// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Thalles Campagnani
/*
 * bench-bandwidth, bench-read, bench-memlat: the memory, as the GPU sees it.
 *
 * They follow the order of t_bench.c: integrity, samples, integrity. A sample repeats
 * its job inside one command buffer until it lasts about TARGET_MS, so that starting
 * a job weighs little. Everything read or written is checked with the clock stopped,
 * and each repetition leaves a trace of its own in the result: one that is lost
 * would otherwise count as a fast one.
 *
 * The buffers are host-visible. On a GPU that shares the memory of the CPU, that is
 * the same memory as any other; on one with its own memory, it may be on the far side
 * of the bus.
 */
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "testGpuFwVulkan.h"

#include "fullscreen.vert.h"
#include "mem_chase.comp.h"
#include "mem_fill.comp.h"
#include "mem_read.comp.h"
#include "mem_tex.frag.h"

constexpr uint32_t DATA = 64u << 20;            /* bytes; far more than the caches of these GPUs */
constexpr uint32_t KIB = 1024;                  /* bytes of one invocation of mem_fill, mem_read */
constexpr uint32_t INVOCATIONS = DATA / KIB;
constexpr uint32_t MAX_REPS = 128;
constexpr uint32_t ROOM = DATA + MAX_REPS * KIB;        /* repetition k starts k KiB further on */
constexpr uint32_t RESEED = 0x10000;            /* above every invocation number: no two alike */
constexpr uint32_t TEX = 2048;                  /* pixels of a side, 4 bytes each */
constexpr uint32_t LINE_WORDS = 16;             /* memlat: one read per 64 bytes */
constexpr uint32_t PC_WORDS = 5;                /* the largest push constants, of mem_read */
constexpr double TARGET_MS = 100;
constexpr uint32_t MAX_SAMPLES = 200;
constexpr VkFormat TEXFMT = VK_FORMAT_R8G8B8A8_UINT;

struct mem {
	struct vk *v;
	struct buf a, b, s;     /* data, copy, small results */
	VkPipelineLayout layout;
	VkPipeline fill, use;   /* use: mem_read or mem_chase */
	VkDescriptorSet set;
};

static enum result pipe_create(struct mem *m, VkPipeline *p, const uint32_t *code, size_t size,
			       const VkSpecializationInfo *spec)
{
	struct vk *v = m->v;
	VkShaderModule cs;

	CHECK(shader_create(v, &cs, code, size));
	VkComputePipelineCreateInfo ci = {
		.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
		.stage = {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_COMPUTE_BIT,
			.module = cs,
			.pName = "main",
			.pSpecializationInfo = spec,
		},
		.layout = m->layout,
	};

	VK_CHECK(v, vkCreateComputePipelines(v->dev, VK_NULL_HANDLE, 1, &ci, nullptr, p));
	vk_track(v, OBJ_PIPELINE, H2U(*p));
	return R_PASS;
}

static enum result mem_init(struct mem *m, struct vk *v, const uint32_t *code, size_t size)
{
	constexpr VkBufferUsageFlags USE = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
					   VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
					   VK_BUFFER_USAGE_TRANSFER_DST_BIT;
	VkDescriptorSetLayout dsl;
	VkDescriptorSetLayoutBinding bind[2];
	VkDescriptorBufferInfo info[2];
	VkWriteDescriptorSet wr[2];

	*m = (struct mem){ .v = v };
	CHECK(buf_create(v, &m->a, ROOM, USE, true));
	CHECK(buf_create(v, &m->s, INVOCATIONS * 4, USE, true));
	for (uint32_t i = 0; i < 2; i++) {
		bind[i] = (VkDescriptorSetLayoutBinding){
			.binding = i,
			.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
		};
	}
	CHECK(desc_create(v, bind, 2, &dsl, &m->set));
	for (uint32_t i = 0; i < 2; i++) {
		info[i] = (VkDescriptorBufferInfo){ i ? m->s.b : m->a.b, 0, VK_WHOLE_SIZE };
		wr[i] = (VkWriteDescriptorSet){
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = m->set,
			.dstBinding = i,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.pBufferInfo = &info[i],
		};
	}
	vkUpdateDescriptorSets(v->dev, 2, wr, 0, nullptr);
	CHECK(layout_create(v, &m->layout, VK_SHADER_STAGE_COMPUTE_BIT, PC_WORDS * 4, &dsl));
	CHECK(pipe_create(m, &m->fill, spv_mem_fill_comp, sizeof(spv_mem_fill_comp), nullptr));
	return code ? pipe_create(m, &m->use, code, size, nullptr) : R_PASS;
}

/* Everything written by shaders and transfers is there for shaders, transfers and the CPU. */
static void all_barrier(VkCommandBuffer cb)
{
	VkMemoryBarrier mb = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
				 VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
				 VK_ACCESS_HOST_READ_BIT,
	};
	constexpr VkPipelineStageFlags GPU = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
					     VK_PIPELINE_STAGE_TRANSFER_BIT;

	vkCmdPipelineBarrier(cb, GPU, GPU | VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0,
			     nullptr);
}

static void dispatch(const struct mem *m, VkCommandBuffer cb, VkPipeline p, const uint32_t pc[PC_WORDS],
		     uint32_t groups)
{
	vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
	vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, m->layout, 0, 1, &m->set, 0,
				nullptr);
	vkCmdPushConstants(cb, m->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, PC_WORDS * 4, pc);
	vkCmdDispatch(cb, groups, 1, 1);
	all_barrier(cb);
}

static void fill(const struct mem *m, VkCommandBuffer cb, uint32_t seed, uint32_t kib)
{
	dispatch(m, cb, m->fill, (uint32_t[PC_WORDS]){ seed, kib * (KIB / 16) }, INVOCATIONS / 32);
}

/* Word w of the KiB that invocation id of mem_fill writes. */
static uint32_t pattern(uint32_t seed, uint32_t id, uint32_t w)
{
	return (id ^ seed) * 0x9E3779B1u + 0x3C6EF372u * (w & 3) + 0x10001001u * (w >> 2);
}

/* ------------------------------------------------------------ the CPU's side */
struct expect {
	uint32_t seed, reps;
	bool reseed;            /* repetition k wrote the pattern of seed + k * RESEED */
};
typedef uint32_t (*word_fn)(uint32_t i, const struct expect *e);

/* Reads of this memory can be uncached, so they go through a block of normal memory. */
static enum result check_words(struct report *r, const char *what, const struct buf *b, uint32_t words,
			       word_fn want, const struct expect *e)
{
	static uint32_t got[4096];
	uint64_t bad = 0;
	uint32_t first = 0, first_got = 0;

	for (uint32_t i = 0; i < words; i += 4096) {
		uint32_t n = words - i < 4096 ? words - i : 4096;

		memcpy(got, b->map + (size_t)i * 4, (size_t)n * 4);
		for (uint32_t j = 0; j < n; j++) {
			if (got[j] != want(i + j, e) && !bad++) {
				first = i + j;
				first_got = got[j];
			}
		}
	}
	r->checked += words;
	r->mismatches += bad;
	if (!bad)
		return R_PASS;
	snprintf(r->detail, sizeof(r->detail),
		 "%s: %" PRIu64 " of %u words wrong, the first at %u: 0x%08x, expected 0x%08x", what, bad,
		 words, first, first_got, want(first, e));
	return R_MISMATCH;
}

/*
 * Each repetition starts 1 KiB after the one before and covers its rest: KiB k is
 * left by repetition k, and all that follows the last start, by the last one.
 */
static uint32_t want_data(uint32_t i, const struct expect *e)
{
	uint32_t kib = i / (KIB / 4), rep = kib < e->reps - 1 ? kib : e->reps - 1;

	return pattern(e->seed + (e->reseed ? rep * RESEED : 0), kib - rep, i % (KIB / 4));
}

static uint32_t want_texel(uint32_t i, const struct expect *e)
{
	uint32_t x = pattern(e->seed, i / (KIB / 4), i % (KIB / 4)), y = 0;

	for (uint32_t c = 0; c < 32; c += 8)
		y |= (((x >> c) + e->reps) & 0xFF) << c;
	return y;
}

/* ------------------------------------------------------------ shapes of a read */
enum mode { ALL, HALF, TWICE, WORDS };           /* as in mem_read.comp */
enum order { APART, TURNS, ALL_TURNS };
struct variant {
	const char *name;
	enum mode mode;
	uint32_t step;          /* bytes read in one step of the loop */
	uint32_t local;         /* invocations of a group */
	uint32_t count;         /* invocations in all */
	uint32_t region;        /* bytes */
	/*
	 * APART: each invocation reads a piece of its own from start to end. TURNS: those of
	 * a group take the steps of its piece in turn; ALL_TURNS: all of them, of the whole.
	 */
	enum order order;
};
constexpr uint32_t READ_WORDS = 4;

/* Sum over what one invocation reads, as the shader makes it. */
static uint32_t variant_sum(const struct variant *t, const uint32_t pc[PC_WORDS], const uint32_t *data,
			    uint32_t id)
{
	static const uint32_t weight[][4] = {
		[ALL] = { 1, 3, 5, 7 }, [HALF] = { 1, 0, 0, 7 }, [TWICE] = { 1, 3, 5, 7 }, [WORDS] = { 1, 1, 1, 1 },
	};
	uint32_t at = id / t->local * pc[1] + id % t->local * pc[2], sum = 0;

	for (uint32_t k = 0; k < pc[0]; k++, at += pc[3]) {
		const uint32_t *w = data + (size_t)(at & pc[4]) * READ_WORDS;

		for (uint32_t i = 0; i < t->step / 4; i++) {
			sum += weight[t->mode][i & 3] * w[i];
			if (t->mode == TWICE)
				sum += 9 * (w[i] ^ 0x5A5A5A5Au);
		}
	}
	return sum;
}

static enum result variant_run(struct mem *m, const struct variant *t, const uint32_t pc[PC_WORDS],
			       const uint32_t *sums, uint32_t reps, struct report *r, double *ms)
{
	struct vk *v = m->v;
	const uint32_t *got = (const uint32_t *)m->s.map;
	VkCommandBuffer cb;

	memset(m->s.map, 0, INVOCATIONS * 4);
	CHECK(cmd_begin(v, &cb));
	for (uint32_t i = 0; i < reps; i++)
		dispatch(m, cb, m->use, pc, t->count / t->local);
	VK_CHECK(v, vkEndCommandBuffer(cb));
	CHECK(timed_submit(v, v->queue, cb, ms));
	vkFreeCommandBuffers(v->dev, v->pool, 1, &cb);
	r->frames += reps;
	r->checked += t->count;
	for (uint32_t id = 0; id < t->count; id++) {
		uint32_t want = 0;

		for (uint32_t k = 0; k < reps; k++)
			want = want * 16777619u + sums[id];
		if (got[id] == want)
			continue;
		r->mismatches++;
		snprintf(r->detail, sizeof(r->detail), "%s: invocation %u has 0x%08x, expected 0x%08x",
			 t->name, id, got[id], want);
		return R_MISMATCH;
	}
	return R_PASS;
}

static uint32_t reps_for(double ms)
{
	double n = TARGET_MS / (ms > 0.1 ? ms : 0.1) + 1;

	return n < MAX_REPS ? (uint32_t)n : MAX_REPS;
}

/* n samples of one shape. The buffer has the pattern of `data`; sums[] is room for INVOCATIONS. */
static enum result variant_measure(struct mem *m, const struct variant *x, const uint32_t *data,
				   uint32_t *sums, uint32_t n, double t[], struct report *r)
{
	const uint32_t reads = x->step / 16, steps = DATA / x->step / x->count;
	const uint32_t spec[3] = { x->local, x->mode, reads };
	const uint32_t pc[PC_WORDS] = {
		steps,
		x->order == ALL_TURNS ? reads * x->local : steps * reads * x->local,
		x->order == APART ? steps * reads : reads,
		x->order == APART ? reads : reads * (x->order == TURNS ? x->local : x->count),
		x->region / 16 - 1,
	};
	const VkSpecializationMapEntry map[3] = { { 0, 0, 4 }, { 1, 4, 4 }, { 2, 8, 4 } };
	const VkSpecializationInfo info = { 3, map, sizeof(spec), spec };
	uint32_t reps;
	double ms;

	CHECK(pipe_create(m, &m->use, spv_mem_read_comp, sizeof(spv_mem_read_comp), &info));
	for (uint32_t id = 0; id < x->count; id++)
		sums[id] = variant_sum(x, pc, data, id);
	CHECK(variant_run(m, x, pc, sums, 1, r, &ms));          /* warm-up */
	CHECK(variant_run(m, x, pc, sums, 1, r, &ms));
	reps = reps_for(ms);
	for (uint32_t s = 0; s < n; s++) {
		CHECK(variant_run(m, x, pc, sums, reps, r, &ms));
		t[s] = ms / reps;
	}
	return R_PASS;
}

/* New data for the reads, compared before use; `data` gets a copy in normal memory. */
static enum result read_data(struct mem *m, uint32_t seed, uint32_t *data, struct report *r)
{
	struct expect e = { .seed = seed, .reps = 1 };
	VkCommandBuffer cb;

	CHECK(cmd_begin(m->v, &cb));
	fill(m, cb, seed, 0);
	CHECK(cmd_submit_wait(m->v, cb));
	CHECK(check_words(r, "data to read", &m->a, DATA / 4, want_data, &e));
	memcpy(data, m->a.map, DATA);
	return R_PASS;
}

/* ------------------------------------------------------------ bench-bandwidth */
struct frames {
	struct img im[2];
	VkFramebuffer fb[2];
	VkDescriptorSet set[2];         /* set[i] samples im[i] */
	VkRenderPass rp;
	VkPipelineLayout layout;
	VkPipeline pipe;
};

static enum result frames_init(struct frames *f, struct vk *v)
{
	VkDescriptorSetLayoutBinding bind = {
		.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
		.descriptorCount = 1,
		.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
	};
	VkSamplerCreateInfo sci = {
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
	};
	VkDescriptorSetLayout dsl[2];
	VkShaderModule vs, fs;
	VkSampler smp;

	CHECK(rp_create(v, &f->rp, TEXFMT, VK_FORMAT_UNDEFINED));
	CHECK(sampler_create(v, &sci, &smp));
	for (uint32_t i = 0; i < 2; i++) {
		CHECK(img_create(v, &f->im[i], TEX, TEX, TEXFMT,
				 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
					 VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
				 VK_SAMPLE_COUNT_1_BIT));
		CHECK(fb_create(v, &f->fb[i], f->rp, &f->im[i], nullptr));
		CHECK(desc_create(v, &bind, 1, &dsl[i], &f->set[i]));
		VkDescriptorImageInfo info = { smp, f->im[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
		VkWriteDescriptorSet wr = {
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = f->set[i],
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.pImageInfo = &info,
		};
		vkUpdateDescriptorSets(v->dev, 1, &wr, 0, nullptr);
	}
	CHECK(layout_create(v, &f->layout, 0, 0, &dsl[0]));
	CHECK(shader_create(v, &vs, spv_fullscreen_vert, sizeof(spv_fullscreen_vert)));
	CHECK(shader_create(v, &fs, spv_mem_tex_frag, sizeof(spv_mem_tex_frag)));
	struct gfx_desc d = { .rp = f->rp, .layout = f->layout, .vs = vs, .fs = fs };

	return gfx_pipeline(v, &f->pipe, &d);
}

/* The first TEX x TEX words of a, to image 0. */
static void frames_load(const struct frames *f, const struct mem *m, VkCommandBuffer cb)
{
	VkBufferImageCopy bic = {
		.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
		.imageExtent = { TEX, TEX, 1 },
	};

	img_barrier(cb, &f->im[0], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
		    VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
		    VK_PIPELINE_STAGE_TRANSFER_BIT);
	vkCmdCopyBufferToImage(cb, m->a.b, f->im[0].i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
	img_barrier(cb, &f->im[0], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT,
		    VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
		    VK_PIPELINE_STAGE_TRANSFER_BIT);
}

/* Repetition k draws image (k + 1) % 2 from the other one. */
static void frames_draw(const struct frames *f, VkCommandBuffer cb, uint32_t k)
{
	uint32_t from = k % 2, to = !from;
	VkClearValue clear = { 0 };
	VkRenderPassBeginInfo rbi = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = f->rp,
		.framebuffer = f->fb[to],
		.renderArea = { { 0, 0 }, { TEX, TEX } },
		.clearValueCount = 1,
		.pClearValues = &clear,
	};
	VkViewport vp = { 0, 0, TEX, TEX, 0, 1 };
	VkRect2D sc = { { 0, 0 }, { TEX, TEX } };

	/* the render pass leaves its image in TRANSFER_SRC_OPTIMAL, as frames_load() does */
	img_barrier(cb, &f->im[from], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		    VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
		    VK_ACCESS_SHADER_READ_BIT,
		    VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
		    VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
	/* the image drawn now was the texture of the repetition before */
	img_barrier(cb, &f->im[to], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
		    VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
		    VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
	vkCmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
	vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, f->pipe);
	vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, f->layout, 0, 1, &f->set[from], 0,
				nullptr);
	vkCmdSetViewport(cb, 0, 1, &vp);
	vkCmdSetScissor(cb, 0, 1, &sc);
	vkCmdDraw(cb, 3, 1, 0, 0);
	vkCmdEndRenderPass(cb);
}

enum way { WRITE, READ, COPY, TEXTURE, WAYS };

/* One sample of WRITE, COPY or TEXTURE: `reps` times the job in one submission, timed;
 * then its check. */
static enum result way_run(struct mem *m, struct frames *f, enum way k, uint32_t seed, uint32_t reps,
			   struct report *r, double *ms)
{
	struct vk *v = m->v;
	struct expect e = { .seed = seed, .reps = reps, .reseed = k == WRITE };
	VkCommandBuffer cb;

	if (k != WRITE) {               /* new data, so that old data cannot pass */
		CHECK(cmd_begin(v, &cb));
		fill(m, cb, seed, 0);
		if (k == TEXTURE)
			frames_load(f, m, cb);
		CHECK(cmd_submit_wait(v, cb));
	}
	CHECK(cmd_begin(v, &cb));
	for (uint32_t i = 0; i < reps; i++) {
		VkBufferCopy bc = { .dstOffset = i * KIB, .size = DATA };

		switch (k) {
		case WRITE:
			fill(m, cb, seed + i * RESEED, i);
			break;
		case COPY:
			vkCmdCopyBuffer(cb, m->a.b, m->b.b, 1, &bc);
			all_barrier(cb);
			break;
		default:
			frames_draw(f, cb, i);
		}
	}
	VK_CHECK(v, vkEndCommandBuffer(cb));
	CHECK(timed_submit(v, v->queue, cb, ms));
	vkFreeCommandBuffers(v->dev, v->pool, 1, &cb);
	r->frames += reps;
	switch (k) {
	case WRITE:
		return check_words(r, "write", &m->a, (DATA + (reps - 1) * KIB) / 4, want_data, &e);
	case COPY:
		return check_words(r, "copy", &m->b, (DATA + (reps - 1) * KIB) / 4, want_data, &e);
	default:
		CHECK(cmd_begin(v, &cb));
		cmd_copy_to_buffer(cb, &f->im[reps % 2], &m->b);
		CHECK(cmd_submit_wait(v, cb));
		return check_words(r, "texture", &m->b, TEX * TEX, want_texel, &e);
	}
}

static uint32_t samples(const struct opts *o)
{
	uint32_t n = OPT(o->frames, 10);

	return n > MAX_SAMPLES ? MAX_SAMPLES : n;
}

static enum result run_bandwidth(struct vk *v, const struct opts *o, struct report *r, uint32_t *data,
				 uint32_t *sums)
{
	/* the fastest shape of bench-read on a BXE-2-32 */
	static const struct variant read = {
		"read", ALL, 256, 32, 128, DATA, ALL_TURNS,
	};
	static const struct {
		const char *name, *unit;
		double bytes;           /* read and written in one repetition */
	} way[WAYS] = {
		[WRITE] = { "write", "ms/64MiB", DATA },
		[READ] = { "read", "ms/64MiB", DATA },
		[COPY] = { "copy", "ms/64MiB", 2.0 * DATA },
		[TEXTURE] = { "texture to render target, 2048x2048", "ms/frame", 2.0 * TEX * TEX * 4 },
	};
	double t[MAX_SAMPLES], gbs[WAYS];
	uint32_t n = samples(o), seed = OPT(o->seed, 1) * 7919u;
	struct frames f;
	struct mem m;

	CHECK(mem_init(&m, v, nullptr, 0));
	CHECK(buf_create(v, &m.b, ROOM, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
			 true));
	CHECK(frames_init(&f, v));
	for (uint32_t k = 0; k < WAYS; k++) {
		if (k == READ) {
			CHECK(read_data(&m, seed += 1009, data, r));
			CHECK(variant_measure(&m, &read, data, sums, n, t, r));
		} else {
			uint32_t reps;
			double ms;

			CHECK(way_run(&m, &f, k, seed += 1009, 1, r, &ms));     /* warm-up */
			CHECK(way_run(&m, &f, k, seed += 1009, 1, r, &ms));
			reps = reps_for(ms);
			for (uint32_t s = 0; s < n; s++) {
				CHECK(way_run(&m, &f, k, seed += 1009, reps, r, &ms));
				t[s] = ms / reps;
			}
		}
		metric_add(r, way[k].name, way[k].unit, t, n);
		gbs[k] = way[k].bytes / 1e6 / r->metric[r->nmetrics - 1].median;
	}
	snprintf(r->detail, sizeof(r->detail),
		 "median GB/s: write %.2f, read %.2f; both ways added: copy %.2f, texture %.2f", gbs[WRITE],
		 gbs[READ], gbs[COPY], gbs[TEXTURE]);
	return R_PASS;
}

/* ------------------------------------------------------------ bench-read */
/*
 * What limits the read of bench-bandwidth? Every variant reads 64 MiB, or as much from
 * a small region again and again, and differs from another one in a single thing.
 */
static enum result run_read(struct vk *v, const struct opts *o, struct report *r, uint32_t *data,
			    uint32_t *sums)
{
	static const struct variant variant[] = {
		{ "1 KiB per step", ALL, KIB, 32, INVOCATIONS, DATA, APART },
		{ "256 bytes per step", ALL, 256, 32, INVOCATIONS, DATA, APART },
		{ "64 bytes per step", ALL, 64, 32, INVOCATIONS, DATA, APART },
		{ "16 bytes per step", ALL, 16, 32, INVOCATIONS, DATA, APART },
		{ "4 bytes per step", WORDS, 16, 32, INVOCATIONS, DATA, APART },
		{ "256 bytes, half the sums", HALF, 256, 32, INVOCATIONS, DATA, APART },
		{ "256 bytes, twice the sums", TWICE, 256, 32, INVOCATIONS, DATA, APART },
		{ "256 bytes, in turns", ALL, 256, 32, INVOCATIONS, DATA, TURNS },
		{ "64 bytes, in turns", ALL, 64, 32, INVOCATIONS, DATA, TURNS },
		{ "256 bytes, groups of 128", ALL, 256, 128, INVOCATIONS, DATA, APART },
		{ "8 KiB again and again", ALL, 256, 32, INVOCATIONS, 8 * KIB, APART },
		{ "8 KiB, half the sums", HALF, 256, 32, INVOCATIONS, 8 * KIB, APART },
		{ "1 invocation", ALL, 256, 1, 1, DATA, ALL_TURNS },
		{ "4 invocations, all in turns", ALL, 256, 4, 4, DATA, ALL_TURNS },
		{ "16 invocations, all in turns", ALL, 256, 16, 16, DATA, ALL_TURNS },
		{ "32 invocations, all in turns", ALL, 256, 32, 32, DATA, ALL_TURNS },
		{ "64 invocations, all in turns", ALL, 256, 32, 64, DATA, ALL_TURNS },
		{ "128 invocations, all in turns", ALL, 256, 32, 128, DATA, ALL_TURNS },
		{ "512 invocations, all in turns", ALL, 256, 32, 512, DATA, ALL_TURNS },
		{ "512 invocations, 128 KiB apart", ALL, 256, 32, 512, DATA, APART },
	};
	constexpr uint32_t N = sizeof(variant) / sizeof(variant[0]);
	static_assert(N <= MAX_METRICS);
	double t[MAX_SAMPLES], best = 0, small = 0;
	uint32_t n = samples(o), seed = OPT(o->seed, 1) * 7919u, top = 0;
	struct mem m;

	CHECK(mem_init(&m, v, nullptr, 0));
	CHECK(read_data(&m, seed, data, r));
	for (uint32_t i = 0; i < N; i++) {
		const struct variant *x = &variant[i];
		double gbs;

		CHECK(variant_measure(&m, x, data, sums, n, t, r));
		metric_add(r, x->name, "ms/64MiB", t, n);
		gbs = DATA / 1e6 / r->metric[r->nmetrics - 1].median;
		if (x->region != DATA) {
			small = gbs > small ? gbs : small;
		} else if (gbs > best) {
			best = gbs;
			top = i;
		}
	}
	snprintf(r->detail, sizeof(r->detail), "best median GB/s: %.2f in 64 MiB (%s), %.2f in 8 KiB", best,
		 variant[top].name, small);
	return R_PASS;
}

typedef enum result (*read_test)(struct vk *v, const struct opts *o, struct report *r, uint32_t *data,
				 uint32_t *sums);

static enum result with_arrays(read_test run, struct vk *v, const struct opts *o, struct report *r)
{
	uint32_t *data = malloc(DATA), *sums = malloc(INVOCATIONS * 4);
	char detail[sizeof(r->detail)];
	enum result res = R_SETUP;

	if (data && sums)
		res = bench_integrity(v, r, "before");
	if (res == R_PASS)
		res = run(v, o, r, data, sums);
	free(data);
	free(sums);
	CHECK(res);
	memcpy(detail, r->detail, sizeof(detail));
	CHECK(bench_integrity(v, r, "after"));
	memcpy(r->detail, detail, sizeof(detail));
	return R_PASS;
}

enum result test_bench_bandwidth(struct vk *v, const struct opts *o, struct report *r)
{
	return with_arrays(run_bandwidth, v, o, r);
}

enum result test_bench_read(struct vk *v, const struct opts *o, struct report *r)
{
	return with_arrays(run_read, v, o, r);
}

/* ------------------------------------------------------------ bench-memlat */
/* One cycle through all the lines, in random order: next[] in lines. */
static void ring(uint32_t *next, uint32_t lines, uint32_t seed)
{
	uint32_t x = seed;

	for (uint32_t i = 0; i < lines; i++)
		next[i] = i;
	for (uint32_t i = lines - 1; i; i--) {          /* Sattolo: a single cycle */
		x = x * 1664525u + 1013904223u;

		uint32_t j = (uint32_t)(((uint64_t)x * i) >> 32), y = next[i];

		next[i] = next[j];
		next[j] = y;
	}
}

static enum result chase(struct mem *m, const uint32_t *next, uint32_t lines, uint32_t *at,
			 uint32_t steps, struct report *r, double *ms)
{
	struct vk *v = m->v;
	uint32_t pc[PC_WORDS] = { *at * LINE_WORDS, steps, lines * LINE_WORDS - 1 }, got[2], p = *at, sum = 0;
	VkCommandBuffer cb;

	memset(m->s.map, 0xA5, sizeof(got));
	CHECK(cmd_begin(v, &cb));
	dispatch(m, cb, m->use, pc, 1);
	VK_CHECK(v, vkEndCommandBuffer(cb));
	CHECK(timed_submit(v, v->queue, cb, ms));
	vkFreeCommandBuffers(v->dev, v->pool, 1, &cb);
	for (uint32_t i = 0; i < steps; i++) {
		p = next[p];
		sum += p * LINE_WORDS;
	}
	memcpy(got, m->s.map, sizeof(got));
	r->frames++;
	r->checked += 2;
	*at = p;
	if (got[0] == p * LINE_WORDS && got[1] == sum)
		return R_PASS;
	r->mismatches++;
	snprintf(r->detail, sizeof(r->detail),
		 "%u KiB, %u reads: ends at 0x%08x with sum 0x%08x, expected 0x%08x and 0x%08x",
		 lines * LINE_WORDS / 256, steps, got[0], got[1], p * LINE_WORDS, sum);
	return R_MISMATCH;
}

static enum result run_memlat(struct vk *v, const struct opts *o, struct report *r, uint32_t *next)
{
	constexpr uint32_t MIN_STEPS = 2000;
	constexpr uint32_t MAX_STEPS = 4000000;
	double t[MAX_SAMPLES], first = 0, last = 0;
	uint32_t n = samples(o), seed = OPT(o->seed, 1);
	struct mem m;

	CHECK(mem_init(&m, v, spv_mem_chase_comp, sizeof(spv_mem_chase_comp)));
	for (uint32_t bytes = 4096; bytes <= DATA; bytes *= 4) {
		uint32_t lines = bytes / (LINE_WORDS * 4), at = 0, steps;
		uint32_t line[LINE_WORDS];
		char name[40];
		double ms;

		ring(next, lines, seed + bytes);
		for (uint32_t i = 0; i < lines; i++) {
			for (uint32_t w = 0; w < LINE_WORDS; w++)
				line[w] = ~i;           /* never read */
			line[0] = next[i] * LINE_WORDS;
			memcpy(m.a.map + (size_t)i * sizeof(line), line, sizeof(line));
		}
		CHECK(chase(&m, next, lines, &at, MIN_STEPS, r, &ms));
		CHECK(chase(&m, next, lines, &at, MIN_STEPS * 10, r, &ms));

		double want = TARGET_MS / (ms > 0.01 ? ms : 0.01) * MIN_STEPS * 10;

		steps = want > MAX_STEPS ? MAX_STEPS : want < MIN_STEPS ? MIN_STEPS : (uint32_t)want;
		for (uint32_t s = 0; s < n; s++) {
			CHECK(chase(&m, next, lines, &at, steps, r, &ms));
			t[s] = ms * 1e6 / steps;
		}
		snprintf(name, sizeof(name), "%u %s", bytes >> 20 ? bytes >> 20 : bytes >> 10,
			 bytes >> 20 ? "MiB" : "KiB");
		metric_add(r, name, "ns/read", t, n);
		last = r->metric[r->nmetrics - 1].median;
		if (bytes == 4096)
			first = last;
	}
	snprintf(r->detail, sizeof(r->detail),
		 "one read at a time, random 64-byte lines: %.0f ns in 4 KiB, %.0f ns in 64 MiB", first, last);
	return R_PASS;
}

enum result test_bench_memlat(struct vk *v, const struct opts *o, struct report *r)
{
	uint32_t *next = malloc(DATA / LINE_WORDS);
	char detail[sizeof(r->detail)];
	enum result res;

	if (!next)
		return R_SETUP;
	res = bench_integrity(v, r, "before");
	if (res == R_PASS)
		res = run_memlat(v, o, r, next);
	free(next);
	CHECK(res);
	memcpy(detail, r->detail, sizeof(detail));
	CHECK(bench_integrity(v, r, "after"));
	memcpy(r->detail, detail, sizeof(detail));
	return R_PASS;
}
