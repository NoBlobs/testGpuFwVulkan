// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Thalles Campagnani
/*
 * The bench group: times, from what depends most on the firmware to what depends
 * most on the hardware.
 *   bench-latency, bench-throughput, bench-contexts, bench-preempt,
 *   (bench-recovery, in t_hwr_more.c,) bench-wakeup, bench-partial, bench-hw,
 *   (bench-bandwidth and bench-memlat, in t_bench_mem.c).
 *
 * The order in every one of them:
 *   1. integrity: jobs of every kind, and the ones to measure, checked, not timed;
 *   2. only if that passed, the samples. What is timed is only the submission and
 *      the wait for its fence. Command buffers are recorded before; results are read
 *      back and checked after each sample, with the clock stopped;
 *   3. the integrity check again.
 * Anything wrong at any point fails the test and drops its times: a firmware that
 * skips work is not a fast one.
 *
 * A time covers the driver, the kernel, the firmware and the GPU. It tells
 * firmwares apart only when all the rest is the same, the GPU clock included;
 * bench-hw is the control: if it changes, the clock changed.
 * Every metric is a time, so lower is better. --frames sets the samples.
 */
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "testGpuFwVulkan.h"

#include "accum.comp.h"
#include "color.frag.h"
#include "fullscreen.vert.h"

constexpr VkFormat FMT = VK_FORMAT_R8G8B8A8_UNORM;
constexpr uint32_t MAX_SAMPLES = 2000;

static uint32_t samples(const struct opts *o, uint32_t def)
{
	uint32_t n = OPT(o->frames, def);

	return n > MAX_SAMPLES ? MAX_SAMPLES : n;
}

/* Submit an ended command buffer and wait for it; *ms is the time of just that. */
enum result timed_submit(struct vk *v, VkQueue q, VkCommandBuffer cb, double *ms)
{
	VkSubmitInfo si = {
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.commandBufferCount = 1,
		.pCommandBuffers = &cb,
	};

	VK_CHECK(v, vkResetFences(v->dev, 1, &v->fence));

	double t0 = now_ms();
	VkResult s = vkQueueSubmit(q, 1, &si, v->fence);
	VkResult w = s == VK_SUCCESS ?
			     vkWaitForFences(v->dev, 1, &v->fence, VK_TRUE, v->timeout_ns) : s;

	*ms = now_ms() - t0;
	enum result res = VK_TRY(v, w);

	if (res == R_TIMEOUT)
		v->lost = true;         /* do not wait for it in vk_fini() */
	return res;
}

/* Run a workload once, timed; then read it back, untimed, and check it. */
static enum result timed_job(struct wload *w, uint32_t n, uint32_t seed, struct report *r, double *ms)
{
	VkCommandBuffer cb;

	wl_prepare(w, n, seed);
	CHECK(cmd_begin_on(w->v, w->pool, &cb));
	wl_record(w, cb, false);
	VK_CHECK(w->v, vkEndCommandBuffer(cb));
	CHECK(timed_submit(w->v, w->queue, cb, ms));
	vkFreeCommandBuffers(w->v->dev, w->pool, 1, &cb);
	if (w->k != WL_CDM) {
		CHECK(cmd_begin(w->v, &cb));
		cmd_copy_to_buffer(cb, &w->color, &w->out);
		CHECK(cmd_submit_wait(w->v, cb));
	}
	return wl_check(w, r, wl_name(w->k));
}

enum result bench_integrity(struct vk *v, struct report *r, const char *when)
{
	static const uint32_t amount[WL_KINDS] = {
		[WL_CDM] = 256, [WL_3D] = 64, [WL_TA] = 20000, [WL_XFER] = 1,
	};

	for (uint32_t k = 0; k < WL_KINDS; k++) {
		struct wload w;
		double ms;
		enum result res = wl_init(&w, v, k, 64);

		if (res == R_PASS)
			res = timed_job(&w, amount[k], 0x1234567u + k, r, &ms);
		if (res != R_PASS) {
			char why[sizeof(r->detail)];

			snprintf(why, sizeof(why), "%s", r->detail);
			snprintf(r->detail, sizeof(r->detail), "integrity %s the measurement: %.130s", when,
				 why[0] ? why : result_name(res));
			return res;
		}
	}
	return R_PASS;
}

typedef enum result (*bench_fn)(struct vk *v, const struct opts *o, struct report *r);

/* A benchmark on the test's own device, between two integrity checks of it. */
static enum result guarded(struct vk *v, const struct opts *o, struct report *r, bench_fn run)
{
	CHECK(bench_integrity(v, r, "before"));
	CHECK(run(v, o, r));
	return bench_integrity(v, r, "after");
}

/*
 * Where the time of round s goes: rounds 1 to n are the samples; round 0 (warm-up)
 * and round n + 1 run and check the same jobs, but their time is dropped.
 */
static double *slot(double *t, uint32_t s, uint32_t n)
{
	static double dropped;

	return s && s <= n ? &t[s - 1] : &dropped;
}

/* ------------------------------------------------------------ bench-latency */
static enum result run_latency(struct vk *v, const struct opts *o, struct report *r)
{
	static const enum wl_kind kinds[3] = { WL_CDM, WL_3D, WL_XFER };
	static const char *const name[3] = { "dispatch", "render", "copy" };
	static double t[MAX_SAMPLES];
	uint32_t n = samples(o, 300), warm = 20, seed = OPT(o->seed, 1);

	for (uint32_t i = 0; i < 3; i++) {
		struct wload w;
		double ms;

		CHECK(wl_init(&w, v, kinds[i], 16));
		for (uint32_t s = 0; s < warm + n + 1; s++) {
			CHECK(timed_job(&w, 1, seed + s * 7919u, r, &ms));
			if (s >= warm && s < warm + n)
				t[s - warm] = ms * 1e3;
		}
		metric_add(r, name[i], "us", t, n);
	}
	snprintf(r->detail, sizeof(r->detail), "one tiny job at a time, every result checked");
	return R_PASS;
}

/* ------------------------------------------------------------ queues full of tiny jobs */
typedef void (*record_fn)(void *lane, uint32_t step, VkCommandBuffer cb);

/*
 * n one-command-buffer submissions, number i to device i % nv, all recorded
 * beforehand and submitted without waiting. *us is the time per submission.
 */
static enum result flood(struct vk *const *v, void *const *lane, uint32_t nv, uint32_t n,
			 record_fn rec, double *us)
{
	VkCommandBuffer *cb = calloc(n, sizeof(VkCommandBuffer));
	enum result res = cb ? R_PASS : R_SETUP;

	for (uint32_t i = 0; res == R_PASS && i < n; i++) {
		res = cmd_begin(v[i % nv], &cb[i]);
		if (res != R_PASS)
			break;
		rec(lane[i % nv], i / nv, cb[i]);
		res = VK_TRY(v[i % nv], vkEndCommandBuffer(cb[i]));
	}
	for (uint32_t d = 0; res == R_PASS && d < nv; d++)
		res = VK_TRY(v[d], vkResetFences(v[d]->dev, 1, &v[d]->fence));

	double t0 = now_ms();

	for (uint32_t i = 0; res == R_PASS && i < n; i++) {
		struct vk *x = v[i % nv];
		VkSubmitInfo si = {
			.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
			.commandBufferCount = 1,
			.pCommandBuffers = &cb[i],
		};

		res = VK_TRY(x, vkQueueSubmit(x->queue, 1, &si,
					      i + nv >= n ? x->fence : VK_NULL_HANDLE));
	}
	for (uint32_t d = 0; res == R_PASS && d < nv; d++)
		res = VK_TRY(v[d], vkWaitForFences(v[d]->dev, 1, &v[d]->fence, VK_TRUE,
						   v[d]->timeout_ns));
	*us = (now_ms() - t0) * 1e3 / n;
	if (res == R_TIMEOUT)
		for (uint32_t d = 0; d < nv; d++)
			v[d]->lost = true;
	for (uint32_t i = 0; res == R_PASS && i < n; i++)
		vkFreeCommandBuffers(v[i % nv]->dev, v[i % nv]->pool, 1, &cb[i]);
	free(cb);
	return res;
}

/* Dispatches of one workgroup, each depending on the one before. */
constexpr uint32_t CHAIN_WORDS = 64;

struct chain {
	struct buf b;
	VkPipelineLayout layout;
	VkPipeline pipe;
	VkDescriptorSet set;
};

static enum result chain_init(struct chain *c, struct vk *v)
{
	CHECK(buf_create(v, &c->b, CHAIN_WORDS * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true));
	return compute_pipeline(v, spv_accum_comp, sizeof(spv_accum_comp), 4, &c->b, &c->layout,
				&c->pipe, &c->set);
}

static void chain_reset(struct chain *c, uint32_t seed)
{
	for (uint32_t i = 0; i < CHAIN_WORDS; i++) {
		uint32_t x = i ^ seed;

		memcpy(c->b.map + (size_t)i * 4, &x, 4);
	}
}

static void chain_record(void *lane, uint32_t step, VkCommandBuffer cb)
{
	const struct chain *c = lane;
	VkMemoryBarrier mb = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
				 VK_ACCESS_HOST_READ_BIT,
	};

	vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipe);
	vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->layout, 0, 1, &c->set, 0,
				nullptr);
	vkCmdPushConstants(cb, c->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &step);
	vkCmdDispatch(cb, 1, 1, 1);
	vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
			     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
			     &mb, 0, nullptr, 0, nullptr);
}

static enum result chain_check(const struct chain *c, uint32_t seed, uint32_t steps,
			       struct report *r, const char *what)
{
	uint64_t bad = 0;

	for (uint32_t i = 0; i < CHAIN_WORDS; i++) {
		uint32_t x = i ^ seed, got;

		for (uint32_t s = 0; s < steps; s++)
			x = x * 1664525u + 1013904223u + s;
		memcpy(&got, c->b.map + (size_t)i * 4, 4);
		bad += got != x;
	}
	r->frames += steps;
	r->checked += CHAIN_WORDS;
	r->mismatches += bad;
	if (!bad)
		return R_PASS;
	snprintf(r->detail, sizeof(r->detail),
		 "%s: %" PRIu64 " of %u words wrong after %u dispatches: work lost or reordered", what,
		 bad, CHAIN_WORDS, steps);
	return R_MISMATCH;
}

/* Renders that each add 1/255 to every pixel of what the one before left. */
constexpr uint32_t ADD_PX = 16;

struct adder {
	struct img color;
	struct buf rb;
	VkRenderPass rp;
	VkFramebuffer fb;
	VkPipelineLayout layout;
	VkPipeline pipe;
};

static enum result adder_init(struct adder *a, struct vk *v)
{
	struct rp_desc rd = { .color = FMT, .color_load = true };
	VkShaderModule vs, fs;

	CHECK(img_create(v, &a->color, ADD_PX, ADD_PX, FMT,
			 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
				 VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_SAMPLE_COUNT_1_BIT));
	CHECK(buf_create(v, &a->rb, ADD_PX * ADD_PX * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true));
	CHECK(rp_build(v, &a->rp, &rd));
	CHECK(fb_create(v, &a->fb, a->rp, &a->color, nullptr));
	CHECK(shader_create(v, &vs, spv_fullscreen_vert, sizeof(spv_fullscreen_vert)));
	CHECK(shader_create(v, &fs, spv_color_frag, sizeof(spv_color_frag)));
	CHECK(layout_create(v, &a->layout, VK_SHADER_STAGE_FRAGMENT_BIT, 12, nullptr));
	struct gfx_desc d = { .rp = a->rp, .layout = a->layout, .vs = vs, .fs = fs, .blend_add = true };

	return gfx_pipeline(v, &a->pipe, &d);
}

/* Clear to zero and leave the image as a render leaves it. */
static enum result adder_reset(struct adder *a, struct vk *v)
{
	VkClearColorValue zero = { .float32 = { 0, 0, 0, 0 } };
	VkImageSubresourceRange all = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
	VkCommandBuffer cb;

	CHECK(cmd_begin(v, &cb));
	img_barrier(cb, &a->color, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
		    VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
		    VK_PIPELINE_STAGE_TRANSFER_BIT);
	vkCmdClearColorImage(cb, a->color.i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &all);
	img_barrier(cb, &a->color, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT,
		    VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
		    VK_PIPELINE_STAGE_TRANSFER_BIT);
	return cmd_submit_wait(v, cb);
}

static void adder_record(void *lane, uint32_t step, VkCommandBuffer cb)
{
	const struct adder *a = lane;
	uint32_t pc[3] = { 0x01010101u, 0, 0 };         /* iters 0: the colour itself */
	VkRenderPassBeginInfo rbi = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = a->rp,
		.framebuffer = a->fb,
		.renderArea = { { 0, 0 }, { ADD_PX, ADD_PX } },
	};
	VkViewport vp = { 0, 0, ADD_PX, ADD_PX, 0, 1 };
	VkRect2D sc = { { 0, 0 }, { ADD_PX, ADD_PX } };

	(void)step;
	img_barrier(cb, &a->color, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
		    VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
		    VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
		    VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
	vkCmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
	vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, a->pipe);
	vkCmdSetViewport(cb, 0, 1, &vp);
	vkCmdSetScissor(cb, 0, 1, &sc);
	vkCmdPushConstants(cb, a->layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), pc);
	vkCmdDraw(cb, 3, 1, 0, 0);
	vkCmdEndRenderPass(cb);
}

static struct rgba solid(uint32_t x, uint32_t y, const void *ctx)
{
	(void)x;
	(void)y;
	return rgba_of(*(const uint32_t *)ctx);
}

/* Copies of 64 bytes, each to a place of its own. */
constexpr uint32_t CHUNK = 64;

struct copier {
	struct buf src, dst;
};

static void copier_record(void *lane, uint32_t step, VkCommandBuffer cb)
{
	const struct copier *c = lane;
	VkBufferCopy bc = { .srcOffset = step * CHUNK, .dstOffset = step * CHUNK, .size = CHUNK };
	VkMemoryBarrier mb = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_HOST_READ_BIT,
	};

	vkCmdCopyBuffer(cb, c->src.b, c->dst.b, 1, &bc);
	vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb,
			     0, nullptr, 0, nullptr);
}

static enum result run_throughput(struct vk *v, const struct opts *o, struct report *r)
{
	constexpr uint32_t JOBS = 500;
	constexpr uint32_t RENDERS = 250;       /* at most 255: the result is a colour */
	static double t[MAX_SAMPLES];
	uint32_t n = samples(o, 10), seed = OPT(o->seed, 1);
	struct chain c;
	struct adder a;
	struct copier k;
	void *lane;

	CHECK(chain_init(&c, v));
	CHECK(adder_init(&a, v));
	CHECK(buf_create(v, &k.src, JOBS * CHUNK, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true));
	CHECK(buf_create(v, &k.dst, JOBS * CHUNK, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true));
	lane = &c;
	for (uint32_t s = 0; s <= n + 1; s++) {
		chain_reset(&c, seed + s);
		CHECK(flood(&v, &lane, 1, JOBS, chain_record, slot(t, s, n)));
		CHECK(chain_check(&c, seed + s, JOBS, r, "queued dispatches"));
	}
	metric_add(r, "dispatch, each after the last", "us/job", t, n);
	lane = &a;
	for (uint32_t s = 0; s <= n + 1; s++) {
		uint32_t want = RENDERS * 0x01010101u;
		VkCommandBuffer cb;

		CHECK(adder_reset(&a, v));
		CHECK(flood(&v, &lane, 1, RENDERS, adder_record, slot(t, s, n)));
		CHECK(cmd_begin(v, &cb));
		cmd_copy_to_buffer(cb, &a.color, &a.rb);
		CHECK(cmd_submit_wait(v, cb));
		r->frames += RENDERS;
		CHECK(check_rgba(v, r, "queued renders", a.rb.map, ADD_PX, ADD_PX, solid, &want));
	}
	metric_add(r, "render, each on top of the last", "us/job", t, n);
	lane = &k;
	for (uint32_t s = 0; s <= n + 1; s++) {
		for (uint32_t i = 0; i < JOBS * CHUNK / 4; i++) {
			uint32_t x = lcg(i ^ (seed + s), 2);

			memcpy(k.src.map + (size_t)i * 4, &x, 4);
		}
		memset(k.dst.map, 0xA5, JOBS * CHUNK);
		CHECK(flood(&v, &lane, 1, JOBS, copier_record, slot(t, s, n)));
		r->frames += JOBS;
		r->checked += JOBS * CHUNK / 4;
		if (memcmp(k.src.map, k.dst.map, JOBS * CHUNK)) {
			r->mismatches++;
			snprintf(r->detail, sizeof(r->detail), "queued copies: the copy differs");
			return R_MISMATCH;
		}
	}
	metric_add(r, "copy, independent", "us/job", t, n);
	snprintf(r->detail, sizeof(r->detail),
		 "%u dispatches, %u renders, %u copies per sample, all of them accounted for", JOBS,
		 RENDERS, JOBS);
	return R_PASS;
}

/* ------------------------------------------------------------ bench-contexts */
enum result test_bench_contexts(struct vk *v, const struct opts *o, struct report *r)
{
	constexpr uint32_t MAX_DEV = 16;
	constexpr uint32_t JOBS = 336;          /* a multiple of every count below */
	static const uint32_t count[] = { 1, 2, 4, 7, 8, 16 };
	static double t[MAX_SAMPLES];
	struct vk *dev = calloc(MAX_DEV, sizeof(*dev)), *vs[MAX_DEV];
	struct chain c[MAX_DEV];
	void *lane[MAX_DEV];
	uint32_t n = samples(o, 10), seed = OPT(o->seed, 1), made = 0;
	enum result res = dev ? R_PASS : R_SETUP;

	(void)v;                /* devices of its own */
	for (; res == R_PASS && made < MAX_DEV; made++) {
		vs[made] = &dev[made];
		lane[made] = &c[made];
		res = vk_init(&dev[made], o);
		if (res == R_PASS)
			res = chain_init(&c[made], &dev[made]);
		if (res == R_PASS)
			res = bench_integrity(&dev[made], r, "before");
	}
	for (size_t k = 0; res == R_PASS && k < sizeof(count) / sizeof(count[0]); k++) {
		uint32_t nd = count[k];
		char name[40];

		snprintf(name, sizeof(name), "%u device%s in turn", nd, nd > 1 ? "s" : "");
		for (uint32_t s = 0; res == R_PASS && s <= n + 1; s++) {
			for (uint32_t d = 0; d < nd; d++)
				chain_reset(&c[d], seed + s * 31u + d);
			res = flood(vs, lane, nd, JOBS, chain_record, slot(t, s, n));
			for (uint32_t d = 0; res == R_PASS && d < nd; d++)
				res = chain_check(&c[d], seed + s * 31u + d, JOBS / nd, r, name);
		}
		if (res == R_PASS)
			metric_add(r, name, "us/job", t, n);
	}
	for (uint32_t i = 0; res == R_PASS && i < made; i++)
		res = bench_integrity(&dev[i], r, "after");
	for (uint32_t i = 0; i < made; i++)
		vk_fini(&dev[i]);
	free(dev);
	if (res == R_PASS)
		snprintf(r->detail, sizeof(r->detail),
			 "%u tiny dispatches per sample, shared by the devices, every chain checked", JOBS);
	return res;
}

/* ------------------------------------------------------------ bench-preempt */
enum result test_bench_preempt(struct vk *v, const struct opts *o, struct report *r)
{
	constexpr uint32_t LONG_MS = 600;       /* the aim; the report has the real time */
	static const uint32_t probe_n[3] = { 1, 1, 2 };
	static double t[MAX_SAMPLES];
	uint32_t n = samples(o, 16), seed = OPT(o->seed, 1);
	struct opts ol = *o, oh = *o;
	struct vk *d = calloc(2, sizeof(*d));
	enum result res;
	bool prio = false;

	(void)v;
	if (!d)
		return R_SETUP;
	ol.priority = PRIO_LOW;
	oh.priority = PRIO_HIGH;
	res = vk_init(&d[0], &ol);
	if (res == R_PASS)
		res = vk_init(&d[1], &oh);
	if (res == R_PASS)
		prio = d[0].has_prio && d[1].has_prio;
	for (uint32_t i = 0; res == R_PASS && i < 2; i++)
		res = bench_integrity(&d[i], r, "before");
	for (uint32_t k = 0; res == R_PASS && k <= WL_TA; k++) {
		struct wload lo, hi;
		uint32_t amount = 0, got = 0;
		char name[40];

		res = wl_init(&lo, &d[0], k, 256);
		if (res == R_PASS)
			res = wl_init(&hi, &d[1], k, 64);
		if (res == R_PASS)
			res = wl_calibrate(&lo, r, LONG_MS, &amount);
		for (uint32_t s = 0; res == R_PASS && s < n; s++)
			res = timed_job(&hi, probe_n[k], seed + s, r, &t[s]);
		if (res != R_PASS)
			break;
		snprintf(name, sizeof(name), "%s, alone", wl_name(k));
		metric_add(r, name, "ms", t, n);
		double alone;

		res = timed_job(&lo, amount, seed, r, &alone);
		if (res != R_PASS)
			break;
		snprintf(name, sizeof(name), "%s, the long job itself", wl_name(k));
		metric_add(r, name, "ms", &alone, 1);
		/* a probe held up by the long job takes all of it: then few samples, not many */
		for (uint32_t l = 0; res == R_PASS && l < 4 && got < n; l++) {
			res = wl_start(&lo, amount, seed + l);
			sleep_for_ms(30);
			while (res == R_PASS && got < n &&
			       vkGetFenceStatus(d[0].dev, lo.fence) == VK_NOT_READY) {
				res = timed_job(&hi, probe_n[k], seed + 100 + got, r, &t[got]);
				got++;
				sleep_for_ms(10);
			}
			if (res == R_PASS)
				res = wl_finish(&lo, r, "the long job");
		}
		if (res != R_PASS)
			break;
		snprintf(name, sizeof(name), "%s, behind a long job", wl_name(k));
		metric_add(r, name, "ms", t, got);
	}
	for (uint32_t i = 0; res == R_PASS && i < 2; i++)
		res = bench_integrity(&d[i], r, "after");
	for (uint32_t i = 0; i < 2; i++)
		vk_fini(&d[i]);
	free(d);
	if (res == R_PASS)
		snprintf(r->detail, sizeof(r->detail), "%s",
			 prio ? "HIGH against LOW priority" :
				"PRIORITIES NOT AVAILABLE: both devices have the same one");
	return res;
}

/* ------------------------------------------------------------ bench-wakeup */
static enum result run_wakeup(struct vk *v, const struct opts *o, struct report *r)
{
	static double on[MAX_SAMPLES], off[MAX_SAMPLES];
	uint32_t n = samples(o, 8), seed = OPT(o->seed, 1), delay = 0;
	bool forced = o->idle_ms != 0;
	struct wload w;
	char dir[512];

	if (!forced && !pm_dir(dir, sizeof(dir), &delay)) {
		snprintf(r->detail, sizeof(r->detail), "no GPU with runtime PM (control = auto)");
		return R_SKIP;
	}
	CHECK(wl_init(&w, v, WL_CDM, 16));
	for (uint32_t s = 0; s < n + 5; s++)
		CHECK(timed_job(&w, 1, seed + s, r, &on[s < 5 ? 0 : s - 5]));
	for (uint32_t s = 0; s < n; s++) {
		if (forced) {
			sleep_for_ms(o->idle_ms);
		} else {
			double t0 = now_ms();

			while (!runtime_suspended(dir)) {
				if (now_ms() - t0 > delay + 1000.0) {
					snprintf(r->detail, sizeof(r->detail),
						 "the GPU stays on %u ms after its autosuspend delay "
						 "(--idle-ms measures anyway)", 1000);
					return R_SKIP;
				}
				sleep_for_ms(20);
			}
		}
		CHECK(timed_job(&w, 1, seed + 1000 + s, r, &off[s]));
	}
	metric_add(r, "dispatch, GPU on", "ms", on, n);
	metric_add(r, forced ? "dispatch, after --idle-ms" : "dispatch, GPU powered off", "ms", off, n);
	if (forced)
		snprintf(r->detail, sizeof(r->detail), "after %u ms idle; power-off NOT confirmed",
			 o->idle_ms);
	else
		snprintf(r->detail, sizeof(r->detail),
			 "powered off before every sample (runtime_status = suspended)");
	return R_PASS;
}

/* ------------------------------------------------------------ bench-partial */
static enum result run_partial(struct vk *v, const struct opts *o, struct report *r)
{
	static double t[MAX_SAMPLES];
	uint32_t w = OPT(o->width, 1024), h = OPT(o->height, 1024);
	uint32_t n = samples(o, 8), seed = OPT(o->seed, 1);
	uint64_t first = OPT(o->tris, 100000), limit = first;
	struct img color, depth;
	struct buf rb;
	VkRenderPass rp;
	VkFramebuffer fb;
	VkPipelineLayout layout;
	VkPipeline pipe;
	VkFormatProperties fp;
	bool seen = false;

	vkGetPhysicalDeviceFormatProperties(v->phys, VK_FORMAT_D32_SFLOAT, &fp);
	if (!v->feat.fragmentStoresAndAtomics ||
	    !(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)) {
		snprintf(r->detail, sizeof(r->detail), "needs fragment stores and D32_SFLOAT");
		return R_SKIP;
	}
	CHECK(partial_probe(v, w, h, &limit, &seen, r));
	if (!seen) {
		snprintf(r->detail, sizeof(r->detail),
			 "no partial render with %" PRIu64 " triangles: nothing to compare", limit);
		return R_SKIP;
	}
	/* the probe goes up by half each time: half of a later count had no partial render */
	if (limit == first) {
		snprintf(r->detail, sizeof(r->detail),
			 "fragments run before the geometry ends with only %" PRIu64
			 " triangles: not a tile-based GPU, or a lower -t is needed", limit);
		return R_SKIP;
	}
	CHECK(img_create(v, &color, w, h, FMT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
				 VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_SAMPLE_COUNT_1_BIT));
	CHECK(img_create(v, &depth, w, h, VK_FORMAT_D32_SFLOAT,
			 VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_SAMPLE_COUNT_1_BIT));
	CHECK(buf_create(v, &rb, (VkDeviceSize)w * h * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true));
	CHECK(rp_create(v, &rp, FMT, VK_FORMAT_D32_SFLOAT));
	CHECK(fb_create(v, &fb, rp, &color, &depth));
	CHECK(grid_pipeline(v, &pipe, &layout, rp, true));
	for (uint32_t over = 0; over < 2; over++) {
		struct grid g;
		char name[40];

		grid_plan(&g, w, h, over ? limit : limit / 2, 2);
		g.final_layer = 0;
		for (uint32_t s = 0; s <= n + 1; s++) {
			VkClearValue clear[2] = { [1] = { .depthStencil = { 1.0f, 0 } } };
			VkRenderPassBeginInfo rbi = {
				.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
				.renderPass = rp,
				.framebuffer = fb,
				.renderArea = { { 0, 0 }, { w, h } },
				.clearValueCount = 2,
				.pClearValues = clear,
			};
			VkViewport vp = { 0, 0, (float)w, (float)h, 0, 1 };
			VkRect2D sc = { { 0, 0 }, { w, h } };
			VkCommandBuffer cb;
			double ms;

			g.seed = seed + s * 104729u;
			CHECK(cmd_begin(v, &cb));
			vkCmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
			vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
			vkCmdSetViewport(cb, 0, 1, &vp);
			vkCmdSetScissor(cb, 0, 1, &sc);
			grid_draw(cb, layout, &g, true, 1);
			vkCmdEndRenderPass(cb);
			VK_CHECK(v, vkEndCommandBuffer(cb));
			CHECK(timed_submit(v, v->queue, cb, &ms));
			vkFreeCommandBuffers(v->dev, v->pool, 1, &cb);
			*slot(t, s, n) = ms * 1e6 / (double)grid_tris(&g);
			CHECK(cmd_begin(v, &cb));
			cmd_copy_to_buffer(cb, &color, &rb);
			CHECK(cmd_submit_wait(v, cb));
			r->frames++;
			CHECK(check_rgba(v, r, over ? "over the limit" : "under the limit", rb.map, w, h,
					 grid_expect, &g));
		}
		snprintf(name, sizeof(name), "%.2fM triangles, %s", (double)grid_tris(&g) / 1e6,
			 over ? "partial" : "one render");
		metric_add(r, name, "ms/Mtri", t, n);
	}
	snprintf(r->detail, sizeof(r->detail),
		 "%ux%u + D32, half and all of the %" PRIu64 " triangles that give a partial render", w, h,
		 limit);
	return R_PASS;
}

/* ------------------------------------------------------------ bench-hw */
static enum result run_hw(struct vk *v, const struct opts *o, struct report *r)
{
	/* fixed amounts, so that runs compare; about 100 ms or more on a small GPU */
	static const struct {
		const char *name;
		uint32_t size, n;
	} job[WL_KINDS] = {
		[WL_CDM] = { "compute, 524M LCG steps", 512, 2000 },
		[WL_3D] = { "fragment, 210M LCG steps", 1024, 200 },
		[WL_TA] = { "geometry, 1M triangles", 1024, 1000000 },
		[WL_XFER] = { "copies, 128 MiB", 1024, 32 },
	};
	static double t[MAX_SAMPLES];
	uint32_t n = samples(o, 8), seed = OPT(o->seed, 1);

	for (uint32_t k = 0; k < WL_KINDS; k++) {
		struct wload w;

		CHECK(wl_init(&w, v, k, job[k].size));
		for (uint32_t s = 0; s <= n + 1; s++)
			CHECK(timed_job(&w, job[k].n, seed + s, r, slot(t, s, n)));
		metric_add(r, job[k].name, "ms", t, n);
	}
	snprintf(r->detail, sizeof(r->detail),
		 "long jobs; if these change between two firmwares, the clock did");
	return R_PASS;
}

/* ------------------------------------------------------------ on the test's device */
enum result test_bench_latency(struct vk *v, const struct opts *o, struct report *r)
{
	return guarded(v, o, r, run_latency);
}

enum result test_bench_throughput(struct vk *v, const struct opts *o, struct report *r)
{
	return guarded(v, o, r, run_throughput);
}

enum result test_bench_wakeup(struct vk *v, const struct opts *o, struct report *r)
{
	return guarded(v, o, r, run_wakeup);
}

enum result test_bench_partial(struct vk *v, const struct opts *o, struct report *r)
{
	return guarded(v, o, r, run_partial);
}

enum result test_bench_hw(struct vk *v, const struct opts *o, struct report *r)
{
	return guarded(v, o, r, run_hw);
}
