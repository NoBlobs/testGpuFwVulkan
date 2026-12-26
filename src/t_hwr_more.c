// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Thalles Campagnani
/*
 * More GPU failures on purpose, one per kind of work, with other devices alive:
 *  hwr-cs-fault, hwr-fs-fault, hwr-geom-fault, hwr-xfer-fault: a compute,
 *      fragment or vertex shader, or a copy, reaches 1 GiB past its buffer;
 *  hwr-geom-lockup: a vertex shader that never ends;
 *  hwr-repeat: the four faults in turn, twice, in one process.
 * The byte offset, 1 GiB, stays below 2^32: an offset that does not fit in 32
 * bits can wrap around to a valid address, and then nothing fails.
 *
 * The guilty device must get VK_ERROR_DEVICE_LOST. Meanwhile a neighbour device
 * works in a loop. The firmware discards a job of it that runs when the GPU is
 * reset, so per failure one round may be wrong, or end in
 * VK_ERROR_DEVICE_LOST with a driver that reports the discarded job. The
 * neighbour then makes a new device, and its later rounds must be right. A third
 * device, idle during the failures, and new devices must work afterwards.
 *
 * The render that fails in its geometry first draws 200000 triangles, so the
 * reset finds parameter-buffer pages in use.
 *
 * bench-recovery measures a compute fault: from its submission to
 * VK_ERROR_DEVICE_LOST, and from there to the end of another device's next job.
 *
 * Disruptive: never run these on a GPU that drives a display.
 */
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>
#include <threads.h>

#include "testGpuFwVulkan.h"

#include "color.frag.h"
#include "fault.comp.h"
#include "faultfrag.frag.h"
#include "faultvert.vert.h"
#include "fullscreen.vert.h"
#include "hangvert.vert.h"

enum failure { CS_FAULT, FS_FAULT, GEOM_FAULT, XFER_FAULT, GEOM_LOCKUP };
static const char *const fail_name[] = { "compute fault", "fragment fault", "geometry fault",
					 "transfer fault", "geometry lockup" };

/* ------------------------------------------------------------ the neighbour */
struct neighbour {
	struct vk v;
	struct wload w[WL_KINDS];
	struct report r;
	atomic_bool stop;
	const struct opts *o;
	atomic_uint rounds, bad, streak;        /* streak: right rounds since the last wrong one */
	atomic_uint lost;                       /* of the bad ones, reported as a lost device */
	_Atomic(enum result) fatal;
};

static enum result neighbour_init(struct neighbour *n)
{
	enum result res = vk_init(&n->v, n->o);

	n->v.verbose = n->o->verbose > 0 ? n->o->verbose : -1;  /* one wrong round is allowed */
	for (uint32_t k = 0; res == R_PASS && k < WL_KINDS; k++)
		res = wl_init(&n->w[k], &n->v, k, 128);
	return res;
}

static int neighbour_thread(void *arg)
{
	struct neighbour *n = arg;
	static const uint32_t amount[WL_KINDS] = { 256, 64, 4000, 1 };

	for (uint32_t f = 0; !atomic_load(&n->stop); f++) {
		enum result res = R_PASS;

		for (uint32_t k = 0; k < WL_KINDS; k++) {
			enum result x = wl_start(&n->w[k], amount[k], f * 7919u + k);

			if (x == R_PASS)
				x = wl_finish(&n->w[k], &n->r, "neighbour");
			res = worse(res, x);
			if (x != R_PASS && x != R_MISMATCH)
				break;
		}
		atomic_fetch_add(&n->rounds, 1);
		if (res == R_PASS) {
			atomic_fetch_add(&n->streak, 1);
			continue;
		}
		atomic_fetch_add(&n->bad, 1);
		atomic_store(&n->streak, 0);
		if (res == R_LOST) {
			atomic_fetch_add(&n->lost, 1);
			n->v.lost = true;       /* do not wait for it in vk_fini() */
			vk_fini(&n->v);
			res = neighbour_init(n);
			if (res == R_PASS)
				continue;
		}
		if (res != R_MISMATCH) {
			atomic_store(&n->fatal, res);
			return 0;
		}
	}
	return 0;
}

/* Wait until the neighbour had `want` right rounds in a row, for at most 20 s. */
static bool neighbour_works(struct neighbour *n, uint32_t want)
{
	double t0 = now_ms();

	atomic_store(&n->streak, 0);
	while (now_ms() - t0 < 20000.0) {
		if (atomic_load(&n->fatal) != R_PASS)
			return false;
		if (atomic_load(&n->streak) >= want)
			return true;
		sleep_for_ms(5);
	}
	return false;
}

/* ------------------------------------------------------------ the guilty job */
static enum result bind_ssbo(struct vk *v, const struct buf *b, VkShaderStageFlags stages,
			     VkDescriptorSetLayout *dsl, VkDescriptorSet *set)
{
	VkDescriptorSetLayoutBinding bind = {
		.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
		.descriptorCount = 1,
		.stageFlags = stages,
	};

	CHECK(desc_create(v, &bind, 1, dsl, set));
	VkDescriptorBufferInfo dbi = { b->b, 0, VK_WHOLE_SIZE };
	VkWriteDescriptorSet wr = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = *set,
		.descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
		.pBufferInfo = &dbi,
	};
	vkUpdateDescriptorSets(v->dev, 1, &wr, 0, nullptr);
	return R_PASS;
}

static enum result guilty_render(struct vk *v, enum failure what, const struct buf *b,
				 VkCommandBuffer cb)
{
	constexpr uint32_t W = 256;
	uint32_t pc[3] = { FAR_WORD, 0, 0 };
	VkShaderStageFlags stage = what == FS_FAULT ? VK_SHADER_STAGE_FRAGMENT_BIT :
						      VK_SHADER_STAGE_VERTEX_BIT;
	struct img color;
	VkRenderPass rp;
	VkFramebuffer fb;
	VkShaderModule vs, fs;
	VkDescriptorSetLayout dsl;
	VkDescriptorSet set;
	VkPipelineLayout layout, gl;
	VkPipeline pipe, grid;
	struct grid g;

	CHECK(img_create(v, &color, W, W, VK_FORMAT_R8G8B8A8_UNORM,
			 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
			 VK_SAMPLE_COUNT_1_BIT));
	CHECK(rp_create(v, &rp, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_UNDEFINED));
	CHECK(fb_create(v, &fb, rp, &color, nullptr));
	CHECK(bind_ssbo(v, b, stage, &dsl, &set));
	/* color.frag reads its colour from the same push constants (iters = 0) */
	CHECK(layout_create(v, &layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 12,
			    &dsl));
	if (what == FS_FAULT) {
		CHECK(shader_create(v, &vs, spv_fullscreen_vert, sizeof(spv_fullscreen_vert)));
		CHECK(shader_create(v, &fs, spv_faultfrag_frag, sizeof(spv_faultfrag_frag)));
	} else {
		if (what == GEOM_FAULT)
			CHECK(shader_create(v, &vs, spv_faultvert_vert, sizeof(spv_faultvert_vert)));
		else
			CHECK(shader_create(v, &vs, spv_hangvert_vert, sizeof(spv_hangvert_vert)));
		CHECK(shader_create(v, &fs, spv_color_frag, sizeof(spv_color_frag)));
	}
	struct gfx_desc d = { .rp = rp, .layout = layout, .vs = vs, .fs = fs };

	CHECK(gfx_pipeline(v, &pipe, &d));
	CHECK(grid_pipeline(v, &grid, &gl, rp, false));
	grid_plan(&g, W, W, 200000, 2);
	g.seed = 1;

	VkClearValue clear = { 0 };
	VkRenderPassBeginInfo rbi = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = rp,
		.framebuffer = fb,
		.renderArea = { { 0, 0 }, { W, W } },
		.clearValueCount = 1,
		.pClearValues = &clear,
	};
	VkViewport vp = { 0, 0, (float)W, (float)W, 0, 1 };
	VkRect2D sc = { { 0, 0 }, { W, W } };

	vkCmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
	vkCmdSetViewport(cb, 0, 1, &vp);
	vkCmdSetScissor(cb, 0, 1, &sc);
	vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, grid);
	grid_draw(cb, gl, &g, false, 1);
	vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
	vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &set, 0, nullptr);
	vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
			   sizeof(pc), pc);
	vkCmdDraw(cb, 3, 1, 0, 0);
	vkCmdEndRenderPass(cb);
	return R_PASS;
}

/*
 * Run the failing job on a new device. R_PASS: the device was lost, as it must be;
 * *ms (optional) is the time from the submission to that.
 */
static enum result guilty(const struct opts *o, enum failure what, struct report *r, double *ms)
{
	uint32_t limit = OPT(o->timeout_s, 120), one = 1, far = FAR_WORD;
	struct vk v;
	struct buf b, dst;
	VkCommandBuffer cb;
	VkFence fence;
	double t0;
	enum result res = vk_init(&v, o);

	LOG(&v, 0, "testGpuFwVulkan: causing a GPU %s on purpose\n", fail_name[what]);
	if (res == R_PASS)
		res = buf_create(&v, &b, 4096, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
					 VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
	if (res == R_PASS)
		res = buf_create(&v, &dst, 4096, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
	if (res == R_PASS) {
		memset(b.map, 0, 4096);
		memcpy(b.map, &one, 4);         /* hangvert.vert spins while this is 1 */
		res = cmd_begin(&v, &cb);
	}
	if (res == R_PASS && what == CS_FAULT) {
		VkPipelineLayout layout;
		VkPipeline pipe;
		VkDescriptorSet set;

		res = compute_pipeline(&v, spv_fault_comp, sizeof(spv_fault_comp), 4, &b, &layout,
				       &pipe, &set);
		if (res == R_PASS) {
			vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
			vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set,
						0, nullptr);
			vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &far);
			vkCmdDispatch(cb, 1, 1, 1);
		}
	} else if (res == R_PASS && what == XFER_FAULT) {
		/* not valid usage: the source range is outside the buffer */
		VkBufferCopy c = { .srcOffset = (VkDeviceSize)FAR_WORD * 4, .size = 4096 };

		vkCmdCopyBuffer(cb, b.b, dst.b, 1, &c);
	} else if (res == R_PASS) {
		res = guilty_render(&v, what, &b, cb);
	}
	t0 = now_ms();
	if (res == R_PASS)
		res = cmd_submit_async(&v, cb, &fence);
	if (res == R_PASS) {
		int saved = v.verbose;

		v.verbose = -1;         /* the expected failure is not an error */
		res = fence_wait(&v, fence, (uint64_t)limit * 1000000000ull);
		v.verbose = saved;
		if (ms)
			*ms = now_ms() - t0;
		if (res == R_LOST) {
			res = R_PASS;
		} else if (res == R_PASS) {
			snprintf(r->detail, sizeof(r->detail),
				 "%s: NO device lost, the job ended normally after %.1f s",
				 fail_name[what], (now_ms() - t0) / 1e3);
			res = R_MISMATCH;
		} else if (res == R_TIMEOUT) {
			snprintf(r->detail, sizeof(r->detail), "%s: no recovery after %u s",
				 fail_name[what], limit);
		}
		v.lost = true;          /* do not wait for it in vk_fini() */
	}
	vk_fini(&v);
	return res;
}

/* ------------------------------------------------------------ the test */
static enum result failures(struct vk *v, const struct opts *o, struct report *r,
			    const enum failure *list, uint32_t n)
{
	static struct neighbour nb;
	struct opts small = *o;
	thrd_t t;
	enum result res;
	uint32_t done = 0;
	bool started = false;

	for (uint32_t i = 0; i < n; i++)
		if (list[i] == FS_FAULT && !v->feat.fragmentStoresAndAtomics) {
			snprintf(r->detail, sizeof(r->detail),
				 "fragmentStoresAndAtomics not supported");
			return R_SKIP;
		}
	small.frames = small.width = small.height = small.iters = small.timeout_s = 0;
	memset(&nb, 0, sizeof(nb));
	/* the idle device has worked before, so its contexts exist during the failures */
	CHECK(test_multiframe(v, &small, r));
	nb.o = &small;
	res = neighbour_init(&nb);
	if (res == R_PASS) {
		started = thrd_create(&t, neighbour_thread, &nb) == thrd_success;
		res = started ? R_PASS : R_SETUP;
	}
	if (res == R_PASS && !neighbour_works(&nb, 3)) {
		snprintf(r->detail, sizeof(r->detail), "the neighbour failed before any failure: %.120s",
			 nb.r.detail);
		res = R_MISMATCH;
	}
	for (; res == R_PASS && done < n; done++) {
		res = guilty(o, list[done], r, nullptr);
		if (res != R_PASS)
			break;
		if (!neighbour_works(&nb, 5)) {
			enum result f = atomic_load(&nb.fatal);

			snprintf(r->detail, sizeof(r->detail), "after a %s, an innocent device: %s",
				 fail_name[list[done]], f == R_PASS ? "wrong results" : result_name(f));
			res = f == R_PASS ? R_MISMATCH : f;
		}
	}
	if (started) {
		atomic_store(&nb.stop, true);
		thrd_join(t, nullptr);
	}
	vk_fini(&nb.v);
	r->frames += nb.r.frames;
	r->checked += nb.r.checked;
	if (res != R_PASS)
		return res;

	uint32_t bad = atomic_load(&nb.bad);

	if (bad > n) {
		snprintf(r->detail, sizeof(r->detail),
			 "%u failures made %u rounds of an innocent device wrong", n, bad);
		r->mismatches += nb.r.mismatches;
		return R_MISMATCH;
	}
	CHECK(test_multiframe(v, &small, r));
	CHECK(run_fresh(&small, test_multiframe, r));
	CHECK(run_fresh(&small, test_precdm, r));
	snprintf(r->detail, sizeof(r->detail),
		 "%u x device lost (%s%s); neighbour: %u rounds, %u lost to the resets (%u reported); "
		 "idle and new devices work", n, fail_name[list[0]], n > 1 ? ", ..." : "",
		 atomic_load(&nb.rounds), bad, atomic_load(&nb.lost));
	return R_PASS;
}

#define FAILURE_TEST(fn, ...)                                                           \
	enum result fn(struct vk *v, const struct opts *o, struct report *r)            \
	{                                                                               \
		static const enum failure list[] = { __VA_ARGS__ };                     \
                                                                                        \
		return failures(v, o, r, list, sizeof(list) / sizeof(list[0]));         \
	}

FAILURE_TEST(test_hwr_cs_fault, CS_FAULT)
FAILURE_TEST(test_hwr_fs_fault, FS_FAULT)
FAILURE_TEST(test_hwr_geom_fault, GEOM_FAULT)
FAILURE_TEST(test_hwr_xfer_fault, XFER_FAULT)
FAILURE_TEST(test_hwr_geom_lockup, GEOM_LOCKUP)
FAILURE_TEST(test_hwr_repeat, CS_FAULT, FS_FAULT, GEOM_FAULT, XFER_FAULT, CS_FAULT, FS_FAULT,
	     GEOM_FAULT, XFER_FAULT)

enum result test_bench_recovery(struct vk *v, const struct opts *o, struct report *r)
{
	constexpr uint32_t MAX = 32;
	uint32_t n = OPT(o->frames, 5);
	double lost[MAX], next[MAX];
	struct wload w;

	n = n > MAX ? MAX : n;
	CHECK(bench_integrity(v, r, "before"));
	CHECK(wl_init(&w, v, WL_CDM, 64));
	for (uint32_t i = 0; i < n; i++) {
		/* before each failure, the other device works */
		CHECK(wl_start(&w, 1, i));
		CHECK(wl_finish(&w, r, "before the failure"));
		CHECK(guilty(o, CS_FAULT, r, &lost[i]));

		double t0 = now_ms();

		CHECK(wl_start(&w, 1, i + 1000));
		CHECK(wl_finish(&w, r, "after the failure"));
		next[i] = now_ms() - t0;
	}
	CHECK(bench_integrity(v, r, "after"));
	metric_add(r, "fault to device lost", "ms", lost, n);
	metric_add(r, "then another device's job", "ms", next, n);
	snprintf(r->detail, sizeof(r->detail), "%u compute faults, every device lost, later jobs right",
		 n);
	return R_PASS;
}
