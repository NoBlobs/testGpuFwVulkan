// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Thalles Campagnani
/*
 * submit-flood: 1500 small dependent submissions with no wait in between, next
 *   to renders and copies, so that the command rings wrap and fill up. Each
 *   dispatch applies x = a x + c + step to every word: a lost, repeated or
 *   reordered submission changes the result.
 * late-signal: the colour output of a render waits for a semaphore that the
 *   host signals only after the GPU has been idle long enough to power off.
 * timestamp-load: timestamps around every kind of work, alone, with another
 *   device busy, and after an idle time: in order, and never longer than the
 *   time the CPU measured.
 * overlap: a render and a dispatch with no dependency between them, also with
 *   what may forbid them to overlap: fragment atomics, a workgroup barrier and
 *   many varyings.
 */
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "testGpuFwVulkan.h"

#include "accum.comp.h"
#include "atomfrag.frag.h"
#include "fullscreen.vert.h"
#include "reduce.comp.h"
#include "vary.vert.h"
#include "vary.frag.h"

/* ------------------------------------------------------------ submit-flood */
enum result test_submit_flood(struct vk *v, const struct opts *o, struct report *r)
{
	constexpr uint32_t WORDS = 4096;
	constexpr uint32_t SIDE = 9;            /* renders and copies among the dispatches */
	uint32_t n = OPT(o->frames, 1500), seed = OPT(o->seed, 1), side = 0;
	struct wload w[SIDE];
	struct buf b;
	VkPipelineLayout layout;
	VkPipeline pipe;
	VkDescriptorSet set;
	VkCommandBufferAllocateInfo cai = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = v->pool,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = n,
	};
	VkMemoryBarrier mb = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
				 VK_ACCESS_HOST_READ_BIT,
	};
	enum result res = R_PASS;
	char what[48];

	CHECK(buf_create(v, &b, WORDS * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true));
	for (uint32_t i = 0; i < WORDS; i++) {
		uint32_t x = i ^ seed;

		memcpy(b.map + (size_t)i * 4, &x, 4);
	}
	CHECK(compute_pipeline(v, spv_accum_comp, sizeof(spv_accum_comp), 4, &b, &layout, &pipe,
			       &set));
	for (uint32_t i = 0; i < SIDE; i++)
		CHECK(wl_init(&w[i], v, WL_3D + i % 3, 64));

	VkCommandBuffer *cb = calloc(n, sizeof(VkCommandBuffer));

	if (!cb)
		return R_SETUP;
	res = VK_TRY(v, vkAllocateCommandBuffers(v->dev, &cai, cb));
	if (res != R_PASS) {
		free(cb);
		return res;
	}
	for (uint32_t i = 0; res == R_PASS && i < n; i++) {
		VkCommandBufferBeginInfo bi = {
			.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
			.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
		};

		res = VK_TRY(v, vkBeginCommandBuffer(cb[i], &bi));
		if (res != R_PASS)
			break;
		vkCmdBindPipeline(cb[i], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
		vkCmdBindDescriptorSets(cb[i], VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0,
					nullptr);
		vkCmdPushConstants(cb[i], layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &i);
		vkCmdDispatch(cb[i], WORDS / 64, 1, 1);
		/* orders the next submission's dispatch, and the host read, after this one */
		vkCmdPipelineBarrier(cb[i], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
				     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
					     VK_PIPELINE_STAGE_HOST_BIT,
				     0, 1, &mb, 0, nullptr, 0, nullptr);
		res = VK_TRY(v, vkEndCommandBuffer(cb[i]));
	}
	if (res == R_PASS)
		res = VK_TRY(v, vkResetFences(v->dev, 1, &v->fence));
	/* recorded beforehand: nothing here but submissions, as fast as they go */
	for (uint32_t i = 0; res == R_PASS && i < n; i++) {
		VkSubmitInfo si = {
			.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
			.commandBufferCount = 1,
			.pCommandBuffers = &cb[i],
		};

		if (side < SIDE && i == (uint64_t)n * (side + 1) / (SIDE + 1)) {
			res = wl_start(&w[side], w[side].k == WL_TA ? 2000 : 4, seed + side);
			side++;
		}
		if (res == R_PASS)
			res = VK_TRY(v, vkQueueSubmit(v->queue, 1, &si,
						      i + 1 == n ? v->fence : VK_NULL_HANDLE));
	}
	if (res == R_PASS)
		res = VK_TRY(v, vkWaitForFences(v->dev, 1, &v->fence, VK_TRUE, v->timeout_ns));
	if (res != R_PASS) {
		if (res == R_TIMEOUT)
			v->lost = true;
		free(cb);
		return res;
	}
	vkFreeCommandBuffers(v->dev, v->pool, n, cb);
	free(cb);

	uint64_t bad = 0;

	for (uint32_t i = 0; i < WORDS; i++) {
		uint32_t x = i ^ seed, got;

		for (uint32_t s = 0; s < n; s++)
			x = x * 1664525u + 1013904223u + s;
		memcpy(&got, b.map + (size_t)i * 4, 4);
		bad += got != x;
	}
	r->frames += n;
	r->checked += WORDS;
	r->mismatches += bad;
	if (bad) {
		snprintf(r->detail, sizeof(r->detail),
			 "%" PRIu64 " of %u words wrong after %u chained dispatches", bad, WORDS, n);
		return R_MISMATCH;
	}
	for (uint32_t i = 0; i < side; i++) {
		snprintf(what, sizeof(what), "%s job %u among the dispatches", wl_name(w[i].k), i);
		CHECK(wl_finish(&w[i], r, what));
	}
	snprintf(r->detail, sizeof(r->detail),
		 "%u chained dispatches and %u other jobs submitted without waiting", n, side);
	return R_PASS;
}

/* ------------------------------------------------------------ late-signal */
enum result test_late_signal(struct vk *v, const struct opts *o, struct report *r)
{
	uint32_t rounds = OPT(o->frames, 4), seed = OPT(o->seed, 1);
	uint32_t idle = OPT(o->idle_ms, 700);
	VkSemaphoreTypeCreateInfo tci = {
		.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
		.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
	};
	VkSemaphoreCreateInfo sci = {
		.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
		.pNext = &tci,
	};
	VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
	VkSemaphore sem;
	struct wload w[2];

	if (!v->has_timeline) {
		snprintf(r->detail, sizeof(r->detail), "timeline semaphores not supported");
		return R_SKIP;
	}
	VK_CHECK(v, vkCreateSemaphore(v->dev, &sci, nullptr, &sem));
	vk_track(v, OBJ_SEMAPHORE, H2U(sem));
	CHECK(wl_init(&w[0], v, WL_TA, 256));
	CHECK(wl_init(&w[1], v, WL_3D, 256));
	for (uint32_t f = 0; f < rounds; f++) {
		struct wload *x = &w[f % 2];
		uint64_t value = f + 1;
		VkPipelineStageFlags stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
		VkTimelineSemaphoreSubmitInfo ts = {
			.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
			.waitSemaphoreValueCount = 1,
			.pWaitSemaphoreValues = &value,
		};
		VkSubmitInfo si = {
			.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
			.pNext = &ts,
			.waitSemaphoreCount = 1,
			.pWaitSemaphores = &sem,
			.pWaitDstStageMask = &stage,
			.commandBufferCount = 1,
			.pCommandBuffers = &x->cb,
		};
		VkSemaphoreSignalInfo sig = {
			.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
			.semaphore = sem,
			.value = value,
		};
		char what[64];

		wl_prepare(x, x->k == WL_TA ? 100000 : 16, seed + f * 7919u);
		CHECK(cmd_begin(v, &x->cb));
		wl_record(x, x->cb, true);
		VK_CHECK(v, vkEndCommandBuffer(x->cb));
		VK_CHECK(v, vkCreateFence(v->dev, &fci, nullptr, &x->fence));
		VK_CHECK(v, vkQueueSubmit(v->queue, 1, &si, x->fence));
		sleep_for_ms(idle);
		bool early = vkGetFenceStatus(v->dev, x->fence) == VK_SUCCESS;

		VK_CHECK(v, vkSignalSemaphore(v->dev, &sig));
		snprintf(what, sizeof(what), "round %u (%s), signalled after %u ms", f, wl_name(x->k),
			 idle);
		CHECK(wl_finish(x, r, what));
		if (early) {
			snprintf(r->detail, sizeof(r->detail),
				 "round %u: the fence signalled before the semaphore it depends on", f);
			return R_MISMATCH;
		}
	}
	snprintf(r->detail, sizeof(r->detail),
		 "%u renders whose colour output waited %u ms for the host", rounds, idle);
	return R_PASS;
}

/* ------------------------------------------------------------ timestamp-load */
enum result test_timestamp_load(struct vk *v, const struct opts *o, struct report *r)
{
	constexpr uint32_t NTS = WL_KINDS + 1;
	static const char *const phase_name[3] = { "alone", "next to a busy device", "after idling" };
	static const uint32_t n[WL_KINDS] = { 256, 64, 20000, 2 };
	uint32_t rounds = OPT(o->frames, 5), seed = OPT(o->seed, 1);
	uint32_t idle = OPT(o->idle_ms, 700);
	struct wload w[WL_KINDS], lw[WL_KINDS];
	struct vk load;
	VkQueueFamilyProperties qf[16];
	uint32_t nq = 16;
	VkQueryPool pool;
	double period = v->props.limits.timestampPeriod, prev_cpu = 0, longest = 0;
	uint64_t prev = 0;
	bool have_prev = false;
	enum result res = R_PASS;

	vkGetPhysicalDeviceQueueFamilyProperties(v->phys, &nq, qf);
	uint32_t bits = qf[v->qfam].timestampValidBits;

	if (!bits) {
		snprintf(r->detail, sizeof(r->detail), "timestampValidBits = 0");
		return R_SKIP;
	}
	uint64_t mask = bits >= 64 ? UINT64_MAX : (1ull << bits) - 1;
	VkQueryPoolCreateInfo qci = {
		.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
		.queryType = VK_QUERY_TYPE_TIMESTAMP,
		.queryCount = NTS,
	};

	VK_CHECK(v, vkCreateQueryPool(v->dev, &qci, nullptr, &pool));
	vk_track(v, OBJ_QUERY_POOL, H2U(pool));
	for (uint32_t k = 0; k < WL_KINDS; k++)
		CHECK(wl_init(&w[k], v, k, 128));
	res = vk_init(&load, o);
	for (uint32_t k = 0; res == R_PASS && k < WL_KINDS; k++)
		res = wl_init(&lw[k], &load, k, 128);

	for (uint32_t f = 0; res == R_PASS && f < rounds * 3; f++) {
		uint32_t phase = f / rounds;
		uint64_t t[NTS];
		VkCommandBuffer cb;
		VkMemoryBarrier mb = {
			.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
			.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
			.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
		};
		char what[80];

		if (phase == 1)
			for (uint32_t k = 0; res == R_PASS && k < WL_KINDS; k++)
				res = wl_start(&lw[k], n[k] * 4, seed + f + k);
		if (phase == 2)
			sleep_for_ms(idle);
		if (res != R_PASS)
			break;
		res = cmd_begin(v, &cb);
		if (res != R_PASS)
			break;
		vkCmdResetQueryPool(cb, pool, 0, NTS);
		vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, pool, 0);
		for (uint32_t k = 0; k < WL_KINDS; k++) {
			wl_prepare(&w[k], n[k], seed + f * 7919u + k);
			wl_record(&w[k], cb, true);
			vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
					     VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0,
					     nullptr, 0, nullptr);
			vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool, k + 1);
		}
		double c0 = now_ms();

		res = cmd_submit_wait(v, cb);

		double c1 = now_ms();

		if (res == R_PASS)
			res = VK_TRY(v, vkGetQueryPoolResults(v->dev, pool, 0, NTS, sizeof(t), t, 8,
							      VK_QUERY_RESULT_64_BIT |
								      VK_QUERY_RESULT_WAIT_BIT));
		for (uint32_t k = 0; res == R_PASS && k < WL_KINDS; k++) {
			snprintf(what, sizeof(what), "%s job %s", wl_name(k), phase_name[phase]);
			res = wl_check(&w[k], r, what);
		}
		for (uint32_t k = 0; phase == 1 && res == R_PASS && k < WL_KINDS; k++)
			res = wl_finish(&lw[k], r, "the busy device's job");
		if (res != R_PASS)
			break;

		/* in order inside the submission, and not longer than the CPU measured */
		double gpu = (double)((t[NTS - 1] - t[0]) & mask) * period / 1e6;

		for (uint32_t i = 1; i < NTS; i++) {
			r->checked++;
			if (((t[i] - t[i - 1]) & mask) > mask / 2) {
				r->mismatches++;
				snprintf(r->detail, sizeof(r->detail),
					 "%s: timestamp %u is before timestamp %u", phase_name[phase], i,
					 i - 1);
				res = R_MISMATCH;
			}
		}
		if (res == R_PASS && (gpu <= 0 || gpu > (c1 - c0) * 1.02 + 1.0)) {
			snprintf(r->detail, sizeof(r->detail),
				 "%s: %.3f ms between the first and last timestamp, %.3f ms on the CPU",
				 phase_name[phase], gpu, c1 - c0);
			res = R_MISMATCH;
		}
		/* and the clock keeps running between submissions, also across a power-off */
		if (res == R_PASS && have_prev) {
			double g = (double)((t[0] - prev) & mask) * period / 1e6;

			if (g > (c1 - prev_cpu) * 1.02 + 1.0 ||
			    (phase == 2 && g < (double)idle * 0.95 - 1.0)) {
				snprintf(r->detail, sizeof(r->detail),
					 "%s: %.3f ms since the previous submission, %.3f ms on the CPU",
					 phase_name[phase], g, c1 - prev_cpu);
				res = R_MISMATCH;
			}
		}
		have_prev = true;
		prev = t[NTS - 1];
		prev_cpu = c0;
		longest = gpu > longest ? gpu : longest;
	}
	vk_fini(&load);
	if (res == R_PASS)
		snprintf(r->detail, sizeof(r->detail),
			 "%u submissions of %u timestamps: alone, next to a busy device, after %u ms "
			 "idle; longest %.1f ms", rounds * 3, NTS, idle, longest);
	return res;
}

/* ------------------------------------------------------------ overlap */
struct vary_expect {
	uint32_t seed;
};

static struct rgba vary_fn(uint32_t x, uint32_t y, const void *ctx)
{
	const struct vary_expect *e = ctx;
	uint32_t c[3] = { 0 };

	(void)x;
	(void)y;
	for (uint32_t i = 0; i < 15; i++) {
		c[0] += (e->seed + i) & 7u;
		c[1] += (e->seed + 3u * i) & 7u;
		c[2] += i & 7u;
	}
	return (struct rgba){ (uint8_t)c[0], (uint8_t)c[1], (uint8_t)c[2], 15 };
}

enum result test_overlap(struct vk *v, const struct opts *o, struct report *r)
{
	constexpr uint32_t REDUCE_N = 64;
	constexpr uint32_t GROUPS = 256;
	uint32_t rounds = OPT(o->frames, 8), seed = OPT(o->seed, 1), ran = 0;
	bool atomics = v->feat.fragmentStoresAndAtomics;
	struct wload frag, atom, vary, comp;
	struct buf count, sums;
	VkShaderModule vs, fs, vvs, vfs;
	VkDescriptorSetLayout dsl;
	VkDescriptorSet aset = VK_NULL_HANDLE, rset;
	VkPipelineLayout rlayout;
	VkPipeline rpipe;
	VkQueue cq = v->queues[v->nqueues - 1];

	CHECK(wl_init(&frag, v, WL_3D, 256));
	CHECK(wl_init(&comp, v, WL_CDM, 256));
	comp.queue = cq;
	CHECK(buf_create(v, &sums, GROUPS * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true));
	CHECK(compute_pipeline(v, spv_reduce_comp, sizeof(spv_reduce_comp), 0, &sums, &rlayout,
			       &rpipe, &rset));
	/* the same layout and set, with the workgroup size given: reduce.comp needs it */
	uint32_t local = REDUCE_N;
	VkSpecializationMapEntry me = { 0, 0, 4 };
	VkSpecializationInfo spec = { 1, &me, 4, &local };
	VkShaderModule rcs;

	CHECK(shader_create(v, &rcs, spv_reduce_comp, sizeof(spv_reduce_comp)));
	VkComputePipelineCreateInfo cci = {
		.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
		.stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			   .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = rcs, .pName = "main",
			   .pSpecializationInfo = &spec },
		.layout = rlayout,
	};
	VK_CHECK(v, vkCreateComputePipelines(v->dev, VK_NULL_HANDLE, 1, &cci, nullptr, &rpipe));
	vk_track(v, OBJ_PIPELINE, H2U(rpipe));
	/* the same render with other shaders */
	CHECK(wl_init(&vary, v, WL_3D, 256));
	CHECK(shader_create(v, &vvs, spv_vary_vert, sizeof(spv_vary_vert)));
	CHECK(shader_create(v, &vfs, spv_vary_frag, sizeof(spv_vary_frag)));
	CHECK(layout_create(v, &vary.layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
			    12, nullptr));
	struct gfx_desc d = { .rp = vary.rp, .layout = vary.layout, .vs = vvs, .fs = vfs };

	CHECK(gfx_pipeline(v, &vary.pipe, &d));
	if (atomics) {
		CHECK(wl_init(&atom, v, WL_3D, 256));
		CHECK(buf_create(v, &count, 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true));
		VkDescriptorSetLayoutBinding bind = {
			.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		};
		CHECK(desc_create(v, &bind, 1, &dsl, &aset));
		VkDescriptorBufferInfo dbi = { count.b, 0, VK_WHOLE_SIZE };
		VkWriteDescriptorSet wr = {
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = aset,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.pBufferInfo = &dbi,
		};
		vkUpdateDescriptorSets(v->dev, 1, &wr, 0, nullptr);
		CHECK(shader_create(v, &vs, spv_fullscreen_vert, sizeof(spv_fullscreen_vert)));
		CHECK(shader_create(v, &fs, spv_atomfrag_frag, sizeof(spv_atomfrag_frag)));
		CHECK(layout_create(v, &atom.layout, VK_SHADER_STAGE_FRAGMENT_BIT, 12, &dsl));
		d = (struct gfx_desc){ .rp = atom.rp, .layout = atom.layout, .vs = vs, .fs = fs };
		CHECK(gfx_pipeline(v, &atom.pipe, &d));
	}

	enum { PLAIN, ATOMICS, BARRIER, VARYINGS, VARIANTS };
	static const char *const name[VARIANTS] = { "plain", "fragment atomics", "workgroup barrier",
						    "60 varyings" };

	for (uint32_t f = 0; f < rounds * VARIANTS; f++) {
		uint32_t var = f % VARIANTS, s = seed + f * 7919u;
		struct wload *w = var == ATOMICS ? &atom : var == VARYINGS ? &vary : &frag;
		VkCommandBuffer rcb = VK_NULL_HANDLE;
		VkFence rfence = VK_NULL_HANDLE;
		char what[64];

		if (var == ATOMICS && !atomics)
			continue;
		ran++;
		snprintf(what, sizeof(what), "%s, round %u", name[var], f / VARIANTS);
		/* the render, then the dispatch: nothing orders them */
		if (var == ATOMICS)
			memset(count.map, 0, 4);
		wl_prepare(w, 200, s);
		CHECK(cmd_begin(v, &w->cb));
		if (var == ATOMICS)
			vkCmdBindDescriptorSets(w->cb, VK_PIPELINE_BIND_POINT_GRAPHICS, w->layout, 0, 1,
						&aset, 0, nullptr);
		if (var == VARYINGS) {
			uint32_t pc[3] = { 0, 0, s };
			VkClearValue clear = { .color.float32 = { 0, 0, 0, 0 } };
			VkRenderPassBeginInfo rbi = {
				.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
				.renderPass = w->rp,
				.framebuffer = w->fb,
				.renderArea = { { 0, 0 }, { w->w, w->h } },
				.clearValueCount = 1,
				.pClearValues = &clear,
			};
			VkViewport vp = { 0, 0, (float)w->w, (float)w->h, 0, 1 };
			VkRect2D sc = { { 0, 0 }, { w->w, w->h } };

			vkCmdBeginRenderPass(w->cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
			vkCmdBindPipeline(w->cb, VK_PIPELINE_BIND_POINT_GRAPHICS, w->pipe);
			vkCmdSetViewport(w->cb, 0, 1, &vp);
			vkCmdSetScissor(w->cb, 0, 1, &sc);
			vkCmdPushConstants(w->cb, w->layout,
					   VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
					   12, pc);
			vkCmdDraw(w->cb, 3, 1, 0, 0);
			vkCmdEndRenderPass(w->cb);
			cmd_copy_to_buffer(w->cb, &w->color, &w->out);
		} else {
			wl_record(w, w->cb, true);
		}
		VkMemoryBarrier mb = {
			.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
			.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
			.dstAccessMask = VK_ACCESS_HOST_READ_BIT,
		};

		if (var == ATOMICS)
			vkCmdPipelineBarrier(w->cb, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
					     VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0,
					     nullptr);
		if (var == BARRIER) {
			memset(sums.map, 0, (size_t)sums.size);
			CHECK(cmd_begin(v, &rcb));
			vkCmdBindPipeline(rcb, VK_PIPELINE_BIND_POINT_COMPUTE, rpipe);
			vkCmdBindDescriptorSets(rcb, VK_PIPELINE_BIND_POINT_COMPUTE, rlayout, 0, 1,
						&rset, 0, nullptr);
			vkCmdDispatch(rcb, GROUPS, 1, 1);
			vkCmdPipelineBarrier(rcb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
					     VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0,
					     nullptr);
		}
		CHECK(cmd_submit_on(v, w->queue, w->cb, &w->fence));
		if (var == BARRIER)
			CHECK(cmd_submit_on(v, cq, rcb, &rfence));
		else
			CHECK(wl_start(&comp, 200, s + 1));

		if (var == VARYINGS) {
			struct vary_expect e = { s };

			CHECK(fence_wait(v, w->fence, v->timeout_ns));
			w->fence = VK_NULL_HANDLE;
			vkFreeCommandBuffers(v->dev, v->pool, 1, &w->cb);
			r->frames++;
			CHECK(check_rgba(v, r, what, w->out.map, w->w, w->h, vary_fn, &e));
		} else {
			CHECK(wl_finish(w, r, what));
		}
		if (var == BARRIER) {
			CHECK(fence_wait(v, rfence, v->timeout_ns));
			vkFreeCommandBuffers(v->dev, v->pool, 1, &rcb);
			for (uint32_t i = 0; i < GROUPS; i++) {
				uint32_t got;

				memcpy(&got, sums.map + (size_t)i * 4, 4);
				r->checked++;
				if (got == REDUCE_N * (REDUCE_N + 1) / 2)
					continue;
				r->mismatches++;
				snprintf(r->detail, sizeof(r->detail), "%s: workgroup %u sum %u, not %u",
					 what, i, got, REDUCE_N * (REDUCE_N + 1) / 2);
				return R_MISMATCH;
			}
		} else {
			CHECK(wl_finish(&comp, r, what));
		}
		if (var == ATOMICS) {
			uint32_t got;

			memcpy(&got, count.map, 4);
			r->checked++;
			if (got != w->w * w->h) {
				r->mismatches++;
				snprintf(r->detail, sizeof(r->detail),
					 "%s: %u atomic increments, not %u", what, got, w->w * w->h);
				return R_MISMATCH;
			}
		}
	}
	snprintf(r->detail, sizeof(r->detail),
		 "%u renders next to dispatches on %s: plain, %sworkgroup barrier, 60 varyings", ran,
		 v->nqueues > 1 ? "two queues" : "one queue", atomics ? "fragment atomics, " : "");
	return R_PASS;
}
