// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Thalles Campagnani
/*
 * alone: a dispatch whose shader has a workgroup barrier must run alone.
 *
 * Every fragment of the renders increments a counter, and the dispatch reads it
 * at its start and at its end: a difference means that both ran at once. Vulkan
 * allows that, but on PowerVR the driver asks the firmware not to do it
 * (PREVENT_ALL_OVERLAP), so there it is a failure. The rounds without a barrier
 * show that the test can see an overlap.
 *
 * With several renders in the queue the dispatch must not wait for all of them:
 * a busy GPU must not hold it back for ever.
 */
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "testGpuFwVulkan.h"

#include "alone.comp.h"
#include "atomfrag.frag.h"
#include "fullscreen.vert.h"

constexpr uint32_t SIZE = 256;          /* pixels of a side; the dispatch has as many invocations */
constexpr uint32_t MANY = 8;
constexpr uint32_t VENDOR_IMGTEC = 0x1010;

struct shared {
	uint32_t count, lo, hi, sum;
};

enum result test_alone(struct vk *v, const struct opts *o, struct report *r)
{
	uint32_t rounds = OPT(o->frames, 6), seed = OPT(o->seed, 1), nfrag, ncomp, seen = 0;
	bool powervr = v->props.vendorID == VENDOR_IMGTEC;
	struct wload w[MANY], comp;
	struct buf b;
	VkShaderModule vs, fs, cs;
	VkDescriptorSetLayout dsl;
	VkDescriptorSet fset, cset;
	VkPipelineLayout clayout;
	VkPipeline cpipe[2];

	if (!v->feat.fragmentStoresAndAtomics) {
		snprintf(r->detail, sizeof(r->detail), "needs fragmentStoresAndAtomics");
		return R_SKIP;
	}
	CHECK(buf_create(v, &b, sizeof(struct shared), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true));
	CHECK(wl_init(&comp, v, WL_CDM, SIZE));
	for (uint32_t i = 0; i < MANY; i++)
		CHECK(wl_init(&w[i], v, WL_3D, SIZE));
	CHECK(wl_calibrate(&w[0], r, 20, &nfrag));
	CHECK(wl_calibrate(&comp, r, 20, &ncomp));

	/* the renders with the counter */
	VkDescriptorSetLayoutBinding bind = {
		.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
		.descriptorCount = 1,
		.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
	};
	VkDescriptorBufferInfo dbi = { b.b, 0, VK_WHOLE_SIZE };

	CHECK(desc_create(v, &bind, 1, &dsl, &fset));
	VkWriteDescriptorSet wr = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = fset,
		.descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
		.pBufferInfo = &dbi,
	};
	vkUpdateDescriptorSets(v->dev, 1, &wr, 0, nullptr);
	CHECK(shader_create(v, &vs, spv_fullscreen_vert, sizeof(spv_fullscreen_vert)));
	CHECK(shader_create(v, &fs, spv_atomfrag_frag, sizeof(spv_atomfrag_frag)));
	for (uint32_t i = 0; i < MANY; i++) {
		CHECK(layout_create(v, &w[i].layout, VK_SHADER_STAGE_FRAGMENT_BIT, 12, &dsl));
		struct gfx_desc d = { .rp = w[i].rp, .layout = w[i].layout, .vs = vs, .fs = fs };

		CHECK(gfx_pipeline(v, &w[i].pipe, &d));
	}

	/* the dispatch, without and with the barrier */
	VkBool32 yes = VK_TRUE;
	VkSpecializationMapEntry me = { 0, 0, sizeof(yes) };
	VkSpecializationInfo spec = { 1, &me, sizeof(yes), &yes };

	CHECK(compute_pipeline(v, spv_alone_comp, sizeof(spv_alone_comp), 8, &b, &clayout, &cpipe[0],
			       &cset));
	CHECK(shader_create(v, &cs, spv_alone_comp, sizeof(spv_alone_comp)));
	VkComputePipelineCreateInfo cci = {
		.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
		.stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			   .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = cs, .pName = "main",
			   .pSpecializationInfo = &spec },
		.layout = clayout,
	};
	VK_CHECK(v, vkCreateComputePipelines(v->dev, VK_NULL_HANDLE, 1, &cci, nullptr, &cpipe[1]));
	vk_track(v, OBJ_PIPELINE, H2U(cpipe[1]));

	/* render first, dispatch first, many renders around the dispatch */
	static const char *const name[3] = { "render, dispatch", "dispatch, render",
					     "dispatch among 8 renders" };
	uint32_t late = 0;

	for (uint32_t f = 0; f < rounds * 6; f++) {
		uint32_t order = f % 3, barrier = (f / 3) % 2, s = seed + f * 7919u, want = 0;
		uint32_t renders = order == 2 ? MANY : 1, pc[2] = { s, ncomp };
		uint32_t first = order == 0 ? 1 : order == 1 ? 0 : 2;
		volatile struct shared *sh = (volatile struct shared *)b.map;
		VkMemoryBarrier mb = {
			.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
			.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
			.dstAccessMask = VK_ACCESS_HOST_READ_BIT,
		};
		VkCommandBuffer cb;
		VkFence fence;
		char what[80];

		snprintf(what, sizeof(what), "%s, %s barrier, round %u", name[order],
			 barrier ? "with" : "without", f / 6);
		sh->count = sh->hi = sh->sum = 0;
		sh->lo = ~0u;
		for (uint32_t i = 0; i < renders; i++) {
			wl_prepare(&w[i], nfrag, s + i);
			CHECK(cmd_begin(v, &w[i].cb));
			vkCmdBindDescriptorSets(w[i].cb, VK_PIPELINE_BIND_POINT_GRAPHICS, w[i].layout, 0,
						1, &fset, 0, nullptr);
			wl_record(&w[i], w[i].cb, true);
			vkCmdPipelineBarrier(w[i].cb, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
					     VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0,
					     nullptr);
		}
		CHECK(cmd_begin(v, &cb));
		vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, cpipe[barrier]);
		vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, clayout, 0, 1, &cset, 0,
					nullptr);
		vkCmdPushConstants(cb, clayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pc);
		vkCmdDispatch(cb, SIZE * SIZE / 64, 1, 1);
		vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
				     0, 1, &mb, 0, nullptr, 0, nullptr);

		for (uint32_t i = 0; i <= renders; i++) {
			if (i == first)
				CHECK(cmd_submit_on(v, v->queues[v->nqueues - 1], cb, &fence));
			if (i < renders)
				CHECK(cmd_submit_on(v, w[i].queue, w[i].cb, &w[i].fence));
		}
		CHECK(fence_wait(v, fence, v->timeout_ns));
		for (uint32_t i = 0; i < renders; i++)
			CHECK(wl_finish(&w[i], r, what));
		vkFreeCommandBuffers(v->dev, v->pool, 1, &cb);

		for (uint32_t i = 0; i < SIZE * SIZE; i++)
			want ^= lcg(i ^ s, ncomp);
		r->checked += 2;
		LOG(v, 1, "testGpuFwVulkan: alone: %s: %u fragments before, %u after, of %u\n", what,
		    sh->lo, sh->hi, sh->count);
		if (sh->sum != want || sh->count != renders * SIZE * SIZE) {
			r->mismatches++;
			snprintf(r->detail, sizeof(r->detail), "%s: result %08x, not %08x; %u fragments, not %u",
				 what, sh->sum, want, sh->count, renders * SIZE * SIZE);
			return R_MISMATCH;
		}
		if (!barrier) {
			seen += sh->hi != sh->lo;
			continue;
		}
		if (powervr && sh->hi != sh->lo) {
			r->mismatches++;
			snprintf(r->detail, sizeof(r->detail),
				 "%s: %u fragments were drawn while the dispatch ran", what, sh->hi - sh->lo);
			return R_MISMATCH;
		}
		if (order == 2 && sh->lo == renders * SIZE * SIZE)
			late++;
	}
	if (powervr && late) {
		snprintf(r->detail, sizeof(r->detail),
			 "the dispatch waited for all of the %u renders in %u of %u rounds", MANY, late,
			 rounds);
		return R_MISMATCH;
	}
	snprintf(r->detail, sizeof(r->detail),
		 "%u dispatches with a barrier ran alone; without one, %u of %u overlapped a render",
		 rounds * 3, seen, rounds * 3);
	return R_PASS;
}
