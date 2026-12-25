// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Thalles Campagnani
/*
 * xfer-async: large buffer/image copies next to renders and dispatches, on the
 * transfer-only queue family when the device has one, else on the second queue,
 * else on the same one (the report says which). With a transfer-only family, a
 * rendered image is also handed over to it (queue family ownership transfer and
 * a semaphore) and read back there.
 */
#include <stdio.h>
#include <string.h>

#include "testGpuFwVulkan.h"

/* Half of an ownership transfer: recorded once on each queue. */
static void hand_over(VkCommandBuffer cb, const struct img *im, uint32_t from, uint32_t to,
		      bool release)
{
	VkImageMemoryBarrier b = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = release ? VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT : 0,
		.dstAccessMask = release ? 0 : VK_ACCESS_TRANSFER_READ_BIT,
		.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		.srcQueueFamilyIndex = from,
		.dstQueueFamilyIndex = to,
		.image = im->i,
		.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
	};

	vkCmdPipelineBarrier(cb,
			     release ? VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT :
				       VK_PIPELINE_STAGE_TRANSFER_BIT,
			     release ? VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT :
				       VK_PIPELINE_STAGE_TRANSFER_BIT,
			     0, 0, nullptr, 0, nullptr, 1, &b);
}

static enum result render_then_copy(struct vk *v, struct wload *w, VkSemaphore sem, uint32_t seed,
				    struct report *r)
{
	VkPipelineStageFlags stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
	VkCommandBuffer cb[2];
	VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
	VkFence fence;

	wl_prepare(w, 16, seed);
	CHECK(cmd_begin(v, &cb[0]));
	wl_record(w, cb[0], false);
	hand_over(cb[0], &w->color, v->qfam, v->xfam, true);
	VK_CHECK(v, vkEndCommandBuffer(cb[0]));
	CHECK(cmd_begin_on(v, v->xpool, &cb[1]));
	hand_over(cb[1], &w->color, v->qfam, v->xfam, false);
	cmd_copy_to_buffer(cb[1], &w->color, &w->out);
	VK_CHECK(v, vkEndCommandBuffer(cb[1]));
	VkSubmitInfo si[2] = {
		{ .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1,
		  .pCommandBuffers = &cb[0], .signalSemaphoreCount = 1, .pSignalSemaphores = &sem },
		{ .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1,
		  .pCommandBuffers = &cb[1], .waitSemaphoreCount = 1, .pWaitSemaphores = &sem,
		  .pWaitDstStageMask = &stage },
	};

	VK_CHECK(v, vkCreateFence(v->dev, &fci, nullptr, &fence));
	VK_CHECK(v, vkQueueSubmit(v->queue, 1, &si[0], VK_NULL_HANDLE));
	VK_CHECK(v, vkQueueSubmit(v->xqueue, 1, &si[1], fence));
	CHECK(fence_wait(v, fence, v->timeout_ns));
	/* the copy ended, so the render did, but its queue may still be retiring it */
	VK_CHECK(v, vkQueueWaitIdle(v->queue));
	vkFreeCommandBuffers(v->dev, v->pool, 1, &cb[0]);
	vkFreeCommandBuffers(v->dev, v->xpool, 1, &cb[1]);
	return wl_check(w, r, "rendered, then read by the transfer queue");
}

static enum result run(struct vk *v, const struct opts *o, struct report *r)
{
	static const uint32_t n[WL_KINDS] = { 400, 200, 50000, 6 };
	uint32_t rounds = OPT(o->frames, 4), size = OPT(o->width, 1024), seed = OPT(o->seed, 1);
	bool own = v->xfam != UINT32_MAX;
	struct wload x[2], w[WL_KINDS], h;
	VkSemaphoreCreateInfo sci = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
	VkSemaphore sem;
	char what[48];

	for (uint32_t i = 0; i < 2; i++) {
		CHECK(wl_init(&x[i], v, WL_XFER, size));
		x[i].queue = own ? v->xqueue : v->queues[v->nqueues - 1];
		x[i].pool = own ? v->xpool : v->pool;
	}
	for (uint32_t k = 0; k < WL_XFER; k++)
		CHECK(wl_init(&w[k], v, k, 256));
	CHECK(wl_init(&h, v, WL_3D, 256));
	VK_CHECK(v, vkCreateSemaphore(v->dev, &sci, nullptr, &sem));
	vk_track(v, OBJ_SEMAPHORE, H2U(sem));
	for (uint32_t f = 0; f < rounds; f++) {
		uint32_t s = seed + f * 7919u;

		CHECK(wl_start(&x[0], n[WL_XFER], s));
		for (uint32_t k = 0; k < WL_XFER; k++)
			CHECK(wl_start(&w[k], n[k], s + k));
		CHECK(wl_start(&x[1], n[WL_XFER], s + 100));
		for (uint32_t k = 0; k < WL_XFER; k++) {
			snprintf(what, sizeof(what), "round %u, %s next to copies", f,
				 wl_name(k));
			CHECK(wl_finish(&w[k], r, what));
		}
		for (uint32_t i = 0; i < 2; i++) {
			snprintf(what, sizeof(what), "round %u, copy %u", f, i);
			CHECK(wl_finish(&x[i], r, what));
		}
		if (own)
			CHECK(render_then_copy(v, &h, sem, s + 200, r));
	}
	snprintf(r->detail, sizeof(r->detail), "%u rounds of %ux%u copies next to other work, on %s",
		 rounds, size, size,
		 own ? "the transfer-only queue family" :
		 v->nqueues > 1 ? "the second queue (no transfer-only family)" :
				  "the only queue (no transfer-only family)");
	return R_PASS;
}

enum result test_xfer_async(struct vk *v, const struct opts *o, struct report *r)
{
	struct opts o2 = *o;
	struct vk v2;
	enum result res;

	(void)v;                /* a device with one more queue */
	o2.xfer_queue = true;
	res = vk_init(&v2, &o2);
	v2.test = v->test;
	if (res == R_PASS)
		res = run(&v2, o, r);
	vk_fini(&v2);
	return res;
}
