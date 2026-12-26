// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Thalles Campagnani
/*
 * Small jobs with exact results for the tests that keep several devices or
 * queues busy: compute, fragment, geometry and transfer work of a chosen
 * length. A job is started without waiting and checked when it is finished.
 */
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "testGpuFwVulkan.h"

#include "fill.comp.h"
#include "fullscreen.vert.h"
#include "color.frag.h"

constexpr VkFormat FMT = VK_FORMAT_R8G8B8A8_UNORM;

struct fill_pc { uint32_t seed, iters; };
struct color_pc { uint32_t color, iters, seed; };

const char *wl_name(enum wl_kind k)
{
	static const char *const n[WL_KINDS] = { "compute", "fragment", "geometry", "transfer" };

	return k < WL_KINDS ? n[k] : "?";
}

void sleep_for_ms(uint32_t ms)
{
	struct timespec t = { ms / 1000, (long)(ms % 1000) * 1000000L };

	nanosleep(&t, nullptr);
}

enum result worse(enum result a, enum result b)
{
	static const enum result order[] = { R_LOST, R_TIMEOUT, R_MISMATCH, R_SETUP, R_SKIP };

	for (size_t i = 0; i < sizeof(order) / sizeof(order[0]); i++)
		if (a == order[i] || b == order[i])
			return order[i];
	return R_PASS;
}

static int by_value(const void *a, const void *b)
{
	double x = *(const double *)a, y = *(const double *)b;

	return (x > y) - (x < y);
}

void metric_add(struct report *r, const char *name, const char *unit, double *sample, uint32_t n)
{
	if (!n || r->nmetrics >= MAX_METRICS)
		return;
	qsort(sample, n, sizeof(*sample), by_value);

	struct metric *m = &r->metric[r->nmetrics++];

	*m = (struct metric){
		.unit = unit,
		.min = sample[0],
		.median = n % 2 ? sample[n / 2] : (sample[n / 2 - 1] + sample[n / 2]) / 2,
		.p95 = sample[((uint64_t)n * 95 + 99) / 100 - 1],
		.n = n,
	};
	snprintf(m->name, sizeof(m->name), "%s", name);
}

enum result cmd_begin_on(struct vk *v, VkCommandPool pool, VkCommandBuffer *cb)
{
	VkCommandBufferAllocateInfo cai = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = pool,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 1,
	};
	VkCommandBufferBeginInfo bi = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};

	VK_CHECK(v, vkAllocateCommandBuffers(v->dev, &cai, cb));
	VK_CHECK(v, vkBeginCommandBuffer(*cb, &bi));
	return R_PASS;
}

enum result cmd_submit_on(struct vk *v, VkQueue q, VkCommandBuffer cb, VkFence *fence)
{
	VkSubmitInfo si = {
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.commandBufferCount = 1,
		.pCommandBuffers = &cb,
	};
	VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };

	VK_CHECK(v, vkEndCommandBuffer(cb));
	VK_CHECK(v, vkCreateFence(v->dev, &fci, nullptr, fence));
	enum result res = VK_TRY(v, vkQueueSubmit(q, 1, &si, *fence));

	if (res != R_PASS) {
		vkDestroyFence(v->dev, *fence, nullptr);
		*fence = VK_NULL_HANDLE;
	}
	return res;
}

enum result wl_init(struct wload *w, struct vk *v, enum wl_kind k, uint32_t size)
{
	VkDeviceSize bytes = (VkDeviceSize)size * size * 4;

	*w = (struct wload){ .v = v, .k = k, .w = size, .h = size, .queue = v->queue,
			     .pool = v->pool };
	if (k == WL_CDM) {
		CHECK(buf_create(v, &w->out, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true));
		return compute_pipeline(v, spv_fill_comp, sizeof(spv_fill_comp),
					sizeof(struct fill_pc), &w->out, &w->layout, &w->pipe,
					&w->set);
	}
	CHECK(buf_create(v, &w->out, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true));
	if (k == WL_XFER) {
		CHECK(buf_create(v, &w->src, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true));
		return img_create(v, &w->color, size, size, FMT,
				  VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
				  VK_SAMPLE_COUNT_1_BIT);
	}
	CHECK(img_create(v, &w->color, size, size, FMT,
			 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
			 VK_SAMPLE_COUNT_1_BIT));
	CHECK(rp_create(v, &w->rp, FMT, VK_FORMAT_UNDEFINED));
	CHECK(fb_create(v, &w->fb, w->rp, &w->color, nullptr));
	if (k == WL_TA)
		return grid_pipeline(v, &w->pipe, &w->layout, w->rp, false);

	VkShaderModule vs, fs;

	CHECK(shader_create(v, &vs, spv_fullscreen_vert, sizeof(spv_fullscreen_vert)));
	CHECK(shader_create(v, &fs, spv_color_frag, sizeof(spv_color_frag)));
	CHECK(layout_create(v, &w->layout, VK_SHADER_STAGE_FRAGMENT_BIT, sizeof(struct color_pc),
			    nullptr));
	struct gfx_desc d = { .rp = w->rp, .layout = w->layout, .vs = vs, .fs = fs };

	return gfx_pipeline(v, &w->pipe, &d);
}

void wl_prepare(struct wload *w, uint32_t n, uint32_t seed)
{
	w->n = OPT(n, 1);
	w->seed = seed;
	memset(w->out.map, 0xA5, (size_t)w->out.size);  /* never the result of an earlier job */
	if (w->k == WL_TA) {
		grid_plan(&w->g, w->w, w->h, w->n, 2);
		w->g.seed = seed;
		w->g.final_layer = w->g.layers - 1;
	} else if (w->k == WL_XFER) {
		for (uint32_t i = 0; i < w->w * w->h; i++) {
			uint32_t x = lcg(i ^ seed, 2);

			memcpy(w->src.map + (size_t)i * 4, &x, 4);
		}
	}
}

static void record_xfer(const struct wload *w, VkCommandBuffer cb, bool readback)
{
	VkBufferImageCopy c = {
		.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
		.imageExtent = { w->w, w->h, 1 },
	};

	for (uint32_t i = 0; i < w->n; i++) {
		img_barrier(cb, &w->color,
			    i ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
			    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT,
			    VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
			    VK_PIPELINE_STAGE_TRANSFER_BIT);
		vkCmdCopyBufferToImage(cb, w->src.b, w->color.i,
				       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
	}
	img_barrier(cb, &w->color, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT,
		    VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
		    VK_PIPELINE_STAGE_TRANSFER_BIT);
	if (readback)
		cmd_copy_to_buffer(cb, &w->color, &w->out);
}

void wl_record(const struct wload *w, VkCommandBuffer cb, bool readback)
{
	if (w->k == WL_XFER) {
		record_xfer(w, cb, readback);
		return;
	}
	if (w->k == WL_CDM) {
		struct fill_pc pc = { w->seed, w->n };
		VkBufferMemoryBarrier hb = {
			.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
			.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
			.dstAccessMask = VK_ACCESS_HOST_READ_BIT,
			.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.buffer = w->out.b,
			.size = VK_WHOLE_SIZE,
		};

		vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, w->pipe);
		vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, w->layout, 0, 1,
					&w->set, 0, nullptr);
		vkCmdPushConstants(cb, w->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
		vkCmdDispatch(cb, w->w * w->h / 64, 1, 1);
		vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
				     VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1, &hb, 0, nullptr);
		return;
	}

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

	vkCmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
	vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, w->pipe);
	vkCmdSetViewport(cb, 0, 1, &vp);
	vkCmdSetScissor(cb, 0, 1, &sc);
	if (w->k == WL_TA) {
		grid_draw(cb, w->layout, &w->g, false, 1);
	} else {
		struct color_pc pc = { 0, w->n, w->seed };

		vkCmdPushConstants(cb, w->layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
		vkCmdDraw(cb, 3, 1, 0, 0);
	}
	vkCmdEndRenderPass(cb);
	if (readback)
		cmd_copy_to_buffer(cb, &w->color, &w->out);
}

enum result wl_start(struct wload *w, uint32_t n, uint32_t seed)
{
	if (w->fence)
		return R_SETUP;         /* the previous job was not finished */
	wl_prepare(w, n, seed);
	CHECK(cmd_begin_on(w->v, w->pool, &w->cb));
	wl_record(w, w->cb, true);
	return cmd_submit_on(w->v, w->queue, w->cb, &w->fence);
}

static struct rgba lcg_fn(uint32_t x, uint32_t y, const void *ctx)
{
	const struct wload *w = ctx;

	return rgba_of(lcg(w->seed + x + y * 65536u, w->n) | 0xFF000000u);
}

enum result wl_check(struct wload *w, struct report *r, const char *what)
{
	uint64_t bad = 0;

	r->frames++;
	if (w->k == WL_TA)
		return check_rgba(w->v, r, what, w->out.map, w->w, w->h, grid_expect, &w->g);
	if (w->k == WL_3D)
		return check_rgba(w->v, r, what, w->out.map, w->w, w->h, lcg_fn, w);
	for (uint32_t i = 0; i < w->w * w->h; i++) {
		uint32_t got;

		memcpy(&got, w->out.map + (size_t)i * 4, 4);
		bad += got != lcg(i ^ w->seed, w->k == WL_CDM ? w->n : 2);
	}
	r->checked += (uint64_t)w->w * w->h;
	r->mismatches += bad;
	if (!bad)
		return R_PASS;
	snprintf(r->detail, sizeof(r->detail), "%s: %" PRIu64 " of %u words wrong", what, bad,
		 w->w * w->h);
	return R_MISMATCH;
}

enum result wl_finish(struct wload *w, struct report *r, const char *what)
{
	enum result res;

	if (!w->fence)
		return R_SETUP;
	res = fence_wait(w->v, w->fence, w->v->timeout_ns);
	w->fence = VK_NULL_HANDLE;
	if (res != R_PASS) {
		/* a job that never ends must not block vk_fini() in vkDeviceWaitIdle */
		if (res == R_TIMEOUT)
			w->v->lost = true;
		snprintf(r->detail, sizeof(r->detail), "%s: %s", what, result_name(res));
		return res;
	}
	vkFreeCommandBuffers(w->v->dev, w->pool, 1, &w->cb);
	return wl_check(w, r, what);
}

enum result wl_calibrate(struct wload *w, struct report *r, double ms, uint32_t *n)
{
	uint32_t max = w->k == WL_TA ? 20000000u : w->k == WL_XFER ? 256u : 100000000u;
	uint32_t c = w->k == WL_TA ? 2000 : w->k == WL_XFER ? 1 : 64;

	for (;;) {
		double t0 = now_ms(), t;

		CHECK(wl_start(w, c, w->seed + 1));
		CHECK(wl_finish(w, r, "calibration"));
		t = now_ms() - t0;
		if (t >= ms / 4 || c > max / 4) {
			double s = (double)c * ms / (t > 0.5 ? t : 0.5);

			*n = s > max ? max : s < 1 ? 1 : (uint32_t)s;
			LOG(w->v, 1, "testGpuFwVulkan: %s: n=%" PRIu32 " for %.0f ms\n",
			    wl_name(w->k), *n, ms);
			return R_PASS;
		}
		c *= 4;
	}
}
