// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Thalles Campagnani
/*
 * partial-render: more geometry than the parameter buffer holds, in every kind
 * of render target a partial render has to store and load again:
 *   clear, loaded colour + depth + stencil, 4x MSAA with a resolve, the same
 *   loaded, up to 8 colour attachments, and 2 multiview views.
 *
 * First a probe finds how many triangles make a partial render happen, with
 * nothing but the API: the first draw's fragments set a word, and the vertices
 * of the last draw read it. A tile-based GPU runs all the vertices of a render
 * pass before its first fragment, so the word is set only when the pass was cut
 * short by a partial render. (An immediate-mode GPU always sets it.)
 *
 * The scene, w x h, checks what a partial render can lose:
 *   - the stencil is set to 1 in the top half;
 *   - the grid (its first layer nearest, depth LESS) is drawn in the left half
 *     where the stencil is 1, inside an occlusion query: the top-left quarter;
 *   - a rectangle behind the grid (depth LESS) covers everything from h/4 down.
 * Lost depth: the rectangle hides the grid. Lost stencil: the grid reaches the
 * bottom. Lost colour: the grid, or the top-right eighth, which only holds the
 * cleared or loaded colour, is wrong.
 */
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "testGpuFwVulkan.h"

#include "color.frag.h"
#include "fullscreen.vert.h"
#include "grid.frag.h"
#include "grid.vert.h"
#include "prgrid.frag.h"
#include "prmv.frag.h"
#include "prrect.frag.h"
#include "rect.frag.h"
#include "rect.vert.h"
#include "seen.vert.h"
#include "seen0.frag.h"
#include "seen1.frag.h"

constexpr VkFormat CFMT = VK_FORMAT_R8G8B8A8_UNORM;
constexpr uint32_t SEED_STEP = 0x01000193u;     /* prgrid.frag, prmv.frag */
constexpr uint32_t COLOR_STEP = 0x00112233u;    /* prrect.frag */
constexpr uint32_t LOAD_ITERS = 3;
constexpr uint64_t MAX_TRIS = 24000000;

struct grid_pc { uint32_t cells, layers, seed, depth; };
struct rect_pc { float rect[4]; uint32_t color; float z; };
struct color_pc { uint32_t color, iters, seed; };

struct variant {
	const char *name;
	uint32_t colors;
	VkSampleCountFlagBits samples;
	bool load;
	uint32_t views;
};

struct target {
	const struct variant *var;
	uint32_t w, h;
	VkFormat dfmt;
	bool stencil;
};

struct scene {
	struct grid g;
	uint32_t w, h, post, base, load_seed;
	bool load, stencil;
};

static struct rgba scene_fn(uint32_t x, uint32_t y, const void *ctx)
{
	const struct scene *s = ctx;

	if (x < s->w / 2 && (y < s->h / 2 || !s->stencil))
		return grid_expect(x, y, &s->g);
	if (y >= s->h / 4)
		return rgba_of(s->post);
	return rgba_of(s->load ? lcg(s->load_seed + x + y * 65536u, LOAD_ITERS) | 0xFF000000u :
				 s->base);
}

static bool format_has(struct vk *v, VkFormat f, VkFormatFeatureFlags want)
{
	VkFormatProperties fp;

	vkGetPhysicalDeviceFormatProperties(v->phys, f, &fp);
	return (fp.optimalTilingFeatures & want) == want;
}

/* Attachment order: colours, resolves, depth. */
static enum result make_pass(struct vk *v, VkRenderPass *rp, const struct target *t, bool load)
{
	const struct variant *k = t->var;
	bool ms = k->samples != VK_SAMPLE_COUNT_1_BIT;
	VkImageLayout keep = ms ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL :
				  VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
	VkAttachmentLoadOp op = load ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR;
	VkAttachmentDescription a[17];
	VkAttachmentReference cref[8], rref[8], dref;
	uint32_t n = 0, mask = (1u << k->views) - 1;

	for (uint32_t i = 0; i < k->colors; i++) {
		a[n] = (VkAttachmentDescription){
			.format = CFMT, .samples = k->samples, .loadOp = op,
			.storeOp = VK_ATTACHMENT_STORE_OP_STORE,
			.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
			.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
			.initialLayout = load ? keep : VK_IMAGE_LAYOUT_UNDEFINED,
			.finalLayout = keep,
		};
		cref[i] = (VkAttachmentReference){ n++, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
	}
	for (uint32_t i = 0; ms && i < k->colors; i++) {
		a[n] = (VkAttachmentDescription){
			.format = CFMT, .samples = VK_SAMPLE_COUNT_1_BIT,
			.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
			.storeOp = VK_ATTACHMENT_STORE_OP_STORE,
			.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
			.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
			.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
			.finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		};
		rref[i] = (VkAttachmentReference){ n++, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
	}
	a[n] = (VkAttachmentDescription){
		.format = t->dfmt, .samples = k->samples, .loadOp = op,
		.storeOp = VK_ATTACHMENT_STORE_OP_STORE,
		.stencilLoadOp = t->stencil ? op : VK_ATTACHMENT_LOAD_OP_DONT_CARE,
		.stencilStoreOp = t->stencil ? VK_ATTACHMENT_STORE_OP_STORE :
					       VK_ATTACHMENT_STORE_OP_DONT_CARE,
		.initialLayout = load ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL :
					VK_IMAGE_LAYOUT_UNDEFINED,
		.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
	};
	dref = (VkAttachmentReference){ n++, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
	VkSubpassDescription sp = {
		.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
		.colorAttachmentCount = k->colors,
		.pColorAttachments = cref,
		.pResolveAttachments = ms ? rref : nullptr,
		.pDepthStencilAttachment = &dref,
	};
	VkRenderPassMultiviewCreateInfo mv = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_MULTIVIEW_CREATE_INFO,
		.subpassCount = 1,
		.pViewMasks = &mask,
	};
	VkRenderPassCreateInfo rci = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
		.pNext = k->views > 1 ? &mv : nullptr,
		.attachmentCount = n,
		.pAttachments = a,
		.subpassCount = 1,
		.pSubpasses = &sp,
	};

	VK_CHECK(v, vkCreateRenderPass(v->dev, &rci, nullptr, rp));
	vk_track(v, OBJ_RENDER_PASS, H2U(*rp));
	return R_PASS;
}

/* A depth/stencil image of any layer and sample count, with a view of both aspects. */
static enum result make_depth(struct vk *v, struct img *im, const struct target *t)
{
	if (t->var->views > 1)
		CHECK(img_create_layers(v, im, t->w, t->h, t->var->views, t->dfmt,
					VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT));
	else
		CHECK(img_create(v, im, t->w, t->h, t->dfmt,
				 VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, t->var->samples));
	if (!t->stencil)
		return R_PASS;
	im->aspect = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
	VkImageViewCreateInfo vci = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = im->i,
		.viewType = im->layers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D,
		.format = t->dfmt,
		.subresourceRange = { im->aspect, 0, 1, 0, im->layers },
	};
	VK_CHECK(v, vkCreateImageView(v->dev, &vci, nullptr, &im->view));
	vk_track(v, OBJ_VIEW, H2U(im->view));
	return R_PASS;
}

static void push_rect(VkCommandBuffer cb, VkPipelineLayout l, float y1, uint32_t color, float z)
{
	struct rect_pc pc = { { -1, -1, 1, y1 }, color, z };

	vkCmdPushConstants(cb, l, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
			   sizeof(pc), &pc);
	vkCmdDraw(cb, 6, 1, 0, 0);
}

static void begin_pass(VkCommandBuffer cb, VkRenderPass rp, VkFramebuffer fb, uint32_t w, uint32_t h,
		       const VkClearValue *clear, uint32_t n)
{
	VkRenderPassBeginInfo rbi = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = rp,
		.framebuffer = fb,
		.renderArea = { { 0, 0 }, { w, h } },
		.clearValueCount = n,
		.pClearValues = clear,
	};
	VkViewport vp = { 0, 0, (float)w, (float)h, 0, 1 };
	VkRect2D sc = { { 0, 0 }, { w, h } };

	vkCmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
	vkCmdSetViewport(cb, 0, 1, &vp);
	vkCmdSetScissor(cb, 0, 1, &sc);
}

/* Everything before the barrier's place in the command buffer, before everything after it. */
static void full_barrier(VkCommandBuffer cb)
{
	VkMemoryBarrier mb = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
	};

	vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
			     VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
}

/* ------------------------------------------------------------ the probe */
/*
 * Raise *tris until a render pass of that many triangles is cut short, twice in
 * a row (the first time may only have grown the parameter buffer).
 */
enum result partial_probe(struct vk *v, uint32_t w, uint32_t h, uint64_t *tris, bool *seen,
			  struct report *r)
{
	struct img color, depth;
	struct buf flag;
	VkRenderPass rp;
	VkFramebuffer fb;
	VkShaderModule rvs, svs, f0, f1;
	VkDescriptorSetLayout dsl;
	VkDescriptorSet set;
	VkPipelineLayout layout, glayout;
	VkPipeline p0, p1, pg;
	uint32_t hits = 0;

	CHECK(img_create(v, &color, w, h, CFMT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
				 VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_SAMPLE_COUNT_1_BIT));
	CHECK(img_create(v, &depth, w, h, VK_FORMAT_D32_SFLOAT,
			 VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_SAMPLE_COUNT_1_BIT));
	CHECK(rp_create(v, &rp, CFMT, VK_FORMAT_D32_SFLOAT));
	CHECK(fb_create(v, &fb, rp, &color, &depth));
	CHECK(buf_create(v, &flag, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true));
	VkDescriptorSetLayoutBinding bind = {
		.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
		.descriptorCount = 1,
		.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
	};
	CHECK(desc_create(v, &bind, 1, &dsl, &set));
	VkDescriptorBufferInfo dbi = { flag.b, 0, VK_WHOLE_SIZE };
	VkWriteDescriptorSet wr = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = set,
		.descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
		.pBufferInfo = &dbi,
	};
	vkUpdateDescriptorSets(v->dev, 1, &wr, 0, nullptr);
	CHECK(layout_create(v, &layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
			    sizeof(struct rect_pc), &dsl));
	CHECK(shader_create(v, &rvs, spv_rect_vert, sizeof(spv_rect_vert)));
	CHECK(shader_create(v, &svs, spv_seen_vert, sizeof(spv_seen_vert)));
	CHECK(shader_create(v, &f0, spv_seen0_frag, sizeof(spv_seen0_frag)));
	CHECK(shader_create(v, &f1, spv_seen1_frag, sizeof(spv_seen1_frag)));
	struct gfx_desc d = { .rp = rp, .layout = layout, .vs = rvs, .fs = f0, .depth = true };

	CHECK(gfx_pipeline(v, &p0, &d));
	d.vs = svs;
	d.fs = f1;
	CHECK(gfx_pipeline(v, &p1, &d));
	CHECK(grid_pipeline(v, &pg, &glayout, rp, true));

	for (;;) {
		VkClearValue clear[2] = { [1] = { .depthStencil = { 1.0f, 0 } } };
		struct grid g;
		VkCommandBuffer cb;
		uint32_t got;

		memset(flag.map, 0, 16);
		grid_plan(&g, w, h, *tris, 2);
		g.seed = 0;
		CHECK(cmd_begin(v, &cb));
		begin_pass(cb, rp, fb, w, h, clear, 2);
		vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &set, 0,
					nullptr);
		/* both rectangles are nearer than the grid, the last one the nearest */
		vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p0);
		push_rect(cb, layout, -0.5f, 0, 0.0005f);
		vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pg);
		grid_draw(cb, glayout, &g, true, 1);
		vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &set, 0,
					nullptr);
		vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p1);
		push_rect(cb, layout, 1, 0, 0.0f);
		vkCmdEndRenderPass(cb);
		VkMemoryBarrier hb = {
			.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
			.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
			.dstAccessMask = VK_ACCESS_HOST_READ_BIT,
		};
		vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
				     VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hb, 0, nullptr, 0, nullptr);
		CHECK(cmd_submit_wait(v, cb));
		r->frames++;
		memcpy(&got, flag.map + 4, 4);
		if (got != 1 && got != 2) {
			snprintf(r->detail, sizeof(r->detail),
				 "probe with %" PRIu64 " triangles: the last draw wrote %u, not 1 or 2",
				 grid_tris(&g), got);
			return R_MISMATCH;
		}
		LOG(v, 1, "testGpuFwVulkan: partial-render probe: %" PRIu64 " triangles: %s\n",
		    grid_tris(&g), got == 2 ? "partial render" : "none");
		if (got == 2 && ++hits == 2) {
			*seen = true;
			return R_PASS;
		}
		if (got == 2)
			continue;
		hits = 0;
		if (*tris >= MAX_TRIS)
			return R_PASS;
		*tris = *tris + *tris / 2 > MAX_TRIS ? MAX_TRIS : *tris + *tris / 2;
	}
}

/* ------------------------------------------------------------ the variants */
static enum result run_variant(struct vk *v, struct report *r, const struct target *t,
			       uint64_t tris, uint32_t seed)
{
	const struct variant *k = t->var;
	bool ms = k->samples != VK_SAMPLE_COUNT_1_BIT;
	uint32_t w = t->w, h = t->h, nout = k->colors * k->views;
	struct img color[8], res[8], depth;
	struct buf rb;
	VkImageView views[17];
	VkRenderPass rp_clear, rp_load = VK_NULL_HANDLE;
	VkFramebuffer fb;
	VkShaderModule gvs, gfs, rvs, rfs, cvs, cfs;
	VkPipelineLayout gl, rl, cl;
	VkPipeline p_sten = VK_NULL_HANDLE, p_grid, p_post, p_base = VK_NULL_HANDLE;
	VkQueryPool qp = VK_NULL_HANDLE;
	VkCommandBuffer cb;
	uint32_t nv = 0;
	struct scene s = { .w = w, .h = h, .stencil = t->stencil, .load = k->load,
			   .base = 0xFF000000u | (lcg(seed, 3) & 0xFFFFFFu),
			   .post = 0xFF000000u | (lcg(seed, 4) & 0xFFFFFFu),
			   .load_seed = seed ^ 0x5A5Au };

	for (uint32_t i = 0; i < k->colors; i++) {
		VkImageUsageFlags u = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
				      VK_IMAGE_USAGE_TRANSFER_SRC_BIT;

		if (k->views > 1)
			CHECK(img_create_layers(v, &color[i], w, h, k->views, CFMT, u));
		else
			CHECK(img_create(v, &color[i], w, h, CFMT, u, k->samples));
		views[nv++] = color[i].view;
	}
	for (uint32_t i = 0; ms && i < k->colors; i++) {
		CHECK(img_create(v, &res[i], w, h, CFMT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
					 VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_SAMPLE_COUNT_1_BIT));
		views[nv++] = res[i].view;
	}
	CHECK(make_depth(v, &depth, t));
	views[nv++] = depth.view;
	CHECK(buf_create(v, &rb, (VkDeviceSize)w * h * 4 * nout, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
			 true));
	memset(rb.map, 0xA5, (size_t)rb.size);
	CHECK(make_pass(v, &rp_clear, t, false));
	if (k->load)
		CHECK(make_pass(v, &rp_load, t, true));
	CHECK(fb_create_views(v, &fb, rp_clear, views, nv, w, h, 1));

	CHECK(shader_create(v, &gvs, spv_grid_vert, sizeof(spv_grid_vert)));
	if (k->views > 1)
		CHECK(shader_create(v, &gfs, spv_prmv_frag, sizeof(spv_prmv_frag)));
	else if (k->colors > 1)
		CHECK(shader_create(v, &gfs, spv_prgrid_frag, sizeof(spv_prgrid_frag)));
	else
		CHECK(shader_create(v, &gfs, spv_grid_frag, sizeof(spv_grid_frag)));
	CHECK(shader_create(v, &rvs, spv_rect_vert, sizeof(spv_rect_vert)));
	if (k->colors > 1)
		CHECK(shader_create(v, &rfs, spv_prrect_frag, sizeof(spv_prrect_frag)));
	else
		CHECK(shader_create(v, &rfs, spv_rect_frag, sizeof(spv_rect_frag)));
	CHECK(shader_create(v, &cvs, spv_fullscreen_vert, sizeof(spv_fullscreen_vert)));
	CHECK(shader_create(v, &cfs, spv_color_frag, sizeof(spv_color_frag)));
	VkShaderStageFlags both = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

	CHECK(layout_create(v, &gl, both, sizeof(struct grid_pc), nullptr));
	CHECK(layout_create(v, &rl, both, sizeof(struct rect_pc), nullptr));
	CHECK(layout_create(v, &cl, VK_SHADER_STAGE_FRAGMENT_BIT, sizeof(struct color_pc), nullptr));

	static const VkColorComponentFlags none[8] = { 0 };
	VkStencilOpState set1 = {
		.failOp = VK_STENCIL_OP_KEEP, .passOp = VK_STENCIL_OP_REPLACE,
		.depthFailOp = VK_STENCIL_OP_KEEP, .compareOp = VK_COMPARE_OP_ALWAYS,
		.compareMask = 0xFF, .writeMask = 0xFF, .reference = 1,
	};
	VkStencilOpState is1 = {
		.failOp = VK_STENCIL_OP_KEEP, .passOp = VK_STENCIL_OP_KEEP,
		.depthFailOp = VK_STENCIL_OP_KEEP, .compareOp = VK_COMPARE_OP_EQUAL,
		.compareMask = 0xFF, .writeMask = 0, .reference = 1,
	};
	VkRenderPass rp = k->load ? rp_load : rp_clear;
	struct gfx_desc d = { .rp = rp, .layout = gl, .vs = gvs, .fs = gfs, .depth = true,
			      .colors = k->colors, .samples = k->samples,
			      .stencil = t->stencil ? &is1 : nullptr };

	CHECK(gfx_pipeline(v, &p_grid, &d));
	d = (struct gfx_desc){ .rp = rp, .layout = rl, .vs = rvs, .fs = rfs, .depth = true,
			       .depth_no_write = true, .colors = k->colors, .samples = k->samples };
	CHECK(gfx_pipeline(v, &p_post, &d));
	if (t->stencil) {
		/* drawn by the pass that clears */
		d = (struct gfx_desc){ .rp = rp_clear, .layout = rl, .vs = rvs, .fs = rfs,
				       .colors = k->colors, .samples = k->samples, .stencil = &set1,
				       .write_masks = none };
		CHECK(gfx_pipeline(v, &p_sten, &d));
	}
	if (k->load) {
		d = (struct gfx_desc){ .rp = rp_clear, .layout = cl, .vs = cvs, .fs = cfs,
				       .samples = k->samples };
		CHECK(gfx_pipeline(v, &p_base, &d));
	}
	bool query = k->views == 1;     /* a multiview query would take one slot per view */

	if (query) {
		VkQueryPoolCreateInfo qci = {
			.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
			.queryType = VK_QUERY_TYPE_OCCLUSION,
			.queryCount = 1,
		};
		VK_CHECK(v, vkCreateQueryPool(v->dev, &qci, nullptr, &qp));
		vk_track(v, OBJ_QUERY_POOL, H2U(qp));
	}

	VkClearValue clear[17] = { 0 };

	for (uint32_t i = 0; i < k->colors; i++) {
		struct rgba c = rgba_of(s.base ^ (i * COLOR_STEP));

		clear[i].color = (VkClearColorValue){ .float32 = { c.r / 255.0f, c.g / 255.0f,
								   c.b / 255.0f, c.a / 255.0f } };
	}
	clear[nv - 1].depthStencil = (VkClearDepthStencilValue){ 1.0f, 0 };
	grid_plan(&s.g, w / 2, h, tris, 2);
	s.g.seed = seed;
	s.g.final_layer = 0;

	CHECK(cmd_begin(v, &cb));
	if (query)
		vkCmdResetQueryPool(cb, qp, 0, 1);
	begin_pass(cb, rp_clear, fb, w, h, clear, nv);
	if (k->load) {
		struct color_pc pc = { 0, LOAD_ITERS, s.load_seed };

		vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_base);
		vkCmdPushConstants(cb, cl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
		vkCmdDraw(cb, 3, 1, 0, 0);
	}
	if (t->stencil) {
		vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_sten);
		push_rect(cb, rl, 0, 0, 0.5f);          /* the top half */
	}
	if (k->load) {
		vkCmdEndRenderPass(cb);
		full_barrier(cb);
		begin_pass(cb, rp_load, fb, w, h, clear, nv);
	}
	VkViewport left = { 0, 0, (float)(w / 2), (float)h, 0, 1 };
	VkViewport full = { 0, 0, (float)w, (float)h, 0, 1 };
	VkRect2D below = { { 0, (int32_t)(h / 4) }, { w, h - h / 4 } };

	vkCmdSetViewport(cb, 0, 1, &left);
	vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_grid);
	if (query)
		vkCmdBeginQuery(cb, qp, 0, v->has_precise_occlusion ? VK_QUERY_CONTROL_PRECISE_BIT : 0);
	grid_draw(cb, gl, &s.g, true, 1);
	if (query)
		vkCmdEndQuery(cb, qp, 0);
	vkCmdSetViewport(cb, 0, 1, &full);
	vkCmdSetScissor(cb, 0, 1, &below);
	vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_post);
	push_rect(cb, rl, 1, s.post, 0.9999f);
	vkCmdEndRenderPass(cb);
	for (uint32_t i = 0; i < nout; i++)
		cmd_copy_layer_to_buffer(cb, ms ? &res[i] : &color[i / k->views], i % k->views, &rb,
					 (VkDeviceSize)i * w * h * 4);
	CHECK(cmd_submit_wait(v, cb));
	r->frames++;

	for (uint32_t i = 0; i < nout; i++) {
		struct scene e = s;
		uint32_t att = i / k->views, view = i % k->views;
		char what[64];

		e.g.seed = seed + (att + view) * SEED_STEP;
		e.base ^= att * COLOR_STEP;
		e.post ^= att * COLOR_STEP;
		snprintf(what, sizeof(what), "%s, attachment %u, view %u", k->name, att, view);
		CHECK(check_rgba(v, r, what, rb.map + (size_t)i * w * h * 4, w, h, scene_fn, &e));
	}
	if (query) {
		uint64_t got = 0;
		uint64_t want = (uint64_t)(w / 2) * (t->stencil ? h / 2 : h) * k->samples;

		VK_CHECK(v, vkGetQueryPoolResults(v->dev, qp, 0, 1, sizeof(got), &got, sizeof(got),
						  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
		r->checked++;
		if (v->has_precise_occlusion ? got != want : !got) {
			r->mismatches++;
			snprintf(r->detail, sizeof(r->detail),
				 "%s: %" PRIu64 " samples passed, not %" PRIu64, k->name, got, want);
			return R_MISMATCH;
		}
	}
	return R_PASS;
}

enum result test_partial_render(struct vk *v, const struct opts *o, struct report *r)
{
	struct variant var[] = {
		{ "clear", 1, VK_SAMPLE_COUNT_1_BIT, false, 1 },
		{ "load", 1, VK_SAMPLE_COUNT_1_BIT, true, 1 },
		{ "msaa4", 1, VK_SAMPLE_COUNT_4_BIT, false, 1 },
		{ "msaa4 load", 1, VK_SAMPLE_COUNT_4_BIT, true, 1 },
		{ "mrt", 8, VK_SAMPLE_COUNT_1_BIT, false, 1 },
		{ "multiview", 1, VK_SAMPLE_COUNT_1_BIT, false, 2 },
	};
	uint32_t w = OPT(o->width, 1024), h = OPT(o->height, 1024);
	uint32_t frames = OPT(o->frames, 1), seed = OPT(o->seed, 1);
	const VkPhysicalDeviceLimits *lim = &v->props.limits;
	constexpr VkFormatFeatureFlags DS = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT;
	struct target t = { .w = w, .h = h, .dfmt = VK_FORMAT_D32_SFLOAT };
	uint64_t tris = OPT(o->tris, 4000000);
	uint32_t ran = 0;
	bool seen = false, can_probe = v->feat.fragmentStoresAndAtomics;
	char note[80];

	if (w % 16 || h % 16) {
		snprintf(r->detail, sizeof(r->detail), "--size must be a multiple of 16");
		return R_SETUP;
	}
	if (!format_has(v, VK_FORMAT_D32_SFLOAT, DS)) {
		snprintf(r->detail, sizeof(r->detail), "D32_SFLOAT depth not supported");
		return R_SKIP;
	}
	if (format_has(v, VK_FORMAT_D24_UNORM_S8_UINT, DS))
		t.dfmt = VK_FORMAT_D24_UNORM_S8_UINT, t.stencil = true;
	else if (format_has(v, VK_FORMAT_D32_SFLOAT_S8_UINT, DS))
		t.dfmt = VK_FORMAT_D32_SFLOAT_S8_UINT, t.stencil = true;
	if (can_probe)
		CHECK(partial_probe(v, w, h, &tris, &seen, r));
	else if (!o->tris)
		tris = 12000000;
	for (uint32_t f = 0; f < frames; f++)
		for (size_t i = 0; i < sizeof(var) / sizeof(var[0]); i++) {
			t.var = &var[i];
			if (var[i].samples != VK_SAMPLE_COUNT_1_BIT &&
			    !(lim->framebufferColorSampleCounts & lim->framebufferDepthSampleCounts &
			      (t.stencil ? lim->framebufferStencilSampleCounts : ~0u) &
			      var[i].samples))
				continue;
			if (var[i].views > 1 && !v->has_multiview)
				continue;
			if (var[i].colors > lim->maxColorAttachments)
				var[i].colors = lim->maxColorAttachments;
			if (var[i].colors > lim->maxFragmentOutputAttachments)
				var[i].colors = lim->maxFragmentOutputAttachments;
			LOG(v, 1, "testGpuFwVulkan: partial-render: %s\n", var[i].name);
			CHECK(run_variant(v, r, &t, tris, seed + f * 104729u + (uint32_t)i * 7919u));
			ran++;
		}
	if (seen)
		snprintf(note, sizeof(note), "fragments ran before the geometry ended");
	else
		snprintf(note, sizeof(note), can_probe ? "NO partial render seen" :
							 "partial renders not measured");
	snprintf(r->detail, sizeof(r->detail), "%u targets, %" PRIu64 " triangles each: %s", ran, tris,
		 note);
	return R_PASS;
}
