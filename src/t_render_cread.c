// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Thalles Campagnani
/*
 * render-cread: the sizes render (one LCG value per pixel), read back by a
 * compute shader (imageLoad into a storage buffer) instead of
 * vkCmdCopyImageToBuffer. The copy is a transfer (TQ) job on the fragment data
 * master, so when sizes fails this test says whether the render itself is
 * wrong (both fail) or only the transfer read-back (this one passes).
 */
#include <stdio.h>

#include "testGpuFwVulkan.h"

#include "fullscreen.vert.h"
#include "color.frag.h"
#include "readimg.comp.h"

constexpr VkFormat FMT = VK_FORMAT_R8G8B8A8_UNORM;

struct color_pc {
	uint32_t color, iters, seed;
};

struct read_pc {
	uint32_t w, h;
};

static struct rgba expect(uint32_t x, uint32_t y, const void *ctx)
{
	uint32_t seed = *(const uint32_t *)ctx;

	return rgba_of(lcg(seed + x + y * 65536u, 1) | 0xFF000000u);
}

struct reader {
	VkDescriptorSetLayout dsl;
	VkPipelineLayout layout;
	VkPipeline pipe;
	VkShaderModule cs;
};

static enum result one_size(struct vk *v, struct report *r, const struct reader *rd,
			    VkPipeline gpipe, VkPipelineLayout glayout, VkRenderPass rp,
			    uint32_t w, uint32_t h, uint32_t seed)
{
	struct img color;
	struct buf out;
	VkFramebuffer fb;
	VkCommandBuffer cb;
	VkDescriptorSet set;
	VkDescriptorSetLayout dsl;
	char what[64];

	CHECK(img_create(v, &color, w, h, FMT,
			 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
			 VK_SAMPLE_COUNT_1_BIT));
	CHECK(buf_create(v, &out, (VkDeviceSize)w * h * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
			 true));
	CHECK(fb_create(v, &fb, rp, &color, nullptr));

	VkDescriptorSetLayoutBinding b[2] = {
		{ 0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
		{ 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
	};
	CHECK(desc_create(v, b, 2, &dsl, &set));
	VkDescriptorImageInfo ii = { VK_NULL_HANDLE, color.view, VK_IMAGE_LAYOUT_GENERAL };
	VkDescriptorBufferInfo bi = { out.b, 0, VK_WHOLE_SIZE };
	VkWriteDescriptorSet wr[2] = {
		{ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .dstBinding = 0,
		  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
		  .pImageInfo = &ii },
		{ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .dstBinding = 1,
		  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
		  .pBufferInfo = &bi },
	};
	vkUpdateDescriptorSets(v->dev, 2, wr, 0, nullptr);

	VkClearValue clear = { .color.float32 = { 0, 0, 0, 0 } };
	VkRenderPassBeginInfo rbi = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = rp,
		.framebuffer = fb,
		.renderArea = { { 0, 0 }, { w, h } },
		.clearValueCount = 1,
		.pClearValues = &clear,
	};
	VkViewport vp = { 0, 0, (float)w, (float)h, 0, 1 };
	struct color_pc pc = { 0, 1, seed };
	struct read_pc rpc = { w, h };
	VkMemoryBarrier mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
			       .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
			       .dstAccessMask = VK_ACCESS_HOST_READ_BIT };

	CHECK(cmd_begin(v, &cb));
	vkCmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
	vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, gpipe);
	vkCmdSetViewport(cb, 0, 1, &vp);
	vkCmdSetScissor(cb, 0, 1, &rbi.renderArea);
	vkCmdPushConstants(cb, glayout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
	vkCmdDraw(cb, 3, 1, 0, 0);
	vkCmdEndRenderPass(cb);
	img_barrier(cb, &color, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
		    VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
		    VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
		    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
	vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, rd->pipe);
	vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, rd->layout, 0, 1, &set, 0,
				nullptr);
	vkCmdPushConstants(cb, rd->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rpc), &rpc);
	vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);
	vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
			     0, 1, &mb, 0, nullptr, 0, nullptr);
	CHECK(cmd_submit_wait(v, cb));
	r->frames++;
	snprintf(what, sizeof(what), "%ux%u", w, h);
	return check_rgba(v, r, what, out.map, w, h, expect, &seed);
}

enum result test_render_cread(struct vk *v, const struct opts *o, struct report *r)
{
	static const uint32_t sizes[][2] = {
		{ 1, 1 }, { 33, 17 }, { 64, 32 }, { 64, 33 }, { 64, 64 }, { 97, 61 },
		{ 128, 16 }, { 256, 256 },
	};
	uint32_t seed = OPT(o->seed, 1);
	VkRenderPass rp;
	VkShaderModule vs, fs;
	VkPipelineLayout glayout;
	VkPipeline gpipe;
	struct reader rd = {};
	struct rp_desc d = { .color = FMT };

	CHECK(rp_build(v, &rp, &d));
	CHECK(shader_create(v, &vs, spv_fullscreen_vert, sizeof(spv_fullscreen_vert)));
	CHECK(shader_create(v, &fs, spv_color_frag, sizeof(spv_color_frag)));
	CHECK(layout_create(v, &glayout, VK_SHADER_STAGE_FRAGMENT_BIT, sizeof(struct color_pc),
			    nullptr));
	struct gfx_desc gd = { .rp = rp, .layout = glayout, .vs = vs, .fs = fs };
	CHECK(gfx_pipeline(v, &gpipe, &gd));

	VkDescriptorSet unused;
	VkDescriptorSetLayoutBinding b[2] = {
		{ 0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
		{ 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
	};
	CHECK(desc_create(v, b, 2, &rd.dsl, &unused));
	CHECK(shader_create(v, &rd.cs, spv_readimg_comp, sizeof(spv_readimg_comp)));
	CHECK(layout_create(v, &rd.layout, VK_SHADER_STAGE_COMPUTE_BIT, sizeof(struct read_pc),
			    &rd.dsl));
	VkComputePipelineCreateInfo cci = {
		.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
		.stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			   .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = rd.cs, .pName = "main" },
		.layout = rd.layout,
	};
	VK_CHECK(v, vkCreateComputePipelines(v->dev, VK_NULL_HANDLE, 1, &cci, nullptr, &rd.pipe));
	vk_track(v, OBJ_PIPELINE, H2U(rd.pipe));

	if (o->width) {
		CHECK(one_size(v, r, &rd, gpipe, glayout, rp, o->width, o->height, seed));
		snprintf(r->detail, sizeof(r->detail), "%ux%u, compute read-back", o->width,
			 o->height);
		return R_PASS;
	}
	for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); i++)
		CHECK(one_size(v, r, &rd, gpipe, glayout, rp, sizes[i][0], sizes[i][1],
			       seed + (uint32_t)i));
	snprintf(r->detail, sizeof(r->detail), "%zu sizes 1x1..256x256, compute read-back",
		 sizeof(sizes) / sizeof(sizes[0]));
	return R_PASS;
}
