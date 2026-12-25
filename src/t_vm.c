// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Thalles Campagnani
/*
 * GPU address space tests.
 *  bda:      3 devices, each with a linked list in its own memory, walked by a
 *            compute shader through buffer device addresses (1.2, optional). The
 *            devices likely give out the same addresses, for different contents;
 *            the largest workgroup up to 256 runs a barrier.
 *  mmu-busy: buffers created, bound, used and destroyed, and sparse pages bound
 *            and unbound, while a long dispatch and a long render run in the same
 *            address space: every map and unmap makes the driver ask the firmware
 *            for an MMU cache maintenance in the middle of a job.
 *  mmu-xfer: the same with short transfer jobs: submissions of 108 copies to and
 *            from every level and layer of an image, while buffers are mapped and
 *            unmapped; and, with sparse images, the memory of every block bound
 *            again between two of those submissions.
 */
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "testGpuFwVulkan.h"

#include "bda.comp.h"

/* ------------------------------------------------------------ bda */
struct node {
	uint64_t next;
	uint32_t v, pad;
};
static_assert(sizeof(struct node) == 16);

struct bda_pc {
	uint64_t head, dst;
	uint32_t seed;
};

struct bda_dev {
	struct vk v;
	uint64_t list, out;     /* device addresses */
	uint8_t *list_map, *out_map;
	VkPipelineLayout layout;
	VkPipeline pipe;
	VkCommandBuffer cb;
	VkFence fence;
};

constexpr uint32_t BDA_GROUPS = 64;

static int host_type(const struct vk *v, uint32_t bits)
{
	constexpr VkMemoryPropertyFlags WANT = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
					       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

	for (uint32_t i = 0; i < v->mem.memoryTypeCount; i++)
		if ((bits & (1u << i)) && (v->mem.memoryTypes[i].propertyFlags & WANT) == WANT)
			return (int)i;
	return -1;
}

static enum result bda_buf(struct vk *v, VkDeviceSize size, uint64_t *addr, uint8_t **map)
{
	VkBufferCreateInfo bci = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
	};
	VkMemoryAllocateFlagsInfo mf = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
		.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
	};
	VkMemoryRequirements req;
	VkBuffer b;
	VkDeviceMemory m;
	void *p;

	VK_CHECK(v, vkCreateBuffer(v->dev, &bci, nullptr, &b));
	vk_track(v, OBJ_BUFFER, H2U(b));
	vkGetBufferMemoryRequirements(v->dev, b, &req);
	int t = host_type(v, req.memoryTypeBits);

	if (t < 0)
		return R_SETUP;
	VkMemoryAllocateInfo mai = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.pNext = &mf,
		.allocationSize = req.size,
		.memoryTypeIndex = (uint32_t)t,
	};
	VK_CHECK(v, vkAllocateMemory(v->dev, &mai, nullptr, &m));
	vk_track(v, OBJ_MEMORY, H2U(m));
	VK_CHECK(v, vkBindBufferMemory(v->dev, b, m, 0));
	VK_CHECK(v, vkMapMemory(v->dev, m, 0, VK_WHOLE_SIZE, 0, &p));
	*map = p;
	VkBufferDeviceAddressInfo ai = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
		.buffer = b,
	};
	*addr = vkGetBufferDeviceAddress(v->dev, &ai);
	return *addr ? R_PASS : R_SETUP;
}

static uint32_t node_value(uint32_t dev, uint32_t i, uint32_t seed)
{
	return lcg(seed + dev * 65537u + i, 3);
}

static enum result bda_setup(struct bda_dev *d, uint32_t n)
{
	VkShaderModule cs;
	VkSpecializationMapEntry me = { 0, 0, 4 };
	VkSpecializationInfo si = { 1, &me, 4, &n };

	CHECK(bda_buf(&d->v, (VkDeviceSize)n * sizeof(struct node), &d->list, &d->list_map));
	CHECK(bda_buf(&d->v, (VkDeviceSize)n * BDA_GROUPS * 4, &d->out, &d->out_map));
	CHECK(shader_create(&d->v, &cs, spv_bda_comp, sizeof(spv_bda_comp)));
	CHECK(layout_create(&d->v, &d->layout, VK_SHADER_STAGE_COMPUTE_BIT, sizeof(struct bda_pc),
			    nullptr));
	VkComputePipelineCreateInfo cci = {
		.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
		.stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			   .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = cs, .pName = "main",
			   .pSpecializationInfo = &si },
		.layout = d->layout,
	};
	VK_CHECK(&d->v, vkCreateComputePipelines(d->v.dev, VK_NULL_HANDLE, 1, &cci, nullptr, &d->pipe));
	vk_track(&d->v, OBJ_PIPELINE, H2U(d->pipe));
	return R_PASS;
}

static enum result bda_start(struct bda_dev *d, uint32_t dev, uint32_t n, uint32_t seed)
{
	struct bda_pc pc = { d->list, d->out, seed };
	VkMemoryBarrier mb = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_HOST_READ_BIT,
	};

	/* node i of the list is at slot i * 5 mod n (n is a power of two) */
	for (uint32_t i = 0; i < n; i++) {
		struct node x = { d->list + (uint64_t)((i + 1) * 5 % n) * sizeof(struct node),
				  node_value(dev, i, seed), 0 };

		memcpy(d->list_map + (size_t)(i * 5 % n) * sizeof(x), &x, sizeof(x));
	}
	memset(d->out_map, 0xA5, (size_t)n * BDA_GROUPS * 4);
	CHECK(cmd_begin(&d->v, &d->cb));
	vkCmdBindPipeline(d->cb, VK_PIPELINE_BIND_POINT_COMPUTE, d->pipe);
	vkCmdPushConstants(d->cb, d->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
	vkCmdDispatch(d->cb, BDA_GROUPS, 1, 1);
	vkCmdPipelineBarrier(d->cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
			     0, 1, &mb, 0, nullptr, 0, nullptr);
	return cmd_submit_async(&d->v, d->cb, &d->fence);
}

static enum result bda_finish(struct bda_dev *d, uint32_t dev, uint32_t n, uint32_t seed,
			      struct report *r)
{
	CHECK(fence_wait(&d->v, d->fence, d->v.timeout_ns));
	vkFreeCommandBuffers(d->v.dev, d->v.pool, 1, &d->cb);
	r->frames++;
	for (uint32_t i = 0; i < n * BDA_GROUPS; i++) {
		uint32_t l = i % n, got;
		uint32_t want = node_value(dev, l, seed) * 1664525u +
				node_value(dev, (l + 1) % n, seed) + seed + i / n;

		memcpy(&got, d->out_map + (size_t)i * 4, 4);
		r->checked++;
		if (got == want)
			continue;
		if (!r->mismatches++)
			snprintf(r->detail, sizeof(r->detail),
				 "device %u, workgroup %u, invocation %u: 0x%08x, not 0x%08x", dev,
				 i / n, l, got, want);
	}
	return r->mismatches ? R_MISMATCH : R_PASS;
}

enum result test_bda(struct vk *v, const struct opts *o, struct report *r)
{
	constexpr uint32_t NDEV = 3;
	static struct bda_dev d[NDEV];
	uint32_t rounds = OPT(o->frames, 8), seed = OPT(o->seed, 1), made = 0, n = 256;
	const VkPhysicalDeviceLimits *lim = &v->props.limits;
	struct opts o2 = *o;
	enum result res = R_PASS;
	bool same = true;

	while (n > lim->maxComputeWorkGroupInvocations || n > lim->maxComputeWorkGroupSize[0])
		n /= 2;
	memset(d, 0, sizeof(d));
	o2.bda = true;
	for (; res == R_PASS && made < NDEV; made++) {
		res = vk_init(&d[made].v, &o2);
		if (res == R_PASS && !d[made].v.has_bda) {
			snprintf(r->detail, sizeof(r->detail), "bufferDeviceAddress not supported");
			res = R_SKIP;
		}
		if (res == R_PASS)
			res = bda_setup(&d[made], n);
		same = same && d[made].list == d[0].list;
	}
	for (uint32_t f = 0; res == R_PASS && f < rounds; f++) {
		uint32_t s = seed + f * 7919u;

		for (uint32_t i = 0; res == R_PASS && i < NDEV; i++)
			res = bda_start(&d[i], i, n, s);
		for (uint32_t i = 0; res == R_PASS && i < NDEV; i++)
			res = bda_finish(&d[i], i, n, s, r);
	}
	for (uint32_t i = 0; i < made; i++)
		vk_fini(&d[i].v);
	if (res == R_PASS)
		snprintf(r->detail, sizeof(r->detail),
			 "%u devices, lists at %s addresses, %u invocations with a barrier, %u rounds",
			 NDEV, same ? "the same" : "different", n, rounds);
	return res;
}

/* ------------------------------------------------------------ mmu-busy */
/* A buffer that lives for one round: not in the object table. */
struct tmp {
	VkBuffer b;
	VkDeviceMemory m;
};

static void tmp_free(struct vk *v, struct tmp *t)
{
	vkDestroyBuffer(v->dev, t->b, nullptr);
	vkFreeMemory(v->dev, t->m, nullptr);
	*t = (struct tmp){ 0 };
}

static enum result tmp_make(struct vk *v, struct tmp *t, VkDeviceSize size)
{
	VkBufferCreateInfo bci = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
	};
	VkMemoryRequirements req;

	*t = (struct tmp){ 0 };
	VK_CHECK(v, vkCreateBuffer(v->dev, &bci, nullptr, &t->b));
	vkGetBufferMemoryRequirements(v->dev, t->b, &req);
	VkMemoryAllocateInfo mai = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.allocationSize = req.size,
	};
	while (!(req.memoryTypeBits & (1u << mai.memoryTypeIndex)))
		mai.memoryTypeIndex++;
	enum result res = VK_TRY(v, vkAllocateMemory(v->dev, &mai, nullptr, &t->m));

	if (res == R_PASS)
		res = VK_TRY(v, vkBindBufferMemory(v->dev, t->b, t->m, 0));
	if (res != R_PASS)
		tmp_free(v, t);
	return res;
}

/* Fill [off, off + size) of a buffer on the GPU, copy it to rb and check it. */
static enum result fill_check(struct vk *v, VkQueue q, VkBuffer b, VkDeviceSize off,
			      const struct buf *rb, uint32_t pat, struct report *r, const char *what)
{
	VkMemoryBarrier mb = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
	};
	VkBufferCopy c = { .srcOffset = off, .size = rb->size };
	VkCommandBuffer cb;
	VkFence fence;
	uint64_t bad = 0;

	memset(rb->map, 0, (size_t)rb->size);
	CHECK(cmd_begin(v, &cb));
	vkCmdFillBuffer(cb, b, off, rb->size, pat);
	vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1,
			     &mb, 0, nullptr, 0, nullptr);
	vkCmdCopyBuffer(cb, b, rb->b, 1, &c);
	mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
	vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb,
			     0, nullptr, 0, nullptr);
	CHECK(cmd_submit_on(v, q, cb, &fence));
	CHECK(fence_wait(v, fence, v->timeout_ns));
	vkFreeCommandBuffers(v->dev, v->pool, 1, &cb);
	for (size_t i = 0; i < rb->size; i += 4) {
		uint32_t got;

		memcpy(&got, rb->map + i, 4);
		bad += got != pat;
	}
	r->checked += rb->size / 4;
	r->mismatches += bad;
	if (!bad)
		return R_PASS;
	snprintf(r->detail, sizeof(r->detail), "%s: %" PRIu64 " of %" PRIu64 " words wrong", what, bad,
		 (uint64_t)rb->size / 4);
	return R_MISMATCH;
}

struct sparse {
	VkBuffer b;
	VkDeviceMemory m;
	VkDeviceSize page;
};

constexpr uint32_t PAGES = 8;

static enum result sparse_make(struct vk *v, struct sparse *s)
{
	VkBufferCreateInfo bci = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT,
		.size = 1u << 20,
		.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
	};
	VkMemoryRequirements req;

	VK_CHECK(v, vkCreateBuffer(v->dev, &bci, nullptr, &s->b));
	vk_track(v, OBJ_BUFFER, H2U(s->b));
	vkGetBufferMemoryRequirements(v->dev, s->b, &req);
	s->page = req.alignment;
	if (s->page * PAGES > bci.size) {
		bci.size = s->page * PAGES;
		VK_CHECK(v, vkCreateBuffer(v->dev, &bci, nullptr, &s->b));
		vk_track(v, OBJ_BUFFER, H2U(s->b));
		vkGetBufferMemoryRequirements(v->dev, s->b, &req);
	}
	VkMemoryAllocateInfo mai = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.allocationSize = s->page,
	};
	while (!(req.memoryTypeBits & (1u << mai.memoryTypeIndex)))
		mai.memoryTypeIndex++;
	VK_CHECK(v, vkAllocateMemory(v->dev, &mai, nullptr, &s->m));
	vk_track(v, OBJ_MEMORY, H2U(s->m));
	return R_PASS;
}

/* Move the page of memory from page `from` of the buffer (PAGES: nowhere) to page `to`. */
static enum result sparse_move(struct vk *v, VkQueue q, const struct sparse *s, uint32_t from,
			       uint32_t to)
{
	VkSparseMemoryBind bind[2];
	VkSparseBufferMemoryBindInfo bbi = { .buffer = s->b, .pBinds = bind };
	VkBindSparseInfo bsi = {
		.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
		.bufferBindCount = 1,
		.pBufferBinds = &bbi,
	};

	if (from < PAGES)
		bind[bbi.bindCount++] = (VkSparseMemoryBind){ .resourceOffset = from * s->page,
							      .size = s->page };
	bind[bbi.bindCount++] = (VkSparseMemoryBind){ .resourceOffset = to * s->page,
						      .size = s->page, .memory = s->m };
	VK_CHECK(v, vkResetFences(v->dev, 1, &v->fence));
	VK_CHECK(v, vkQueueBindSparse(q, 1, &bsi, v->fence));
	return VK_TRY(v, vkWaitForFences(v->dev, 1, &v->fence, VK_TRUE, v->timeout_ns));
}

enum result test_mmu_busy(struct vk *v, const struct opts *o, struct report *r)
{
	uint32_t rounds = OPT(o->frames, 6), seed = OPT(o->seed, 1);
	uint32_t n_cdm, n_3d, maps = 0, moves = 0, page = PAGES;
	bool sparse = v->feat.sparseBinding && v->feat.sparseResidencyBuffer && v->has_sparse_queue;
	VkQueue q2 = v->queues[v->nqueues - 1];
	struct wload cdm, frag;
	struct sparse sp;
	struct buf rb, rbs;

	CHECK(wl_init(&cdm, v, WL_CDM, 256));
	CHECK(wl_init(&frag, v, WL_3D, 256));
	CHECK(buf_create(v, &rb, 65536, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true));
	if (sparse) {
		CHECK(sparse_make(v, &sp));
		CHECK(buf_create(v, &rbs, sp.page, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true));
	}
	CHECK(wl_calibrate(&cdm, r, 150, &n_cdm));
	CHECK(wl_calibrate(&frag, r, 150, &n_3d));
	for (uint32_t f = 0; f < rounds; f++) {
		struct tmp keep[4] = { 0 };
		uint32_t i = 0;
		enum result res = R_PASS;
		char what[64];

		CHECK(wl_start(&cdm, n_cdm, seed + f));
		CHECK(wl_start(&frag, n_3d, seed + f + 1000));
		/* map and unmap for as long as one of the two jobs runs */
		while (res == R_PASS && i < 2000 &&
		       (i < 16 || vkGetFenceStatus(v->dev, cdm.fence) == VK_NOT_READY ||
			vkGetFenceStatus(v->dev, frag.fence) == VK_NOT_READY)) {
			struct tmp *t = &keep[i % 4];

			if (t->b)
				tmp_free(v, t);
			res = tmp_make(v, t, 65536u << (i % 6));
			maps++;
			/* with a second queue, also use some of them during the jobs */
			if (res == R_PASS && v->nqueues > 1 && i % 8 == 0) {
				snprintf(what, sizeof(what), "round %u, new buffer %u", f, i);
				res = fill_check(v, q2, t->b, 0, &rb, lcg(seed + i, 3), r, what);
			}
			if (res == R_PASS && sparse && i % 8 == 4) {
				uint32_t to = page < PAGES ? (page + 3) % PAGES : 0;

				res = sparse_move(v, q2, &sp, page, to);
				page = to;
				moves++;
				if (res == R_PASS && v->nqueues > 1) {
					snprintf(what, sizeof(what), "round %u, sparse page %u", f, to);
					res = fill_check(v, q2, sp.b, to * sp.page, &rbs,
							 lcg(seed + i, 5), r, what);
				}
			}
			i++;
		}
		for (uint32_t k = 0; k < 4; k++)
			if (keep[k].b) {
				if (res == R_PASS && k == f % 4) {
					snprintf(what, sizeof(what), "round %u, kept buffer", f);
					res = fill_check(v, q2, keep[k].b, 0, &rb, lcg(seed + f, 7), r,
							 what);
				}
				tmp_free(v, &keep[k]);
			}
		CHECK(res);
		CHECK(wl_finish(&cdm, r, "the long dispatch"));
		CHECK(wl_finish(&frag, r, "the long render"));
	}
	snprintf(r->detail, sizeof(r->detail),
		 "%u buffers mapped and unmapped, %u sparse binds%s, during %u long jobs", maps, moves,
		 sparse ? "" : " (not supported)", rounds * 2);
	return R_PASS;
}

/* ------------------------------------------------------------ mmu-xfer */
constexpr uint32_t XSIZE = 256;
constexpr uint32_t XLEVELS = 9;
constexpr uint32_t XLAYERS = 6;
constexpr uint32_t XCOPIES = 2 * XLEVELS * XLAYERS;     /* per submission */
constexpr uint32_t XPLAIN = 3;                          /* plain submissions in flight */
constexpr uint32_t XBLOCKS = 256;                       /* sparse blocks, at most */

/* One submission: what it writes into an image, and what it reads back. */
struct xcopy {
	VkImage i;
	struct buf up, down;
	VkCommandBuffer cb;
	VkFence fence;
	uint32_t base;
	char what[48];
};

struct xsparse {
	VkImage i;
	VkDeviceMemory m;
	VkDeviceSize page;
	uint32_t blocks, tails;
	VkSparseImageMemoryBind block[XBLOCKS];
	VkSparseMemoryBind tail[XLAYERS];
	VkDeviceSize tail_size;
	VkSemaphore copied, bound;
};

static VkDeviceSize xoffset(uint32_t level, uint32_t layer)
{
	VkDeviceSize off = 0;

	for (uint32_t l = 0; l < level; l++)
		off += (VkDeviceSize)(XSIZE >> l) * (XSIZE >> l) * 4 * XLAYERS;
	return off + (VkDeviceSize)(XSIZE >> level) * (XSIZE >> level) * 4 * layer;
}

static uint32_t xword(uint32_t base, size_t i)
{
	return base + (uint32_t)i * 0x9e3779b1u;
}

static enum result ximage(struct vk *v, VkImage *i, VkImageCreateFlags flags)
{
	VkImageCreateInfo ici = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.flags = flags,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = VK_FORMAT_R8G8B8A8_UNORM,
		.extent = { XSIZE, XSIZE, 1 },
		.mipLevels = XLEVELS,
		.arrayLayers = XLAYERS,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
	};

	VK_CHECK(v, vkCreateImage(v->dev, &ici, nullptr, i));
	vk_track(v, OBJ_IMAGE, H2U(*i));
	return R_PASS;
}

static enum result xmemory(struct vk *v, VkDeviceMemory *m, uint32_t bits, VkDeviceSize size)
{
	VkMemoryAllocateInfo mai = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.allocationSize = size,
	};

	while (!(bits & (1u << mai.memoryTypeIndex)))
		mai.memoryTypeIndex++;
	VK_CHECK(v, vkAllocateMemory(v->dev, &mai, nullptr, m));
	vk_track(v, OBJ_MEMORY, H2U(*m));
	return R_PASS;
}

static enum result xcopy_make(struct vk *v, struct xcopy *c, VkImage image)
{
	const VkDeviceSize size = xoffset(XLEVELS, 0);

	*c = (struct xcopy){ .i = image };
	CHECK(buf_create(v, &c->up, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true));
	CHECK(buf_create(v, &c->down, size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true));
	if (image)
		return R_PASS;
	VkMemoryRequirements req;
	VkDeviceMemory m;

	CHECK(ximage(v, &c->i, 0));
	vkGetImageMemoryRequirements(v->dev, c->i, &req);
	CHECK(xmemory(v, &m, req.memoryTypeBits, req.size));
	VK_CHECK(v, vkBindImageMemory(v->dev, c->i, m, 0));
	return R_PASS;
}

/* Write every level and layer, each with its own copy, and read them back the same way. */
static enum result xcopy_start(struct vk *v, struct xcopy *c, uint32_t base, VkSemaphore wait,
			       VkSemaphore signal)
{
	VkImageMemoryBarrier b = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
		.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = c->i,
		.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, XLEVELS, 0, XLAYERS },
	};
	VkMemoryBarrier host = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_HOST_READ_BIT,
	};
	const VkPipelineStageFlags stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
	uint32_t *up = (uint32_t *)(void *)c->up.map;

	c->base = base;
	for (size_t i = 0; i < c->up.size / 4; i++)
		up[i] = xword(base, i);
	memset(c->down.map, 0, (size_t)c->down.size);
	CHECK(cmd_begin(v, &c->cb));
	vkCmdPipelineBarrier(c->cb, stage, stage, 0, 0, nullptr, 0, nullptr, 1, &b);
	for (uint32_t back = 0; back < 2; back++) {
		for (uint32_t k = 0; k < XLEVELS * XLAYERS; k++) {
			const uint32_t l = k % XLEVELS, a = k / XLEVELS;
			VkBufferImageCopy bic = {
				.bufferOffset = xoffset(l, a),
				.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, l, a, 1 },
				.imageExtent = { XSIZE >> l, XSIZE >> l, 1 },
			};

			if (back)
				vkCmdCopyImageToBuffer(c->cb, c->i, b.newLayout, c->down.b, 1, &bic);
			else
				vkCmdCopyBufferToImage(c->cb, c->up.b, c->i, b.newLayout, 1, &bic);
		}
		if (back)
			break;
		b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
		b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
		b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
		b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
		vkCmdPipelineBarrier(c->cb, stage, stage, 0, 0, nullptr, 0, nullptr, 1, &b);
	}
	vkCmdPipelineBarrier(c->cb, stage, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host, 0, nullptr, 0,
			     nullptr);
	VK_CHECK(v, vkEndCommandBuffer(c->cb));
	VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
	VkSubmitInfo si = {
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.waitSemaphoreCount = wait != VK_NULL_HANDLE,
		.pWaitSemaphores = &wait,
		.pWaitDstStageMask = &stage,
		.commandBufferCount = 1,
		.pCommandBuffers = &c->cb,
		.signalSemaphoreCount = signal != VK_NULL_HANDLE,
		.pSignalSemaphores = &signal,
	};

	VK_CHECK(v, vkCreateFence(v->dev, &fci, nullptr, &c->fence));
	return VK_TRY(v, vkQueueSubmit(v->queue, 1, &si, c->fence));
}

static enum result xcopy_finish(struct vk *v, struct xcopy *c, struct report *r)
{
	const uint32_t *down = (const uint32_t *)(const void *)c->down.map;
	uint64_t bad = 0;
	uint32_t where = 0;

	CHECK(fence_wait(v, c->fence, v->timeout_ns));
	c->fence = VK_NULL_HANDLE;
	vkFreeCommandBuffers(v->dev, v->pool, 1, &c->cb);
	for (uint32_t k = 0; k < XLEVELS * XLAYERS; k++) {
		const uint32_t l = k % XLEVELS, a = k / XLEVELS;
		const size_t from = (size_t)xoffset(l, a) / 4;
		const uint64_t before = bad;

		for (size_t i = from; i < from + (size_t)(XSIZE >> l) * (XSIZE >> l); i++)
			bad += down[i] != xword(c->base, i);
		if (bad && !before)
			where = k;
	}
	r->checked += c->down.size / 4;
	r->mismatches += bad;
	if (!bad)
		return R_PASS;
	snprintf(r->detail, sizeof(r->detail), "%s: %" PRIu64 " of %" PRIu64
		 " words wrong, the first at level %u, layer %u", c->what, bad, (uint64_t)c->down.size / 4,
		 where % XLEVELS, where / XLEVELS);
	return R_MISMATCH;
}

/* The sparse twin of the image, with memory for each block and for two sets of tails. */
static enum result xsparse_make(struct vk *v, struct xsparse *s)
{
	VkSemaphoreCreateInfo sci = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
	VkSparseImageMemoryRequirements sr[4];
	VkMemoryRequirements req;
	uint32_t n = 4;

	*s = (struct xsparse){ 0 };
	CHECK(ximage(v, &s->i, VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT));
	vkGetImageMemoryRequirements(v->dev, s->i, &req);
	vkGetImageSparseMemoryRequirements(v->dev, s->i, &n, sr);
	if (n != 1)
		return R_SKIP;
	const VkExtent3D g = sr[0].formatProperties.imageGranularity;

	s->page = req.alignment;
	for (uint32_t a = 0; a < XLAYERS; a++)
		for (uint32_t l = 0; l < XLEVELS && l < sr[0].imageMipTailFirstLod; l++) {
			const uint32_t side = XSIZE >> l;

			for (uint32_t y = 0; y < side; y += g.height)
				for (uint32_t x = 0; x < side; x += g.width) {
					if (s->blocks == XBLOCKS)
						return R_SKIP;
					s->block[s->blocks++] = (VkSparseImageMemoryBind){
						.subresource = { VK_IMAGE_ASPECT_COLOR_BIT, l, a },
						.offset = { (int32_t)x, (int32_t)y, 0 },
						.extent = { side - x < g.width ? side - x : g.width,
							    side - y < g.height ? side - y : g.height, 1 },
					};
				}
		}
	if (sr[0].imageMipTailFirstLod < XLEVELS) {
		s->tails = sr[0].formatProperties.flags & VK_SPARSE_IMAGE_FORMAT_SINGLE_MIPTAIL_BIT ?
				   1 : XLAYERS;
		s->tail_size = sr[0].imageMipTailSize;
	}
	for (uint32_t a = 0; a < s->tails; a++)
		s->tail[a] = (VkSparseMemoryBind){
			.resourceOffset = sr[0].imageMipTailOffset + a * sr[0].imageMipTailStride,
			.size = s->tail_size,
		};
	CHECK(xmemory(v, &s->m, req.memoryTypeBits, s->page * s->blocks + 2 * s->tails * s->tail_size));
	VK_CHECK(v, vkCreateSemaphore(v->dev, &sci, nullptr, &s->copied));
	vk_track(v, OBJ_SEMAPHORE, H2U(s->copied));
	VK_CHECK(v, vkCreateSemaphore(v->dev, &sci, nullptr, &s->bound));
	vk_track(v, OBJ_SEMAPHORE, H2U(s->bound));
	return R_PASS;
}

/* Give every block the memory of another one, and the tails their other memory. */
static enum result xsparse_bind(struct vk *v, struct xsparse *s, uint32_t turn, VkSemaphore wait,
				VkSemaphore signal)
{
	for (uint32_t i = 0; i < s->blocks; i++) {
		s->block[i].memory = s->m;
		s->block[i].memoryOffset = (i + (uint64_t)turn * 7) % s->blocks * s->page;
	}
	for (uint32_t a = 0; a < s->tails; a++) {
		s->tail[a].memory = s->m;
		s->tail[a].memoryOffset = s->blocks * s->page + (a + turn % 2 * s->tails) * s->tail_size;
	}
	VkSparseImageMemoryBindInfo blocks = { .image = s->i, .bindCount = s->blocks, .pBinds = s->block };
	VkSparseImageOpaqueMemoryBindInfo tails = { .image = s->i, .bindCount = s->tails, .pBinds = s->tail };
	VkBindSparseInfo bsi = {
		.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
		.waitSemaphoreCount = wait != VK_NULL_HANDLE,
		.pWaitSemaphores = &wait,
		.imageOpaqueBindCount = s->tails != 0,
		.pImageOpaqueBinds = &tails,
		.imageBindCount = s->blocks != 0,
		.pImageBinds = &blocks,
		.signalSemaphoreCount = signal != VK_NULL_HANDLE,
		.pSignalSemaphores = &signal,
	};

	return VK_TRY(v, vkQueueBindSparse(v->queue, 1, &bsi, VK_NULL_HANDLE));
}

enum result test_mmu_xfer(struct vk *v, const struct opts *o, struct report *r)
{
	const uint32_t rounds = OPT(o->frames, 40), seed = OPT(o->seed, 1);
	uint32_t subs = 0, maps = 0, binds = 0;
	struct xcopy plain[XPLAIN], pair[2];
	struct tmp keep[4] = { 0 };
	struct xsparse sp;
	bool sparse = v->feat.sparseBinding && v->feat.sparseResidencyImage2D && v->has_sparse_queue;

	for (uint32_t i = 0; i < XPLAIN; i++)
		CHECK(xcopy_make(v, &plain[i], VK_NULL_HANDLE));
	if (sparse) {
		enum result res = xsparse_make(v, &sp);

		if (res == R_SKIP)
			sparse = false;
		else
			CHECK(res);
	}
	if (sparse) {
		CHECK(xcopy_make(v, &pair[0], sp.i));
		CHECK(xcopy_make(v, &pair[1], sp.i));
		CHECK(xsparse_bind(v, &sp, binds++, VK_NULL_HANDLE, sp.bound));
	}
	for (uint32_t f = 0; f < rounds; f++) {
		struct xcopy *p = &plain[f % XPLAIN];
		enum result res = R_PASS;

		if (p->fence)
			CHECK(xcopy_finish(v, p, r));
		snprintf(p->what, sizeof(p->what), "round %u, plain image", f);
		CHECK(xcopy_start(v, p, lcg(seed + f, 1), VK_NULL_HANDLE, VK_NULL_HANDLE));
		subs++;
		if (sparse) {
			/* copies, every block somewhere else, copies, and again for the next round */
			for (uint32_t k = 0; k < 2; k++) {
				snprintf(pair[k].what, sizeof(pair[k].what), "round %u, sparse image, bind %u", f,
					 binds - 1);
				CHECK(xcopy_start(v, &pair[k], lcg(seed + f, 2 + k), sp.bound, sp.copied));
				CHECK(xsparse_bind(v, &sp, binds++, sp.copied, sp.bound));
				subs++;
			}
		}
		/* map and unmap for as long as the copies run */
		for (uint32_t i = 0; res == R_PASS && i < 2000 &&
				     (i < 16 || vkGetFenceStatus(v->dev, p->fence) == VK_NOT_READY ||
				      (sparse && vkGetFenceStatus(v->dev, pair[1].fence) == VK_NOT_READY));
		     i++) {
			struct tmp *t = &keep[i % 4];

			if (t->b)
				tmp_free(v, t);
			res = tmp_make(v, t, 4096u << (i % 8));
			maps++;
		}
		CHECK(res);
		for (uint32_t k = 0; sparse && k < 2; k++)
			CHECK(xcopy_finish(v, &pair[k], r));
	}
	for (uint32_t i = 0; i < XPLAIN; i++)
		if (plain[i].fence)
			CHECK(xcopy_finish(v, &plain[i], r));
	/* the last bind signalled a semaphore that nothing waits for */
	VK_CHECK(v, vkQueueWaitIdle(v->queue));
	for (uint32_t k = 0; k < 4; k++)
		if (keep[k].b)
			tmp_free(v, &keep[k]);
	r->frames += subs;
	if (sparse)
		snprintf(r->detail, sizeof(r->detail), "%u submissions of %u copies, %u buffers mapped and "
			 "unmapped, %u blocks bound again %u times", subs, XCOPIES, maps, sp.blocks, binds - 1);
	else
		snprintf(r->detail, sizeof(r->detail), "%u submissions of %u copies, %u buffers mapped and "
			 "unmapped, sparse images not supported", subs, XCOPIES, maps);
	return R_PASS;
}
