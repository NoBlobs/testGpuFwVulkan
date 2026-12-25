// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Thalles Campagnani
/*
 * Transfers next to other work. The firmware programs the 3D pipe for every
 * job, so a register that it forgets keeps the value of the job before, which
 * may belong to another process.
 *  xfer-msaa:   multisampled renders, then transfers: first on one device, then
 *               with the renders on a second device that never stops. A transfer
 *               that keeps the sample positions of a render reads the wrong
 *               texels, and only a pattern with a different value per pixel
 *               shows it;
 *  xfer-crowd:  12 devices, one thread each, with renders and transfers all the
 *               time: more address spaces than MMU slots, so the slots change
 *               owner between most jobs.
 */
#include <stdatomic.h>
#include <stdio.h>
#include <threads.h>

#include "testGpuFwVulkan.h"

static struct opts small(const struct opts *o, uint32_t frames)
{
	struct opts s = *o;

	s.frames = frames;
	s.width = s.height = 0;
	s.iters = 0;
	return s;
}

static bool has_msaa4(struct vk *v)
{
	VkImageFormatProperties ip;

	return vkGetPhysicalDeviceImageFormatProperties(
		       v->phys, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL,
		       VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0, &ip) == VK_SUCCESS &&
	       (ip.sampleCounts & VK_SAMPLE_COUNT_4_BIT);
}

/* ------------------------------------------------------------ xfer-msaa */
/* The transfers follow the renders at once: a power-off would reset the registers. */
static enum result msaa_then_xfer(struct vk *v, const struct opts *o, struct report *r)
{
	struct opts one = small(o, 1), sz = one;

	CHECK(test_msaa(v, &one, r));
	CHECK(test_xfer(v, &one, r));
	CHECK(test_msaa(v, &one, r));
	sz.width = 97;
	sz.height = 61;
	return test_sizes(v, &sz, r);
}

struct neighbour {
	struct opts o;
	struct report r;
	atomic_bool stop, ready;
	enum result res;
	uint32_t runs;
};

static int neighbour_thread(void *arg)
{
	struct neighbour *n = arg;

	while (!atomic_load(&n->stop) && n->res == R_PASS) {
		n->res = run_fresh(&n->o, test_msaa, &n->r);
		n->runs++;
		atomic_store(&n->ready, true);
	}
	return 0;
}

enum result test_xfer_msaa(struct vk *v, const struct opts *o, struct report *r)
{
	uint32_t rounds = OPT(o->frames, 4), beside = 0;
	struct opts one = small(o, 1);
	struct neighbour n = { .o = one, .res = R_PASS };
	enum result res = R_PASS;
	char d[sizeof(r->detail)];
	thrd_t t;

	if (!has_msaa4(v)) {
		snprintf(r->detail, sizeof(r->detail), "no 4x multisampling");
		return R_SKIP;
	}
	for (uint32_t i = 0; i < rounds; i++) {
		res = run_fresh(&one, msaa_then_xfer, r);
		if (res != R_PASS) {
			snprintf(d, sizeof(d), "%.150s", r->detail);
			snprintf(r->detail, sizeof(r->detail), "same device, round %u: %.150s", i, d);
			return res;
		}
	}
	if (thrd_create(&t, neighbour_thread, &n) != thrd_success)
		return R_SETUP;
	while (!atomic_load(&n.ready))
		sleep_for_ms(1);
	for (uint32_t i = 0; res == R_PASS && i < rounds * 4; i++, beside++)
		res = run_fresh(&one, test_xfer, r);
	atomic_store(&n.stop, true);
	thrd_join(t, nullptr);
	r->frames += n.r.frames;
	r->checked += n.r.checked;
	r->mismatches += n.r.mismatches;
	if (res != R_PASS) {
		snprintf(d, sizeof(d), "%.150s", r->detail);
		snprintf(r->detail, sizeof(r->detail), "beside a multisampling device, round %u: %.140s",
			 beside - 1, d);
	} else if (n.res != R_PASS) {
		snprintf(r->detail, sizeof(r->detail), "the multisampling device: %.150s", n.r.detail);
	} else {
		snprintf(r->detail, sizeof(r->detail),
			 "%u rounds on one device, %u beside a device with %u runs of msaa", rounds, beside,
			 n.runs);
	}
	return worse(res, n.res);
}

/* ------------------------------------------------------------ xfer-crowd */
constexpr uint32_t CROWD = 12;

struct member {
	struct opts o;
	struct report r;
	enum result res;
	uint32_t rounds, done;
};

/* Every round has a new device, so a new address space that needs a slot. */
static enum result member_rounds(struct vk *v, const struct opts *o, struct report *r)
{
	struct opts mf = *o;

	mf.width = mf.height = 64;
	mf.frames = 4;
	CHECK(test_multiframe(v, &mf, r));
	return test_xfer(v, o, r);
}

static int member_thread(void *arg)
{
	struct member *m = arg;

	for (; m->done < m->rounds && m->res == R_PASS; m->done++)
		m->res = run_fresh(&m->o, member_rounds, &m->r);
	return 0;
}

enum result test_xfer_crowd(struct vk *v, const struct opts *o, struct report *r)
{
	uint32_t rounds = OPT(o->frames, 20), started = 0, bad = 0;
	static struct member m[CROWD];
	enum result res = R_PASS;
	thrd_t t[CROWD];

	(void)v;                /* devices of its own */
	for (; started < CROWD; started++) {
		m[started] = (struct member){ .o = small(o, 2), .res = R_PASS, .rounds = rounds };
		m[started].o.seed = OPT(o->seed, 1) + started * 1299709u;
		if (thrd_create(&t[started], member_thread, &m[started]) != thrd_success) {
			res = R_SETUP;
			break;
		}
	}
	for (uint32_t i = 0; i < started; i++) {
		thrd_join(t[i], nullptr);
		r->frames += m[i].r.frames;
		r->checked += m[i].r.checked;
		r->mismatches += m[i].r.mismatches;
		bad += m[i].res != R_PASS;
		if (worse(res, m[i].res) != res) {
			res = m[i].res;
			snprintf(r->detail, sizeof(r->detail), "device %u of %u, round %u: %.140s", i + 1,
				 CROWD, m[i].done - 1, m[i].r.detail);
		}
	}
	if (res == R_PASS)
		snprintf(r->detail, sizeof(r->detail),
			 "%u devices at once, %u rounds of renders and transfers each", CROWD, rounds);
	else
		LOG(&(struct vk){ .verbose = o->verbose }, 0, "xfer-crowd: %u of %u devices failed\n", bad,
		    CROWD);
	return res;
}
