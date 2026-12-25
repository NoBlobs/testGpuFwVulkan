// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Thalles Campagnani
/*
 * Many devices alive at once, all with work queued. Every VkDevice has its own
 * GPU address space, and every VkQueue its own firmware contexts for geometry,
 * fragment, compute and transfer work.
 *  contexts:      10 devices, more than the MMU has address-space slots for, so
 *                 the firmware has to recycle slots between jobs;
 *  contexts-many: 20 devices using every queue of each, at least 80 firmware
 *                 contexts: a full context table must not lose a job;
 *  prio-mix:      6 devices of LOW, MEDIUM and HIGH global priority;
 *  pb-contexts:   5 devices growing their parameter buffers at the same time,
 *                 next to one with long fragment jobs;
 *  kill-busy:     a process killed with work running and queued.
 * All devices have the same buffer sizes, so their GPU addresses are likely the
 * same: a job run in the wrong address space gives another device's values.
 */
#include <inttypes.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <threads.h>
#include <unistd.h>

#include "testGpuFwVulkan.h"

struct dev {
	struct vk v;
	struct wload w[2][WL_KINDS];
};

/* Work amounts that give short jobs of every kind. */
static const uint32_t small_n[WL_KINDS] = { 64, 32, 4000, 1 };

static enum result run_devices(const struct opts *o, struct report *r, uint32_t ndev,
			       uint32_t max_queues, uint32_t rounds, bool prio)
{
	struct dev *d = calloc(ndev, sizeof(*d));
	uint32_t seed = OPT(o->seed, 1), made = 0, jobs = 0, nq = 1;
	enum result res = R_PASS;
	char what[80];

	if (!d)
		return R_SETUP;
	for (; made < ndev; made++) {
		struct opts od = *o;

		if (prio)
			od.priority = PRIO_LOW + made % 3;
		res = vk_init(&d[made].v, &od);
		nq = d[made].v.nqueues < max_queues ? d[made].v.nqueues : max_queues;
		for (uint32_t q = 0; res == R_PASS && q < nq; q++)
			for (uint32_t k = 0; res == R_PASS && k < WL_KINDS; k++) {
				res = wl_init(&d[made].w[q][k], &d[made].v, k, 64);
				d[made].w[q][k].queue = d[made].v.queues[q];
			}
		if (res != R_PASS) {
			snprintf(r->detail, sizeof(r->detail), "setting up device %u of %u: %s",
				 made + 1, ndev, result_name(res));
			made++;
			goto out;
		}
	}
	for (uint32_t f = 0; f < rounds; f++) {
		/* one job per device and kind in turn, so that contexts alternate */
		for (uint32_t k = 0; k < WL_KINDS; k++)
			for (uint32_t q = 0; q < nq; q++)
				for (uint32_t i = 0; i < ndev; i++) {
					uint32_t s = seed + f * 7919u + i * 104729u + k * 31u + q;

					res = wl_start(&d[i].w[q][k], small_n[k], s);
					if (res != R_PASS)
						goto out;
				}
		for (uint32_t i = 0; i < ndev; i++)
			for (uint32_t q = 0; q < nq; q++)
				for (uint32_t k = 0; k < WL_KINDS; k++) {
					snprintf(what, sizeof(what),
						 "round %u, device %u of %u, queue %u, %s job", f,
						 i + 1, ndev, q, wl_name(k));
					res = wl_finish(&d[i].w[q][k], r, what);
					if (res != R_PASS)
						goto out;
					jobs++;
				}
	}
	snprintf(r->detail, sizeof(r->detail),
		 "%u devices x %u queue(s) x %d kinds of work, %u rounds: %u jobs right", ndev, nq,
		 (int)WL_KINDS, rounds, jobs);
out:
	/* jobs that never end would block the other devices' vkDeviceWaitIdle too */
	for (uint32_t i = 0; i < made; i++) {
		if (res == R_TIMEOUT)
			d[i].v.lost = true;
		vk_fini(&d[i].v);
	}
	free(d);
	return res;
}

enum result test_contexts(struct vk *v, const struct opts *o, struct report *r)
{
	(void)v;                /* devices of its own */
	return run_devices(o, r, 10, 1, OPT(o->frames, 6), false);
}

enum result test_contexts_many(struct vk *v, const struct opts *o, struct report *r)
{
	struct opts o2 = *o;

	(void)v;
	o2.timeout_s = OPT(o->timeout_s, 20);
	return run_devices(&o2, r, 20, 2, OPT(o->frames, 2), false);
}

enum result test_prio_mix(struct vk *v, const struct opts *o, struct report *r)
{
	(void)v;
	return run_devices(o, r, 6, 1, OPT(o->frames, 8), true);
}

/* ------------------------------------------------------------ pb-contexts */
struct job {
	test_fn fn;
	struct opts o;
	struct report r;
	enum result res;
};

static int job_thread(void *arg)
{
	struct job *j = arg;

	j->res = run_fresh(&j->o, j->fn, &j->r);
	return 0;
}

enum result test_pb_contexts(struct vk *v, const struct opts *o, struct report *r)
{
	constexpr uint32_t PB = 5;      /* devices with millions of triangles */
	struct job j[PB + 1];
	thrd_t t[PB + 1];
	uint32_t started = 0;
	enum result res = R_PASS;

	(void)v;
	for (uint32_t i = 0; i <= PB; i++) {
		j[i] = (struct job){ .fn = i < PB ? test_bigpb : test_multiframe, .o = *o };
		j[i].o.seed = OPT(o->seed, 1) + i * 1299709u;
		j[i].o.frames = i < PB ? OPT(o->frames, 1) : 24;
		j[i].o.tris = OPT(o->tris, 6000000);
		j[i].o.iters = i < PB ? 0 : 400;
	}
	for (; started <= PB; started++)
		if (thrd_create(&t[started], job_thread, &j[started]) != thrd_success) {
			res = R_SETUP;
			break;
		}
	for (uint32_t i = 0; i < started; i++) {
		thrd_join(t[i], nullptr);
		r->frames += j[i].r.frames;
		r->checked += j[i].r.checked;
		r->mismatches += j[i].r.mismatches;
		if (worse(res, j[i].res) != res) {
			res = j[i].res;
			snprintf(r->detail, sizeof(r->detail), "device %u of %u (%s): %.140s", i + 1,
				 PB + 1, i < PB ? "bigpb" : "multiframe", j[i].r.detail);
		}
	}
	if (res == R_PASS)
		snprintf(r->detail, sizeof(r->detail),
			 "%u devices with %" PRIu64 " triangles per frame at once, 1 with long "
			 "fragment jobs", PB, j[0].o.tris);
	return res;
}

/* ------------------------------------------------------------ kill-busy */
constexpr uint32_t DEEP = 3;            /* jobs queued per kind */

/* The victim: queue work of every kind, tell the parent, wait to be killed. */
static int victim(const struct opts *o, uint32_t first, int fd)
{
	static const uint32_t long_n[WL_KINDS] = { 40000, 8000, 1000000, 32 };
	static struct vk v;
	static struct wload w[DEEP][WL_KINDS];
	enum result res = vk_init(&v, o);

	for (uint32_t i = 0; res == R_PASS && i < DEEP * WL_KINDS; i++)
		res = wl_init(&w[i / WL_KINDS][i % WL_KINDS], &v, i % WL_KINDS, 256);
	for (uint32_t i = 0; res == R_PASS && i < DEEP * WL_KINDS; i++) {
		enum wl_kind k = (first + i) % WL_KINDS;        /* `first` runs when it dies */

		res = wl_start(&w[i / WL_KINDS][k], long_n[k], i);
	}
	if (res != R_PASS || write(fd, "k", 1) != 1)
		return res == R_PASS ? (int)R_SETUP : (int)res;
	/* one more byte if everything ends before the process is killed */
	for (uint32_t i = 0; i < DEEP * WL_KINDS; i++) {
		struct wload *x = &w[i / WL_KINDS][i % WL_KINDS];

		if (vkWaitForFences(v.dev, 1, &x->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS)
			break;
	}
	if (write(fd, "d", 1) != 1)
		return R_SETUP;
	for (;;)
		pause();
}

enum result test_kill_busy(struct vk *v, const struct opts *o, struct report *r)
{
	uint32_t rounds = OPT(o->frames, 2 * WL_KINDS), seed = OPT(o->seed, 1), busy = 0;
	struct wload w[WL_KINDS];

	for (uint32_t k = 0; k < WL_KINDS; k++)
		CHECK(wl_init(&w[k], v, k, 64));
	for (uint32_t f = 0; f < rounds; f++) {
		int p[2], st = 0;
		char c, what[64];

		fflush(nullptr);
		if (pipe(p))
			return R_SETUP;
		pid_t pid = fork();

		if (pid < 0) {
			close(p[0]);
			close(p[1]);
			return R_SETUP;
		}
		if (!pid) {
			close(p[0]);
			_exit(victim(o, f % WL_KINDS, p[1]));
		}
		close(p[1]);
		bool ready = read(p[0], &c, 1) == 1;    /* end of file: the victim gave up */

		if (ready) {
			sleep_for_ms(f * 3);            /* let a different part of the queue run */
			kill(pid, SIGKILL);
		}
		waitpid(pid, &st, 0);
		busy += ready && read(p[0], &c, 1) == 0;
		close(p[0]);
		if (!ready) {
			enum result res = WIFEXITED(st) ? (enum result)WEXITSTATUS(st) : R_SETUP;

			snprintf(r->detail, sizeof(r->detail), "round %u: the victim process: %s", f,
				 result_name(res));
			return res;
		}
		/* this process's device, idle meanwhile, must still give right results */
		for (uint32_t k = 0; k < WL_KINDS; k++)
			CHECK(wl_start(&w[k], small_n[k], seed + f * 7919u + k));
		for (uint32_t k = 0; k < WL_KINDS; k++) {
			snprintf(what, sizeof(what), "after killed process %u, %s job", f + 1,
				 wl_name(k));
			CHECK(wl_finish(&w[k], r, what));
		}
	}
	snprintf(r->detail, sizeof(r->detail),
		 "%u processes with %u jobs each killed, %u before their work ended; the other device's "
		 "jobs right", rounds, DEEP * WL_KINDS, busy);
	return R_PASS;
}
