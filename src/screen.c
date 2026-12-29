// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Thalles Campagnani
/*
 * Reading the screen: ask KMS for the framebuffer of the active primary plane, map
 * its memory and convert it. It works under any compositor or server, and needs
 * CAP_SYS_ADMIN. The test card is computed here a second time, on the CPU.
 */
#include <drm/drm.h>
#include <drm/drm_fourcc.h>
#include <drm/drm_mode.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include "screen.h"

enum result err(const struct vk *v, enum result r, const char *fmt, ...)
{
	va_list ap;

	if (v->verbose < 0)
		return r;
	fprintf(stderr, "testGpuFwVulkan: %s: ", v->test ? v->test : "?");
	va_start(ap, fmt);
	vfprintf(stderr, fmt, ap);
	va_end(ap);
	fputc('\n', stderr);
	return r;
}

static int xioctl(int fd, unsigned long req, void *arg)
{
	int r;

	do
		r = ioctl(fd, req, arg);
	while (r < 0 && (errno == EINTR || errno == EAGAIN));
	return r;
}

int screen_open(void)
{
	for (int n = 0; n < 16; n++) {
		struct drm_set_client_cap cap = { DRM_CLIENT_CAP_UNIVERSAL_PLANES, 1 };
		struct drm_mode_card_res r = { 0 };
		char path[32];
		int fd;

		snprintf(path, sizeof(path), "/dev/dri/card%d", n);
		fd = open(path, O_RDWR | O_CLOEXEC);
		if (fd < 0)
			continue;
		/* the first to open a card becomes its master: leave that to others */
		ioctl(fd, DRM_IOCTL_DROP_MASTER, 0);
		if (!xioctl(fd, DRM_IOCTL_MODE_GETRESOURCES, &r) && r.count_crtcs &&
		    !xioctl(fd, DRM_IOCTL_SET_CLIENT_CAP, &cap))
			return fd;
		close(fd);
	}
	return -1;
}

static bool is_primary(int fd, uint32_t plane)
{
	uint32_t ids[64];
	uint64_t vals[64];
	struct drm_mode_obj_get_properties p = {
		.props_ptr = (uintptr_t)ids, .prop_values_ptr = (uintptr_t)vals,
		.count_props = 64, .obj_id = plane, .obj_type = DRM_MODE_OBJECT_PLANE,
	};

	if (xioctl(fd, DRM_IOCTL_MODE_OBJ_GETPROPERTIES, &p))
		return false;
	for (uint32_t i = 0; i < p.count_props && i < 64; i++) {
		struct drm_mode_get_property q = { .prop_id = ids[i] };

		if (!xioctl(fd, DRM_IOCTL_MODE_GETPROPERTY, &q) && !strcmp(q.name, "type"))
			return vals[i] == 1;    /* DRM_PLANE_TYPE_PRIMARY */
	}
	return false;
}

/* The framebuffer on the active primary plane, or 0. */
static uint32_t shown_fb(int fd)
{
	uint32_t ids[64];
	struct drm_mode_get_plane_res r = { .plane_id_ptr = (uintptr_t)ids, .count_planes = 64 };

	if (xioctl(fd, DRM_IOCTL_MODE_GETPLANERESOURCES, &r))
		return 0;
	for (uint32_t i = 0; i < r.count_planes && i < 64; i++) {
		struct drm_mode_get_plane p = { .plane_id = ids[i] };

		if (!xioctl(fd, DRM_IOCTL_MODE_GETPLANE, &p) && p.crtc_id && p.fb_id &&
		    is_primary(fd, ids[i]))
			return p.fb_id;
	}
	return 0;
}

/* One row to RGBA8; false: an unknown format. */
static bool unpack(uint32_t fmt, const uint8_t *src, uint8_t *dst, uint32_t w)
{
	for (uint32_t x = 0; x < w; x++, dst += 4) {
		uint32_t v;

		dst[3] = 255;
		if (fmt == DRM_FORMAT_RGB565) {
			v = (uint32_t)(src[x * 2] | src[x * 2 + 1] << 8);
			dst[0] = (uint8_t)((v >> 11) * 255 / 31);
			dst[1] = (uint8_t)(((v >> 5) & 63) * 255 / 63);
			dst[2] = (uint8_t)((v & 31) * 255 / 31);
			continue;
		}
		memcpy(&v, src + (size_t)x * 4, 4);
		switch (fmt) {
		case DRM_FORMAT_XRGB8888:
		case DRM_FORMAT_ARGB8888:
			dst[0] = (uint8_t)(v >> 16), dst[1] = (uint8_t)(v >> 8), dst[2] = (uint8_t)v;
			break;
		case DRM_FORMAT_XBGR8888:
		case DRM_FORMAT_ABGR8888:
			dst[0] = (uint8_t)v, dst[1] = (uint8_t)(v >> 8), dst[2] = (uint8_t)(v >> 16);
			break;
		case DRM_FORMAT_XRGB2101010:
		case DRM_FORMAT_ARGB2101010:
			dst[0] = (uint8_t)(v >> 22), dst[1] = (uint8_t)(v >> 12), dst[2] = (uint8_t)(v >> 2);
			break;
		case DRM_FORMAT_XBGR2101010:
		case DRM_FORMAT_ABGR2101010:
			dst[0] = (uint8_t)(v >> 2), dst[1] = (uint8_t)(v >> 12), dst[2] = (uint8_t)(v >> 22);
			break;
		default:
			return false;
		}
	}
	return true;
}

/* One step of the narrowest channel: the GPU may round or truncate. */
uint32_t screen_tol(uint32_t fmt)
{
	switch (fmt) {
	case DRM_FORMAT_RGB565:
		return 9;
	case DRM_FORMAT_XRGB2101010:
	case DRM_FORMAT_ARGB2101010:
	case DRM_FORMAT_XBGR2101010:
	case DRM_FORMAT_ABGR2101010:
		return 1;
	default:
		return 0;
	}
}

static enum result read_map(struct vk *v, int fd, const struct drm_mode_fb_cmd2 *f, uint8_t *px)
{
	struct drm_prime_handle ph = { .handle = f->handles[0], .flags = DRM_CLOEXEC, .fd = -1 };
	struct dma_buf_sync sy = { DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ };
	size_t size = f->offsets[0] + (size_t)f->pitches[0] * f->height;
	uint8_t *m = MAP_FAILED, *row = malloc(f->pitches[0]);
	enum result e = R_PASS;

	if (row && !xioctl(fd, DRM_IOCTL_PRIME_HANDLE_TO_FD, &ph)) {
		m = mmap(nullptr, size, PROT_READ, MAP_SHARED, ph.fd, 0);
		xioctl(ph.fd, DMA_BUF_IOCTL_SYNC, &sy);
	}
	if (m == MAP_FAILED) {
		e = err(v, R_SETUP, "cannot map the screen's buffer: %s", strerror(errno));
	} else {
		/* row by row through a copy: the mapping is often uncached */
		for (uint32_t y = 0; y < f->height && e == R_PASS; y++) {
			memcpy(row, m + f->offsets[0] + (size_t)y * f->pitches[0], f->pitches[0]);
			if (!unpack(f->pixel_format, row, px + (size_t)y * f->width * 4, f->width))
				e = err(v, R_SETUP, "unknown screen format %.4s",
					(const char *)&f->pixel_format);
		}
		munmap(m, size);
		sy.flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ;
		xioctl(ph.fd, DMA_BUF_IOCTL_SYNC, &sy);
	}
	if (ph.fd >= 0)
		close(ph.fd);
	free(row);
	return e;
}

enum result screen_read(struct vk *v, int fd, struct screen *s)
{
	struct drm_mode_fb_cmd2 f = { 0 };
	enum result e;

	*s = (struct screen){ 0 };
	/* the buffer can be replaced between the two calls */
	for (int i = 0; i < 100 && !f.handles[0]; i++) {
		uint32_t fb = shown_fb(fd);

		f = (struct drm_mode_fb_cmd2){ .fb_id = fb };
		if (fb && !xioctl(fd, DRM_IOCTL_MODE_GETFB2, &f) && !f.handles[0])
			return R_SKIP;
		if (!f.handles[0])
			sleep_for_ms(5);
	}
	if (!f.handles[0])
		return err(v, R_SETUP, "the display shows no framebuffer");
	*s = (struct screen){ f.width, f.height, f.pixel_format,
			      malloc((size_t)f.width * f.height * 4) };
	if (!s->px)
		e = err(v, R_SETUP, "out of memory");
	else if ((f.flags & DRM_MODE_FB_MODIFIERS) && f.modifier[0] != DRM_FORMAT_MOD_LINEAR)
		e = err(v, R_SETUP, "the screen's buffer is not linear (modifier 0x%llx)",
			(unsigned long long)f.modifier[0]);
	else
		e = read_map(v, fd, &f, s->px);
	for (int i = 0; i < 4; i++) {
		struct drm_gem_close c = { .handle = f.handles[i] };
		bool dup = !c.handle;

		for (int j = 0; j < i; j++)
			dup |= f.handles[j] == c.handle;
		if (!dup)
			xioctl(fd, DRM_IOCTL_GEM_CLOSE, &c);
	}
	return e;
}

void screen_dump(const struct vk *v, const struct screen *s)
{
	char path[512];
	FILE *f;

	if (!v->dump || !s->px)
		return;
	snprintf(path, sizeof(path), "%s/%s-screen.ppm", v->dump, v->test);
	f = fopen(path, "wb");
	if (!f)
		return;
	fprintf(f, "P6\n%u %u\n255\n", s->w, s->h);
	for (size_t i = 0; i < (size_t)s->w * s->h; i++)
		fwrite(s->px + i * 4, 1, 3, f);
	fclose(f);
}

/* ------------------------------------------------------------ test card */
/*
 * Gradients in red and green, blocks and heavy-shader bits in blue, a one-pixel
 * white frame, a diagonal from each top corner and a bar that moves with the frame.
 */
struct card card_of(uint32_t w, uint32_t h, uint32_t frame, uint32_t iters)
{
	return (struct card){ w, h, frame, lcg(1, iters) - lcg(0, iters), lcg(0, iters) };
}

struct rgba card_expect(uint32_t x, uint32_t y, const void *ctx)
{
	const struct card *c = ctx;
	uint32_t w = c->w, h = c->h;
	uint32_t n = ((x + y * 4096u) ^ c->frame) * c->mul + c->add;

	if (x == 0 || y == 0 || x == w - 1 || y == h - 1)
		return (struct rgba){ 255, 255, 255, 255 };
	if (x == y || w - 1 - x == y)
		return (struct rgba){ 0, 255, 255, 255 };
	if (x - (c->frame * 8) % w < 16)
		return (struct rgba){ 255, 128, 0, 255 };
	return (struct rgba){ x & 255, y & 255,
			      (uint8_t)((((x >> 6) ^ (y >> 6)) & 1) << 7 | ((n >> 16) & 63)), 255 };
}

static bool alike(const uint8_t *a, const struct rgba *b, uint32_t n, uint32_t tol)
{
	const uint8_t *q = (const uint8_t *)b;

	for (uint32_t i = 0; i < n * 4; i++)
		if ((uint32_t)abs(a[i] - q[i]) > tol)
			return false;
	return true;
}

/* From a run of the card's pixels, in three places. */
bool card_find(const struct screen *s, const struct card *c, uint32_t tol, uint32_t *ox, uint32_t *oy)
{
	constexpr uint32_t RUN = 48;
	const struct rgba white = { 255, 255, 255, 255 };
	struct rgba want[RUN];
	bool some = false;

	if (c->w < 2 * RUN || c->w > s->w || c->h > s->h)
		return false;
	for (uint32_t a = 1; a <= 3; a++) {
		uint32_t ax = (c->w - RUN) * a / 4, ay = c->h * a / 4;

		for (uint32_t i = 0; i < RUN; i++)
			want[i] = card_expect(ax + i, ay, c);
		for (uint32_t y = 0; y + c->h <= s->h; y++)
			for (uint32_t x = 0; x + c->w <= s->w; x++)
				if (alike(s->px + ((size_t)(y + ay) * s->w + x + ax) * 4, want, RUN, tol)) {
					const uint8_t *top = s->px + ((size_t)y * s->w + x) * 4;

					/* neighbours are alike within a tolerance: the frame decides */
					if (some && !alike(top, &white, 1, tol))
						continue;
					*ox = x;
					*oy = y;
					some = true;
					if (alike(top, &white, 1, tol) &&
					    alike(top + (size_t)(c->w - 1) * 4, &white, 1, tol))
						return true;
				}
	}
	return some;
}

bool card_cut(const struct screen *s, const struct card *c, uint32_t tol, uint32_t ox, uint32_t oy,
	      uint8_t *out)
{
	bool ok = true;

	for (uint32_t y = 0; y < c->h; y++) {
		uint8_t *row = out + (size_t)y * c->w * 4;

		memcpy(row, s->px + ((size_t)(y + oy) * s->w + ox) * 4, (size_t)c->w * 4);
		for (uint32_t x = 0; x < c->w && ok; x++) {
			struct rgba e = card_expect(x, y, c);

			ok = alike(row + (size_t)x * 4, &e, 1, tol);
		}
	}
	return ok;
}
