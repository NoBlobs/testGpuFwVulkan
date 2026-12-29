/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Copyright (C) 2026 Thalles Campagnani */
/*
 * What is on the screen: the buffer that the display controller scans out, read
 * through KMS, and the test card that should be in it.
 */
#pragma once

#include "testGpuFwVulkan.h"

struct screen {
	uint32_t w, h;
	uint32_t fmt;           /* DRM fourcc */
	uint8_t *px;            /* RGBA8, top row first; malloc */
};

/* The first card with a display controller, or -1. */
int screen_open(void);
/* Copy the buffer of the active primary plane. R_SKIP: only root may. */
enum result screen_read(struct vk *v, int fd, struct screen *s);
/* How far a channel of this format may be from the value the shader wrote. */
uint32_t screen_tol(uint32_t fmt);
/* --dump: the whole screen as <test>-screen.ppm */
void screen_dump(const struct vk *v, const struct screen *s);

/* Print an error and return `r`. */
enum result err(const struct vk *v, enum result r, const char *fmt, ...)
	__attribute__((format(printf, 3, 4)));

struct card { uint32_t w, h, frame, mul, add; };

struct card card_of(uint32_t w, uint32_t h, uint32_t frame, uint32_t iters);
struct rgba card_expect(uint32_t x, uint32_t y, const void *ctx);
/* Look for the card in the screen; its top left corner goes to *ox, *oy. */
bool card_find(const struct screen *s, const struct card *c, uint32_t tol, uint32_t *ox,
	       uint32_t *oy);
/* Cut the card out of the screen into `out`; true when every pixel is right. */
bool card_cut(const struct screen *s, const struct card *c, uint32_t tol, uint32_t ox, uint32_t oy,
	      uint8_t *out);
