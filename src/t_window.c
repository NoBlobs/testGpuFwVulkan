// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Thalles Campagnani
/*
 * present and desktop: swapchains. present-* own the display through VK_KHR_display,
 * with no window system; wayland-* and x11-* are windows, full screen or not. All of
 * them show the test card, then read the buffer that the display controller scans
 * out and compare every pixel: the driver's WSI, the compositor or server and the
 * display are all in the path.
 *
 * tools/desktop.sh starts each graphical environment and runs the tests in it.
 */
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "screen.h"

#ifdef HAVE_WAYLAND
#include <wayland-client.h>
#include <vulkan/vulkan_wayland.h>
#include "xdg-shell.h"
#endif
#ifdef HAVE_X11
#include <X11/Xatom.h>
#include <X11/Xlib.h>
#include <vulkan/vulkan_xlib.h>
#endif

#include "fullscreen.vert.h"
#include "card.frag.h"

#define DETAIL(r, ...) snprintf((r)->detail, sizeof((r)->detail), __VA_ARGS__)

constexpr uint32_t MAX_IMG = 16;

struct window {
	struct vk *v;
	int fd;                 /* the display's card node, to read the screen */
	const char *name;
	bool full;
	uint32_t w, h;
	uint32_t tol;           /* extra tolerance: a compositor draws with a linear filter */
	bool maximized;         /* the window manager made it fill the screen */
	bool closed;

	VkSurfaceKHR surf;
	VkSurfaceFormatKHR fmt;
	VkPresentModeKHR mode;
	VkSwapchainKHR sc;
	uint32_t n;             /* swapchain images */
	VkImage img[MAX_IMG];
	VkImageView view[MAX_IMG];
	VkFramebuffer fb[MAX_IMG];
	VkSemaphore done[MAX_IMG], ready;
	VkRenderPass rp;
	VkPipelineLayout layout;
	VkPipeline pipe;
	VkCommandBuffer cb;
	VkFence fence;          /* the frame in flight, else null */
	uint64_t shown;         /* present id of the last frame */

	/* the window system */
	void (*pump)(struct window *w);         /* handle the pending events */
	void (*resize)(struct window *w, uint32_t width, uint32_t height);
	void (*close)(struct window *w);
	bool (*where)(struct window *w, int *x, int *y);        /* null: it cannot tell */
#ifdef HAVE_WAYLAND
	struct wl_display *wd;
	struct wl_registry *reg;
	struct wl_compositor *comp;
	struct xdg_wm_base *wm;
	struct wl_seat *seat;
	struct wl_pointer *ptr;
	struct wl_surface *ws;
	struct xdg_surface *xs;
	struct xdg_toplevel *top;
	bool configured;
	int32_t cw, ch;         /* the size the compositor asked for */
#endif
#ifdef HAVE_X11
	Display *xd;
	Window xw;
#endif
};

/* ------------------------------------------------------------ Wayland */
#ifdef HAVE_WAYLAND
static void on_ping(void *data, struct xdg_wm_base *wm, uint32_t serial)
{
	(void)data;
	xdg_wm_base_pong(wm, serial);
}
static const struct xdg_wm_base_listener wm_listener = { .ping = on_ping };

/* Hide the pointer: with no hardware cursor it is drawn over the card. */
static void ptr_enter(void *data, struct wl_pointer *p, uint32_t serial, struct wl_surface *s,
		      wl_fixed_t x, wl_fixed_t y)
{
	(void)data, (void)s, (void)x, (void)y;
	wl_pointer_set_cursor(p, serial, nullptr, 0, 0);
}
static void ptr_leave(void *d, struct wl_pointer *p, uint32_t serial, struct wl_surface *s)
{
	(void)d, (void)p, (void)serial, (void)s;
}
static void ptr_motion(void *d, struct wl_pointer *p, uint32_t t, wl_fixed_t x, wl_fixed_t y)
{
	(void)d, (void)p, (void)t, (void)x, (void)y;
}
static void ptr_button(void *d, struct wl_pointer *p, uint32_t s, uint32_t t, uint32_t b, uint32_t st)
{
	(void)d, (void)p, (void)s, (void)t, (void)b, (void)st;
}
static void ptr_axis(void *d, struct wl_pointer *p, uint32_t t, uint32_t a, wl_fixed_t v)
{
	(void)d, (void)p, (void)t, (void)a, (void)v;
}
static const struct wl_pointer_listener ptr_listener = {
	.enter = ptr_enter, .leave = ptr_leave, .motion = ptr_motion, .button = ptr_button,
	.axis = ptr_axis,
};

static void seat_caps(void *data, struct wl_seat *seat, uint32_t caps)
{
	struct window *w = data;

	if ((caps & WL_SEAT_CAPABILITY_POINTER) && !w->ptr) {
		w->ptr = wl_seat_get_pointer(seat);
		wl_pointer_add_listener(w->ptr, &ptr_listener, w);
	}
}
static const struct wl_seat_listener seat_listener = { .capabilities = seat_caps };

static void on_global(void *data, struct wl_registry *reg, uint32_t id, const char *iface,
		      uint32_t version)
{
	struct window *w = data;

	(void)version;
	if (!strcmp(iface, wl_compositor_interface.name)) {
		w->comp = wl_registry_bind(reg, id, &wl_compositor_interface, 1);
	} else if (!strcmp(iface, xdg_wm_base_interface.name)) {
		w->wm = wl_registry_bind(reg, id, &xdg_wm_base_interface, 1);
		xdg_wm_base_add_listener(w->wm, &wm_listener, w);
	} else if (!strcmp(iface, wl_seat_interface.name) && !w->seat) {
		w->seat = wl_registry_bind(reg, id, &wl_seat_interface, 1);
		wl_seat_add_listener(w->seat, &seat_listener, w);
	}
}
static void on_global_remove(void *data, struct wl_registry *reg, uint32_t id)
{
	(void)data, (void)reg, (void)id;
}
static const struct wl_registry_listener reg_listener = { on_global, on_global_remove };

static void xs_configure(void *data, struct xdg_surface *xs, uint32_t serial)
{
	struct window *w = data;

	xdg_surface_ack_configure(xs, serial);
	w->configured = true;
}
static const struct xdg_surface_listener xs_listener = { .configure = xs_configure };

static void top_configure(void *data, struct xdg_toplevel *top, int32_t width, int32_t height,
			  struct wl_array *states)
{
	struct window *w = data;
	const uint32_t *st = states->data;

	(void)top;
	w->cw = width;
	w->ch = height;
	w->maximized = false;
	for (size_t i = 0; i < states->size / 4; i++)
		w->maximized |= st[i] == XDG_TOPLEVEL_STATE_MAXIMIZED ||
				st[i] == XDG_TOPLEVEL_STATE_FULLSCREEN;
}
static void top_close(void *data, struct xdg_toplevel *top)
{
	(void)top;
	((struct window *)data)->closed = true;
}
static const struct xdg_toplevel_listener top_listener = { .configure = top_configure,
							    .close = top_close };

static void way_pump(struct window *w)
{
	if (wl_display_roundtrip(w->wd) < 0)
		w->closed = true;
}

static void set_size(struct window *w, uint32_t width, uint32_t height)
{
	w->w = width;
	w->h = height;
}

static void way_close(struct window *w)
{
	if (w->top)
		xdg_toplevel_destroy(w->top);
	if (w->xs)
		xdg_surface_destroy(w->xs);
	if (w->ws)
		wl_surface_destroy(w->ws);
	if (w->ptr)
		wl_pointer_destroy(w->ptr);
	if (w->seat)
		wl_seat_destroy(w->seat);
	if (w->wm)
		xdg_wm_base_destroy(w->wm);
	if (w->comp)
		wl_compositor_destroy(w->comp);
	if (w->reg)
		wl_registry_destroy(w->reg);
	wl_display_disconnect(w->wd);
}

static enum result way_open(struct window *w, struct report *r)
{
	w->name = "Wayland";
	w->tol = 2;
	w->wd = wl_display_connect(nullptr);
	if (!w->wd) {
		DETAIL(r, "no Wayland compositor (WAYLAND_DISPLAY)");
		return R_SKIP;
	}
	w->pump = way_pump;
	w->resize = set_size;
	w->close = way_close;
	w->reg = wl_display_get_registry(w->wd);
	wl_registry_add_listener(w->reg, &reg_listener, w);
	wl_display_roundtrip(w->wd);
	wl_display_roundtrip(w->wd);
	if (!w->comp || !w->wm)
		return err(w->v, R_SETUP, "the compositor has no xdg_wm_base");
	w->ws = wl_compositor_create_surface(w->comp);
	w->xs = xdg_wm_base_get_xdg_surface(w->wm, w->ws);
	xdg_surface_add_listener(w->xs, &xs_listener, w);
	w->top = xdg_surface_get_toplevel(w->xs);
	xdg_toplevel_add_listener(w->top, &top_listener, w);
	xdg_toplevel_set_title(w->top, "testGpuFwVulkan");
	xdg_toplevel_set_app_id(w->top, "testGpuFwVulkan");
	if (w->full)
		xdg_toplevel_set_fullscreen(w->top, nullptr);
	wl_surface_commit(w->ws);
	while (!w->configured)
		if (wl_display_dispatch(w->wd) < 0)
			return err(w->v, R_SETUP, "the compositor closed the connection");
	if (w->cw > 0 && w->ch > 0 && (w->full || w->maximized)) {
		w->w = (uint32_t)w->cw;
		w->h = (uint32_t)w->ch;
	}

	VkWaylandSurfaceCreateInfoKHR ci = {
		.sType = VK_STRUCTURE_TYPE_WAYLAND_SURFACE_CREATE_INFO_KHR,
		.display = w->wd, .surface = w->ws,
	};

	VK_CHECK(w->v, vkCreateWaylandSurfaceKHR(w->v->inst, &ci, nullptr, &w->surf));
	return R_PASS;
}
#endif

/* ------------------------------------------------------------ X11 */
#ifdef HAVE_X11
static int x_error(Display *d, XErrorEvent *e)
{
	(void)d;
	fprintf(stderr, "testGpuFwVulkan: X error %d in request %d\n", e->error_code, e->request_code);
	return 0;
}

/* The first items of a property of format 32; how many there are. */
static unsigned long x_prop(Display *d, Window win, const char *name, unsigned long *out,
			    unsigned long max)
{
	Atom type;
	int fmt = 0;
	unsigned long n = 0, left;
	unsigned char *p = nullptr;

	if (XGetWindowProperty(d, win, XInternAtom(d, name, False), 0, (long)max, False,
			       AnyPropertyType, &type, &fmt, &n, &left, &p) != Success)
		return 0;
	if (fmt != 32)
		n = 0;
	for (unsigned long i = 0; i < n; i++)
		out[i] = ((unsigned long *)p)[i];
	if (p)
		XFree(p);
	return n;
}

static void x_pump(struct window *w)
{
	XWindowAttributes a;
	unsigned long st[16], n;
	Atom v = XInternAtom(w->xd, "_NET_WM_STATE_MAXIMIZED_VERT", False);
	Atom f = XInternAtom(w->xd, "_NET_WM_STATE_FULLSCREEN", False);

	XSync(w->xd, False);
	while (XPending(w->xd)) {
		XEvent e;

		XNextEvent(w->xd, &e);
	}
	if (XGetWindowAttributes(w->xd, w->xw, &a)) {
		w->w = (uint32_t)a.width;
		w->h = (uint32_t)a.height;
	}
	w->maximized = false;
	n = x_prop(w->xd, w->xw, "_NET_WM_STATE", st, 16);
	for (unsigned long i = 0; i < n; i++)
		w->maximized |= st[i] == v || st[i] == f;
}

static void x_resize(struct window *w, uint32_t width, uint32_t height)
{
	XResizeWindow(w->xd, w->xw, width, height);
	for (int i = 0; i < 100; i++) {         /* the window manager decides */
		x_pump(w);
		if (w->w == width && w->h == height)
			return;
		sleep_for_ms(10);
	}
}

static bool x_where(struct window *w, int *x, int *y)
{
	Window child;

	return XTranslateCoordinates(w->xd, w->xw, DefaultRootWindow(w->xd), 0, 0, x, y, &child);
}

static void x_close(struct window *w)
{
	if (w->xw)
		XDestroyWindow(w->xd, w->xw);
	XCloseDisplay(w->xd);
}

static enum result x_open(struct window *w, struct report *r)
{
	unsigned long wm[1];
	XSetWindowAttributes a = { 0 };
	Visual *vis;
	Window root;

	w->name = "X11";
	w->xd = XOpenDisplay(nullptr);
	if (!w->xd) {
		DETAIL(r, "no X server (DISPLAY)");
		return R_SKIP;
	}
	XSetErrorHandler(x_error);
	w->pump = x_pump;
	w->resize = x_resize;
	w->close = x_close;
	w->where = x_where;
	root = DefaultRootWindow(w->xd);
	vis = DefaultVisual(w->xd, DefaultScreen(w->xd));
	if (!w->full && x_prop(w->xd, root, "_NET_SUPPORTING_WM_CHECK", wm, 1) != 1) {
		DETAIL(r, "no window manager");
		return R_SKIP;
	}
	if (w->full) {
		w->w = (uint32_t)DisplayWidth(w->xd, DefaultScreen(w->xd));
		w->h = (uint32_t)DisplayHeight(w->xd, DefaultScreen(w->xd));
	}

	/* an empty cursor: a software one would be drawn over the card */
	Pixmap none = XCreateBitmapFromData(w->xd, root, (const char[]){ 0 }, 1, 1);
	XColor black = { 0 };

	a.cursor = XCreatePixmapCursor(w->xd, none, none, &black, &black, 0, 0);
	a.colormap = XCreateColormap(w->xd, root, vis, AllocNone);
	a.event_mask = StructureNotifyMask;
	w->xw = XCreateWindow(w->xd, root, 0, 0, w->w, w->h, 0, DefaultDepth(w->xd, DefaultScreen(w->xd)), InputOutput, vis,
			      CWBorderPixel | CWColormap | CWEventMask | CWCursor, &a);
	XFreePixmap(w->xd, none);
	XStoreName(w->xd, w->xw, "testGpuFwVulkan");
	if (w->full) {
		Atom f = XInternAtom(w->xd, "_NET_WM_STATE_FULLSCREEN", False);

		XChangeProperty(w->xd, w->xw, XInternAtom(w->xd, "_NET_WM_STATE", False), XA_ATOM, 32,
				PropModeReplace, (const unsigned char *)&f, 1);
	}
	XMapWindow(w->xd, w->xw);
	for (int i = 0; i < 300; i++) {
		XWindowAttributes at;

		XSync(w->xd, False);
		if (XGetWindowAttributes(w->xd, w->xw, &at) && at.map_state == IsViewable)
			break;
		sleep_for_ms(10);
	}
	sleep_for_ms(100);          /* the window manager may still place it */
	x_pump(w);

	VkXlibSurfaceCreateInfoKHR ci = {
		.sType = VK_STRUCTURE_TYPE_XLIB_SURFACE_CREATE_INFO_KHR,
		.dpy = w->xd, .window = w->xw,
	};

	VK_CHECK(w->v, vkCreateXlibSurfaceKHR(w->v->inst, &ci, nullptr, &w->surf));
	return R_PASS;
}
#endif

/* ------------------------------------------------------------ the display itself */
struct disp {
	VkDisplayKHR d;
	uint32_t plane, stack, n;
	VkDisplayModePropertiesKHR m[64];
};

static enum result disp_open(struct window *w, struct disp *d, struct report *r)
{
	VkDisplayPropertiesKHR p[8];
	VkDisplayPlanePropertiesKHR pl[32];
	uint32_t n = 8, npl = 32;
	VkResult e = vkGetPhysicalDeviceDisplayPropertiesKHR(w->v->phys, &n, p);

	w->name = "display";
	if ((e != VK_SUCCESS && e != VK_INCOMPLETE) || !n) {
		DETAIL(r, "the driver offers no display (no permission, or none connected)");
		return R_SKIP;
	}
	d->d = p[0].display;
	d->n = 64;
	vkGetDisplayModePropertiesKHR(w->v->phys, d->d, &d->n, d->m);
	vkGetPhysicalDeviceDisplayPlanePropertiesKHR(w->v->phys, &npl, pl);
	for (uint32_t i = 0; i < npl && d->n; i++) {
		VkDisplayKHR on[8];
		uint32_t k = 8;

		if (pl[i].currentDisplay != VK_NULL_HANDLE && pl[i].currentDisplay != d->d)
			continue;
		vkGetDisplayPlaneSupportedDisplaysKHR(w->v->phys, i, &k, on);
		for (uint32_t j = 0; j < k; j++)
			if (on[j] == d->d) {
				d->plane = i;
				d->stack = pl[i].currentStackIndex;
				return R_PASS;
			}
	}
	DETAIL(r, "the display has no usable plane or mode");
	return R_SKIP;
}

static enum result disp_surface(struct window *w, const struct disp *d, uint32_t mode)
{
	VkExtent2D e = d->m[mode].parameters.visibleRegion;
	VkDisplaySurfaceCreateInfoKHR ci = {
		.sType = VK_STRUCTURE_TYPE_DISPLAY_SURFACE_CREATE_INFO_KHR,
		.displayMode = d->m[mode].displayMode, .planeIndex = d->plane,
		.planeStackIndex = d->stack, .transform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
		.globalAlpha = 1.0f, .alphaMode = VK_DISPLAY_PLANE_ALPHA_OPAQUE_BIT_KHR, .imageExtent = e,
	};

	w->w = e.width;
	w->h = e.height;
	VK_CHECK(w->v, vkCreateDisplayPlaneSurfaceKHR(w->v->inst, &ci, nullptr, &w->surf));
	return R_PASS;
}

/* The mode of --size, or the first one. */
static uint32_t disp_mode(const struct disp *d, const struct opts *o)
{
	for (uint32_t i = 0; o->width && i < d->n; i++)
		if (d->m[i].parameters.visibleRegion.width == o->width &&
		    d->m[i].parameters.visibleRegion.height == o->height)
			return i;
	return 0;
}

/* ------------------------------------------------------------ swapchain */
static bool is_srgb(VkFormat f)
{
	return f == VK_FORMAT_B8G8R8A8_SRGB || f == VK_FORMAT_R8G8B8A8_SRGB;
}

/* The formats screen.c can read back. */
static bool known(VkFormat f)
{
	return is_srgb(f) || f == VK_FORMAT_B8G8R8A8_UNORM || f == VK_FORMAT_R8G8B8A8_UNORM ||
	       f == VK_FORMAT_R5G6B5_UNORM_PACK16 || f == VK_FORMAT_A2R10G10B10_UNORM_PACK32 ||
	       f == VK_FORMAT_A2B10G10R10_UNORM_PACK32;
}

/* The render pass and pipeline of a format, and what lasts as long as the surface. */
static enum result win_setup(struct window *w, VkSurfaceFormatKHR fmt)
{
	struct vk *v = w->v;
	VkShaderModule vs, fs;
	VkAttachmentDescription at = {
		.format = fmt.format, .samples = VK_SAMPLE_COUNT_1_BIT,
		.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
		.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
		.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
		.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
	};
	VkAttachmentReference ref = { 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
	VkSubpassDescription sub = { .colorAttachmentCount = 1, .pColorAttachments = &ref };
	/* the layout change waits for the acquire semaphore, which waits at this stage */
	VkSubpassDependency dep = {
		.srcSubpass = VK_SUBPASS_EXTERNAL,
		.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
		.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
		.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
	};
	VkRenderPassCreateInfo ci = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, .attachmentCount = 1,
		.pAttachments = &at, .subpassCount = 1, .pSubpasses = &sub, .dependencyCount = 1,
		.pDependencies = &dep,
	};

	w->fmt = fmt;
	VK_CHECK(v, vkCreateRenderPass(v->dev, &ci, nullptr, &w->rp));
	vk_track(v, OBJ_RENDER_PASS, H2U(w->rp));
	CHECK(shader_create(v, &vs, spv_fullscreen_vert, sizeof(spv_fullscreen_vert)));
	CHECK(shader_create(v, &fs, spv_card_frag, sizeof(spv_card_frag)));
	CHECK(layout_create(v, &w->layout, VK_SHADER_STAGE_FRAGMENT_BIT, 6 * 4, nullptr));
	return gfx_pipeline(v, &w->pipe, &(struct gfx_desc){ .rp = w->rp, .layout = w->layout,
							     .vs = vs, .fs = fs });
}

static enum result frame_done(struct window *w)
{
	enum result e;

	if (!w->fence)
		return R_PASS;
	e = fence_wait(w->v, w->fence, w->v->timeout_ns);
	if (e != R_TIMEOUT)
		w->fence = VK_NULL_HANDLE;      /* fence_wait() destroyed it */
	if (e == R_PASS)
		vkFreeCommandBuffers(w->v->dev, w->v->pool, 1, &w->cb);
	return e;
}

static void chain_free(struct window *w)
{
	VkDevice d = w->v->dev;

	if (!w->v->lost)
		vkDeviceWaitIdle(d);
	(void)!frame_done(w);
	for (uint32_t i = 0; i < w->n; i++) {
		vkDestroyFramebuffer(d, w->fb[i], nullptr);
		vkDestroyImageView(d, w->view[i], nullptr);
		vkDestroySemaphore(d, w->done[i], nullptr);
	}
	vkDestroySemaphore(d, w->ready, nullptr);
	vkDestroySwapchainKHR(d, w->sc, nullptr);
	w->ready = VK_NULL_HANDLE;
	w->sc = VK_NULL_HANDLE;
	w->n = 0;
}

static enum result chain_create(struct window *w)
{
	struct vk *v = w->v;
	VkSurfaceCapabilitiesKHR cap;
	VkSemaphoreCreateInfo si = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
	VkBool32 can = VK_FALSE;
	uint32_t n = MAX_IMG;

	VK_CHECK(v, vkGetPhysicalDeviceSurfaceSupportKHR(v->phys, v->qfam, w->surf, &can));
	if (!can)
		return err(v, R_SETUP, "the queue cannot present to the %s", w->name);
	VK_CHECK(v, vkGetPhysicalDeviceSurfaceCapabilitiesKHR(v->phys, w->surf, &cap));
	if (cap.currentExtent.width != UINT32_MAX) {
		w->w = cap.currentExtent.width;
		w->h = cap.currentExtent.height;
	}

	uint32_t want = cap.minImageCount < 3 ? 3 : cap.minImageCount;
	VkSwapchainCreateInfoKHR ci = {
		.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR, .surface = w->surf,
		.minImageCount = cap.maxImageCount && want > cap.maxImageCount ? cap.maxImageCount : want,
		.imageFormat = w->fmt.format, .imageColorSpace = w->fmt.colorSpace,
		.imageExtent = { w->w, w->h }, .imageArrayLayers = 1,
		.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
		.preTransform = cap.currentTransform,
		.compositeAlpha = cap.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR
				? VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR : VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR,
		.presentMode = w->mode, .clipped = VK_TRUE,
	};

	VK_CHECK(v, vkCreateSwapchainKHR(v->dev, &ci, nullptr, &w->sc));
	VK_CHECK(v, vkCreateSemaphore(v->dev, &si, nullptr, &w->ready));
	VK_CHECK(v, vkGetSwapchainImagesKHR(v->dev, w->sc, &n, w->img));
	w->n = n;
	for (uint32_t i = 0; i < n; i++)
		w->view[i] = VK_NULL_HANDLE, w->fb[i] = VK_NULL_HANDLE, w->done[i] = VK_NULL_HANDLE;
	for (uint32_t i = 0; i < n; i++) {
		VkImageViewCreateInfo vi = {
			.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = w->img[i],
			.viewType = VK_IMAGE_VIEW_TYPE_2D, .format = w->fmt.format,
			.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
		};

		VK_CHECK(v, vkCreateImageView(v->dev, &vi, nullptr, &w->view[i]));
		VkFramebufferCreateInfo fi = {
			.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, .renderPass = w->rp,
			.attachmentCount = 1, .pAttachments = &w->view[i], .width = w->w, .height = w->h,
			.layers = 1,
		};

		VK_CHECK(v, vkCreateFramebuffer(v->dev, &fi, nullptr, &w->fb[i]));
		VK_CHECK(v, vkCreateSemaphore(v->dev, &si, nullptr, &w->done[i]));
	}
	return R_PASS;
}

/* Draw frame `frame` and present it. */
static enum result win_frame(struct window *w, uint32_t frame, uint32_t iters)
{
	struct vk *v = w->v;
	uint32_t i = 0;
	VkResult e;

	CHECK(frame_done(w));
	for (int again = 0; ; again++) {
		e = vkAcquireNextImageKHR(v->dev, w->sc, v->timeout_ns, w->ready, VK_NULL_HANDLE, &i);
		if (e != VK_ERROR_OUT_OF_DATE_KHR || again == 3)
			break;
		chain_free(w);
		CHECK(chain_create(w));
	}
	if (e != VK_SUBOPTIMAL_KHR)
		VK_CHECK(v, e);

	uint32_t pc[6] = { w->w, w->h, frame, iters, (frame * 8) % w->w, is_srgb(w->fmt.format) };
	VkClearValue clear = { 0 };
	VkRenderPassBeginInfo rbi = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, .renderPass = w->rp,
		.framebuffer = w->fb[i], .renderArea = { { 0, 0 }, { w->w, w->h } },
		.clearValueCount = 1, .pClearValues = &clear,
	};
	VkViewport vp = { 0, 0, (float)w->w, (float)w->h, 0, 1 };

	CHECK(cmd_begin(v, &w->cb));
	vkCmdBeginRenderPass(w->cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
	vkCmdBindPipeline(w->cb, VK_PIPELINE_BIND_POINT_GRAPHICS, w->pipe);
	vkCmdSetViewport(w->cb, 0, 1, &vp);
	vkCmdSetScissor(w->cb, 0, 1, &rbi.renderArea);
	vkCmdPushConstants(w->cb, w->layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), pc);
	vkCmdDraw(w->cb, 3, 1, 0, 0);
	vkCmdEndRenderPass(w->cb);
	VK_CHECK(v, vkEndCommandBuffer(w->cb));

	VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
	VkPipelineStageFlags stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
	VkSubmitInfo si = {
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .waitSemaphoreCount = 1,
		.pWaitSemaphores = &w->ready, .pWaitDstStageMask = &stage, .commandBufferCount = 1,
		.pCommandBuffers = &w->cb, .signalSemaphoreCount = 1, .pSignalSemaphores = &w->done[i],
	};
	VkPresentInfoKHR pi = {
		.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, .waitSemaphoreCount = 1,
		.pWaitSemaphores = &w->done[i], .swapchainCount = 1, .pSwapchains = &w->sc,
		.pImageIndices = &i,
	};

	VK_CHECK(v, vkCreateFence(v->dev, &fci, nullptr, &w->fence));
	VK_CHECK(v, vkQueueSubmit(v->queue, 1, &si, w->fence));
#ifdef VK_KHR_present_wait
	uint64_t id = ++w->shown;
	VkPresentIdKHR pid = { .sType = VK_STRUCTURE_TYPE_PRESENT_ID_KHR, .swapchainCount = 1,
			       .pPresentIds = &id };

	if (v->has_present_wait)
		pi.pNext = &pid;
#endif
	e = vkQueuePresentKHR(v->queue, &pi);
	/* a window that changed: the next acquire makes a new swapchain */
	if (e != VK_SUBOPTIMAL_KHR && e != VK_ERROR_OUT_OF_DATE_KHR)
		VK_CHECK(v, e);
	return R_PASS;
}

/* Wait until the last frame is on the screen; the GPU must have finished it by then. */
static enum result win_shown(struct window *w, uint32_t frame)
{
#ifdef VK_KHR_present_wait
	struct vk *v = w->v;
	PFN_vkWaitForPresentKHR wait =
		(PFN_vkWaitForPresentKHR)vkGetDeviceProcAddr(v->dev, "vkWaitForPresentKHR");

	if (!v->has_present_wait || !wait)
		return R_PASS;
	VK_CHECK(v, wait(v->dev, w->sc, w->shown, v->timeout_ns));
	if (vkGetFenceStatus(v->dev, w->fence) == VK_NOT_READY)
		return err(v, R_MISMATCH, "frame %u was shown before the GPU finished it", frame);
#else
	(void)w, (void)frame;
#endif
	return R_PASS;
}

/* The frame reaches the screen a few refreshes later: look until it is right, or time is up. */
static enum result win_check(struct window *w, struct report *r, uint32_t frame, uint32_t iters,
			     uint32_t pos[2])
{
	struct vk *v = w->v;
	struct card c = card_of(w->w, w->h, frame, iters);
	uint8_t *got = malloc((size_t)c.w * c.h * 4);
	double t0;
	enum result e = frame_done(w);
	char what[40];

	t0 = now_ms();
	snprintf(what, sizeof(what), "frame %u, %ux%u", frame, c.w, c.h);
	if (!got)
		e = err(v, R_SETUP, "out of memory");
	while (e == R_PASS) {
		struct screen s = { 0 };
		uint32_t x = 0, y = 0, tol;
		bool found, last = now_ms() - t0 > 2000;

		if (w->pump)
			w->pump(w);
		e = screen_read(v, w->fd, &s);
		if (e == R_SKIP)
			DETAIL(r, "reading the screen needs root");
		if (e != R_PASS) {
			free(s.px);
			break;
		}
		tol = w->tol + screen_tol(s.fmt) + is_srgb(w->fmt.format);
		found = card_find(&s, &c, tol, &x, &y);
		if (!last && !(found && card_cut(&s, &c, tol, x, y, got))) {
			free(s.px);
			sleep_for_ms(20);
			continue;
		}
		if (last)
			screen_dump(v, &s);
		if (!found) {
			e = err(v, R_MISMATCH, "%s: it is not on the screen (%ux%u)", what, s.w, s.h);
			DETAIL(r, "%s: not on the screen", what);
		} else {
			int wx = 0, wy = 0;

			pos[0] = x;
			pos[1] = y;
			card_cut(&s, &c, tol, x, y, got);
			e = check_rgba_tol(v, r, what, got, c.w, c.h, tol, card_expect, &c);
			if (e == R_PASS && w->full && (x || y || c.w != s.w || c.h != s.h))
				e = err(v, R_MISMATCH, "%s: at (%u,%u), not the whole %ux%u screen", what,
					x, y, s.w, s.h);
			if (e == R_PASS && w->where && w->where(w, &wx, &wy) &&
			    (wx != (int)x || wy != (int)y))
				e = err(v, R_MISMATCH, "%s: at (%u,%u), but the window is at (%d,%d)", what,
					x, y, wx, wy);
		}
		free(s.px);
		break;
	}
	free(got);
	return e;
}

static void win_close(struct window *w)
{
	chain_free(w);
	if (w->surf)
		vkDestroySurfaceKHR(w->v->inst, w->surf, nullptr);
	w->surf = VK_NULL_HANDLE;
	if (w->close)
		w->close(w);
	w->close = nullptr;
}

/* ------------------------------------------------------------ tests */
/* An UNORM format of 8 bits per channel, or the first known one. */
static enum result pick_format(struct window *w, VkSurfaceFormatKHR *out)
{
	VkSurfaceFormatKHR f[64];
	uint32_t n = 64;

	vkGetPhysicalDeviceSurfaceFormatsKHR(w->v->phys, w->surf, &n, f);
	for (int pass = 0; pass < 2; pass++)
		for (uint32_t i = 0; i < n; i++)
			if (f[i].format == VK_FORMAT_B8G8R8A8_UNORM || (pass && known(f[i].format))) {
				*out = f[i];
				return R_PASS;
			}
	return err(w->v, R_SETUP, "no known surface format among %u", n);
}

/* Frames on an open surface, 1 in every `every` checked. */
static enum result win_run(struct window *w, struct report *r, uint32_t frames, uint32_t every,
			   uint32_t iters, bool resize, double *fps, uint32_t pos[2])
{
	enum result e = chain_create(w);
	double busy = 0;

	for (uint32_t f = 0; e == R_PASS && f < frames; f++) {
		double t;

		/* halfway, another size: the swapchain has to follow */
		if (resize && f == frames / 2 && f) {
			w->resize(w, w->w * 5 / 4 + 1, w->h * 7 / 8 + 1);
			chain_free(w);
			CHECK(chain_create(w));
		}
		if (w->pump)
			w->pump(w);
		if (w->closed)
			return err(w->v, R_SETUP, "the window was closed");
		t = now_ms();
		e = win_frame(w, f, iters);
		busy += now_ms() - t;
		r->frames++;
		if (e == R_PASS && (f % every == 0 || f + 1 == frames)) {
			t = now_ms();
			e = win_shown(w, f);
			busy += now_ms() - t;
			if (e == R_PASS)
				e = win_check(w, r, f, iters, pos);
		}
	}
	*fps = frames * 1000.0 / (busy > 0 ? busy : 1);
	return e;
}

static enum result disp_run(struct vk *v, const struct opts *o, struct report *r, uint32_t frames,
			    uint32_t every, uint32_t iters)
{
	struct window w = { .v = v, .fd = screen_open(), .full = true, .mode = VK_PRESENT_MODE_FIFO_KHR };
	struct disp d = { 0 };
	VkSurfaceFormatKHR f;
	uint32_t pos[2], m = 0;
	double fps = 0;
	enum result e = disp_open(&w, &d, r);

	if (e == R_PASS)
		e = disp_surface(&w, &d, m = disp_mode(&d, o));
	if (e == R_PASS)
		e = pick_format(&w, &f);
	if (e == R_PASS)
		e = win_setup(&w, f);
	if (e == R_PASS)
		e = win_run(&w, r, frames, every, iters, false, &fps, pos);
	if (e == R_PASS)
		DETAIL(r, "%ux%u@%u, %u frames, %.1f frames/s%s", w.w, w.h,
		       (d.m[m].parameters.refreshRate + 500) / 1000, r->frames, fps,
		       v->has_present_wait ? "" : ", no present wait");
	win_close(&w);
	close(w.fd);
	return e;
}

static enum result t_swap(struct vk *v, const struct opts *o, struct report *r)
{
	uint32_t frames = OPT(o->frames, 60);

	return disp_run(v, o, r, frames, frames > 8 ? frames / 8 : 1, OPT(o->iters, 1));
}

static enum result t_heavy(struct vk *v, const struct opts *o, struct report *r)
{
	return disp_run(v, o, r, OPT(o->frames, 16), 1, OPT(o->iters, 50));
}

/* Up to 5 resolutions, first the widths that are not a multiple of 64. */
static enum result t_modes(struct vk *v, const struct opts *o, struct report *r)
{
	struct window w = { .v = v, .fd = screen_open(), .full = true, .mode = VK_PRESENT_MODE_FIFO_KHR };
	struct disp d = { 0 };
	uint32_t max = OPT(o->frames, 5), n = 0, pos[2];
	VkExtent2D done[32];
	size_t len = 0;
	double fps;
	enum result e = disp_open(&w, &d, r);

	max = max < 32 ? max : 32;
	for (int pass = 0; pass < 2; pass++)
		for (uint32_t i = 0; i < d.n && n < max && e == R_PASS; i++) {
			VkExtent2D x = d.m[i].parameters.visibleRegion;
			bool seen = (x.width % 64 == 0) != (pass == 1);
			VkSurfaceFormatKHR f;

			for (uint32_t j = 0; j < n; j++)
				seen |= done[j].width == x.width && done[j].height == x.height;
			if (seen)
				continue;
			done[n++] = x;
			e = disp_surface(&w, &d, i);
			if (e == R_PASS && !w.pipe) {
				e = pick_format(&w, &f);
				if (e == R_PASS)
					e = win_setup(&w, f);
			}
			if (e == R_PASS)
				e = win_run(&w, r, 3, 1, 1, false, &fps, pos);
			win_close(&w);
			if (e == R_PASS && len < sizeof(r->detail))
				len += (size_t)snprintf(r->detail + len, sizeof(r->detail) - len, "%s%ux%u",
							len ? ", " : "", x.width, x.height);
		}
	close(w.fd);
	return e;
}

/* Every surface format and present mode the display offers. */
static enum result t_formats(struct vk *v, const struct opts *o, struct report *r)
{
	struct window w = { .v = v, .fd = screen_open(), .full = true };
	struct disp d = { 0 };
	VkSurfaceFormatKHR f[64];
	VkPresentModeKHR pm[8];
	uint32_t nf = 64, npm = 8, pos[2], shown = 0;
	double fps;
	enum result e = disp_open(&w, &d, r);

	if (e == R_PASS)
		e = disp_surface(&w, &d, disp_mode(&d, o));
	if (e == R_PASS) {
		vkGetPhysicalDeviceSurfaceFormatsKHR(v->phys, w.surf, &nf, f);
		vkGetPhysicalDeviceSurfacePresentModesKHR(v->phys, w.surf, &npm, pm);
	}
	for (uint32_t i = 0; i < nf && e == R_PASS; i++) {
		if (!known(f[i].format))
			continue;
		e = win_setup(&w, f[i]);
		for (uint32_t j = 0; j < npm && e == R_PASS; j++) {
			w.mode = pm[j];
			e = win_run(&w, r, 3, 1, 1, false, &fps, pos);
			chain_free(&w);
			LOG(v, e == R_PASS ? 1 : 0, "testGpuFwVulkan: format %d, present mode %d: %s\n",
			    (int)f[i].format, (int)pm[j], result_name(e));
		}
		shown++;
	}
	if (e == R_PASS) {
		DETAIL(r, "%u of %u formats, %u present modes", shown, nf, npm);
		if (!shown)
			e = R_SKIP;
	}
	win_close(&w);
	close(w.fd);
	return e;
}

typedef enum result (*open_fn)(struct window *w, struct report *r);

[[maybe_unused]]
static enum result win_test(struct vk *v, const struct opts *o, struct report *r, open_fn open_it,
			    bool full)
{
	struct window w = {
		.v = v, .fd = screen_open(), .full = full, .w = OPT(o->width, 800),
		.h = OPT(o->height, 600), .mode = VK_PRESENT_MODE_FIFO_KHR,
	};
	uint32_t frames = OPT(o->frames, 60), pos[2] = { 0 }, w0, h0;
	VkSurfaceFormatKHR f;
	double fps = 0;
	enum result e = open_it(&w, r);

	w0 = w.w;
	h0 = w.h;
	if (e == R_PASS && !full && w.maximized) {
		DETAIL(r, "%s makes every window fill the screen", w.name);
		e = R_SKIP;
	}
	if (e == R_PASS)
		e = pick_format(&w, &f);
	if (e == R_PASS)
		e = win_setup(&w, f);
	if (e == R_PASS)
		e = win_run(&w, r, frames, frames > 8 ? frames / 8 : 1, OPT(o->iters, 1), !full, &fps, pos);
	if (e == R_PASS && full)
		DETAIL(r, "%s, %ux%u, %u frames, %.1f frames/s", w.name, w.w, w.h, r->frames, fps);
	else if (e == R_PASS)
		DETAIL(r, "%s, %ux%u then %ux%u at (%u,%u), %u frames, %.1f frames/s", w.name, w0, h0, w.w,
		       w.h, pos[0], pos[1], r->frames, fps);
	win_close(&w);
	close(w.fd);
	return e;
}

#ifdef HAVE_WAYLAND
static enum result t_way_full(struct vk *v, const struct opts *o, struct report *r)
{
	return win_test(v, o, r, way_open, true);
}

static enum result t_way_win(struct vk *v, const struct opts *o, struct report *r)
{
	return win_test(v, o, r, way_open, false);
}
#endif
#ifdef HAVE_X11
static enum result t_x11_full(struct vk *v, const struct opts *o, struct report *r)
{
	return win_test(v, o, r, x_open, true);
}

static enum result t_x11_win(struct vk *v, const struct opts *o, struct report *r)
{
	return win_test(v, o, r, x_open, false);
}
#endif

/* Run it on a device made with the extensions of that window system. */
static enum result on(const struct vk *v, const struct opts *o, struct report *r, const char *ext,
		      test_fn fn)
{
	struct opts w = *o;
	struct vk v2;
	enum result e;

	if (!fn) {
		DETAIL(r, "built without this window system");
		return R_SKIP;
	}
	w.wsi = ext;
	e = vk_init(&v2, &w);
	v2.test = v->test;
	if (e == R_PASS)
		e = fn(&v2, &w, r);
	vk_fini(&v2);
	return e;
}

#define TEST(fn, ext, body)                                                             \
	enum result fn(struct vk *v, const struct opts *o, struct report *r)            \
	{                                                                               \
		return on(v, o, r, ext, body);                                          \
	}

TEST(test_present_swap, "VK_KHR_display", t_swap)
TEST(test_present_heavy, "VK_KHR_display", t_heavy)
TEST(test_present_modes, "VK_KHR_display", t_modes)
TEST(test_present_formats, "VK_KHR_display", t_formats)
#ifdef HAVE_WAYLAND
TEST(test_wayland_full, "VK_KHR_wayland_surface", t_way_full)
TEST(test_wayland_window, "VK_KHR_wayland_surface", t_way_win)
#else
TEST(test_wayland_full, "", nullptr)
TEST(test_wayland_window, "", nullptr)
#endif
#ifdef HAVE_X11
TEST(test_x11_full, "VK_KHR_xlib_surface", t_x11_full)
TEST(test_x11_window, "VK_KHR_xlib_surface", t_x11_win)
#else
TEST(test_x11_full, "", nullptr)
TEST(test_x11_window, "", nullptr)
#endif
