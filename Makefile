# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Thalles Campagnani
#
# testGpuFwVulkan: GNU C23, built with GCC. Any CPU architecture: override CC (and
# PKG_CONFIG / CFLAGS / LDFLAGS) to cross-compile against a sysroot with
# libvulkan, e.g.  make CC=riscv64-linux-gnu-gcc PKG_CONFIG=riscv64-linux-gnu-pkg-config

ifeq ($(origin CC),default)
CC         := gcc
endif
PKG_CONFIG ?= pkg-config
GLSLANG    ?= glslangValidator
BUILD      ?= build

VK_CFLAGS := $(shell $(PKG_CONFIG) --cflags vulkan 2>/dev/null)
VK_LIBS   := $(shell $(PKG_CONFIG) --libs vulkan 2>/dev/null || echo -lvulkan)

CFLAGS  ?= -O2 -g
CFLAGS  += -std=gnu23 -Wall -Wextra -Werror -Wshadow -Wformat=2 -I$(BUILD) -Isrc $(VK_CFLAGS)
LDFLAGS ?=
LDLIBS  += $(VK_LIBS) -lpthread -lm

# Wayland and X11 windows (the desktop group) only where their headers are installed
SCANNER ?= wayland-scanner
WAYLAND ?= $(shell $(PKG_CONFIG) --exists wayland-client wayland-protocols 2>/dev/null && command -v $(SCANNER) >/dev/null && echo 1)
X11     ?= $(shell $(PKG_CONFIG) --exists x11 2>/dev/null && echo 1)
ifeq ($(WAYLAND),1)
XDG     := $(shell $(PKG_CONFIG) --variable=pkgdatadir wayland-protocols)/stable/xdg-shell/xdg-shell.xml
WIN_DEP := $(BUILD)/xdg-shell.h
WIN_OBJ := $(BUILD)/xdg-shell.o
CFLAGS  += -DHAVE_WAYLAND $(shell $(PKG_CONFIG) --cflags wayland-client)
LDLIBS  += $(shell $(PKG_CONFIG) --libs wayland-client)
endif
ifeq ($(X11),1)
CFLAGS  += -DHAVE_X11 $(shell $(PKG_CONFIG) --cflags x11)
LDLIBS  += $(shell $(PKG_CONFIG) --libs x11)
endif

SRCS    := $(wildcard src/*.c)
OBJS    := $(SRCS:src/%.c=$(BUILD)/%.o)
SHADERS := $(wildcard shaders/*.vert shaders/*.frag shaders/*.comp)
SPV_H   := $(SHADERS:shaders/%=$(BUILD)/%.h)

all: $(BUILD)/testGpuFwVulkan

$(BUILD)/testGpuFwVulkan: $(OBJS) $(WIN_OBJ)
	$(CC) $(LDFLAGS) -o $@ $^ $(LDLIBS)

# Shaders target SPIR-V 1.0 (Vulkan 1.0), so nothing raises the required
# version; only the ones listed here need SPIR-V 1.3 (Vulkan 1.1), and their
# tests run only on 1.1 devices.
SPV13 := sub.comp bda.comp

# shaders are embedded as uint32_t arrays: no shader compiler on the target
$(BUILD)/%.h: shaders/% | $(BUILD)
	$(GLSLANG) -V --target-env $(if $(filter $*,$(SPV13)),vulkan1.1,vulkan1.0) --quiet --vn spv_$(subst .,_,$*) -o $@.tmp $<
	sed 's/^const uint32_t/static const uint32_t/' $@.tmp > $@ && rm -f $@.tmp

$(BUILD)/%.o: src/%.c $(wildcard src/*.h) $(SPV_H) $(WIN_DEP) | $(BUILD)
	$(CC) $(CFLAGS) -c -o $@ $<

$(BUILD)/xdg-shell.h: $(XDG) | $(BUILD)
	$(SCANNER) client-header $< $@

$(BUILD)/xdg-shell.c: $(XDG) | $(BUILD)
	$(SCANNER) private-code $< $@

$(BUILD)/xdg-shell.o: $(BUILD)/xdg-shell.c
	$(CC) -O2 $(shell $(PKG_CONFIG) --cflags wayland-client 2>/dev/null) -c -o $@ $<

$(BUILD):
	mkdir -p $@

clean:
	rm -rf $(BUILD)

.PHONY: all clean
