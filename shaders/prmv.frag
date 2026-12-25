// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Thalles Campagnani
// grid.frag for multiview: view i uses the seed pc.seed + i * 0x01000193.
#version 450
#extension GL_EXT_multiview : require
layout(push_constant) uniform PC { uint cells; uint layers; uint seed; uint depth; } pc;
layout(location = 0) flat in uint v_cell;
layout(location = 1) flat in uint v_layer;
layout(location = 0) out vec4 o;

void main()
{
	uint h = (v_cell * 2654435761u) ^ (v_layer * 40503u + 0x9E3779B9u) ^
		 (pc.seed + uint(gl_ViewIndex) * 0x01000193u);
	h ^= h >> 15;
	o = vec4(uvec4(h & 255u, (h >> 8) & 255u, (h >> 16) & 255u, 255u)) / 255.0;
}
