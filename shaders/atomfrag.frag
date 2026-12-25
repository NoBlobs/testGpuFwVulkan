// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Thalles Campagnani
// color.frag's LCG, and one atomic increment per fragment.
#version 450
layout(early_fragment_tests) in;
layout(std430, set = 0, binding = 0) buffer B { uint count; } b;
layout(push_constant) uniform PC { uint color; uint iters; uint seed; } pc;
layout(location = 0) out vec4 o;

void main()
{
	uint x = pc.seed + uint(gl_FragCoord.x) + uint(gl_FragCoord.y) * 65536u;
	for (uint i = 0u; i < pc.iters; i++)
		x = x * 1664525u + 1013904223u;
	atomicAdd(b.count, 1u);
	x |= 0xFF000000u;
	o = vec4(uvec4(x & 255u, (x >> 8) & 255u, (x >> 16) & 255u, (x >> 24) & 255u)) / 255.0;
}
