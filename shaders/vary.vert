// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Thalles Campagnani
// A full-screen triangle with 15 vec4 varyings (60 components, the most every
// Vulkan device takes besides gl_Position), each constant over the triangle.
#version 450
layout(push_constant) uniform PC { uint color; uint iters; uint seed; } pc;
layout(location = 0) out vec4 a[15];

void main()
{
	vec2 p = vec2((gl_VertexIndex & 1) * 4 - 1, (gl_VertexIndex >> 1) * 4 - 1);
	gl_Position = vec4(p, 0.0, 1.0);
	for (uint i = 0u; i < 15u; i++)
		a[i] = vec4((pc.seed + i) & 7u, (pc.seed + 3u * i) & 7u, i & 7u, 1.0);
}
