// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Thalles Campagnani
// Controlled MMU fault in the geometry phase: a vertex shader reads far beyond
// its storage buffer (no robust buffer access) and uses the value.
#version 450
layout(std430, set = 0, binding = 0) readonly buffer B { uint data[]; } b;
layout(push_constant) uniform PC { uint index; } pc;

void main()
{
	uint x = b.data[pc.index + uint(gl_VertexIndex)];
	vec2 p = vec2((gl_VertexIndex & 1) * 4 - 1, (gl_VertexIndex >> 1) * 4 - 1);
	gl_Position = vec4(p, float(x & 1u) * 0.5, 1.0);
}
