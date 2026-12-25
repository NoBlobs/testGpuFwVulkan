// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Thalles Campagnani
// Controlled lockup in the geometry phase: spins while the storage buffer's
// first word is 1 (it always is).
#version 450
layout(std430, set = 0, binding = 0) coherent readonly buffer B { uint data[]; } b;
layout(push_constant) uniform PC { uint index; } pc;

void main()
{
	uint x = pc.index;
	while (b.data[0] == 1u)
		x += 1u;
	vec2 p = vec2((gl_VertexIndex & 1) * 4 - 1, (gl_VertexIndex >> 1) * 4 - 1);
	gl_Position = vec4(p, float(x & 1u) * 0.5, 1.0);
}
