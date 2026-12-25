// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Thalles Campagnani
// A rectangle whose vertices read the word that seen0.frag writes: non-zero
// only if fragments of this render pass ran before these vertices.
#version 450
layout(std430, set = 0, binding = 0) coherent readonly buffer B { uint data[]; } b;
layout(push_constant) uniform PC { vec4 rect; uint color; float z; } pc;
layout(location = 0) flat out uint v_seen;

void main()
{
	const uvec2 c[6] = uvec2[](uvec2(0, 0), uvec2(1, 0), uvec2(0, 1),
				   uvec2(1, 0), uvec2(1, 1), uvec2(0, 1));
	uvec2 k = c[gl_VertexIndex];
	gl_Position = vec4(k.x == 0u ? pc.rect.x : pc.rect.z, k.y == 0u ? pc.rect.y : pc.rect.w,
			   pc.z, 1.0);
	v_seen = b.data[0];
}
