// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Thalles Campagnani
// rect.frag for 8 attachments: attachment i gets pc.color ^ (i * 0x00112233).
#version 450
layout(push_constant) uniform PC { vec4 rect; uint color; float z; } pc;
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
layout(location = 2) out vec4 o2;
layout(location = 3) out vec4 o3;
layout(location = 4) out vec4 o4;
layout(location = 5) out vec4 o5;
layout(location = 6) out vec4 o6;
layout(location = 7) out vec4 o7;

vec4 c(uint i)
{
	uint x = pc.color ^ (i * 0x00112233u);
	return vec4(uvec4(x & 255u, (x >> 8) & 255u, (x >> 16) & 255u, (x >> 24) & 255u)) / 255.0;
}

void main()
{
	o0 = c(0u); o1 = c(1u); o2 = c(2u); o3 = c(3u);
	o4 = c(4u); o5 = c(5u); o6 = c(6u); o7 = c(7u);
}
