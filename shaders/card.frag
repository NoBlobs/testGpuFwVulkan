// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Thalles Campagnani
// The test card of the present and desktop groups; card_expect() in src/screen.c is its twin.
#version 450
layout(push_constant) uniform pc {
	uint w, h, frame, iters;
	uint bar;       // left edge of the moving bar
	uint srgb;      // the target encodes: hand it linear values
};
layout(location = 0) out vec4 o;
void main()
{
	uint x = uint(gl_FragCoord.x), y = uint(gl_FragCoord.y);
	uint n = (x + y * 4096u) ^ frame;
	for (uint i = 0u; i < iters; i++)
		n = n * 1664525u + 1013904223u;
	uvec3 c = uvec3(x & 255u, y & 255u,
			((((x >> 6) ^ (y >> 6)) & 1u) << 7) | ((n >> 16) & 63u));
	if (x - bar < 16u)
		c = uvec3(255u, 128u, 0u);
	if (x == y || w - 1u - x == y)
		c = uvec3(0u, 255u, 255u);
	if (x == 0u || y == 0u || x == w - 1u || y == h - 1u)
		c = uvec3(255u);
	vec3 v = vec3(c) / 255.0;
	if (srgb != 0u)
		v = mix(v / 12.92, pow((v + 0.055) / 1.055, vec3(2.4)), greaterThan(v, vec3(0.04045)));
	o = vec4(v, 1.0);
}
