// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Thalles Campagnani
// Every channel of the texel under the pixel, plus one.
#version 450
layout(set = 0, binding = 0) uniform usampler2D tex;
layout(location = 0) out uvec4 o;

void main()
{
	o = (texelFetch(tex, ivec2(gl_FragCoord.xy), 0) + 1u) & 255u;
}
