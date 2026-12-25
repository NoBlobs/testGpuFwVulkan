// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Thalles Campagnani
// The last draw of the partial-render probe: reports what its vertices read.
#version 450
layout(early_fragment_tests) in;
layout(std430, set = 0, binding = 0) coherent buffer B { uint data[]; } b;
layout(location = 0) flat in uint v_seen;
layout(location = 0) out vec4 o;

void main()
{
	b.data[1] = 1u + v_seen;
	o = vec4(0.0, 1.0, 0.0, 1.0);
}
