// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Thalles Campagnani
// The sum of the 15 varyings of vary.vert, as k/255 (t_overlap.c adds the same).
#version 450
layout(location = 0) in vec4 a[15];
layout(location = 0) out vec4 o;

void main()
{
	vec4 s = vec4(0.0);
	for (int i = 0; i < 15; i++)
		s += a[i];
	o = s / 255.0;
}
