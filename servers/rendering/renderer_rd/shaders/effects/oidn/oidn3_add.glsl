/**************************************************************************/
/*  oidn3_add.glsl                                                        */
/**************************************************************************/
/*                         This file is part of:                          */
/*                             GODOT ENGINE                               */
/*                        https://godotengine.org                         */
/**************************************************************************/
/* Copyright (c) 2014-present Godot Engine contributors (see AUTHORS.md). */
/* Copyright (c) 2007-2014 Juan Linietsky, Ariel Manzur.                  */
/*                                                                        */
/* Permission is hereby granted, free of charge, to any person obtaining  */
/* a copy of this software and associated documentation files (the        */
/* "Software"), to deal in the Software without restriction, including    */
/* without limitation the rights to use, copy, modify, merge, publish,    */
/* distribute, sublicense, and/or sell copies of the Software, and to     */
/* permit persons to whom the Software is furnished to do so, subject to  */
/* the following conditions:                                              */
/*                                                                        */
/* The above copyright notice and this permission notice shall be         */
/* included in all copies or substantial portions of the Software.        */
/*                                                                        */
/* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,        */
/* EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF     */
/* MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. */
/* IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY   */
/* CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,   */
/* TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE      */
/* SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.                 */
/**************************************************************************/

#[compute]

#version 450

#VERSION_DEFINES

#include "nn_tensor_inc.glsl"

// Adds a tensor, upsampled 2x, to one of the same channel count in place. The sum is limited to 255 like all activations.

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) buffer Arena {
	NN_VEC4 data[];
}
arena;

layout(push_constant, std430) uniform Params {
	ivec2 size; // Of the destination.
	int source; // Tensor offsets, in groups of four channels.
	int dest;
	int channel_groups; // Of four channels.
	int pad0;
	int pad1;
	int pad2;
}
params;

void main() {
	ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(pos, params.size))) {
		return;
	}
	int source = params.source + ((pos.y >> 1) * ((params.size.x >> 1) + 1) + (pos.x >> 1)) * params.channel_groups;
	int dest = params.dest + (pos.y * (params.size.x + 1) + pos.x) * params.channel_groups;
	for (int i = 0; i < params.channel_groups; i++) {
		arena.data[dest + i] = nn_pack(min(nn_unpack(arena.data[dest + i]) + nn_unpack(arena.data[source + i]), 255.0));
	}
}
