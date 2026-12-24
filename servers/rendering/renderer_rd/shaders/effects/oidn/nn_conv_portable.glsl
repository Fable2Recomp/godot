/**************************************************************************/
/*  nn_conv_portable.glsl                                                 */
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

#extension GL_EXT_control_flow_attributes : require

#include "nn_tensor_inc.glsl"

// 3x3 convolution with zero padding, bias and ReLU, for devices without cooperative matrices.
// One invocation computes 2x2 pixels and 16 output channels. The gl_GlobalInvocationID.z selects the output channels.

#define MODE_PLAIN 0
#define MODE_POOL 1 // 2x2 max pool on the output.
#define MODE_UPSAMPLE 2 // Source A is upsampled 2x and source B is appended to it.

layout(local_size_x = 8, local_size_y = 4, local_size_z = 1) in;

// All channel counts are multiples of 16.
layout(constant_id = 0) const int CHANNELS_A = 32;
layout(constant_id = 1) const int CHANNELS_B = 0;
layout(constant_id = 2) const int CHANNELS_OUT = 32;
layout(constant_id = 3) const int MODE = MODE_PLAIN;

const int CHANNELS_IN = CHANNELS_A + CHANNELS_B;

layout(set = 0, binding = 0, std430) buffer Arena {
	NN_VEC4 data[];
}
arena;

layout(set = 0, binding = 1, std430) readonly buffer Weights {
	NN_VEC4 data[];
}
weights;

layout(push_constant, std430) uniform Params {
	int width; // Size before pooling.
	int height;
	int source_a; // Tensor offsets, in groups of four channels.
	int source_b;
	int dest;
	int weights_offset; // In half floats, [out / 16][kernel y][kernel x][in][16].
	int bias_offset; // In half floats, 256 for every 16 output channels, of which 16 are used.
	int pad;
}
params;

void main() {
	ivec2 pos = ivec2(gl_GlobalInvocationID.xy) * 2;
	if (pos.x >= params.width || pos.y >= params.height) {
		return;
	}
	int out_block = int(gl_GlobalInvocationID.z);

	vec4 sums[16]; // [output channels / 4][pixel]
	[[unroll]] for (int v = 0; v < 4; v++) {
		vec4 bias = nn_unpack(weights.data[(params.bias_offset + out_block * 256) / 4 + v]);
		[[unroll]] for (int i = 0; i < 4; i++) {
			sums[v * 4 + i] = bias;
		}
	}

	// The kernel around 2x2 pixels covers 4x4 pixels of the source. Only rows can fall outside of the tensor.
	bvec4 row_valid;
	int row_a[4];
	int row_b[4];
	[[unroll]] for (int j = 0; j < 4; j++) {
		int y = pos.y + j - 1;
		row_valid[j] = y >= 0 && y < params.height;
		y = clamp(y, 0, params.height - 1);
		if (MODE == MODE_UPSAMPLE) {
			row_a[j] = params.source_a + (y >> 1) * ((params.width >> 1) + 1) * (CHANNELS_A / 4);
		} else {
			row_a[j] = params.source_a + y * (params.width + 1) * (CHANNELS_A / 4);
		}
		row_b[j] = params.source_b + y * (params.width + 1) * (CHANNELS_B / 4);
	}
	ivec4 x = pos.x + ivec4(-1, 0, 1, 2);
	ivec4 column_a = (MODE == MODE_UPSAMPLE ? x >> 1 : x) * (CHANNELS_A / 4);
	ivec4 column_b = x * (CHANNELS_B / 4);

	int weights_base = (params.weights_offset + out_block * 9 * CHANNELS_IN * 16) / 4;

	[[dont_unroll]] for (int k = 0; k < CHANNELS_IN / 4; k++) {
		vec4 source[16];
		[[unroll]] for (int j = 0; j < 4; j++) {
			[[unroll]] for (int i = 0; i < 4; i++) {
				vec4 value = vec4(0.0);
				if (row_valid[j]) {
					if (k < CHANNELS_A / 4) {
						value = nn_unpack(arena.data[row_a[j] + column_a[i] + k]);
					} else {
						value = nn_unpack(arena.data[row_b[j] + column_b[i] + k - CHANNELS_A / 4]);
					}
				}
				source[j * 4 + i] = value;
			}
		}

		[[unroll]] for (int e = 0; e < 9; e++) {
			int w = weights_base + (e * CHANNELS_IN + k * 4) * 4;
			[[unroll]] for (int v = 0; v < 4; v++) {
				vec4 w0 = nn_unpack(weights.data[w + v]);
				vec4 w1 = nn_unpack(weights.data[w + 4 + v]);
				vec4 w2 = nn_unpack(weights.data[w + 8 + v]);
				vec4 w3 = nn_unpack(weights.data[w + 12 + v]);
				[[unroll]] for (int i = 0; i < 4; i++) {
					vec4 value = source[(e / 3 + (i >> 1)) * 4 + e % 3 + (i & 1)];
					vec4 sum = sums[v * 4 + i];
					sum = fma(w3, value.wwww, sum);
					sum = fma(w2, value.zzzz, sum);
					sum = fma(w1, value.yyyy, sum);
					sum = fma(w0, value.xxxx, sum);
					sums[v * 4 + i] = sum;
				}
			}
		}
	}

	[[unroll]] for (int v = 0; v < 4; v++) {
		int dest = params.dest + out_block * 4 + v;
		if (MODE == MODE_POOL) {
			int row = (pos.y >> 1) * ((params.width >> 1) + 1);
			vec4 value = max(max(sums[v * 4], sums[v * 4 + 1]), max(sums[v * 4 + 2], sums[v * 4 + 3]));
			arena.data[dest + (row + (pos.x >> 1)) * (CHANNELS_OUT / 4)] = nn_pack(max(value, vec4(0.0)));
			if (pos.x + 2 >= params.width) {
				arena.data[dest + (row + (params.width >> 1)) * (CHANNELS_OUT / 4)] = nn_pack(vec4(0.0));
			}
		} else {
			[[unroll]] for (int j = 0; j < 2; j++) {
				if (pos.y + j < params.height) {
					int row = (pos.y + j) * (params.width + 1);
					[[unroll]] for (int i = 0; i < 2; i++) {
						if (pos.x + i < params.width) {
							arena.data[dest + (row + pos.x + i) * (CHANNELS_OUT / 4)] = nn_pack(max(sums[v * 4 + j * 2 + i], vec4(0.0)));
						}
					}
					if (pos.x + 2 >= params.width) {
						arena.data[dest + (row + params.width) * (CHANNELS_OUT / 4)] = nn_pack(vec4(0.0));
					}
				}
			}
		}
		if (pos == ivec2(0)) {
			arena.data[dest - CHANNELS_OUT / 4] = nn_pack(vec4(0.0));
		}
	}
}
