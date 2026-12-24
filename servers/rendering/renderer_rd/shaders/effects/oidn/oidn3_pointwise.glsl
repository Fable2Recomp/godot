/**************************************************************************/
/*  oidn3_pointwise.glsl                                                  */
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

// Derived from Intel Open Image Denoise 3.0.0-alpha (devices/sycl/sycl_conv_block.h and sycl_common.h).
// Copyright 2022 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
// Changed for Godot: rewritten for GLSL cooperative matrices.

#[compute]

#version 450

#VERSION_DEFINES

#include "oidn3_layer_inc.glsl"

// One or two 1x1 convolutions. With CHANNELS_HIDDEN the first one expands the source, with ReLU, and the second one reads
// that. The hidden channels are never stored: each group of 16 is added to all outputs as soon as it is complete.
// A workgroup computes MATRIX_M pixels and all output channels. Rows are not checked, so the dispatch must be exact.

#define MODE_PLAIN 0 // ReLU. With hidden channels, the scaled source is added first.
#define MODE_POOL 1 // The same, followed by 2x2 max pool. The workgroup computes two rows.
#define MODE_FEATURES 2 // No ReLU. The output has no padding and is rounded to E3M4 floating point numbers.

const int BLOCKS_IN = CHANNELS_IN / MATRIX_K;
const int BLOCKS_OUT = CHANNELS_OUT / MATRIX_N;

// Kept small, because it limits how many workgroups run at the same time.
shared float scratch[MATRIX_M * 16];
shared float16_t half_scratch[MATRIX_M * 16];

// Position of a matrix row. Four pixels that are pooled into one are neighbors in the matrix.
ivec2 get_pixel(int p_row) {
	ivec2 group = ivec2(gl_WorkGroupID.xy);
	if (MODE == MODE_POOL) {
		return ivec2(group.x * (MATRIX_M / 2) + (p_row >> 2) * 2 + (p_row & 1), group.y * 2 + ((p_row >> 1) & 1));
	}
	return ivec2(group.x * MATRIX_M + p_row, group.y);
}

int get_source_index(ivec2 p_pixel) {
	return params.source + (p_pixel.y * (params.width + 1) + p_pixel.x) * (CHANNELS_IN / 4);
}

void load_weights(out WeightMatrix r_weights, int p_offset, int p_inputs, int p_k, int p_n) {
	int index = p_offset + ((p_n * MATRIX_N / 16) * p_inputs + p_k * MATRIX_K) * 4 + (p_n * MATRIX_N) % 16 / 4;
	coopMatLoad(r_weights, weights.data, index, 4, gl_CooperativeMatrixLayoutRowMajor);
}

vec4 load_scratch(int p_index) {
	return vec4(scratch[p_index], scratch[p_index + 1], scratch[p_index + 2], scratch[p_index + 3]);
}

void store_half_scratch(int p_index, f16vec4 p_value) {
	half_scratch[p_index] = p_value.x;
	half_scratch[p_index + 1] = p_value.y;
	half_scratch[p_index + 2] = p_value.z;
	half_scratch[p_index + 3] = p_value.w;
}

// Rounds to a number with 3 exponent bits and 4 mantissa bits. The unit is its smallest step, 1/32.
vec4 round_feature(vec4 p_value) {
	vec4 magnitude = min(abs(p_value), 1984.0);
	vec4 unit = vec4(ivec4(1) << clamp(findMSB(uvec4(magnitude)) - 4, 0, 6));
	return roundEven(magnitude / unit) * unit * sign(p_value) / 32.0;
}

void main() {
	int invocation = int(gl_LocalInvocationID.x);

	SourceMatrix source[BLOCKS_IN];
	if (MODE == MODE_POOL) {
		[[unroll]] for (int c = 0; c < CHANNELS_IN; c += 16) {
			[[unroll]] for (int e = invocation; e < MATRIX_M * 4; e += LOCAL_SIZE) {
				store_half_scratch(e * 4, arena.data[get_source_index(get_pixel(e / 4)) + c / 4 + e % 4]);
			}
			barrier();
			[[unroll]] for (int k = 0; k < 16 / MATRIX_K; k++) {
				coopMatLoad(source[c / MATRIX_K + k], half_scratch, k * MATRIX_K, 16, gl_CooperativeMatrixLayoutRowMajor);
			}
			barrier();
		}
	} else {
		[[unroll]] for (int k = 0; k < BLOCKS_IN; k++) {
			coopMatLoad(source[k], arena.data, get_source_index(get_pixel(0)) + k * MATRIX_K / 4, CHANNELS_IN / 4, gl_CooperativeMatrixLayoutRowMajor);
		}
	}

	SumMatrix sums[BLOCKS_OUT];
	[[unroll]] for (int n = 0; n < BLOCKS_OUT; n++) {
		sums[n] = SumMatrix(0.0);
	}

	if (CHANNELS_HIDDEN == 0) {
		[[unroll]] for (int k = 0; k < BLOCKS_IN; k++) {
			[[unroll]] for (int n = 0; n < BLOCKS_OUT; n++) {
				WeightMatrix w;
				load_weights(w, params.out_weights, CHANNELS_IN, k, n);
				sums[n] = coopMatMulAdd(source[k], w, sums[n]);
			}
		}
	}

	[[dont_unroll]] for (int h = 0; h < CHANNELS_HIDDEN / 16; h++) {
		SumMatrix hidden_sums[16 / MATRIX_N];
		[[unroll]] for (int n = 0; n < 16 / MATRIX_N; n++) {
			hidden_sums[n] = SumMatrix(0.0);
			[[unroll]] for (int k = 0; k < BLOCKS_IN; k++) {
				WeightMatrix w;
				load_weights(w, params.hidden_weights, CHANNELS_IN, k, h * (16 / MATRIX_N) + n);
				hidden_sums[n] = coopMatMulAdd(source[k], w, hidden_sums[n]);
			}
		}
		SourceMatrix hidden[16 / MATRIX_K];
		barrier();
		[[unroll]] for (int n = 0; n < 16 / MATRIX_N; n++) {
			coopMatStore(hidden_sums[n], scratch, n * MATRIX_N, 16, gl_CooperativeMatrixLayoutRowMajor);
		}
		barrier();
		[[unroll]] for (int e = invocation; e < MATRIX_M * 4; e += LOCAL_SIZE) {
			store_half_scratch(e * 4, f16vec4(quantize(scale_sums(load_scratch(e * 4), params.hidden_scale, CHANNELS_HIDDEN, h * 16 + e % 4 * 4))));
		}
		barrier();
		[[unroll]] for (int k = 0; k < 16 / MATRIX_K; k++) {
			coopMatLoad(hidden[k], half_scratch, k * MATRIX_K, 16, gl_CooperativeMatrixLayoutRowMajor);
		}
		[[unroll]] for (int k = 0; k < 16 / MATRIX_K; k++) {
			[[unroll]] for (int n = 0; n < BLOCKS_OUT; n++) {
				WeightMatrix w;
				load_weights(w, params.out_weights, CHANNELS_HIDDEN, h * (16 / MATRIX_K) + k, n);
				sums[n] = coopMatMulAdd(hidden[k], w, sums[n]);
			}
		}
	}

	const int pooled = MODE == MODE_POOL ? 4 : 1;
	int dest_width = MODE == MODE_POOL ? params.width / 2 : params.width;
	[[unroll]] for (int n = 0; n < BLOCKS_OUT; n++) {
		barrier();
		coopMatStore(sums[n], scratch, 0, MATRIX_N, gl_CooperativeMatrixLayoutRowMajor);
		barrier();
		[[unroll]] for (int e = invocation; e < (MATRIX_M / pooled) * (MATRIX_N / 4); e += LOCAL_SIZE) {
			int channel = n * MATRIX_N + e % (MATRIX_N / 4) * 4;
			int row = e / (MATRIX_N / 4) * pooled;
			ivec2 pixel = get_pixel(row);
			if (pixel.x >= params.width || (MODE == MODE_FEATURES && channel >= params.dest_channels)) {
				continue;
			}

			vec4 value = vec4(-1e30);
			[[unroll]] for (int i = 0; i < pooled; i++) {
				vec4 pixel_value = scale_sums(load_scratch((row + i) * MATRIX_N + channel % MATRIX_N), params.out_scale, CHANNELS_OUT, channel);
				if (CHANNELS_HIDDEN > 0 && MODE != MODE_FEATURES) {
					pixel_value += vec4(arena.data[get_source_index(get_pixel(row + i)) + channel / 4]) * params.residual_scale;
				}
				value = max(value, pixel_value);
			}

			if (MODE == MODE_FEATURES) {
				arena.data[params.dest + ((pixel.y * params.width + pixel.x) * params.dest_channels + channel) / 4] = f16vec4(round_feature(value));
			} else {
				pixel = MODE == MODE_POOL ? pixel / 2 : pixel;
				arena.data[params.dest + ((pixel.y * (dest_width + 1) + pixel.x) * CHANNELS_OUT + channel) / 4] = f16vec4(quantize(value));
			}
		}
	}

	if (MODE != MODE_FEATURES) {
		clear_padding(dest_width, int(gl_WorkGroupID.y), get_pixel(MATRIX_M).x >= params.width);
	}
}
