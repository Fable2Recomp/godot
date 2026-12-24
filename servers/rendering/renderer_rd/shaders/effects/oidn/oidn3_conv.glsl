/**************************************************************************/
/*  oidn3_conv.glsl                                                       */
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

// Derived from Intel Open Image Denoise 3.0.0-alpha (devices/sycl/sycl_conv_block.h).
// Copyright 2022 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
// Changed for Godot: rewritten for GLSL cooperative matrices.

#[compute]

#version 450

#VERSION_DEFINES

#include "oidn3_layer_inc.glsl"

// 3x3 convolution with zero padding and ReLU. A workgroup computes MATRIX_M pixels of two rows and some of the output channels.
// Two rows share each block of weights, because loading these takes most of the bandwidth.

#define ROWS 2

const int GROUP_CHANNELS = CHANNELS_OUT % 64 == 0 ? 64 : 48; // The dispatch must match this.
const int BLOCKS_IN = CHANNELS_IN / MATRIX_K;
const int BLOCKS_OUT = GROUP_CHANNELS / MATRIX_N;

// Kept small, because it limits how many workgroups run at the same time.
shared float scratch[MATRIX_M * MATRIX_N];

void main() {
	int invocation = int(gl_LocalInvocationID.x);
	int y = int(gl_WorkGroupID.y) * ROWS;
	int first_channel = int(gl_WorkGroupID.z) * GROUP_CHANNELS;

	// The last group of a row moves left to stay inside of the image. Pixels before `first` belong to its neighbor.
	// Images narrower than a matrix are read past their end, but these pixels are not written.
	int first = int(gl_WorkGroupID.x) * MATRIX_M;
	int x = max(min(first, params.width - MATRIX_M), 0);

	SumMatrix sums[BLOCKS_OUT * ROWS];
	[[unroll]] for (int i = 0; i < BLOCKS_OUT * ROWS; i++) {
		sums[i] = SumMatrix(0.0);
	}

	// The kernel loops must stay rolled, or a large layer takes seconds to compile.
	[[dont_unroll]] for (int ky = 0; ky < 3; ky++) {
		[[dont_unroll]] for (int kx = 0; kx < 3; kx++) {
			[[unroll]] for (int k = 0; k < BLOCKS_IN; k++) {
				SourceMatrix source[ROWS];
				bool row_valid[ROWS];
				[[unroll]] for (int r = 0; r < ROWS; r++) {
					int source_y = y + r + ky - 1;
					row_valid[r] = source_y >= 0 && source_y < params.height;
					source_y = clamp(source_y, 0, params.height - 1);
					int index = params.source + ((source_y * (params.width + 1) + x + kx - 1) * CHANNELS_IN + k * MATRIX_K) / 4;
					coopMatLoad(source[r], arena.data, index, CHANNELS_IN / 4, gl_CooperativeMatrixLayoutRowMajor);
				}

				[[unroll]] for (int n = 0; n < BLOCKS_OUT; n++) {
					WeightMatrix w;
					int channel = first_channel + n * MATRIX_N;
					int block = ((channel / 16) * 3 + ky) * 3 + kx;
					int index = params.out_weights + (block * CHANNELS_IN + k * MATRIX_K) * 4 + (channel % 16) / 4;
					coopMatLoad(w, weights.data, index, 4, gl_CooperativeMatrixLayoutRowMajor);
					[[unroll]] for (int r = 0; r < ROWS; r++) {
						if (row_valid[r]) {
							sums[n * ROWS + r] = coopMatMulAdd(source[r], w, sums[n * ROWS + r]);
						}
					}
				}
			}
		}
	}

	[[unroll]] for (int i = 0; i < BLOCKS_OUT * ROWS; i++) {
		coopMatStore(sums[i], scratch, 0, MATRIX_N, gl_CooperativeMatrixLayoutRowMajor);
		barrier();
		[[unroll]] for (int e = invocation; e < MATRIX_M * MATRIX_N / 4; e += LOCAL_SIZE) {
			int channel = first_channel + (i / ROWS) * MATRIX_N + e % (MATRIX_N / 4) * 4;
			ivec2 dest = ivec2(x + e / (MATRIX_N / 4), y + i % ROWS);
			if (dest.x >= first && dest.x < params.width && dest.y < params.height) {
				vec4 value = vec4(scratch[e * 4], scratch[e * 4 + 1], scratch[e * 4 + 2], scratch[e * 4 + 3]);
				value = quantize(scale_sums(value, params.out_scale, CHANNELS_OUT, channel));
				arena.data[params.dest + ((dest.y * (params.width + 1) + dest.x) * CHANNELS_OUT + channel) / 4] = f16vec4(value);
			}
		}
		barrier();
	}

	if (first_channel == 0) {
		for (int r = 0; r < min(ROWS, params.height - y); r++) {
			clear_padding(params.width, y + r, x + MATRIX_M >= params.width);
		}
	}
}
