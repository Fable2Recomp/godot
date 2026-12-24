/**************************************************************************/
/*  nn_conv_coopmat.glsl                                                  */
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
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require

// 3x3 convolution with zero padding, bias and ReLU. The memory layout is described in nn_tensor_inc.glsl.
// One workgroup is one full subgroup and computes MATRIX_M pixels of a row and all output channels.
// LOCAL_SIZE must equal the subgroup size, and the pipeline must require full subgroups.
// The width must be at least MATRIX_M, or twice that with MODE_UPSAMPLE. Rows are not checked, so the dispatch must be exact.

#define MODE_PLAIN 0
#define MODE_POOL 1 // 2x2 max pool on the output. The workgroup computes two rows.
#define MODE_UPSAMPLE 2 // Source A is upsampled 2x and source B is appended to it. The workgroup computes every other pixel.

#ifndef LOCAL_SIZE
#define LOCAL_SIZE 32
#endif

layout(local_size_x = LOCAL_SIZE, local_size_y = 1, local_size_z = 1) in;

// All channel counts are multiples of 16.
layout(constant_id = 0) const int CHANNELS_A = 32;
layout(constant_id = 1) const int CHANNELS_B = 0;
layout(constant_id = 2) const int CHANNELS_OUT = 32;
layout(constant_id = 3) const int MODE = MODE_PLAIN;
// A shape from the list that the device reports, with float16 A and B and float32 C and result.
// M must be 2, 4, 8 or 16. N and K must be 4, 8 or 16, because the buffers are read in groups of four channels.
layout(constant_id = 4) const int MATRIX_M = 16;
layout(constant_id = 5) const int MATRIX_N = 16;
layout(constant_id = 6) const int MATRIX_K = 16;

const int CHANNELS_IN = CHANNELS_A + CHANNELS_B;
const int BLOCKS_IN = CHANNELS_IN / MATRIX_K;
const int BLOCKS_OUT = CHANNELS_OUT / MATRIX_N;
const int ROWS = MODE == MODE_POOL ? 2 : 1;

// Unrolling the loop over the input channels is about 10 % faster, but the pipelines take twice as long to compile.
#ifdef ROLLED_CHANNEL_LOOP
#define CHANNEL_LOOP [[dont_unroll]]
#else
#define CHANNEL_LOOP [[unroll]]
#endif

layout(set = 0, binding = 0, std430) buffer Arena {
	f16vec4 data[];
}
arena;

layout(set = 0, binding = 1, std430) readonly buffer Weights {
	f16vec4 data[];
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

#define SumMatrix coopmat<float, gl_ScopeSubgroup, MATRIX_M, MATRIX_N, gl_MatrixUseAccumulator>
#define SourceMatrix coopmat<float16_t, gl_ScopeSubgroup, MATRIX_M, MATRIX_K, gl_MatrixUseA>
#define WeightMatrix coopmat<float16_t, gl_ScopeSubgroup, MATRIX_K, MATRIX_N, gl_MatrixUseB>

shared float scratch[2 * 16 * 16];

void main() {
	int invocation = int(gl_LocalInvocationID.x);
	int group = int(gl_WorkGroupID.x);
	int y = int(gl_WorkGroupID.y) * ROWS;

	// The last group of a row moves left to stay inside of the image. Pixels before `first` belong to its neighbor.
	int step = 1;
	int first = group * MATRIX_M;
	int x = min(first, params.width - MATRIX_M);
	if (MODE == MODE_UPSAMPLE) {
		// Pixels two apart are neighbors in the smaller source A.
		step = 2;
		first = (group >> 1) * 2 * MATRIX_M + (group & 1);
		x = min((group >> 1) * 2 * MATRIX_M, params.width - 2 * MATRIX_M) + (group & 1);
	}
	bool is_row_end = x + MATRIX_M * step >= params.width;

	SumMatrix sums[BLOCKS_OUT * ROWS];
	[[unroll]] for (int n = 0; n < BLOCKS_OUT; n++) {
		[[unroll]] for (int e = invocation; e < MATRIX_M * MATRIX_N; e += LOCAL_SIZE) {
			int channel = (n * MATRIX_N) % 16 + e % MATRIX_N;
			scratch[e] = float(weights.data[(params.bias_offset + (n * MATRIX_N / 16) * 256 + channel) >> 2][channel & 3]);
		}
		barrier();
		SumMatrix bias;
		coopMatLoad(bias, scratch, 0, MATRIX_N, gl_CooperativeMatrixLayoutRowMajor);
		barrier();
		[[unroll]] for (int r = 0; r < ROWS; r++) {
			sums[n * ROWS + r] = bias;
		}
	}

	// The kernel loops must stay rolled, or a large layer takes seconds to compile.
	[[dont_unroll]] for (int ky = 0; ky < 3; ky++) {
		[[dont_unroll]] for (int kx = 0; kx < 3; kx++) {
			CHANNEL_LOOP for (int k = 0; k < BLOCKS_IN; k++) {
				SourceMatrix source[ROWS];
				bool row_valid[ROWS];
				[[unroll]] for (int r = 0; r < ROWS; r++) {
					int sy = y + r + ky - 1;
					int sx = x + kx - 1;
					row_valid[r] = sy >= 0 && sy < params.height;
					sy = clamp(sy, 0, params.height - 1);
					if (k * MATRIX_K >= CHANNELS_A) {
						int index = params.source_b + ((sy * (params.width + 1) + sx) * CHANNELS_B + k * MATRIX_K - CHANNELS_A) / 4;
						coopMatLoad(source[r], arena.data, index, step * CHANNELS_B / 4, gl_CooperativeMatrixLayoutRowMajor);
					} else if (MODE == MODE_UPSAMPLE) {
						int index = params.source_a + (((sy >> 1) * ((params.width >> 1) + 1) + (sx >> 1)) * CHANNELS_A + k * MATRIX_K) / 4;
						coopMatLoad(source[r], arena.data, index, CHANNELS_A / 4, gl_CooperativeMatrixLayoutRowMajor);
					} else {
						int index = params.source_a + ((sy * (params.width + 1) + sx) * CHANNELS_A + k * MATRIX_K) / 4;
						coopMatLoad(source[r], arena.data, index, CHANNELS_A / 4, gl_CooperativeMatrixLayoutRowMajor);
					}
				}

				[[unroll]] for (int n = 0; n < BLOCKS_OUT; n++) {
					WeightMatrix w;
					int block = ((n * MATRIX_N / 16) * 3 + ky) * 3 + kx;
					int index = (params.weights_offset + (block * CHANNELS_IN + k * MATRIX_K) * 16 + (n * MATRIX_N) % 16) / 4;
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

	int dest_width = params.width / ROWS;
	int dest_row = params.dest + (y / ROWS) * (dest_width + 1) * (CHANNELS_OUT / 4);

	[[unroll]] for (int n = 0; n < BLOCKS_OUT; n++) {
		[[unroll]] for (int r = 0; r < ROWS; r++) {
			coopMatStore(sums[n * ROWS + r], scratch, r * MATRIX_M * MATRIX_N, MATRIX_N, gl_CooperativeMatrixLayoutRowMajor);
		}
		barrier();
		[[unroll]] for (int e = invocation; e < (MATRIX_M / ROWS) * (MATRIX_N / 4); e += LOCAL_SIZE) {
			int pixel = e / (MATRIX_N / 4);
			int channel = (e % (MATRIX_N / 4)) * 4;
			vec4 value = vec4(0.0);
			[[unroll]] for (int i = 0; i < ROWS * ROWS; i++) {
				int s = ((i >> 1) * MATRIX_M + pixel * ROWS + (i & 1)) * MATRIX_N + channel;
				value = max(value, vec4(scratch[s], scratch[s + 1], scratch[s + 2], scratch[s + 3]));
			}
			int dest_x = x + pixel * ROWS * step;
			if (dest_x >= first) {
				arena.data[dest_row + ((dest_x / ROWS) * CHANNELS_OUT + n * MATRIX_N + channel) / 4] = f16vec4(value);
			}
		}
		barrier();
	}

	if (is_row_end) {
		for (int i = invocation; i < CHANNELS_OUT / 4; i += LOCAL_SIZE) {
			arena.data[dest_row + dest_width * (CHANNELS_OUT / 4) + i] = f16vec4(0.0);
		}
	}
	if (gl_WorkGroupID.xy == uvec2(0)) {
		for (int i = invocation; i < CHANNELS_OUT / 4; i += LOCAL_SIZE) {
			arena.data[params.dest - CHANNELS_OUT / 4 + i] = f16vec4(0.0);
		}
	}
}
