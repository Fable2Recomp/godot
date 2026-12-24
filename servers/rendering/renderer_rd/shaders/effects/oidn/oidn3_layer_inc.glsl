/**************************************************************************/
/*  oidn3_layer_inc.glsl                                                  */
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

// What the layers of the OIDN 3 network share. Include this before any declaration, because it enables extensions.
//
// Tensors have the layout of nn_tensor_inc.glsl and all offsets count groups of four channels. Activations are whole
// numbers from 0 to 255 and weights from -128 to 127. Both are exact in half floats, and so are their sums in 32 bit floats.

#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require

// One workgroup is one full subgroup. LOCAL_SIZE must equal the subgroup size, and the pipeline must require full subgroups.
#ifndef LOCAL_SIZE
#define LOCAL_SIZE 32
#endif

layout(local_size_x = LOCAL_SIZE, local_size_y = 1, local_size_z = 1) in;

// Channel counts are multiples of 16.
layout(constant_id = 0) const int CHANNELS_IN = 128;
layout(constant_id = 1) const int CHANNELS_HIDDEN = 0;
layout(constant_id = 2) const int CHANNELS_OUT = 128;
layout(constant_id = 3) const int MODE = 0;
// A shape from the list that the device reports, with float16 A and B and float32 C and result.
// M must be 4, 8 or 16, and so must N and K.
layout(constant_id = 4) const int MATRIX_M = 16;
layout(constant_id = 5) const int MATRIX_N = 16;
layout(constant_id = 6) const int MATRIX_K = 16;

layout(set = 0, binding = 0, std430) buffer Arena {
	f16vec4 data[];
}
arena;

layout(set = 0, binding = 1, std430) readonly buffer Weights {
	f16vec4 data[];
}
weights;

layout(push_constant, std430) uniform Params {
	int width; // Size of the source.
	int height;
	int source;
	int dest;
	int hidden_weights; // Weights are [out / 16][kernel y][kernel x][in][16].
	int hidden_scale; // Scales of all output channels, followed by their biases, both as 32 bit floats.
	int out_weights;
	int out_scale;
	float residual_scale;
	int dest_channels; // Without padding. Only used for features.
	int pad0;
	int pad1;
}
params;

#define SumMatrix coopmat<float, gl_ScopeSubgroup, MATRIX_M, MATRIX_N, gl_MatrixUseAccumulator>
#define SourceMatrix coopmat<float16_t, gl_ScopeSubgroup, MATRIX_M, MATRIX_K, gl_MatrixUseA>
#define WeightMatrix coopmat<float16_t, gl_ScopeSubgroup, MATRIX_K, MATRIX_N, gl_MatrixUseB>

// Reads four 32 bit floats, each stored in two half floats.
vec4 load_floats(int p_offset) {
	f16vec4 a = weights.data[p_offset];
	f16vec4 b = weights.data[p_offset + 1];
	return uintBitsToFloat(uvec4(packFloat2x16(a.xy), packFloat2x16(a.zw), packFloat2x16(b.xy), packFloat2x16(b.zw)));
}

// Applies the scale and bias of four output channels, starting at a multiple of four.
vec4 scale_sums(vec4 p_sums, int p_scale_offset, int p_channel_count, int p_channel) {
	vec4 scale = load_floats(p_scale_offset + p_channel / 2);
	vec4 bias = load_floats(p_scale_offset + (p_channel_count + p_channel) / 2);
	return p_sums * scale + bias;
}

vec4 quantize(vec4 p_value) {
	return clamp(roundEven(p_value), 0.0, 255.0);
}

// Writes the zero pixels of the destination that surround a row.
void clear_padding(int p_dest_width, int p_dest_y, bool p_is_row_end) {
	int pixel_size = CHANNELS_OUT / 4;
	for (int i = int(gl_LocalInvocationID.x); i < pixel_size; i += LOCAL_SIZE) {
		if (p_is_row_end) {
			arena.data[params.dest + (p_dest_y * (p_dest_width + 1) + p_dest_width) * pixel_size + i] = f16vec4(0.0);
		}
		if (gl_WorkGroupID.xy == uvec2(0)) {
			arena.data[params.dest - pixel_size + i] = f16vec4(0.0);
		}
	}
}
