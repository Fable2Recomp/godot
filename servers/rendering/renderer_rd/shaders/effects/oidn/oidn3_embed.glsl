// Copyright 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Changed for Godot Engine: ported from Open Image Denoise 3.0.0-alpha (devices/sycl/sycl_input_embed.h) to GLSL,
// fixed to the temporal model, and writing the zero padding of our tensor layout.

#[compute]

#version 450

#VERSION_DEFINES

#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require

#include "nn_tensor_inc.glsl"
#include "oidn3_inc.glsl"
#include "oidn_color_inc.glsl"

// All sizes are in groups of four channels.
#define INPUT_GROUPS 7 // 26 channels, padded with zeros.
#define INPUT_STRIDE 32 // Channels in the weight buffer.
#define HIDDEN_GROUPS 16
#define OUTPUT_GROUPS 8
#define DEST_GROUPS (OUTPUT_GROUPS * 4)

#define FLAG_RESET 1 // Ignore the history.

// An invocation computes two neighboring pixels of the output size, which are half of the channels of one pixel of the network.
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform sampler2D source_color;
layout(set = 0, binding = 1) uniform sampler2D source_diffuse_albedo;
layout(set = 0, binding = 2) uniform sampler2D source_specular_albedo;
layout(set = 0, binding = 3) uniform sampler2D source_normal_roughness;
layout(set = 0, binding = 4) uniform sampler2D source_motion;
layout(set = 0, binding = 5) uniform sampler2D source_disocclusion;
layout(set = 0, binding = 6) uniform sampler2D prev_output;
layout(set = 0, binding = 7) uniform sampler2D prev_hidden;

layout(set = 0, binding = 8, std430) restrict readonly buffer Exposure {
	float scale;
	float inv_scale;
}
exposure;

// An invocation writes half of the channels of a group, so this is an array of half groups.
layout(set = 0, binding = 9, std430) restrict writeonly buffer Arena {
	f16vec2 data[];
}
arena;

layout(set = 0, binding = 10, std430) restrict readonly buffer Weights {
	NN_VEC4 data[];
}
weights;

// The history textures of this frame. They carry the warped history to the later passes, which then replace it.
layout(rgba16f, set = 0, binding = 11) uniform restrict writeonly image2D dest_warped_output;
layout(rgba16f, set = 0, binding = 12) uniform restrict writeonly image2D dest_warped_hidden;

layout(push_constant, std430) uniform Params {
	ivec2 size;
	ivec2 padded_size;
	ivec2 render_size;
	vec2 jitter; // In render pixels.
	vec2 inv_scale; // Render size divided by size.
	int offset;
	int weights;
	uint flags;
	uint pad[3];
}
params;

vec4 catmull_rom(float p_t) {
	return vec4(
			p_t * (-0.5 + p_t * (1.0 - 0.5 * p_t)),
			1.0 + p_t * p_t * (-2.5 + 1.5 * p_t),
			p_t * (0.5 + p_t * (2.0 - 1.5 * p_t)),
			p_t * p_t * (-0.5 + 0.5 * p_t));
}

void warp_history(vec2 p_pos, out vec4 r_output, out vec4 r_hidden) {
	vec2 pos_floor = floor(p_pos);
	vec2 f = p_pos - pos_floor;
	vec4 weights_x = catmull_rom(f.x);
	vec4 weights_y = catmull_rom(f.y);

	r_output = vec4(0.0);
	r_hidden = vec4(0.0);
	vec4 output_min = vec4(OIDN_COLOR_MAX);
	vec4 output_max = vec4(-OIDN_COLOR_MAX);
	vec4 hidden_min = output_min;
	vec4 hidden_max = output_max;

	for (int y = 0; y < 4; y++) {
		for (int x = 0; x < 4; x++) {
			ivec2 tap = ivec2(pos_floor) + ivec2(x, y) - 1;
			vec4 tap_output = vec4(0.0);
			vec4 tap_hidden = vec4(0.0);
			if (all(greaterThanEqual(tap, ivec2(0))) && all(lessThan(tap, params.size))) {
				tap_output = texelFetch(prev_output, tap, 0);
				tap_hidden = texelFetch(prev_hidden, tap, 0);
				float weight = weights_x[x] * weights_y[y];
				r_output += tap_output * weight;
				r_hidden += tap_hidden * weight;
			}
			if ((x == 1 || x == 2) && (y == 1 || y == 2)) {
				output_min = min(output_min, tap_output);
				output_max = max(output_max, tap_output);
				hidden_min = min(hidden_min, tap_hidden);
				hidden_max = max(hidden_max, tap_hidden);
			}
		}
	}

	// Remove the ringing of the filter.
	r_output = clamp(r_output, output_min, output_max);
	r_hidden = clamp(r_hidden, hidden_min, hidden_max);
}

vec3 encode_color(vec3 p_color) {
	vec3 color = p_color * exposure.scale;
	return vec3(oidn_pu_forward(color.r), oidn_pu_forward(color.g), oidn_pu_forward(color.b)) / OIDN_PU_MAX;
}

void load_input(ivec2 p_pos, out vec4 r_input[INPUT_GROUPS]) {
	// Pixels outside of the image have zero input.
	[[unroll]] for (int i = 0; i < INPUT_GROUPS; i++) {
		r_input[i] = vec4(0.0);
	}
	if (any(greaterThanEqual(p_pos, params.size))) {
		return;
	}
	bool reset = bool(params.flags & FLAG_RESET);

	vec2 source_pos = (vec2(p_pos) + 0.5) * params.inv_scale + params.jitter;
	vec2 source_floor = floor(source_pos);
	vec2 source_fract = source_pos - source_floor;
	ivec2 source = clamp(ivec2(source_floor), ivec2(0), params.render_size - 1);

	vec3 color = encode_color(oidn_sanitize_color(texelFetch(source_color, source, 0).rgb));
	vec3 diffuse = min(oidn_sanitize_color(texelFetch(source_diffuse_albedo, source, 0).rgb), vec3(1.0));
	vec3 specular = min(oidn_sanitize_color(texelFetch(source_specular_albedo, source, 0).rgb), vec3(1.0));
	vec4 normal_roughness = texelFetch(source_normal_roughness, source, 0);
	vec3 normal = clamp(normal_roughness.xyz, -1.0, 1.0) * 0.5 + 0.5;
	float roughness = clamp(normal_roughness.w, 0.0, 1.0);
	vec4 disocclusion = texelFetch(source_disocclusion, source, 0);

	float speed = 0.0;
	vec4 warped_output = vec4(0.0);
	vec4 warped_hidden = vec4(0.0);
	if (!reset) {
		vec2 motion = oidn3_nan_to_zero(texelFetch(source_motion, source, 0).xy) * vec2(params.render_size);
		speed = length(clamp(motion, -OIDN_COLOR_MAX, OIDN_COLOR_MAX) / params.inv_scale);
		warp_history(vec2(p_pos) + disocclusion.xy / params.inv_scale, warped_output, warped_hidden);
		warped_output = oidn3_round_to_half(warped_output);
		warped_hidden = oidn3_round_to_half(warped_hidden);
	}
	imageStore(dest_warped_output, p_pos, warped_output);
	imageStore(dest_warped_hidden, p_pos, warped_hidden);
	vec3 history = encode_color(max(warped_output.rgb, vec3(0.0)));

	r_input[0] = vec4(color, diffuse.r);
	r_input[1] = vec4(diffuse.gb, specular.rg);
	r_input[2] = vec4(specular.b, normal);
	r_input[3] = vec4(roughness, disocclusion.zw, source_fract.x);
	r_input[4] = vec4(source_fract.y, min(speed, 1.0), min(speed / 64.0, 1.0), history.r);
	r_input[5] = vec4(history.gb, warped_hidden.xy);
	r_input[6] = vec4(warped_hidden.zw, 0.0, 0.0);
}

// Weights are [out / 16][in][16] half floats. This returns those of a group of inputs and a group of outputs.
mat4 load_matrix(int p_offset, int p_inputs, int p_output_group, int p_input_group) {
	int index = params.weights + p_offset + ((p_output_group >> 2) * p_inputs + p_input_group * 4) * 4 + (p_output_group & 3);
	return mat4(nn_unpack(weights.data[index]), nn_unpack(weights.data[index + 4]), nn_unpack(weights.data[index + 8]), nn_unpack(weights.data[index + 12]));
}

// Biases are 32 bit floats, each stored in two half floats.
vec4 load_bias(int p_offset, int p_group) {
	f16vec4 a = weights.data[params.weights + p_offset + p_group * 2];
	f16vec4 b = weights.data[params.weights + p_offset + p_group * 2 + 1];
	return uintBitsToFloat(uvec4(packFloat2x16(a.xy), packFloat2x16(a.zw), packFloat2x16(b.xy), packFloat2x16(b.zw)));
}

void main() {
	ivec2 pos = ivec2(gl_GlobalInvocationID.xy); // A column of the network and a row of the output.
	ivec2 dest_size = params.padded_size / 2;
	if (pos.x > dest_size.x || pos.y >= params.padded_size.y) {
		return;
	}

	if (pos == ivec2(0)) {
		for (int i = 1; i <= DEST_GROUPS * 2; i++) {
			arena.data[params.offset * 2 - i] = f16vec2(vec2(0.0));
		}
	}

	// Channel c of the output pixel (2 * x + i, 2 * y + j) becomes channel 4 * c + 2 * j + i of the network pixel (x, y).
	int index = (params.offset + ((pos.y >> 1) * (dest_size.x + 1) + pos.x) * DEST_GROUPS) * 2 + (pos.y & 1);

	if (pos.x == dest_size.x) {
		// The zero padding.
		for (int i = 0; i < DEST_GROUPS; i++) {
			arena.data[index + i * 2] = f16vec2(vec2(0.0));
		}
		return;
	}

	vec4 inputs_a[INPUT_GROUPS];
	vec4 inputs_b[INPUT_GROUPS];
	load_input(ivec2(pos.x * 2, pos.y), inputs_a);
	load_input(ivec2(pos.x * 2 + 1, pos.y), inputs_b);

	// Two 1x1 convolutions with ReLU. Each group of the first result is added to all sums of the second and then dropped.
	const int bias_a = INPUT_STRIDE * HIDDEN_GROUPS;
	const int weight_b = bias_a + HIDDEN_GROUPS * 2;
	const int bias_b = weight_b + HIDDEN_GROUPS * 4 * OUTPUT_GROUPS;

	vec4 sums_a[OUTPUT_GROUPS];
	vec4 sums_b[OUTPUT_GROUPS];
	[[unroll]] for (int o = 0; o < OUTPUT_GROUPS; o++) {
		sums_a[o] = load_bias(bias_b, o);
		sums_b[o] = sums_a[o];
	}

	[[dont_unroll]] for (int h = 0; h < HIDDEN_GROUPS; h++) {
		vec4 hidden_a = load_bias(bias_a, h);
		vec4 hidden_b = hidden_a;
		[[unroll]] for (int i = 0; i < INPUT_GROUPS; i++) {
			mat4 weight = load_matrix(0, INPUT_STRIDE, h, i);
			hidden_a += weight * inputs_a[i];
			hidden_b += weight * inputs_b[i];
		}
		hidden_a = max(hidden_a, vec4(0.0));
		hidden_b = max(hidden_b, vec4(0.0));
		[[unroll]] for (int o = 0; o < OUTPUT_GROUPS; o++) {
			mat4 weight = load_matrix(weight_b, HIDDEN_GROUPS * 4, o, h);
			sums_a[o] += weight * hidden_a;
			sums_b[o] += weight * hidden_b;
		}
	}

	[[unroll]] for (int o = 0; o < OUTPUT_GROUPS; o++) {
		vec4 result_a = clamp(roundEven(sums_a[o]), 0.0, 255.0);
		vec4 result_b = clamp(roundEven(sums_b[o]), 0.0, 255.0);
		[[unroll]] for (int c = 0; c < 4; c++) {
			arena.data[index + (o * 4 + c) * 2] = f16vec2(vec2(result_a[c], result_b[c]));
		}
	}
}
