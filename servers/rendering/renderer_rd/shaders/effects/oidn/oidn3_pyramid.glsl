// Copyright 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Changed for Godot Engine: ported from Open Image Denoise 3.0.0-alpha (devices/sycl/sycl_input_pyramid.h) to GLSL,
// fixed to the temporal model, with one dispatch per level.

#[compute]

#version 450

#VERSION_DEFINES

#include "nn_tensor_inc.glsl"
#include "oidn3_inc.glsl"
#include "oidn_color_inc.glsl"

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) restrict buffer Arena {
	NN_VEC4 data[];
}
arena;

#ifdef MODE_RESAMPLE

layout(set = 0, binding = 1) uniform sampler2D source_color;
layout(rgba16f, set = 0, binding = 2) uniform restrict readonly image2D warped_output;
layout(rgba16f, set = 0, binding = 3) uniform restrict image2D hidden_state; // Holds the warped state, which the new one replaces.

layout(push_constant, std430) uniform Params {
	ivec2 size;
	ivec2 padded_size;
	ivec2 render_size;
	vec2 jitter; // In render pixels.
	vec2 inv_scale; // Render size divided by size.
	int features;
	int dest;
	float history_scale; // Largest weight of the history, 0 after a reset.
	uint pad[3];
}
params;

void main() {
	ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(pos, params.padded_size))) {
		return;
	}
	// The padding repeats the nearest pixel of the image.
	ivec2 image_pos = min(pos, params.size - 1);

	int features = params.features + ((image_pos.y >> 1) * (params.padded_size.x >> 1) + (image_pos.x >> 1)) * OIDN3_FEATURES_FINEST;
	int component = (image_pos.y & 1) * 2 + (image_pos.x & 1);
#define FEATURE(m_index) nn_unpack(arena.data[features + (m_index)])[component]

	float history_gate = oidn3_sigmoid(FEATURE(OIDN3_FEATURE_HISTORY_GATE)) * params.history_scale;

	if (pos == image_pos) {
		vec4 state;
		for (int i = 0; i < 4; i++) {
			state[i] = oidn3_sigmoid(FEATURE(OIDN3_FEATURE_HIDDEN + i));
		}
		float weight = oidn3_sigmoid(FEATURE(OIDN3_FEATURE_HIDDEN_BLEND)) * history_gate;
		state += weight * (imageLoad(hidden_state, pos) - state);
		imageStore(hidden_state, pos, oidn3_round_to_half(state));
	}

	float weights[9];
	for (int i = 0; i < 9; i++) {
		weights[i] = FEATURE(OIDN3_FEATURE_RESAMPLE + i);
	}
	oidn3_softmax(weights, 9);

	ivec2 source = ivec2(floor((vec2(image_pos) + 0.5) * params.inv_scale + params.jitter));
	vec3 color = vec3(0.0);
	for (int i = 0; i < 9; i++) {
		ivec2 tap = clamp(source + ivec2(i % 3, i / 3) - 1, ivec2(0), params.render_size - 1);
		color += oidn_sanitize_color(texelFetch(source_color, tap, 0).rgb) * weights[i];
	}

	float weight = oidn3_sigmoid(FEATURE(OIDN3_FEATURE_HISTORY_BLEND)) * history_gate;
	color += weight * (imageLoad(warped_output, image_pos).rgb - color);
	arena.data[params.dest + pos.y * params.padded_size.x + pos.x] = nn_pack(vec4(color, 0.0));
}

#endif // MODE_RESAMPLE

#ifdef MODE_POOL

layout(push_constant, std430) uniform Params {
	ivec2 dest_size;
	int source;
	int dest;
}
params;

void main() {
	ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(pos, params.dest_size))) {
		return;
	}
	int row_length = params.dest_size.x * 2;
	int index = params.source + pos.y * 2 * row_length + pos.x * 2;
	vec4 sum = nn_unpack(arena.data[index]) + nn_unpack(arena.data[index + 1]);
	sum += nn_unpack(arena.data[index + row_length]) + nn_unpack(arena.data[index + row_length + 1]);
	arena.data[params.dest + pos.y * params.dest_size.x + pos.x] = nn_pack(sum * 0.25);
}

#endif // MODE_POOL
