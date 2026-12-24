// Copyright 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Changed for Godot Engine: ported from Open Image Denoise 3.0.0-alpha (devices/sycl/sycl_output_filter.h) to GLSL,
// fixed to 3x3 filters.

#[compute]

#version 450

#VERSION_DEFINES

#include "nn_tensor_inc.glsl"
#include "oidn3_inc.glsl"
#include "oidn_color_inc.glsl"

#ifdef MODE_COARSEST
#define FEATURES OIDN3_FEATURES_COARSEST
#endif
#ifdef MODE_MIDDLE
#define FEATURES OIDN3_FEATURES_MIDDLE
#endif
#ifdef MODE_FINEST
#define FEATURES OIDN3_FEATURES_FINEST
#endif

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) restrict buffer Arena {
	NN_VEC4 data[];
}
arena;

#ifdef MODE_FINEST
layout(rgba16f, set = 0, binding = 1) uniform restrict writeonly image2D dest_history;
layout(rgba16f, set = 0, binding = 2) uniform restrict writeonly image2D dest_color;
#endif

layout(push_constant, std430) uniform Params {
	ivec2 level_size; // Padded.
	int fine;
	int coarse; // Result of the next coarser level.
	int features;
	int dest;
	// The rest is for the finest level.
	ivec2 size;
	float alpha;
	uint pad[3];
}
params;

void main() {
	ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
#ifdef MODE_FINEST
	if (any(greaterThanEqual(pos, params.size))) {
#else
	if (any(greaterThanEqual(pos, params.level_size))) {
#endif
		return;
	}

	int features = params.features + ((pos.y >> 1) * (params.level_size.x >> 1) + (pos.x >> 1)) * FEATURES;
	int component = (pos.y & 1) * 2 + (pos.x & 1);
#define FEATURE(m_index) nn_unpack(arena.data[features + (m_index)])[component]

	float weights[9];
	for (int i = 0; i < 9; i++) {
		weights[i] = FEATURE(OIDN3_FEATURE_FILTER + i);
	}
	oidn3_softmax(weights, 9);

	vec3 color = vec3(0.0);
	for (int i = 0; i < 9; i++) {
		ivec2 tap = clamp(pos + ivec2(i % 3, i / 3) - 1, ivec2(0), params.level_size - 1);
		color += nn_unpack(arena.data[params.fine + tap.y * params.level_size.x + tap.x]).rgb * weights[i];
	}

#ifndef MODE_COARSEST
	float upsample_weights[4];
	for (int i = 0; i < 4; i++) {
		upsample_weights[i] = FEATURE(OIDN3_FEATURE_UPSAMPLE + i);
	}
	oidn3_softmax(upsample_weights, 4);

	ivec2 coarse_size = params.level_size >> 1;
	vec3 coarse_color = vec3(0.0);
	for (int i = 0; i < 4; i++) {
		ivec2 tap = clamp(((pos - 1) >> 1) + ivec2(i & 1, i >> 1), ivec2(0), coarse_size - 1);
		coarse_color += nn_unpack(arena.data[params.coarse + tap.y * coarse_size.x + tap.x]).rgb * upsample_weights[i];
	}
	color += oidn3_sigmoid(FEATURE(OIDN3_FEATURE_BLEND)) * (coarse_color - color);
#endif

#ifdef MODE_FINEST
	imageStore(dest_history, pos, oidn3_round_to_half(vec4(color, 0.0)));
	imageStore(dest_color, pos, vec4(oidn3_round_to_half(vec4(max(color, vec3(0.0)), 0.0)).rgb, params.alpha));
#else
	arena.data[params.dest + pos.y * params.level_size.x + pos.x] = nn_pack(vec4(color, 0.0));
#endif
}
