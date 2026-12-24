// Copyright 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Changed for Godot Engine: ported from Open Image Denoise 3.0.0-alpha (devices/sycl/sycl_disocclusion.h) to GLSL,
// fixed to linear depth, with a smaller value for the depth of the sky.

#[compute]

#version 450

#VERSION_DEFINES

#include "oidn3_inc.glsl"
#include "oidn_color_inc.glsl"

// Depth of the sky. Intel uses the largest float, but Vulkan only defines the precision of divisions by up to 2^126.
#define SKY_DEPTH 1e30
#define MIN_DEPTH 1e-30

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform sampler2D source_depth; // Linear view depth, and that of the previous frame minus this one.
layout(set = 0, binding = 1) uniform sampler2D source_motion; // Previous UV minus the current one.
layout(set = 0, binding = 2) uniform sampler2D prev_dilated_depth;
layout(rgba16f, set = 0, binding = 3) uniform restrict writeonly image2D dest_disocclusion; // Dilated motion in pixels, 1 if the history is valid, slope.
layout(r32f, set = 0, binding = 4) uniform restrict writeonly image2D dest_dilated_depth;

layout(push_constant, std430) uniform Params {
	vec2 motion_scale; // From UV to pixels, 0 after a reset.
	vec2 jitter_delta; // Previous jitter minus the current one, in pixels.
	ivec2 render_size;
	float threshold; // Largest relative change of the depth, 0 after a reset.
	uint pad;
}
params;

void main() {
	ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(pos, params.render_size))) {
		return;
	}
	ivec2 last = params.render_size - 1;

	// Find the closest pixel, starting at the center.
	const ivec2 neighbors[9] = ivec2[](ivec2(0, 0), ivec2(-1, -1), ivec2(0, -1), ivec2(1, -1), ivec2(-1, 0), ivec2(1, 0), ivec2(-1, 1), ivec2(0, 1), ivec2(1, 1));
	float center_depth = SKY_DEPTH;
	float dilated_depth = SKY_DEPTH;
	float reprojected_depth = SKY_DEPTH;
	vec2 dilated_motion = vec2(0.0);

	for (int i = 0; i < 9; i++) {
		ivec2 tap = clamp(pos + neighbors[i], ivec2(0), last);
		vec2 depth_change = texelFetch(source_depth, tap, 0).rg;
		float depth = depth_change.r;
		uint bits = floatBitsToUint(depth);
		if (bits < floatBitsToUint(MIN_DEPTH) || bits > floatBitsToUint(SKY_DEPTH)) {
			depth = SKY_DEPTH; // Also for negative values and NaN.
		}
		vec2 motion = texelFetch(source_motion, tap, 0).xy;

		if (i == 0 || depth < dilated_depth) {
			dilated_depth = depth;
			dilated_motion = motion;
		}
		if (i == 0) {
			center_depth = depth;
		}
		reprojected_depth = min(reprojected_depth, depth + oidn3_nan_to_zero(depth_change.gg).x);
	}

	// Clamp before scaling as well, because infinity times zero is NaN.
	dilated_motion = clamp(oidn3_nan_to_zero(dilated_motion), -OIDN_COLOR_MAX, OIDN_COLOR_MAX);
	dilated_motion = clamp(dilated_motion * params.motion_scale, -OIDN_COLOR_MAX, OIDN_COLOR_MAX);
	float slope = (center_depth - dilated_depth) / center_depth;

	// Compare with the four nearest depths of the previous frame.
	vec2 prev_pos = vec2(pos) + (dilated_motion + params.jitter_delta);
	vec2 prev_floor = floor(prev_pos);
	vec2 f = prev_pos - prev_floor;
	float valid = 0.0;

	for (int i = 0; i < 4; i++) {
		ivec2 offset = ivec2(i & 1, i >> 1);
		ivec2 tap = ivec2(prev_floor) + offset;
		if (all(greaterThanEqual(tap, ivec2(0))) && all(lessThanEqual(tap, last))) {
			float prev_depth = texelFetch(prev_dilated_depth, tap, 0).r;
			if (abs(reprojected_depth - prev_depth) < params.threshold * max(prev_depth, 1e-7)) {
				vec2 weight = mix(1.0 - f, f, bvec2(offset));
				valid += weight.x * weight.y;
			}
		}
	}

	imageStore(dest_disocclusion, pos, oidn3_round_to_half(vec4(dilated_motion, valid, slope)));
	imageStore(dest_dilated_depth, pos, vec4(dilated_depth));
}
