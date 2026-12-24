// Copyright 2018 Intel Corporation
// Copyright 2022 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Changed for Godot Engine: ported from Open Image Denoise 2.5.1 (core/autoexposure.h, devices/gpu/gpu_autoexposure.h) to GLSL,
// with a single reduction pass and smoothing over time.

#[compute]

#version 450

#VERSION_DEFINES

#define BIN_SIZE 16
#define GROUP_SIZE 64

layout(set = 0, binding = 1, std430) restrict buffer Bins {
	float data[];
}
bins;

#ifdef MODE_BIN

#include "oidn_color_inc.glsl"

// One workgroup averages one bin. Every invocation adds up 2x2 pixels, which keeps the group within the 128 invocations
// that all devices support.
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform sampler2D source_color;

layout(push_constant, std430) uniform Params {
	ivec2 size;
	ivec2 bin_count;
}
params;

shared float sums[GROUP_SIZE];

void main() {
	ivec2 bin = ivec2(gl_WorkGroupID.xy);
	ivec2 begin = bin * params.size / params.bin_count;
	ivec2 end = (bin + 1) * params.size / params.bin_count;

	float sum = 0.0;
	for (int i = 0; i < 4; i++) {
		ivec2 pos = begin + ivec2(gl_LocalInvocationID.xy) * 2 + ivec2(i & 1, i >> 1);
		if (all(lessThan(pos, end))) {
			vec3 color = oidn_sanitize_color(texelFetch(source_color, pos, 0).rgb);
			sum += dot(color, vec3(0.212671, 0.715160, 0.072169));
		}
	}

	uint index = gl_LocalInvocationIndex;
	sums[index] = sum;

	for (uint i = GROUP_SIZE / 2; i > 0; i >>= 1) {
		barrier();
		if (index < i) {
			sums[index] += sums[index + i];
		}
	}

	if (index == 0) {
		ivec2 bin_size = end - begin;
		bins.data[bin.y * params.bin_count.x + bin.x] = sums[0] / float(bin_size.x * bin_size.y);
	}
}

#endif // MODE_BIN

#ifdef MODE_REDUCE

#define EXPOSURE_KEY 0.18
#define LUMINANCE_MIN 1e-8

layout(local_size_x = GROUP_SIZE, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 2, std430) restrict buffer Exposure {
	float scale;
	float inv_scale;
}
exposure;

layout(push_constant, std430) uniform Params {
	int bin_count; // Total number of bins.
	float blend; // Weight of the previous frame, 0.95 ^ (delta * 60).
	uint reset;
	uint pad;
}
params;

shared vec2 sums[GROUP_SIZE]; // Sum of the logarithms, number of valid bins.

void main() {
	uint index = gl_LocalInvocationIndex;

	vec2 sum = vec2(0.0);
	for (int i = int(index); i < params.bin_count; i += GROUP_SIZE) {
		float luminance = bins.data[i];
		if (luminance > LUMINANCE_MIN) {
			sum += vec2(log2(luminance), 1.0);
		}
	}
	sums[index] = sum;

	for (uint i = GROUP_SIZE / 2; i > 0; i >>= 1) {
		barrier();
		if (index < i) {
			sums[index] += sums[index + i];
		}
	}

	if (index == 0) {
		bool reset = params.reset != 0;
		float inv_scale = reset ? 1.0 : exposure.inv_scale;
		if (sums[0].y > 0.0) {
			float inv_scale_new = exp2(sums[0].x / sums[0].y) / EXPOSURE_KEY;
			inv_scale = reset ? inv_scale_new : mix(inv_scale_new, inv_scale, params.blend);
		}
		exposure.scale = 1.0 / inv_scale;
		exposure.inv_scale = inv_scale;
	}
}

#endif // MODE_REDUCE
