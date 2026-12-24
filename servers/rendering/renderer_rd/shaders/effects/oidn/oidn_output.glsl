// Copyright 2021 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Changed for Godot Engine: ported from Open Image Denoise 2.5.1 (devices/gpu/gpu_output_process.h) to GLSL,
// fixed to HDR colour, with a bypass for sky pixels and a limit for half float targets.

#[compute]

#version 450

#VERSION_DEFINES

#include "nn_tensor_inc.glsl"
#include "oidn_color_inc.glsl"

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer Arena {
	NN_VEC4 data[];
}
arena;

layout(set = 0, binding = 1, std430) restrict readonly buffer Exposure {
	float scale;
	float inv_scale;
}
exposure;

layout(set = 0, binding = 2) uniform sampler2D source_color;
layout(set = 0, binding = 3) uniform sampler2D source_diffuse_albedo;
layout(rgba16f, set = 0, binding = 4) uniform restrict writeonly image2D dest_color;

layout(push_constant, std430) uniform Params {
	ivec2 size;
	int offset;
	float alpha;
}
params;

void main() {
	ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(pos, params.size))) {
		return;
	}

	vec3 color;
	if (texelFetch(source_diffuse_albedo, pos, 0).a == 0.0) {
		// Pure sky has no noise, and the network would erase the stars.
		color = oidn_sanitize_color(texelFetch(source_color, pos, 0).rgb);
	} else {
		int row_length = ((params.size.x + 15) & ~15) + 1;
		color = oidn_sanitize_color(nn_unpack(arena.data[params.offset + (pos.y * row_length + pos.x) * 4]).rgb) * OIDN_PU_MAX;
		color = vec3(oidn_pu_inverse(color.r), oidn_pu_inverse(color.g), oidn_pu_inverse(color.b));
		color = oidn_sanitize_color(color * exposure.inv_scale);
	}

	imageStore(dest_color, pos, vec4(color, params.alpha));
}
