// Copyright 2021 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Changed for Godot Engine: ported from Open Image Denoise 2.5.1 (devices/gpu/gpu_input_process.h) to GLSL,
// fixed to HDR colour with albedo and normal, and writing the zero padding of our tensor layout.

#[compute]

#version 450

#VERSION_DEFINES

#include "nn_tensor_inc.glsl"
#include "oidn_color_inc.glsl"

#define FLAG_NORMAL_UNORM 1 // The normal is stored as n * 0.5 + 0.5.
#define SKY_FILL_RADIUS 2 // In pixels; reaches across the widest gap of a 4x4 dither pattern.

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform sampler2D source_color;
layout(set = 0, binding = 1) uniform sampler2D source_diffuse_albedo;
layout(set = 0, binding = 2) uniform sampler2D source_specular_albedo;
layout(set = 0, binding = 3) uniform sampler2D source_normal;

layout(set = 0, binding = 4, std430) restrict readonly buffer Exposure {
	float scale;
	float inv_scale;
}
exposure;

layout(set = 0, binding = 5, std430) restrict writeonly buffer Arena {
	NN_VEC4 data[];
}
arena;

layout(push_constant, std430) uniform Params {
	ivec2 size;
	ivec2 padded_size;
	int offset;
	uint flags;
	uvec2 pad;
}
params;

vec3 nan_to_zero(vec3 p_value) {
	uvec3 bits = floatBitsToUint(p_value);
	return uintBitsToFloat(mix(bits, uvec3(0u), greaterThan(bits & 0x7FFFFFFFu, uvec3(0x7F800000u))));
}

// Colour before the transfer function, albedo and normal of a pixel, as the network takes them.
void load_pixel(ivec2 p_pos, out vec3 r_color, out vec3 r_albedo, out vec3 r_normal) {
	// There is no upper limit after scaling, or bright lights in dark scenes would lose energy.
	r_color = oidn_sanitize_color(texelFetch(source_color, p_pos, 0).rgb) * exposure.scale;

	r_albedo = oidn_sanitize_color(texelFetch(source_diffuse_albedo, p_pos, 0).rgb);
	r_albedo += oidn_sanitize_color(texelFetch(source_specular_albedo, p_pos, 0).rgb);
	r_albedo = min(r_albedo, vec3(1.0));

	r_normal = nan_to_zero(texelFetch(source_normal, p_pos, 0).xyz);
	if (!bool(params.flags & FLAG_NORMAL_UNORM)) {
		r_normal = clamp(r_normal, -1.0, 1.0) * 0.5 + 0.5;
	}
}

void main() {
	ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
	if (pos.x > params.padded_size.x || pos.y >= params.padded_size.y) {
		return;
	}

	vec3 color = vec3(0.0);
	vec3 albedo = vec3(0.0);
	vec3 normal = vec3(0.0);

	if (all(lessThan(pos, params.size))) {
		load_pixel(pos, color, albedo, normal);

		if (texelFetch(source_diffuse_albedo, pos, 0).a == 0.0) {
			// The output pass keeps this pixel as it is, so the network's answer for it is not used. What the network
			// reads here still reaches the pixels around it: next to bright sky it lit up leaves that fade with a
			// dither pattern, in the colour of their albedo. Such pixels show the network the surfaces around them
			// instead, nearer ones first, and it then cleans a surface with samples of that surface only.
			vec3 color_sum = vec3(0.0);
			vec3 albedo_sum = vec3(0.0);
			vec3 normal_sum = vec3(0.0);
			float weight_sum = 0.0;
			for (int y = -SKY_FILL_RADIUS; y <= SKY_FILL_RADIUS; y++) {
				for (int x = -SKY_FILL_RADIUS; x <= SKY_FILL_RADIUS; x++) {
					ivec2 near_pos = pos + ivec2(x, y);
					if (any(lessThan(near_pos, ivec2(0))) || any(greaterThanEqual(near_pos, params.size)) ||
							texelFetch(source_diffuse_albedo, near_pos, 0).a == 0.0) {
						continue;
					}
					vec3 near_color, near_albedo, near_normal;
					load_pixel(near_pos, near_color, near_albedo, near_normal);
					float weight = 1.0 / float(x * x + y * y);
					color_sum += near_color * weight;
					albedo_sum += near_albedo * weight;
					normal_sum += near_normal * weight;
					weight_sum += weight;
				}
			}
			if (weight_sum > 0.0) {
				color = color_sum / weight_sum;
				albedo = albedo_sum / weight_sum;
				normal = normal_sum / weight_sum;
			}
		}

		color = vec3(oidn_pu_forward(color.r), oidn_pu_forward(color.g), oidn_pu_forward(color.b)) / OIDN_PU_MAX;
	}

	// 9 channels padded to 16. The column at padded_size.x stays zero.
	int index = params.offset + (pos.y * (params.padded_size.x + 1) + pos.x) * 4;
	arena.data[index] = nn_pack(vec4(color, albedo.r));
	arena.data[index + 1] = nn_pack(vec4(albedo.gb, normal.xy));
	arena.data[index + 2] = nn_pack(vec4(normal.z, 0.0, 0.0, 0.0));
	arena.data[index + 3] = nn_pack(vec4(0.0));

	if (pos == ivec2(0)) {
		for (int i = 1; i <= 4; i++) {
			arena.data[params.offset - i] = nn_pack(vec4(0.0));
		}
	}
}
