#[compute]

#version 450

#VERSION_DEFINES

#extension GL_EXT_samplerless_texture_functions : require

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform texture2D source_color;
layout(set = 0, binding = 1) uniform texture2D source_diffuse_albedo;
layout(set = 0, binding = 2) uniform texture2D source_sky;
layout(rgba16f, set = 0, binding = 3) uniform restrict writeonly image2D dest_layer;
layout(rgba16f, set = 0, binding = 4) uniform restrict writeonly image2D dest_color;

layout(push_constant, std430) uniform Params {
	bool has_sky; // Whether source_sky holds the sky the path tracer used.
	uint pad[3];
}
params;

// Splits the noise-free sky from the image, also where thin transparent layers cover it. What remains is denoised.
void main() {
	ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(pos, imageSize(dest_layer)))) {
		return;
	}

	vec4 color = texelFetch(source_color, pos, 0);
	// How much the layers in front of the sky cover. Zero if there are none, one if there is no sky.
	float coverage = texelFetch(source_diffuse_albedo, pos, 0).a;

	if (!params.has_sky) {
		// The sky behind the layers is not known, so all of the pixel is denoised.
		bool is_sky = coverage == 0.0;
		imageStore(dest_layer, pos, is_sky ? vec4(color.rgb, 1.0) : vec4(0.0));
		imageStore(dest_color, pos, color);
		return;
	}

	vec3 sky = coverage == 0.0 ? color.rgb : texelFetch(source_sky, pos, 0).rgb * (1.0 - coverage);
	sky = clamp(sky, vec3(0.0), max(color.rgb, vec3(0.0)));
	// The zero alpha adds the layer to the denoised image.
	imageStore(dest_layer, pos, vec4(sky, 0.0));
	imageStore(dest_color, pos, vec4(color.rgb - sky, color.a));
}
