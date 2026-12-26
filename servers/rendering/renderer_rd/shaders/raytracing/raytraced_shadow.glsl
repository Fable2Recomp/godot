#[compute]

#version 460

#VERSION_DEFINES

#extension GL_EXT_samplerless_texture_functions : enable

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

#define RT_RAY_QUERY_SAMPLER_STATE
#include "raytracing_query_scene_inc.glsl"

// Hard shadows of one directional light: one ray per surface in a pixel towards the centre of the light, and up to two more
// where the first may have hit its own surface. Nothing here is random and no result of another pixel or frame is used, so
// there is no noise to remove and no filter or history to add.

#ifdef USE_MSAA
// The samples of a pixel at the edge of an object lie on two surfaces, which each need their own shadow. Read by
// scene_forward_clustered.glsl. With one shadow for the whole pixel, r is the visibility and g is 0. With two, g is the depth
// between the surfaces and r holds both visibilities in steps of 1/255: that of the nearest surface plus 256 times that of the
// farthest one. The depth needs all 32 bits: with an orthographic or strongly zoomed camera, both surfaces are almost equal.
layout(set = 0, binding = 0) uniform texture2DMS depth_texture;
layout(rg32f, set = 0, binding = 1) uniform restrict writeonly image2DArray shadow_image;
#else
layout(set = 0, binding = 0) uniform texture2D depth_texture;
layout(r8, set = 0, binding = 1) uniform restrict writeonly image2DArray shadow_image;
#endif

// Must match RTEffects::ParamsUBO.
layout(set = 1, binding = 4, std140) uniform Params {
	mat4 inv_projection[2];
	mat4 view_to_world;
	ivec2 screen_size;
	float lod_threshold;
	int sample_count;
}
params;

layout(push_constant, std430) uniform ShadowParams {
	vec3 direction;
	uint mask;
	uint view;
	uint layer;
	uvec2 pad;
}
shadow_params;

// Distance of the ray origin from the surface, in pixels, on top of the mesh LOD error allowed on screen. That error is
// params.lod_threshold divided by the lod_bias of the object, which isn't known here: objects with a lod_bias below 1 may be
// drawn further from the traced mesh than this covers, and shadow themselves.
#define SHADOW_BIAS_PIXELS 0.5
// Rounding error of world space positions, relative to their largest coordinate.
#define SHADOW_POSITION_ERROR 2e-6
#define SHADOW_RAY_LENGTH 100000.0
#define SHADOW_MIN_VISIBILITY (1.0 / 255.0)
// A hit within this many times the bias may be the surface the ray starts on.
#define SHADOW_RETRY_DISTANCE 16.0
// Distance of the second origin from the surface, in pixels: along the line of sight, and from there towards the light.
#define SHADOW_RETRY_VIEW_BIAS_PIXELS 0.25
#define SHADOW_RETRY_LIGHT_BIAS_PIXELS 0.05
#ifdef USE_MSAA
// Surfaces of one pixel closer to each other than this, in pixels, share a shadow.
#define SHADOW_SPLIT_PIXELS 8.0

// The standard sample locations of Vulkan, relative to the centre of the pixel. Sample i of n is at n - 2 + i.
const vec2 sample_locations[14] = vec2[](
		vec2(0.25, 0.25), vec2(-0.25, -0.25),
		vec2(-0.125, -0.375), vec2(0.375, -0.125), vec2(-0.375, 0.125), vec2(0.125, 0.375),
		vec2(0.0625, -0.1875), vec2(-0.0625, 0.1875), vec2(0.3125, 0.0625), vec2(-0.1875, -0.3125),
		vec2(-0.3125, 0.3125), vec2(-0.4375, -0.0625), vec2(0.1875, 0.4375), vec2(0.4375, -0.4375));
#endif

// The sample all depths are read from, and where it is in the pixel.
int sample_index = 0;
vec2 sample_offset = vec2(0.0);

float fetch_depth(ivec2 p_pixel) {
	return texelFetch(depth_texture, p_pixel, sample_index).r;
}

vec3 get_view_position(vec2 p_pixel, float p_depth) {
	vec2 ndc = (p_pixel + 0.5 + sample_offset) / vec2(params.screen_size) * 2.0 - 1.0;
	vec4 position = params.inv_projection[shadow_params.view] * vec4(ndc, p_depth, 1.0);
	return position.xyz / position.w;
}

// Step along the surface from the pixel to the neighbour closest in depth, which is most likely on the same surface.
vec3 get_surface_step(ivec2 p_pixel, ivec2 p_axis, float p_depth, vec3 p_position) {
	ivec2 before = p_pixel - p_axis;
	ivec2 after = p_pixel + p_axis;
	float depth_before = all(greaterThanEqual(before, ivec2(0))) ? fetch_depth(before) : 0.0;
	float depth_after = all(lessThan(after, params.screen_size)) ? fetch_depth(after) : 0.0;
	if (depth_before == 0.0 && depth_after == 0.0) {
		return get_view_position(vec2(after), p_depth) - p_position;
	}
	// A depth of 0 is the sky or off screen.
	if (depth_before == 0.0 || (depth_after != 0.0 && abs(depth_after - p_depth) <= abs(depth_before - p_depth))) {
		return get_view_position(vec2(after), depth_after) - p_position;
	}
	return p_position - get_view_position(vec2(before), depth_before);
}

// Additive and subtractive surfaces, such as flames and glows, add to what is behind them and block none of the light. Multiplied
// ones do filter it, but by their colour, which one visibility value can't hold, and their alpha says nothing about it. Like in
// shadow maps, neither casts a shadow.
bool blend_class_casts_shadow(uint p_mat_flags) {
	uint blend_class = (p_mat_flags & RT_MAT_BLEND_CLASS_MASK) >> RT_MAT_BLEND_CLASS_SHIFT;
	return blend_class != RT_BLEND_CLASS_ADD && blend_class != RT_BLEND_CLASS_SUB && blend_class != RT_BLEND_CLASS_MUL;
}

// Share of the light that arrives. Blended casters let 1 - alpha of it through each. The driver may report a triangle more
// than once, which would darken it more, so the last ones are remembered. r_distance is that of any
// hit, not of the nearest one.
#define SHADOW_SEEN_COUNT 8

float trace_shadow(vec3 p_origin, float p_min_distance, vec3 p_direction, out float r_distance) {
	float visibility = 1.0;
	uvec2 seen[SHADOW_SEEN_COUNT];
	uint seen_count = 0u;

	rayQueryEXT rq;
	// Blended surfaces are built as opaque geometry too, so every candidate has to be looked at.
	rayQueryInitializeEXT(rq, tlas, gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsNoOpaqueEXT, shadow_params.mask, p_origin, p_min_distance, p_direction, SHADOW_RAY_LENGTH);
	while (rayQueryProceedEXT(rq)) {
		if (rayQueryGetIntersectionTypeEXT(rq, false) != gl_RayQueryCandidateIntersectionTriangleEXT) {
			continue;
		}
		uint geometry_idx = RT_RQ_GEOMETRY_IDX(rq, false);
		uint mat_flags = rt_entry_material_flags(geometry_idx);
		if ((mat_flags & (RT_MAT_FLAG_TRANSPARENT | RT_MAT_FLAG_ALPHA_SCISSOR)) == 0u) {
			rayQueryConfirmIntersectionEXT(rq);
			continue;
		}

		bool transparent = (mat_flags & RT_MAT_FLAG_TRANSPARENT) != 0u;
		if (transparent && !blend_class_casts_shadow(mat_flags)) {
			continue;
		}
		// Same rule as ray_query_shadow_transmittance(): the alpha is unknown, so cast no shadow.
		if (transparent && (mat_flags & (RT_MAT_FLAG_NO_RAY_QUERY_ALPHA | RT_MAT_FLAG_INSTANCE_FADE)) == RT_MAT_FLAG_NO_RAY_QUERY_ALPHA) {
			continue;
		}

		uint primitive_id = uint(rayQueryGetIntersectionPrimitiveIndexEXT(rq, false));
		float alpha = ray_query_alpha(geometry_idx, primitive_id, rayQueryGetIntersectionBarycentricsEXT(rq, false));
		if (!transparent) {
			if (alpha >= 0.5) {
				rayQueryConfirmIntersectionEXT(rq);
			}
			continue;
		}

		uvec2 key = uvec2(geometry_idx, primitive_id);
		bool repeated = false;
		for (uint i = 0u; i < min(seen_count, uint(SHADOW_SEEN_COUNT)); i++) {
			repeated = repeated || seen[i] == key;
		}
		if (repeated) {
			continue;
		}
		seen[seen_count % SHADOW_SEEN_COUNT] = key;
		seen_count++;

		visibility *= 1.0 - alpha;
		if (visibility < SHADOW_MIN_VISIBILITY) {
			rayQueryConfirmIntersectionEXT(rq);
		}
	}
	if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT) {
		r_distance = SHADOW_RAY_LENGTH;
		return visibility;
	}
	r_distance = rayQueryGetIntersectionTEXT(rq, true);
	return 0.0;
}

float get_visibility(ivec2 p_pixel, float p_depth) {
	vec3 view_position = get_view_position(vec2(p_pixel), p_depth);
	float pixel_size = distance(get_view_position(vec2(p_pixel) + vec2(1.0, 0.0), p_depth), view_position);

	vec3 step_x = get_surface_step(p_pixel, ivec2(1, 0), p_depth, view_position);
	vec3 step_y = get_surface_step(p_pixel, ivec2(0, 1), p_depth, view_position);
	vec3 normal = mat3(params.view_to_world) * cross(normalize(step_x), normalize(step_y));
	float normal_length = length(normal);
	normal = normal_length > 1e-6 ? normal / normal_length : shadow_params.direction;
	// Leave the surface on the side of the light. The inside of a closed mesh is still in its own shadow, while thin
	// foliage lit from behind isn't.
	normal = dot(normal, shadow_params.direction) < 0.0 ? -normal : normal;

	vec3 position = (params.view_to_world * vec4(view_position, 1.0)).xyz;
	vec3 position_abs = abs(position);
	float position_error = max(position_abs.x, max(position_abs.y, position_abs.z)) * SHADOW_POSITION_ERROR;
	float bias = pixel_size * (SHADOW_BIAS_PIXELS + params.lod_threshold) + position_error;
	vec3 origin = position + normal * bias;
	float retry_distance = bias * SHADOW_RETRY_DISTANCE;
	float hit_distance;
	float visibility = trace_shadow(origin, 0.0, shadow_params.direction, hit_distance);
	if (hit_distance < retry_distance) {
		// Where the surface has details smaller than a pixel, like a ridge far away, the normal is a guess and the ray may
		// have started below the surface. Try again from a point that can't be: one on the line of sight, which is free
		// up to the surface. For the same reason this doesn't step over a thin object that stands on the surface. The tiny
		// step towards the light is for surfaces seen at a grazing angle, which the line of sight hardly leaves.
		vec3 to_camera = mat3(params.view_to_world) * normalize(get_view_position(vec2(p_pixel), 1.0) - view_position);
		vec3 retry_offset = to_camera * SHADOW_RETRY_VIEW_BIAS_PIXELS + shadow_params.direction * SHADOW_RETRY_LIGHT_BIAS_PIXELS;
		visibility = trace_shadow(position + retry_offset * pixel_size + to_camera * position_error, 0.0, shadow_params.direction, hit_distance);
		if (visibility > 0.0) {
			// Which hit the first ray reported depends on how the acceleration structures were built. Look past the near
			// ones, so the result doesn't.
			visibility = min(visibility, trace_shadow(origin, retry_distance, shadow_params.direction, hit_distance));
		}
	}
	return visibility;
}

void main() {
	ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(pixel, params.screen_size))) {
		return;
	}

#ifdef USE_MSAA
	float near_depth = 0.0; // Depth is reversed, 0 is the sky.
	float far_depth = 2.0;
	int near_sample = 0;
	int far_sample = 0;
	for (int i = 0; i < params.sample_count; i++) {
		float depth = texelFetch(depth_texture, pixel, i).r;
		if (depth > near_depth) {
			near_depth = depth;
			near_sample = i;
		}
		if (depth > 0.0 && depth < far_depth) {
			far_depth = depth;
			far_sample = i;
		}
	}

	vec2 result = vec2(1.0, 0.0);
	if (near_depth > 0.0) {
		sample_index = near_sample;
		sample_offset = sample_locations[params.sample_count - 2 + near_sample];
		result.r = get_visibility(pixel, near_depth);

		vec3 near_position = get_view_position(vec2(pixel), near_depth);
		float pixel_size = distance(get_view_position(vec2(pixel) + vec2(1.0, 0.0), near_depth), near_position);
		if (distance(get_view_position(vec2(pixel), far_depth), near_position) > pixel_size * SHADOW_SPLIT_PIXELS) {
			sample_index = far_sample;
			sample_offset = sample_locations[params.sample_count - 2 + far_sample];
			result.r = round(result.r * 255.0) + 256.0 * round(get_visibility(pixel, far_depth) * 255.0);
			result.g = (near_depth + far_depth) * 0.5;
		}
	}
	imageStore(shadow_image, ivec3(pixel, int(shadow_params.layer)), vec4(result, 0.0, 0.0));
#else
	float depth = fetch_depth(pixel);
	float visibility = depth > 0.0 ? get_visibility(pixel, depth) : 1.0;
	imageStore(shadow_image, ivec3(pixel, int(shadow_params.layer)), vec4(visibility));
#endif
}
