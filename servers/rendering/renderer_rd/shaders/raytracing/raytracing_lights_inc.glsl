// Light sampling and Next Event Estimation (NEE) for raytracing.
// Requires: raytracing_inc.glsl, brdf_inc.glsl, tlas at binding 1, payload at location 0, bindless_textures[].
// Note: raytracing_shadow_query_inc.glsl requires GL_EXT_ray_query.

// ============================================================================
// Light Types and Constants
// ============================================================================

#define RT_LIGHT_TYPE_OMNI 0 // Point light with radius (soft shadows)
#define RT_LIGHT_TYPE_DIRECTIONAL 1 // Sun/moon with angular size
#define RT_LIGHT_TYPE_AREA 2 // One-sided rectangle emitting along local -Z
#define RT_LIGHT_TYPE_SPOT 3 // Spot light with cone falloff

// Lights weighed per selection. Up to this many are all weighed, more are subsampled.
#ifndef RT_LIGHT_RESERVOIR_SIZE
#define RT_LIGHT_RESERVOIR_SIZE 16
#endif

// Share of the choices made uniformly. The target ignores shadows, so without it a bright but occluded
// light (the sun over an interior) starves the lights that do reach the surface.
#define RT_LIGHT_UNIFORM_SHARE 0.25

// ============================================================================
// Light Data (matches C++ RT_LightData, 64 bytes, std430)
// ============================================================================

#define RT_LIGHT_NO_PROJECTOR 0u // Bindless default white texture.

// Bitfield words of C++ RT_LightData; see it for the layout. Positional-only fields are zero for directional lights.
struct RTLightPacked {
	vec3 position; // World pos (omni/spot/area) or normalized direction (directional).
	float range; // Omni/spot/area range, 0 = infinite.
	uint emission_rg; // fp16 r, g.
	uint emission_b_radius; // fp16 b, radius.
	uint energy; // fp16 specular, indirect.
	uint masks; // cull_mask : 20, type : 2, unused : 2, shadow_ray_mask : 8.
	uint attenuation_shadow; // fp16 attenuation, shadow opacity.
	uint spot; // fp16 1 - cos(spot angle), 1 / spot attenuation.
	uint orientation_xy; // snorm16 quaternion x, y.
	uint orientation_zw; // snorm16 quaternion z, w.
	uint projector_texture; // index : 24, mirrored : 1, unused : 7.
	float area_width; // Area lights only, along local X.
	float area_height; // Area lights only, along local Y.
	float area_radiance_scale; // Area lights only, scales emission.
};

struct RTLightData {
	vec3 position; // World pos (omni/spot/area) or direction (directional).
	uint type; // RT_LIGHT_TYPE_*.
	vec3 emission; // HDR emission color (color * energy), radiance for area lights.
	float radius; // Light size (omni/spot) or angular radius (directional).
	float attenuation; // Attenuation exponent (2=inverse-square, 1=linear).
	float inv_max_range; // 1/range (-1 = infinite).
	float max_range_squared; // range^2 (0 = infinite).
	float specular_amount; // Godot specular multiplier [0..1].
	float indirect_energy; // Godot indirect energy multiplier.
	float shadow_opacity; // 0 skips the shadow ray; otherwise blends traced transmittance towards 1.
	float one_minus_cos_spot; // 1 - cosine of the spot cone half-angle.
	float inv_spot_attenuation; // Spot cone softness.
	uint light_masks; // Bits 0-19: light_cull_mask (lighting test). Bits 24-31: TLAS shadow-ray mask.
	uint projector_texture; // Bindless sRGB index, RT_LIGHT_NO_PROJECTOR when unset.
	bool mirrored; // The transform mirrors X, which orientation cannot express.
	vec4 orientation; // Unit rotation quaternion (omni/spot/area); spot and area lights point along local -Z.
	vec2 area_size; // Area light width and height.
};

// Light buffer SSBO (binding provided by the including shader via RT_LIGHT_BUFFER_BINDING).
#ifndef RT_LIGHT_BUFFER_BINDING
#define RT_LIGHT_BUFFER_BINDING 13
#endif

layout(set = 0, binding = RT_LIGHT_BUFFER_BINDING, std430) readonly buffer LightBuffer {
	RTLightPacked rt_light_buffer[];
};

layout(set = 0, binding = 40) uniform sampler rt_light_projector_sampler;

uint lights_get_type(uint idx) {
	return bitfieldExtract(rt_light_buffer[idx].masks, 20, 2);
}

RTLightData lights_get(uint idx) {
	RTLightPacked p = rt_light_buffer[idx];
	RTLightData light;
	light.position = p.position;
	light.type = bitfieldExtract(p.masks, 20, 2);
	vec2 emission_b_radius = unpackHalf2x16(p.emission_b_radius);
	light.emission = vec3(unpackHalf2x16(p.emission_rg), emission_b_radius.x);
	light.radius = emission_b_radius.y;
	vec2 energy = unpackHalf2x16(p.energy);
	light.specular_amount = energy.x;
	light.indirect_energy = energy.y;
	vec2 attenuation_shadow = unpackHalf2x16(p.attenuation_shadow);
	light.attenuation = attenuation_shadow.x;
	light.shadow_opacity = attenuation_shadow.y;
	light.inv_max_range = p.range > 0.0 ? 1.0 / p.range : -1.0;
	light.max_range_squared = p.range * p.range;
	vec2 spot = unpackHalf2x16(p.spot);
	light.one_minus_cos_spot = spot.x;
	light.inv_spot_attenuation = spot.y;
	light.light_masks = p.masks;
	light.projector_texture = bitfieldExtract(p.projector_texture, 0, 24);
	light.mirrored = bitfieldExtract(p.projector_texture, 24, 1) != 0u;
	vec4 q = vec4(unpackSnorm2x16(p.orientation_xy), unpackSnorm2x16(p.orientation_zw));
	light.orientation = q * inversesqrt(max(dot(q, q), 1e-8));
	light.area_size = vec2(p.area_width, p.area_height);
	if (light.type == RT_LIGHT_TYPE_AREA) {
		light.emission *= p.area_radiance_scale;
	}
	return light;
}

// Rotates p_v by the unit quaternion p_q.
vec3 lights_rotate(vec4 p_q, vec3 p_v) {
	return p_v + 2.0 * cross(p_q.xyz, cross(p_q.xyz, p_v) + p_q.w * p_v);
}

// ============================================================================
// Unified Cone Sampling (for sphere, directional, spot lights)
// ============================================================================

struct LightSample {
	vec3 cone_axis; // Direction to sample around (normalized).
	float cos_theta_max; // Cone half-angle cosine (1.0 = point, 0.0 = hemisphere).
	vec3 emission; // Light radiance.
	float distance_sq; // Squared distance to light (0 = directional).
	float max_distance; // Max shadow ray distance.
};

// Build orthonormal basis from a single direction.
void lights_build_basis(vec3 dir, out vec3 tangent, out vec3 bitangent) {
	vec3 up = abs(dir.z) < 0.999 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
	tangent = normalize(cross(up, dir));
	bitangent = cross(dir, tangent);
}

// Transform local direction to world space around axis.
vec3 lights_local_to_world(vec3 local_dir, vec3 axis) {
	vec3 tangent, bitangent;
	lights_build_basis(axis, tangent, bitangent);
	return local_dir.x * tangent + local_dir.y * bitangent + local_dir.z * axis;
}

// Prepare unified cone sample from any light type.
LightSample lights_prepare_sample(vec3 hit_pos, RTLightData light) {
	LightSample s;

	vec3 to_light = light.position - hit_pos;
	float dist_sq = dot(to_light, to_light);
	float inv_dist = inversesqrt(dist_sq + 1e-10);
	float dist = dist_sq * inv_dist;

	float is_directional = (light.type == RT_LIGHT_TYPE_DIRECTIONAL) ? 1.0 : 0.0;

	// Cone axis.
	vec3 sphere_axis = to_light * inv_dist;
	vec3 dir_axis = -normalize(light.position);
	s.cone_axis = mix(sphere_axis, dir_axis, is_directional);

	// Distance (0 for directional = no falloff).
	s.distance_sq = mix(dist_sq, 0.0, is_directional);

	// Cone angle from subtended solid angle.
	float sin_theta_sphere = clamp(light.radius * inv_dist, 0.0, 1.0);
	float cos_theta_sphere = sqrt(max(0.0, 1.0 - sin_theta_sphere * sin_theta_sphere));
	float cos_theta_dir = cos(light.radius);
	s.cos_theta_max = mix(cos_theta_sphere, cos_theta_dir, is_directional);
	s.cos_theta_max = min(s.cos_theta_max, 0.999999);

	s.emission = light.emission;

	// Max shadow ray distance.
	float sphere_max = dist + light.radius;
	float dir_max = RT_RAY_T_MAX;
	s.max_distance = mix(sphere_max, dir_max, is_directional);

	return s;
}

// Sample a direction within the light's cone.
vec3 lights_sample_cone(LightSample ls, vec2 u, out float pdf) {
	float cos_theta = 1.0 - u.x * (1.0 - ls.cos_theta_max);
	float sin_theta = sqrt(max(0.0, 1.0 - cos_theta * cos_theta));
	float phi = 2.0 * PI * u.y;

	vec3 local_dir = vec3(sin_theta * cos(phi), sin_theta * sin(phi), cos_theta);
	vec3 L = lights_local_to_world(local_dir, ls.cone_axis);

	float solid_angle = 2.0 * PI * (1.0 - ls.cos_theta_max);
	pdf = 1.0 / max(solid_angle, 1e-10);

	return L;
}

// ============================================================================
// Rectangle Sampling (area lights)
// ============================================================================

// Rectangle seen from the shaded point, in the light's local axes: it spans [lo, hi] at distance z > 0.
struct LightRect {
	vec2 lo;
	vec2 hi;
	float z;
	float closest_distance; // To the nearest point of the rectangle.
};

// p_to_light goes from the shaded point to the light center. Returns false behind the light.
bool lights_get_rect(vec3 p_to_light, vec4 p_orientation, vec2 p_size, out LightRect r_rect) {
	vec3 center = lights_rotate(vec4(-p_orientation.xyz, p_orientation.w), p_to_light);
	r_rect.lo = center.xy - 0.5 * p_size;
	r_rect.hi = r_rect.lo + p_size;
	r_rect.z = max(center.z, 1e-5);
	r_rect.closest_distance = length(vec3(clamp(vec2(0.0), r_rect.lo, r_rect.hi), r_rect.z));
	return center.z > 0.0;
}

// Solid angle of the rectangle as two triangles (Van Oosterom and Strackee 1983). Unlike the sum of
// the corner angles, this keeps its relative precision for small solid angles.
float lights_rect_solid_angle(LightRect p_rect) {
	vec3 a = vec3(p_rect.lo, p_rect.z);
	vec3 b = vec3(p_rect.hi.x, p_rect.lo.y, p_rect.z);
	vec3 c = vec3(p_rect.hi, p_rect.z);
	vec3 d = vec3(p_rect.lo.x, p_rect.hi.y, p_rect.z);
	float la = length(a);
	float lb = length(b);
	float lc = length(c);
	float ld = length(d);
	vec2 size = p_rect.hi - p_rect.lo;
	float triple = p_rect.z * size.x * size.y; // Same triple product for both triangles.
	float ac = dot(a, c);
	float abc = la * lb * lc + dot(a, b) * lc + ac * lb + dot(b, c) * la;
	float acd = la * lc * ld + ac * ld + dot(a, d) * lc + dot(c, d) * la;
	return 2.0 * (atan(triple, abc) + atan(triple, acd));
}

// Samples a point of the rectangle, in its local axes relative to the shaded point.
// r_inv_pdf is the inverse of the solid angle density.
vec3 lights_sample_rect(LightRect p_rect, vec2 u, out float r_inv_pdf) {
	vec2 size = p_rect.hi - p_rect.lo;
	float z = p_rect.z;
	float solid_angle = lights_rect_solid_angle(p_rect);

	// Uniform area sampling where the rectangle is small or far: the density barely varies over it there,
	// and the angles below would cancel out.
	if (dot(size, size) < 0.04 * p_rect.closest_distance * p_rect.closest_distance || solid_angle < 0.01) {
		vec3 point = vec3(p_rect.lo + u * size, z);
		float dist_sq = dot(point, point);
		r_inv_pdf = z * size.x * size.y / (dist_sq * sqrt(dist_sq));
		return point;
	}

	// Uniform solid angle sampling, after Urena, Fajardo and King 2013, "An Area-Preserving
	// Parametrization for Spherical Rectangles". edge_z holds the local z of the normals of the planes
	// through the shaded point and the edges y = lo.y, x = hi.x, y = hi.y, x = lo.x.
	vec4 edge = vec4(-p_rect.lo.y, p_rect.hi.x, p_rect.hi.y, -p_rect.lo.x);
	float z_sq = z * z;
	vec4 edge_z = edge * inversesqrt(edge * edge + z_sq);
	vec4 corner_angles = acos(clamp(-edge_z * edge_z.yzwx, -1.0, 1.0));

	// Pick x so that the part of the rectangle left of it covers u.x of the solid angle.
	float phi = mix(2.0 * PI - corner_angles.z - corner_angles.w, corner_angles.x + corner_angles.y, u.x);
	float sin_phi = sin(phi);
	float n = cos(phi) * edge_z.x - edge_z.z;
	float sin_sq_lo = z_sq / (z_sq + edge.x * edge.x);
	float x = z * (n < 0.0 ? -sin_phi : sin_phi) * inversesqrt(max(n * n - sin_sq_lo * sin_phi * sin_phi, 1e-20));
	x = clamp(x, p_rect.lo.x, p_rect.hi.x);

	// On the line at x, uniform solid angle is uniform in the sine of the elevation.
	float line_dist_sq = x * x + z_sq;
	vec2 y_edges = vec2(p_rect.lo.y, p_rect.hi.y);
	vec2 sin_edges = y_edges * inversesqrt(line_dist_sq + y_edges * y_edges);
	float sin_y = mix(sin_edges.x, sin_edges.y, u.y);
	float y = sin_y * sqrt(line_dist_sq / max(1.0 - sin_y * sin_y, 1e-12));

	r_inv_pdf = solid_angle;
	return vec3(x, clamp(y, p_rect.lo.y, p_rect.hi.y), z);
}

// ============================================================================
// Attenuation
// ============================================================================

// Godot-style windowed distance attenuation, identical to the rasterizer's get_omni_attenuation().
// window = (1 - (d/range)^4)^2, combined with pow(d, -decay). Not clamped: lights closer than
// 1 unit must brighten past 1.0, which small-range fixture lights rely on.
float lights_get_attenuation(LightSample ls, float inv_max_range, float decay) {
	if (ls.distance_sq <= 0.0) {
		return 1.0; // Directional: no distance attenuation.
	}

	float distance = sqrt(ls.distance_sq);
	float atten = pow(max(distance, 0.0001), -decay);

	// Windowed falloff if range is finite (inv_max_range >= 0).
	if (inv_max_range >= 0.0) {
		float nd = distance * inv_max_range;
		nd *= nd;
		nd *= nd; // nd^4
		nd = max(1.0 - nd, 0.0);
		nd *= nd; // nd^2 window
		return atten * nd;
	}

	return atten;
}

// Area light attenuation from the distance to the nearest point of the rectangle, as in raster: the solid
// angle already falls off with the squared distance, so that much is taken out of the decay.
float lights_get_area_attenuation(float p_distance, float p_inv_max_range, float p_decay) {
	float atten = pow(max(p_distance, 0.0001), 2.0 - p_decay);
	if (p_inv_max_range >= 0.0) {
		float nd = p_distance * p_inv_max_range;
		nd *= nd;
		nd = max(1.0 - nd * nd, 0.0);
		atten *= nd * nd;
	}
	return atten;
}

// Per-light specular multiplier.
float lights_get_specular_multiplier(float specular_amount, float roughness) {
	if (specular_amount >= 0.0) {
		return specular_amount;
	} else {
		float r3 = roughness * roughness * roughness;
		return mix(0.0, r3, -specular_amount);
	}
}

// Projector tint for light-to-surface direction p_dir, using the rasterizer's mapping. 1.0 without a projector.
vec3 lights_projector_color(RTLightData light, vec3 p_dir) {
	if (light.projector_texture == RT_LIGHT_NO_PROJECTOR) {
		return vec3(1.0);
	}
	vec3 local = lights_rotate(vec4(-light.orientation.xyz, light.orientation.w), p_dir);
	vec2 uv;
	if (light.type == RT_LIGHT_TYPE_SPOT) {
		// Perspective onto [-1, 1] along -Z with the rasterizer's fov = 2 * spot angle, clamped below 90 degrees.
		// The texture's V axis points down.
		float omc = light.one_minus_cos_spot;
		float cot_spot = max(1.0 - omc, 0.0017453) * inversesqrt(max(omc * (2.0 - omc), 1e-8));
		vec2 ndc = local.xy * cot_spot / max(-local.z, 1e-4);
		uv = vec2(ndc.x, -ndc.y) * 0.5 + 0.5;
	} else {
		// Equirectangular panorama, as the rasterizer's decal atlas converts it to dual paraboloid: -Z at u = 0, down at v = 0.
		uv = vec2(fract(atan(-local.x, -local.z) * (0.5 / PI)), acos(clamp(-local.y, -1.0, 1.0)) * (1.0 / PI));
	}
	vec4 projector = textureLod(sampler2D(bindless_textures[nonuniformEXT(light.projector_texture)], rt_light_projector_sampler), uv, 0.0);
	return projector.rgb * projector.a;
}

#include "raytracing_shadow_query_inc.glsl"

// ============================================================================
// Shadow Ray (traceRayEXT pipeline)
// ============================================================================

#ifndef USE_SER
// Shadow and sky visibility rays have their own payload: tracing with the incoming one loses the result on RADV.
layout(location = 1) rayPayloadEXT PathPayload shadow_payload;
#endif

// Returns colored light transmittance.
// Uses SkipClosestHitShader so only any_hit (alpha test) and miss are invoked.
// TerminateOnFirstHit exits on the first opaque or stochastic alpha blocker.
// p_shadow_mask is the light's 8-bit shadow-caster group mask.
vec3 lights_trace_shadow_ray(vec3 origin, vec3 direction, float max_dist, uint p_shadow_mask, inout uint rng_state) {
#ifdef USE_RAY_QUERY_SHADOWS
	// Ray queries are faster but approximate custom or animated material outputs
	// with a direct albedo texture sample.
	return ray_query_shadow_transmittance(origin, direction, 0.001, max_dist - 0.001, p_shadow_mask, 0.0, rng_state);
#elif defined(USE_SER)
	PathPayload saved_payload = payload;
	PathState shadow_ps;
	shadow_ps.radiance = vec3(0.0);
	shadow_ps.throughput = vec3(1.0);
	shadow_ps.packed_bounces_flags = set_shadow_ray(0u);
	shadow_ps.rng_state = rng_state;
	shadow_ps.hit_t = 0.0;
	shadow_ps.offset_normal = vec3(0.0, 0.0, 1.0);
	shadow_ps.next_ray_dir = vec3(0.0, 0.0, 1.0);
	path_pack(payload, shadow_ps);

	hitObjectEXT hitObject;
	hitObjectTraceRayEXT(hitObject, tlas,
			gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsSkipClosestHitShaderEXT | gl_RayFlagsNoOpaqueEXT,
			p_shadow_mask, 0, 0, 0,
			origin, 0.001, direction, max_dist - 0.001, 0);

	shadow_ps = path_unpack(payload);
	rng_state = shadow_ps.rng_state;
	payload = saved_payload;
	return hitObjectIsHitEXT(hitObject) ? vec3(0.0) : shadow_ps.throughput;
#else
	// The miss shader copies accumulated transmittance to radiance.
	// If an opaque hit occurs, miss is never called and radiance stays vec3(0.0).
	PathState shadow_ps;
	shadow_ps.radiance = vec3(0.0);
	shadow_ps.throughput = vec3(1.0);
	shadow_ps.packed_bounces_flags = set_shadow_ray(0u);
	shadow_ps.rng_state = rng_state;
	shadow_ps.hit_t = 0.0;
	shadow_ps.offset_normal = vec3(0.0, 0.0, 1.0);
	shadow_ps.next_ray_dir = vec3(0.0, 0.0, 1.0);
	path_pack(shadow_payload, shadow_ps);

	traceRayEXT(tlas,
			gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsSkipClosestHitShaderEXT | gl_RayFlagsNoOpaqueEXT,
			p_shadow_mask, 0, 0, 0,
			origin, 0.001, direction, max_dist - 0.001, 1);

	// Unpack the colored visibility written by the miss shader.
	shadow_ps = path_unpack(shadow_payload);
	rng_state = shadow_ps.rng_state;
	return shadow_ps.radiance;
#endif
}

// What the shadow rays of one hit need to know about the surface.
struct ShadowReceiver {
	uint shadow_mask; // Shadow-caster groups it receives shadows from.
	// The surface shades lights behind it, so shadow rays leave from the light's side of the triangle.
	// hit_pos of the light functions is then the exact hit position, else it is already offset to the front.
	bool two_sided;
	vec3 face_normal; // Normal of the hit triangle, on the side the ray came from. Only with two_sided.
#ifdef RT_USES_SSS
	vec3 geometry_normal; // Smooth normal without normal mapping.
	int instance; // Custom index of the TLAS instance.
#endif
};

// Shadow transmittance from origin towards the light, blended towards 1 by the light's shadow opacity.
// Skips the trace when the path tracer draws no shadow for this light. p_receiver.shadow_mask filters the light's caster groups.
// p_ignore_own_instance is for subsurface scattering only.
vec3 lights_shadow_transmittance(RTLightData light, vec3 origin, vec3 direction, float max_dist, ShadowReceiver p_receiver, bool p_ignore_own_instance, inout uint rng_state) {
	if (p_receiver.two_sided) {
		vec3 light_side_origin = offset_ray_origin(origin, dot(p_receiver.face_normal, direction) < 0.0 ? -p_receiver.face_normal : p_receiver.face_normal);
		// Keep the end of the ray in place.
		max_dist -= dot(light_side_origin - origin, direction);
		origin = light_side_origin;
	}
	// The second test keeps the ray interval of lights_trace_shadow_ray() valid.
	if (light.shadow_opacity <= 0.001 || max_dist <= 0.002) {
		return vec3(1.0);
	}
	uint shadow_mask = (light.light_masks >> 24u) & p_receiver.shadow_mask;
	vec3 traced;
#ifdef RT_USES_SSS
	if (p_ignore_own_instance) {
		// Always a ray query: any-hit shaders cannot tell which instance the shadow ray left from.
		traced = ray_query_shadow_transmittance(origin, direction, 0.001, max_dist - 0.001, shadow_mask, 0.0, p_receiver.instance, rng_state);
	} else
#endif
	{
		traced = lights_trace_shadow_ray(origin, direction, max_dist, shadow_mask, rng_state);
	}
	return mix(vec3(1.0), traced, light.shadow_opacity);
}

// BRDF times NdotL for light from L, including the light's specular amount. r_transmittance is its shadow transmittance.
vec3 lights_evaluate_shadowed_brdf(RTLightData light, vec3 hit_pos, vec3 N, vec3 L, vec3 V, float max_dist, MaterialProperties material,
		ShadowReceiver p_receiver, inout uint rng_state, out vec3 r_transmittance) {
	vec3 brdf_diffuse, brdf_specular;
	float spec_mul = lights_get_specular_multiplier(light.specular_amount, material.roughness);

#ifdef RT_USES_SSS
	// Past the terminator the surface shadows itself, which would cut the scattered light off in a hard line.
	// Its own instance is ignored there, for the scattered light only.
	float geometry_NdotL = dot(p_receiver.geometry_normal, L);
	if (any(greaterThan(material.sssWrap, vec3(0.0))) && min(geometry_NdotL, dot(p_receiver.face_normal, L)) < 0.0) {
		vec3 scattered = evalScatteredDiffuse(N, L, V, material);
		// Fades normal mapped detail that faces the light out over the same band. 1 without normal mapping.
		vec3 fade = clamp((geometry_NdotL + material.sssWrap) / max(min(dot(N, L), 0.0) + material.sssWrap, vec3(1e-4)), 0.0, 1.0);
		vec3 result = scattered * fade;
		if (any(greaterThan(result, vec3(0.0)))) {
			result *= lights_shadow_transmittance(light, hit_pos, L, max_dist, p_receiver, true, rng_state);
		}
		if (godotShadesBackfacingLight(material)) {
			evalCombinedBRDFSeparate(N, L, V, material, brdf_diffuse, brdf_specular);
			result += (brdf_diffuse - scattered + brdf_specular * spec_mul) * lights_shadow_transmittance(light, hit_pos, L, max_dist, p_receiver, false, rng_state);
		}
		r_transmittance = vec3(1.0);
		return result;
	}
#endif

	r_transmittance = lights_shadow_transmittance(light, hit_pos, L, max_dist, p_receiver, false, rng_state);
	evalCombinedBRDFSeparate(N, L, V, material, brdf_diffuse, brdf_specular);
	return brdf_diffuse + brdf_specular * spec_mul;
}

// ============================================================================
// Next Event Estimation (NEE) - Direct Light Sampling
// ============================================================================

// gather_lights() packs every directional light before the positional ones.
uint lights_directional_count(uint light_count) {
	uint count = 0u;
	while (count < light_count && lights_get_type(count) == RT_LIGHT_TYPE_DIRECTIONAL) {
		count++;
	}
	return count;
}

// Surface terms of the light selection target, shared by all candidates of one hit.
struct LightTargetSurface {
	vec3 N;
	vec3 V;
	vec3 R; // Mirror direction of V.
	float diffuse; // Luminance of the diffuse reflectance.
	float backlit; // Luminance of the diffuse reflectance times BACKLIGHT.
	float specular_f0; // Luminance.
	float specular_f90;
	float specular_scale; // Energy compensation, 0 when direct specular is disabled.
	float roughness;
	float alpha;
	float alpha_squared;
	float NdotV;
	float defensive; // Small share for every light that may contribute.
	uint diffuse_mode;
	uint specular_mode;
	bool shades_backfacing;
	float min_NdotL; // See godotMinNdotL().
#ifdef RT_USES_SSS
	float sss_wrap; // Luminance of MaterialProperties::sssWrap.
#endif
};

LightTargetSurface lights_get_target_surface(vec3 N, vec3 V, MaterialProperties material) {
	LightTargetSurface s;
	s.N = N;
	s.V = V;
	s.R = reflect(-V, N);
	vec3 reflectance = baseColorToDiffuseReflectance(material.baseColor, material.metalness);
	vec3 f0 = baseColorToSpecularF0(material.baseColor, material.metalness, material.dielectricF0);
	s.diffuse = luminance(reflectance);
	s.backlit = luminance(reflectance * material.backlight);
	s.specular_f0 = luminance(f0);
	s.specular_f90 = godotF90(f0, material.metalness);
	s.specular_scale = (material.roughness <= 0.0 || material.specularMode == GODOT_SPECULAR_DISABLED) ? 0.0 : luminance(material.energyCompensation);
	s.roughness = material.roughness;
	s.alpha = material.roughness * material.roughness;
	s.alpha_squared = s.alpha * s.alpha;
	s.NdotV = clamp(dot(N, V), 0.00001, 1.0);
	s.defensive = 0.01 * (s.diffuse + s.backlit + s.specular_f0 * s.specular_scale) + 1e-4;
	s.diffuse_mode = material.diffuseMode;
	s.specular_mode = material.specularMode;
	s.shades_backfacing = godotShadesBackfacingLight(material);
	s.min_NdotL = godotMinNdotL(material);
#ifdef RT_USES_SSS
	s.sss_wrap = luminance(material.sssWrap);
#endif
	return s;
}

// Largest cosine to an axis over a cone of directions, p_cos_axis being the cosine at the cone center.
float lights_cone_max_cos(float p_cos_axis, float p_cos_cone, float p_sin_cone) {
	return p_cos_axis >= p_cos_cone ? 1.0 : p_cos_axis * p_cos_cone + sqrt(max(0.0, 1.0 - p_cos_axis * p_cos_axis)) * p_sin_cone;
}

// Approximate BRDF luminance (times NdotL) for light arriving from a cone around p_dir. Returns 0 only
// when the whole cone is behind a surface that ignores light from there.
float lights_target_brdf(LightTargetSurface s, vec3 p_dir, float p_cos_cone, float p_sin_cone, float p_specular_multiplier) {
	float NdotL_center = dot(s.N, p_dir);
	float NdotL_max = lights_cone_max_cos(NdotL_center, p_cos_cone, p_sin_cone);
	if (NdotL_max <= s.min_NdotL - 1e-3 && !s.shades_backfacing) {
		return 0.0;
	}
	float NdotL = max(NdotL_center, 0.5 * NdotL_max);

	float diffuse;
	if (s.diffuse_mode == GODOT_DIFFUSE_LAMBERT_WRAP) {
		diffuse = max(0.0, (NdotL + s.roughness) / ((1.0 + s.roughness) * (1.0 + s.roughness)));
	} else if (s.diffuse_mode == GODOT_DIFFUSE_TOON) {
		diffuse = smoothstep(-s.roughness, max(s.roughness, 0.01), NdotL);
	} else {
#ifdef RT_USES_SSS
		diffuse = max(NdotL + s.sss_wrap, 0.0) / ((1.0 + s.sss_wrap) * (1.0 + s.sss_wrap));
#else
		diffuse = max(NdotL, 0.0);
#endif
	}
	float value = (s.diffuse * diffuse + s.backlit * max(1.0 - diffuse, 0.0) + s.defensive) * ONE_OVER_PI;

	if (s.specular_scale * p_specular_multiplier > 0.0) {
		// Direction of the cone closest to the mirror direction.
		float RdotL = dot(s.R, p_dir);
		vec3 L = s.R;
		if (RdotL < p_cos_cone) {
			vec3 tangent = s.R - RdotL * p_dir;
			L = p_dir * p_cos_cone + tangent * (p_sin_cone * inversesqrt(max(dot(tangent, tangent), 1e-12)));
		}
		if (s.specular_mode == GODOT_SPECULAR_TOON) {
			float mid = (1.0 - s.roughness) * (1.0 - s.roughness);
			float half_width = s.roughness * 0.5;
			value += s.diffuse * smoothstep(mid - half_width, mid + half_width, dot(s.R, L)) * mid * p_specular_multiplier;
		} else if (NdotL > 0.0) {
			vec3 H = s.V + L;
			H *= inversesqrt(max(dot(H, H), 1e-12));
			// The cone blurs the lobe; half vectors spread half as much as directions.
			float alpha_squared = clamp(s.alpha_squared + 0.5 * (1.0 - p_cos_cone), 0.00001, 1.0);
			float D = GGX_D(alpha_squared, clamp(dot(s.N, H), 0.0, 1.0));
			float G2 = Smith_G2(s.alpha, s.alpha_squared, max(NdotL, 0.00001), s.NdotV);
			float f = 1.0 - clamp(dot(L, H), 0.0, 1.0);
			float f_sq = f * f;
			float F = s.specular_f0 + (s.specular_f90 - s.specular_f0) * f_sq * f_sq * f;
			value += max(F, 0.0) * D * G2 * NdotL * s.specular_scale * p_specular_multiplier;
		}
	}
	return value;
}

// Resampling target of one light: its approximate unshadowed contribution. Any positive value keeps
// lights_select() unbiased, so this returns 0 only when the light evaluation always returns 0.
// Reads the packed light directly to skip the fields most lights don't need.
float lights_get_target(LightTargetSurface s, uint idx, vec3 hit_pos, uint instance_layers, bool is_indirect_bounce) {
	uint masks = rt_light_buffer[idx].masks;
	// light_cull_mask: the light only affects intersecting layers.
	if ((masks & instance_layers & 0xFFFFFu) == 0u) {
		return 0.0;
	}
	uint type = bitfieldExtract(masks, 20, 2);

	vec3 position = rt_light_buffer[idx].position;
	float range = 0.0;
	vec3 to_light = -position;
	float dist_sq = 1.0;
	if (type != RT_LIGHT_TYPE_DIRECTIONAL) {
		range = rt_light_buffer[idx].range;
		to_light = position - hit_pos;
		dist_sq = dot(to_light, to_light);
		// Area lights measure their range from the rectangle, not the center.
		if (type != RT_LIGHT_TYPE_AREA && range > 0.0 && dist_sq > range * range) {
			return 0.0;
		}
	}

	vec2 emission_b_radius = unpackHalf2x16(rt_light_buffer[idx].emission_b_radius);
	// Negative lights subtract light, their importance is the magnitude.
	float power = luminance(abs(vec3(unpackHalf2x16(rt_light_buffer[idx].emission_rg), emission_b_radius.x)));
	vec2 energy = unpackHalf2x16(rt_light_buffer[idx].energy);
	if (is_indirect_bounce) {
		power *= abs(energy.y);
	}
	if (power <= 0.0) {
		return 0.0;
	}

	// Cone holding every direction the evaluation can sample.
	float dist = sqrt(dist_sq);
	vec3 dir = to_light / max(dist, 0.0001);
	float radius = emission_b_radius.y;
	float cos_cone = 1.0;
	float sin_cone = 0.0;

	if (type == RT_LIGHT_TYPE_DIRECTIONAL) {
		dir = normalize(to_light);
		cos_cone = min(cos(radius), 0.999999);
		sin_cone = sqrt(max(0.0, 1.0 - cos_cone * cos_cone));
	} else {
		float decay = unpackHalf2x16(rt_light_buffer[idx].attenuation_shadow).x;
		float inv_max_range = range > 0.0 ? 1.0 / range : -1.0;
		float atten;
		if (type == RT_LIGHT_TYPE_AREA) {
			vec4 q = vec4(unpackSnorm2x16(rt_light_buffer[idx].orientation_xy), unpackSnorm2x16(rt_light_buffer[idx].orientation_zw));
			vec2 size = vec2(rt_light_buffer[idx].area_width, rt_light_buffer[idx].area_height);
			LightRect rect;
			if (!lights_get_rect(to_light, q * inversesqrt(max(dot(q, q), 1e-8)), size, rect) || (range > 0.0 && rect.closest_distance > range)) {
				return 0.0;
			}
			atten = lights_get_area_attenuation(rect.closest_distance, inv_max_range, decay);
			power *= rt_light_buffer[idx].area_radiance_scale * lights_rect_solid_angle(rect);
			// Bounding sphere, with some margin. Inside it the rectangle can be in any direction.
			float bound = 0.505 * length(size);
			if (dist > bound) {
				sin_cone = bound / dist;
				cos_cone = sqrt(max(0.0, 1.0 - sin_cone * sin_cone));
			} else {
				cos_cone = -1.0;
			}
		} else {
			LightSample ls_atten;
			ls_atten.distance_sq = dist_sq;
			atten = lights_get_attenuation(ls_atten, inv_max_range, decay);
			if (radius > 0.01) {
				float sin_sphere = min(radius / max(dist, 0.0001), 1.0);
				cos_cone = min(sqrt(max(0.0, 1.0 - sin_sphere * sin_sphere)), 0.999999);
				sin_cone = sqrt(max(0.0, 1.0 - cos_cone * cos_cone));
			}
			if (type == RT_LIGHT_TYPE_SPOT) {
				vec4 q = vec4(unpackSnorm2x16(rt_light_buffer[idx].orientation_xy), unpackSnorm2x16(rt_light_buffer[idx].orientation_zw));
				vec3 spot_dir = lights_rotate(q * inversesqrt(max(dot(q, q), 1e-8)), vec3(0.0, 0.0, 1.0));
				vec2 spot = unpackHalf2x16(rt_light_buffer[idx].spot);
				// Smallest angle to the spot axis over the cone; the slack covers rounding.
				float one_minus_scos = max(1.0 - lights_cone_max_cos(dot(dir, spot_dir), cos_cone, sin_cone) - 1e-6 - 1e-3 * sin_cone, 0.0);
				if (one_minus_scos >= spot.x) {
					return 0.0;
				}
				atten *= 1.0 - pow(max(1e-4, one_minus_scos / spot.x), spot.y);
			}
		}
		// Bounds keep extreme decays finite.
		power *= min(atten, 1e18);
	}

	float brdf = lights_target_brdf(s, dir, cos_cone, sin_cone, abs(lights_get_specular_multiplier(energy.x, s.roughness)));
	if (brdf <= 0.0) {
		return 0.0;
	}
	return clamp(min(power, 1e18) * brdf, 1e-12, 1e18);
}

// Selects one light of rt_light_buffer[first, first + count) by resampled importance sampling (Talbot et
// al. 2005) with a streaming weighted choice (Chao 1982). contribution(r_idx) * r_weight estimates the
// sum over all lights without bias. Returns false if no candidate can contribute.
//
// Up to RT_LIGHT_RESERVOIR_SIZE lights are all weighed, making the weighted choice exactly proportional to the
// target. Beyond that, one candidate is drawn per equal-sized stratum of the index range. The strata's
// densities of any light add up to k / count, so with the balance heuristic every candidate's
// resampling weight is target * count / k.
bool lights_select(LightTargetSurface s, vec3 hit_pos, uint first, uint count, uint instance_layers, bool is_indirect_bounce,
		inout uint rng_state, out uint r_idx, out float r_weight) {
	r_idx = first;
	r_weight = 0.0;

	const uint k = min(uint(RT_LIGHT_RESERVOIR_SIZE), count);
	const float stride = float(count) / float(max(k, 1u));
	const bool choose_uniformly = rand(rng_state) < RT_LIGHT_UNIFORM_SHARE;
	float target_sum = 0.0;
	float selected_target = 0.0;
	float valid_count = 0.0;

	for (uint i = 0u; i < k; i++) {
		uint idx = first + (k == count ? i : min(uint((float(i) + rand(rng_state)) * stride), count - 1u));
		float target = lights_get_target(s, idx, hit_pos, instance_layers, is_indirect_bounce);
		if (target > 0.0) {
			target_sum += target;
			valid_count += 1.0;
			float share = choose_uniformly ? 1.0 / valid_count : target / target_sum;
			if (selected_target == 0.0 || rand(rng_state) < share) {
				r_idx = idx;
				selected_target = target;
			}
		}
	}

	if (selected_target == 0.0) {
		return false;
	}
	r_weight = stride / mix(selected_target / target_sum, 1.0 / valid_count, RT_LIGHT_UNIFORM_SHARE);
	return true;
}

// Unweighted contribution of one area light, one shadow ray.
vec3 lights_evaluate_area(RTLightData light, vec3 hit_pos, vec3 N, vec3 V, MaterialProperties material,
		inout uint rng_state, bool is_indirect_bounce, ShadowReceiver p_receiver) {
	LightRect rect;
	if (!lights_get_rect(light.position - hit_pos, light.orientation, light.area_size, rect)) {
		return vec3(0.0);
	}
	float atten = lights_get_area_attenuation(rect.closest_distance, light.inv_max_range, light.attenuation);
	if (atten <= 0.0) {
		return vec3(0.0);
	}

	float inv_pdf;
	vec3 point = lights_sample_rect(rect, rand2(rng_state), inv_pdf);
	float dist = length(point);
	vec3 L = lights_rotate(light.orientation, point / dist);
	if (dot(N, L) <= godotMinNdotL(material) && !godotShadesBackfacingLight(material)) {
		return vec3(0.0);
	}

	vec3 texture_color = vec3(1.0);
	if (light.projector_texture != RT_LIGHT_NO_PROJECTOR) {
		// Upright for a viewer facing the light, as in raster.
		vec2 uv = 1.0 - (point.xy - rect.lo) / light.area_size;
		uv.x = light.mirrored ? 1.0 - uv.x : uv.x;
		vec4 texel = textureLod(sampler2D(bindless_textures[nonuniformEXT(light.projector_texture)], rt_light_projector_sampler), uv, 0.0);
		texture_color = texel.rgb * texel.a;
		if (all(lessThanEqual(texture_color, vec3(0.0)))) {
			return vec3(0.0);
		}
	}

	vec3 shadow_transmittance;
	vec3 brdf_value = lights_evaluate_shadowed_brdf(light, hit_pos, N, L, V, dist, material, p_receiver, rng_state, shadow_transmittance);

	float indirect_mul = is_indirect_bounce ? light.indirect_energy : 1.0;

	return brdf_value * light.emission * texture_color * shadow_transmittance * (atten * inv_pdf * indirect_mul);
}

// Unweighted contribution of one omni, spot or area light, one shadow ray.
vec3 lights_evaluate_positional(RTLightData light, vec3 hit_pos, vec3 N, vec3 V, MaterialProperties material,
		inout uint rng_state, bool is_indirect_bounce, ShadowReceiver p_receiver) {
	if (light.type == RT_LIGHT_TYPE_AREA) {
		return lights_evaluate_area(light, hit_pos, N, V, material, rng_state, is_indirect_bounce, p_receiver);
	}

	vec3 to_light = light.position - hit_pos;
	float dist_sq = dot(to_light, to_light);

	// Early out: outside max range.
	if (light.max_range_squared != 0.0 && dist_sq > light.max_range_squared) {
		return vec3(0.0);
	}

	float dist = sqrt(dist_sq);
	vec3 L;
	float shadow_dist;

	if (light.radius <= 0.01) {
		// True point light: exact direction.
		L = to_light / max(dist, 0.0001);
		shadow_dist = dist;
	} else {
		// Sphere light: cone sampling for soft shadows.
		LightSample ls = lights_prepare_sample(hit_pos, light);
		float light_pdf;
		L = lights_sample_cone(ls, rand2(rng_state), light_pdf);
		float t_center = dot(to_light, L);
		vec3 perp = to_light - t_center * L;
		float perp_sq = dot(perp, perp);
		float dt = sqrt(max(0.0, light.radius * light.radius - perp_sq));
		shadow_dist = max(0.0, t_center - dt);
	}

	// Spot cone early-out.
	float spot_atten = 1.0;
	if (light.type == RT_LIGHT_TYPE_SPOT) {
		float one_minus_scos = 1.0 + dot(L, lights_rotate(light.orientation, vec3(0.0, 0.0, -1.0)));
		if (one_minus_scos >= light.one_minus_cos_spot) {
			return vec3(0.0);
		}
		float spot_rim = max(1e-4, one_minus_scos / light.one_minus_cos_spot);
		spot_atten = 1.0 - pow(spot_rim, light.inv_spot_attenuation);
	}

	// From the light center, as in raster, so area lights keep a sharp projection.
	vec3 projector_color = lights_projector_color(light, -to_light / max(dist, 0.0001));
	if (all(lessThanEqual(projector_color, vec3(0.0)))) {
		return vec3(0.0);
	}

	vec3 shadow_transmittance;
	vec3 brdf_value = lights_evaluate_shadowed_brdf(light, hit_pos, N, L, V, shadow_dist, material, p_receiver, rng_state, shadow_transmittance);

	// Distance attenuation.
	LightSample ls_atten;
	ls_atten.distance_sq = dist_sq;
	float atten = lights_get_attenuation(ls_atten, light.inv_max_range, light.attenuation) * spot_atten;

	float indirect_mul = is_indirect_bounce ? light.indirect_energy : 1.0;

	// NdotL is already included in brdf_value.
	return brdf_value * light.emission * projector_color * shadow_transmittance * atten * indirect_mul;
}

// Unweighted contribution of one directional light, one shadow ray.
vec3 lights_evaluate_directional(RTLightData light, vec3 hit_pos, vec3 N, vec3 V, MaterialProperties material,
		inout uint rng_state, bool is_indirect_bounce, ShadowReceiver p_receiver) {
	LightSample ls = lights_prepare_sample(hit_pos, light);
	float light_pdf;
	vec3 L = lights_sample_cone(ls, rand2(rng_state), light_pdf);

	if (dot(N, L) <= godotMinNdotL(material) && !godotShadesBackfacingLight(material)) {
		return vec3(0.0);
	}

	vec3 shadow_transmittance;
	vec3 brdf_value = lights_evaluate_shadowed_brdf(light, hit_pos, N, L, V, ls.max_distance, material, p_receiver, rng_state, shadow_transmittance);

	float indirect_mul = is_indirect_bounce ? light.indirect_energy : 1.0;

	return brdf_value * light.emission * shadow_transmittance * indirect_mul;
}

// NEE with one shadow ray to a single light selected among all lights.
vec3 lights_evaluate_direct_lighting(
		vec3 hit_pos,
		vec3 N,
		vec3 V,
		MaterialProperties material,
		inout uint rng_state,
		bool is_indirect_bounce,
		uint light_count,
		uint instance_layers,
		ShadowReceiver p_receiver) {
	LightTargetSurface surface = lights_get_target_surface(N, V, material);
	uint idx;
	float select_weight;
	if (!lights_select(surface, hit_pos, 0u, light_count, instance_layers, is_indirect_bounce, rng_state, idx, select_weight)) {
		return vec3(0.0);
	}

	RTLightData light = lights_get(idx);
	vec3 contribution;
	if (light.type == RT_LIGHT_TYPE_DIRECTIONAL) {
		contribution = lights_evaluate_directional(light, hit_pos, N, V, material,
				rng_state, is_indirect_bounce, p_receiver);
	} else {
		contribution = lights_evaluate_positional(light, hit_pos, N, V, material,
				rng_state, is_indirect_bounce, p_receiver);
	}
	return contribution * select_weight;
}

// NEE with up to two shadow rays: one to a directional light and one to a
// positional light, each selected within its own group.
vec3 lights_evaluate_direct_lighting_per_group(
		vec3 hit_pos,
		vec3 N,
		vec3 V,
		MaterialProperties material,
		inout uint rng_state,
		bool is_indirect_bounce,
		uint light_count,
		uint instance_layers,
		ShadowReceiver p_receiver) {
	vec3 result = vec3(0.0);
	uint directional_count = lights_directional_count(light_count);
	LightTargetSurface surface = lights_get_target_surface(N, V, material);

	uint idx;
	float select_weight;
	if (lights_select(surface, hit_pos, 0u, directional_count, instance_layers, is_indirect_bounce, rng_state, idx, select_weight)) {
		vec3 contribution = lights_evaluate_directional(lights_get(idx), hit_pos, N, V, material,
				rng_state, is_indirect_bounce, p_receiver);
		result += contribution * select_weight;
	}
	if (lights_select(surface, hit_pos, directional_count, light_count - directional_count, instance_layers, is_indirect_bounce, rng_state, idx, select_weight)) {
		vec3 contribution = lights_evaluate_positional(lights_get(idx), hit_pos, N, V, material,
				rng_state, is_indirect_bounce, p_receiver);
		result += contribution * select_weight;
	}
	return result;
}
