// Sky radiance and, in the closest-hit stage, importance sampling of it.
// Requires: raytracing_inc.glsl, raytracing_common_inc.glsl.

#ifdef USE_RADIANCE_OCTMAP_ARRAY

layout(set = 0, binding = 7) uniform texture2DArray radiance_octmap;
layout(set = 0, binding = 8) uniform sampler radiance_sampler;

// Array-backed octahedral radiance: roughness selects the prefiltered array
// layer (with a blend between adjacent layers). Ray/hit stages have no
// screen-space derivatives, so the intra-layer mip is fixed at 0.0; roughness is
// represented entirely by the layer selection.
vec3 radiance_octmap_sample(vec2 p_oct_uv, float p_roughness) {
	float layer;
	float blend = modf(clamp(p_roughness, 0.0, 1.0) * MAX_ROUGHNESS_LOD, layer);
	vec3 a = textureLod(sampler2DArray(radiance_octmap, radiance_sampler), vec3(p_oct_uv, layer), 0.0).rgb;
	vec3 b = textureLod(sampler2DArray(radiance_octmap, radiance_sampler), vec3(p_oct_uv, layer + 1.0), 0.0).rgb;
	return mix(a, b, blend);
}

#else

layout(set = 0, binding = 7) uniform texture2D radiance_octmap;
layout(set = 0, binding = 8) uniform sampler radiance_sampler;

// Single-texture octahedral radiance: roughness maps to the mip LOD.
vec3 radiance_octmap_sample(vec2 p_oct_uv, float p_roughness) {
	return textureLod(sampler2D(radiance_octmap, radiance_sampler), p_oct_uv, clamp(p_roughness, 0.0, 1.0) * MAX_ROUGHNESS_LOD).rgb;
}

#endif // USE_RADIANCE_OCTMAP_ARRAY

// Sky seen by a ray that leaves the scene. The octmap already contains the environment fog.
vec3 rt_sky_radiance(vec3 p_world_dir) {
	return radiance_octmap_sample(rt_sky_oct_uv(p_world_dir), 0.0) * scene_data_block.data.IBL_exposure_normalization;
}

#ifdef RT_STAGE_CLOSEST_HIT

// Quadtree over the octahedral square, built by sky_importance.glsl. A node holds the weights of its four children
// (bit 0: x, bit 1: y); the 4^l nodes of level l start at index (4^l - 1) / 3, in Morton order.
layout(set = 0, binding = 43, std430) readonly buffer RTSkyImportance {
	float total; // 0 when there is nothing to sample: no sky, a uniform one, or the setting is off.
	float levels;
	vec2 pad;
	vec4 nodes[];
}
rt_sky_importance;

bool rt_sky_sampling_enabled() {
	return rt_sky_importance.total > 0.0;
}

// A rotation, as cameras are orthonormalized.
mat3 rt_world_to_sky() {
	return scene_data_block.data.radiance_inverse_xform * mat3(scene_data_block.data.inv_view_matrix);
}

uint rt_morton_spread(uint p_x) {
	p_x = (p_x | (p_x << 4u)) & 0x0F0Fu;
	p_x = (p_x | (p_x << 2u)) & 0x3333u;
	return (p_x | (p_x << 1u)) & 0x5555u;
}

uint rt_morton_compact(uint p_x) {
	p_x &= 0x5555u;
	p_x = (p_x | (p_x >> 1u)) & 0x3333u;
	p_x = (p_x | (p_x >> 2u)) & 0x0F0Fu;
	return (p_x | (p_x >> 4u)) & 0x00FFu;
}

// Solid angle density of rt_sky_sample().
float rt_sky_pdf(vec3 p_world_dir) {
	if (!rt_sky_sampling_enabled()) {
		return 0.0;
	}
	uint levels = uint(rt_sky_importance.levels);
	uint size = 1u << levels;
	vec3 dir = normalize(rt_world_to_sky() * p_world_dir);
	uvec2 cell = min(uvec2(vec3_to_oct(dir) * float(size)), uvec2(size - 1u));
	uint morton = rt_morton_spread(cell.x) | (rt_morton_spread(cell.y) << 1u);
	uint last_level = ((1u << (2u * (levels - 1u))) - 1u) / 3u;
	float weight = rt_sky_importance.nodes[last_level + (morton >> 2u)][morton & 3u];
	// The octahedral map covers 4 * l1^3 steradians per unit of its UV area.
	float l1 = abs(dir.x) + abs(dir.y) + abs(dir.z);
	return weight / rt_sky_importance.total * float(size * size) / (4.0 * l1 * l1 * l1);
}

// Draws a direction in proportion to the sky's brightness above its average. Returns false without one.
bool rt_sky_sample(inout uint r_rng_state, out vec3 r_world_dir, out float r_pdf) {
	r_world_dir = vec3(0.0, 1.0, 0.0);
	r_pdf = 0.0;
	if (!rt_sky_sampling_enabled()) {
		return false;
	}
	uint levels = uint(rt_sky_importance.levels);
	uint node = 0u;
	uint level_start = 0u;
	float u = rand(r_rng_state);
	for (uint level = 0u; level < levels; level++) {
		if (level == 4u) {
			u = rand(r_rng_state); // Every level uses up 2 of the 24 random bits.
		}
		vec4 weights = rt_sky_importance.nodes[level_start + node];
		float x = u * (weights.x + weights.y + weights.z + weights.w);
		uint child = 0u;
		while (child < 3u && x >= weights[child]) {
			x -= weights[child];
			child++;
		}
		if (weights[child] <= 0.0) {
			return false; // Only by rounding.
		}
		u = min(x / weights[child], 1.0 - 1.0 / 16777216.0);
		level_start += 1u << (2u * level);
		node = node * 4u + child;
	}
	vec2 cell = vec2(rt_morton_compact(node), rt_morton_compact(node >> 1u));
	vec2 oct_uv = (cell + rand2(r_rng_state)) / float(1u << levels);
	r_world_dir = normalize(transpose(rt_world_to_sky()) * oct_to_vec3(oct_uv * 2.0 - 1.0));
	r_pdf = rt_sky_pdf(r_world_dir);
	return r_pdf > 0.0;
}

// Share of the light from one direction that rt_sky_sample() accounts for, the bounce ray adding the rest (power
// heuristic). Rounded to what the payload stores, so that both parts add up to exactly 1.
// p_bounce_pdf: density of the bounce ray, 0 where it does not follow a known one and keeps everything.
float rt_sky_nee_share(float p_sky_pdf, float p_bounce_pdf) {
	if (!(p_sky_pdf > 0.0) || !(p_bounce_pdf > 0.0)) { // Also when not a number.
		return 0.0;
	}
	float ratio = p_bounce_pdf / p_sky_pdf;
	return floor(255.0 / (1.0 + ratio * ratio) + 0.5) / 255.0;
}

#endif // RT_STAGE_CLOSEST_HIT
