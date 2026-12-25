// Custom shader globals for RT hit groups (closest-hit and any-hit).
// Include under #ifdef RT_CUSTOM_HIT_GROUP, outside main().
// Requires: bindless_textures[] and rt_entry_material() already declared.

layout(buffer_reference, std140) readonly buffer CustomMaterialUniforms{
	/* RT_CUSTOM_UNIFORM_MEMBERS */
};

// Shared vertex/fragment built-ins at global scope so that the vertex function,
// texture #defines, and fragment_globals functions can all access them.
// Assigned to real hit values in main() before use.
CustomMaterialUniforms material = CustomMaterialUniforms(uint64_t(0));
MaterialData rt_mat; // Assigned in main() before rt_run_fragment_shader() is called.
vec3 vertex = vec3(0.0);
vec3 normal = vec3(0.0, 0.0, 1.0);
vec3 tangent = vec3(1.0, 0.0, 0.0);
vec3 binormal = vec3(0.0, 1.0, 0.0);
vec2 uv_interp = vec2(0.0);
vec2 uv2_interp = vec2(0.0);
vec4 color_interp = vec4(1.0);
vec3 view = vec3(0.0, 0.0, -1.0);
mat4 read_model_matrix = mat4(1.0);
mat3 model_normal_matrix = mat3(1.0);
// Writable so vertex code can override them (billboard shaders).
mat4 rt_modelview_matrix = mat4(1.0);
mat3 rt_modelview_normal_matrix = mat3(1.0);
mat4 read_view_matrix = mat4(1.0);
mat4 inv_view_matrix = mat4(1.0);
mat4 projection_matrix = mat4(1.0);
mat4 inv_projection_matrix = mat4(1.0);
float global_time = 0.0;
vec2 read_viewport_size = vec2(1.0);
bool rt_front_facing = true;
vec2 rt_screen_uv = vec2(0.0);
vec4 rt_frag_coord = vec4(0.0);
float alpha_antialiasing_edge = 0.0;
vec2 alpha_texture_coordinate = vec2(0.0);
// Vertex-stage built-ins with no RT equivalent; writes are discarded.
vec4 position = vec4(0.0);
vec4 instance_custom = vec4(0.0); // Filled by hit setup only when the material uses INSTANCE_CUSTOM.
float rt_point_size = 1.0;
int rt_instance_id = 0;
int rt_vertex_id = 0;
float roughness = 0.5;
uvec4 bone_attrib = uvec4(0);
vec4 weight_attrib = vec4(0.0);
vec4 custom0_attrib = vec4(0.0);
vec4 custom1_attrib = vec4(0.0);
vec4 custom2_attrib = vec4(0.0);
vec4 custom3_attrib = vec4(0.0);
vec3 eye_offset = vec3(0.0);
float global_prev_time = 0.0;

// Global so rt_run_fragment_shader() can `return` on discard and keep its outputs.
vec3 albedo = vec3(1.0);
float alpha = 1.0;
float metallic = 0.0;
float specular = 0.5;
vec3 emission = vec3(0.0);
float emission_indirect = 1.0;
vec3 normal_map = vec3(0.5, 0.5, 1.0);
float normal_map_depth = 1.0;
float ao = 1.0;
float ao_light_affect = 0.0;
vec3 backlight = vec3(0.0);
float sss_strength = 0.0;
float rim = 0.0;
float rim_tint = 0.0;
float clearcoat = 0.0;
float clearcoat_roughness = 0.0;
float anisotropy = 0.0;
vec2 anisotropy_flow = vec2(1.0, 0.0);
float alpha_scissor_threshold = -1.0; // Negative until the shader writes ALPHA_SCISSOR_THRESHOLD; 0 keeps every texel, as in raster.
float alpha_hash_scale = 1.0;
vec3 light_vertex = vec3(0.0);
vec2 rt_point_coord = vec2(0.0);
float rt_depth = 0.0;
float premul_alpha = 1.0;
vec4 custom_radiance = vec4(0.0);
vec4 custom_irradiance = vec4(0.0);
vec4 transmittance_color = vec4(0.0);
float transmittance_depth = 0.0;
float transmittance_boost = 0.0;
// Raster-only builtin. FOG writes are discarded.
vec4 fog = vec4(0.0);

// IN_SHADOW_PASS. Shadow rays are the shadow pass of the path tracer, and they never run a closest-hit shader.
#ifdef RT_STAGE_ANY_HIT
#define RT_IN_SHADOW_PASS is_shadow_ray(payload.packed_bounces_flags)
#else
#define RT_IN_SHADOW_PASS false
#endif

#ifndef ViewIndex
#define ViewIndex 0
#endif
#ifndef SHADER_SPACE_FAR
#define SHADER_SPACE_FAR 0.0
#endif

// There are no screen textures yet while tracing. ShaderCompiler turns reads of the color and depth textures into
// rt_screen_texture() and rt_depth_texture(); everything else (textureSize()) sees bindless slot 0.
#define depth_buffer bindless_textures[0]
#define color_buffer bindless_textures[0]
#define normal_roughness_buffer bindless_textures[0]

// SCENE_DEPTH; far (0.0) except for primary transparent hits.
float rt_scene_depth = 0.0;

// Only what is behind this pixel is known, so reads further than this from it (in screen UV) see nothing.
// Refraction stays within it, while screen-space ray marches do not find false hits.
const float RT_SCREEN_READ_RADIUS = 0.1;

// Brightness of the screen texture. The fragment code runs with white and with black, and the difference is the
// share of the light behind the surface that it lets through (see raytracing_custom_fragment_inc.glsl).
float rt_screen_value = 0.0;

bool rt_screen_read_known(vec2 p_uv) {
	return all(lessThan(abs(p_uv - rt_screen_uv), vec2(RT_SCREEN_READ_RADIUS)));
}

vec4 rt_screen_texture(vec2 p_uv) {
	return vec4(vec3(rt_screen_read_known(p_uv) ? rt_screen_value : 0.0), 1.0);
}

vec4 rt_depth_texture(vec2 p_uv) {
	return vec4(rt_screen_read_known(p_uv) ? rt_scene_depth : 0.0, 0.0, 0.0, 1.0);
}

// texelFetch()
vec4 rt_screen_texture(ivec2 p_pixel) {
	return rt_screen_texture((vec2(p_pixel) + 0.5) / read_viewport_size);
}

vec4 rt_depth_texture(ivec2 p_pixel) {
	return rt_depth_texture((vec2(p_pixel) + 0.5) / read_viewport_size);
}

// textureProj()
vec4 rt_screen_texture(vec3 p_uv) {
	return rt_screen_texture(p_uv.xy / p_uv.z);
}

vec4 rt_depth_texture(vec3 p_uv) {
	return rt_depth_texture(p_uv.xy / p_uv.z);
}

vec4 rt_screen_texture(vec4 p_uv) {
	return rt_screen_texture(p_uv.xy / p_uv.w);
}

vec4 rt_depth_texture(vec4 p_uv) {
	return rt_depth_texture(p_uv.xy / p_uv.w);
}

// Hit shaders have no neighboring pixels. dFdx/dFdy evaluate their argument a second time with VERTEX moved by one pixel
// along the hit triangle, which is what flat shading with cross(dFdx(VERTEX), dFdy(VERTEX)) needs. Anything not computed
// from VERTEX inside the argument itself (locals, varyings, UV) has a derivative of zero.
vec3 rt_vertex_base = vec3(0.0);
vec3 rt_vertex_ddx = vec3(0.0);
vec3 rt_vertex_ddy = vec3(0.0);

bool rt_vertex_move(vec3 p_offset) {
	vertex = rt_vertex_base + p_offset;
	return true;
}

// Arguments are evaluated from left to right. They must be computed values: glslang copies plain variables only once
// all arguments are evaluated.
float rt_derivative(float p_base, bool p_moved, float p_neighbor, bool p_restored) {
	return p_neighbor - p_base;
}

vec2 rt_derivative(vec2 p_base, bool p_moved, vec2 p_neighbor, bool p_restored) {
	return p_neighbor - p_base;
}

vec3 rt_derivative(vec3 p_base, bool p_moved, vec3 p_neighbor, bool p_restored) {
	return p_neighbor - p_base;
}

vec4 rt_derivative(vec4 p_base, bool p_moved, vec4 p_neighbor, bool p_restored) {
	return p_neighbor - p_base;
}

#undef dFdx
#undef dFdy
#undef dFdxFine
#undef dFdyFine
#undef dFdxCoarse
#undef dFdyCoarse
#define dFdx(p) rt_derivative((p) + 0.0, rt_vertex_move(rt_vertex_ddx), (p) + 0.0, rt_vertex_move(vec3(0.0)))
#define dFdy(p) rt_derivative((p) + 0.0, rt_vertex_move(rt_vertex_ddy), (p) + 0.0, rt_vertex_move(vec3(0.0)))
#define dFdxFine(p) dFdx(p)
#define dFdyFine(p) dFdy(p)
#define dFdxCoarse(p) dFdx(p)
#define dFdyCoarse(p) dFdy(p)

// View space steps to the neighboring pixels on a plane, for a ray in p_direction that hit it at p_distance.
// Oriented as in the rasterizer: x to the right and y down as seen from the ray's origin.
void rt_vertex_derivatives_setup(vec3 p_direction, float p_distance, vec3 p_plane_normal) {
	rt_vertex_base = vertex;
	vec3 up = abs(p_direction.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(0.0, 0.0, 1.0);
	vec3 right = normalize(cross(p_direction, up));
	vec3 down = cross(p_direction, right);
	float facing = dot(p_direction, p_plane_normal);
	facing = facing < 0.0 ? min(facing, -0.01) : max(facing, 0.01);
	float pixel = p_distance * 2.0 / max(abs(projection_matrix[1][1]) * read_viewport_size.y, 1.0);
	rt_vertex_ddx = (right - p_direction * (dot(right, p_plane_normal) / facing)) * pixel;
	rt_vertex_ddy = (down - p_direction * (dot(down, p_plane_normal) / facing)) * pixel;
}

// Non-zero keeps 1.0 / fwidth() finite.
const float RT_FWIDTH_EPSILON = 1e-6;

float rt_fwidth(float value) {
	return RT_FWIDTH_EPSILON;
}

vec2 rt_fwidth(vec2 value) {
	return vec2(RT_FWIDTH_EPSILON);
}

vec3 rt_fwidth(vec3 value) {
	return vec3(RT_FWIDTH_EPSILON);
}

vec4 rt_fwidth(vec4 value) {
	return vec4(RT_FWIDTH_EPSILON);
}

#include "raytracing_custom_texture_inc.glsl"

/* RT_CUSTOM_TEXTURE_DEFINES */
/* RT_CUSTOM_FRAGMENT_GLOBALS */

/* RT_CUSTOM_VERTEX_FUNCTION */
/* RT_CUSTOM_FRAGMENT_FUNCTION */
