// Custom shader fragment setup for RT hit groups (closest-hit and any-hit).
// Include inside main() under #ifdef RT_CUSTOM_HIT_GROUP.
//
// Required variables before inclusion:
//   uint  rt_geometry_idx   -- geometry/material index
//   vec3  rt_hit_pos        -- world-space hit position
//   vec2  rt_uv             -- interpolated UV
//   vec2  rt_uv2            -- interpolated UV2
//   vec3  rt_normal         -- world-space geometry normal (flipped like raster DO_SIDE_CHECK)
//   vec3  rt_tangent        -- world-space tangent
//   vec3  rt_bitangent      -- world-space bitangent
//   bool  rt_front_face     -- FRONT_FACING equivalent
//
// Required bindings/types:
//   rt_entry_material(), CustomMaterialUniforms, scene_data_block

rt_mat = rt_entry_material(rt_geometry_idx);
material = CustomMaterialUniforms(rt_mat.uniform_address);

// Matrices.
mat4 rt_view_matrix = transpose(mat4(scene_data_block.data.view_matrix[0],
		scene_data_block.data.view_matrix[1],
		scene_data_block.data.view_matrix[2],
		vec4(0.0, 0.0, 0.0, 1.0)));

GeometryData rt_geom = geometries[rt_geometry_idx];
#ifdef RT_USES_INSTANCE_CUSTOM
instance_custom = fetch_instance_custom(rt_geom, uint(gl_PrimitiveID));
#endif
read_model_matrix = mat4(gl_ObjectToWorldEXT);
mat4 rt_world_to_object = mat4(gl_WorldToObjectEXT);
// MODEL_MATRIX and the object space of MultiMeshes and particles are those of the single instance, as in raster.
mat4 rt_instance_transform;
if (fetch_merged_instance_transform(rt_geom, uint(gl_PrimitiveID), rt_instance_transform)) {
	read_model_matrix = read_model_matrix * rt_instance_transform;
	rt_world_to_object = inverse(rt_instance_transform) * rt_world_to_object;
}
// Matches the rasterizer's uniform-scale case; instance scale flags that would
// select the inverse-transpose form are not available to hit shaders.
model_normal_matrix = mat3(read_model_matrix);
read_view_matrix = rt_view_matrix;
inv_view_matrix = transpose(mat4(scene_data_block.data.inv_view_matrix[0],
		scene_data_block.data.inv_view_matrix[1],
		scene_data_block.data.inv_view_matrix[2],
		vec4(0.0, 0.0, 0.0, 1.0)));
projection_matrix = scene_data_block.data.projection_matrix;
inv_projection_matrix = scene_data_block.data.inv_projection_matrix;
read_viewport_size = scene_data_block.data.viewport_size;
global_time = scene_data_block.data.time;

vertex = (rt_world_to_object * vec4(rt_hit_pos, 1.0)).xyz;
normal = mat3(rt_world_to_object) * rt_normal;
tangent = mat3(rt_world_to_object) * rt_tangent;
binormal = mat3(rt_world_to_object) * rt_bitangent;
uv_interp = rt_uv;
uv2_interp = rt_uv2;
color_interp = rt_color * fetch_instance_color(rt_geom, uint(gl_PrimitiveID));
// VIEW is view-space in the rasterizer; rotate the incoming ray to match.
view = -normalize(mat3(rt_view_matrix) * gl_WorldRayDirectionEXT);
rt_front_facing = rt_front_face;
rt_screen_uv = vec2(gl_LaunchIDEXT.xy) / vec2(gl_LaunchSizeEXT.xy);
rt_frag_coord = vec4(gl_LaunchIDEXT.xy, 0.0, 1.0);

mat4 rt_default_modelview_matrix = rt_view_matrix * read_model_matrix;
rt_modelview_matrix = rt_default_modelview_matrix;
rt_modelview_normal_matrix = mat3(rt_modelview_matrix);

// Captured geometry already went through vertex(); re-running it must only produce the varyings.
bool rt_captured = (rt_geom.flags & FLAG_CAPTURED) != 0u;
vec3 rt_captured_vertex = vertex;
vec3 rt_captured_normal = normal;
vec3 rt_captured_tangent = tangent;
vec3 rt_captured_binormal = binormal;

// Run vertex shader (computes varyings, may modify built-ins).
/* RT_CUSTOM_VERTEX_CALL */

if (rt_captured) {
	vertex = rt_captured_vertex;
	normal = rt_captured_normal;
	tangent = rt_captured_tangent;
	binormal = rt_captured_binormal;
	rt_modelview_matrix = rt_default_modelview_matrix;
	rt_modelview_normal_matrix = mat3(rt_modelview_matrix);
}

// Post-vertex transform: object-space -> view-space (mirrors rasterizer post-vertex,
// honoring MODELVIEW_MATRIX overrides from the vertex code).
vertex = (rt_modelview_matrix * vec4(vertex, 1.0)).xyz;
normal = normalize(rt_modelview_normal_matrix * normal);
tangent = normalize(rt_modelview_normal_matrix * tangent);
binormal = normalize(rt_modelview_normal_matrix * binormal);

#ifdef RT_USES_SCENE_DEPTH
rt_scene_depth = payload_peel_scene_depth(payload);
#endif

// Fragment outputs are globals, reset per invocation.
light_vertex = vertex;

#ifdef RT_USES_DERIVATIVES
{
	vec3 rt_plane_normal = normal;
	if ((rt_geom.flags & FLAG_PROCEDURAL) == 0u) {
		uint rt_i0, rt_i1, rt_i2;
		get_triangle_indices(rt_geom, rt_i0, rt_i1, rt_i2);
		vec3 rt_p0 = fetch_position_vertex(rt_geom, rt_i0);
		mat3 rt_model_view = mat3(rt_view_matrix) * mat3(gl_ObjectToWorldEXT);
		vec3 rt_face = cross(rt_model_view * (fetch_position_vertex(rt_geom, rt_i1) - rt_p0),
				rt_model_view * (fetch_position_vertex(rt_geom, rt_i2) - rt_p0));
		float rt_face_length = length(rt_face);
		rt_plane_normal = rt_face_length > 0.0 ? rt_face / rt_face_length : normal;
	}
	rt_vertex_derivatives_setup(-view, gl_HitTEXT, rt_plane_normal);
}
#endif

// A call so that `discard` (rewritten to `return`) only exits the fragment code.
#if defined(RT_USES_SCREEN_TEXTURE) && defined(RT_STAGE_CLOSEST_HIT)
vec3 rt_transmission = vec3(0.0);
if ((rt_mat.flags & RT_MAT_FLAG_TRANSPARENT) == 0u) {
	rt_screen_value = 0.5; // Nothing is traced behind opaque surfaces, so they get a neutral gray.
	rt_run_fragment_shader();
} else {
	// The outputs start from their defaults again in the second run, as the code may read them before writing.
	vec3 rt_first_normal = normal;
	vec3 rt_first_tangent = tangent;
	vec3 rt_first_binormal = binormal;
	rt_screen_value = 1.0;
	rt_run_fragment_shader();
	vec3 rt_white_albedo = albedo;
	vec3 rt_white_emission = emission;

	normal = rt_first_normal;
	tangent = rt_first_tangent;
	binormal = rt_first_binormal;
	light_vertex = vertex;
	albedo = vec3(1.0);
	alpha = 1.0;
	metallic = 0.0;
	roughness = 0.5;
	specular = 0.5;
	emission = vec3(0.0);
	normal_map = vec3(0.5, 0.5, 1.0);
	normal_map_depth = 1.0;
	ao = 1.0;
	backlight = vec3(0.0);
	rt_screen_value = 0.0;
	rt_run_fragment_shader();
	rt_transmission = rt_white_emission - emission;
	if ((rt_mat.flags & RT_MAT_FLAG_UNSHADED) != 0u) {
		rt_transmission += rt_white_albedo - albedo;
	}
	rt_transmission = clamp(rt_transmission, vec3(0.0), vec3(1.0));
}
#else
rt_run_fragment_shader();
#endif
