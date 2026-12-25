// Ray cone texture footprints, shared by the closest-hit and any-hit shaders: both must sample a blended layer's
// alpha at the same mip, or its coverage is applied twice.
//
// Requires (before this file): raytracing_hit_inc.glsl, raytracing_material_eval_inc.glsl, payload, scene_data_block.

// Ray cones only follow primary and mirror paths: rough bounces blur texture detail away.
bool rt_ray_cone_active() {
	return (RT_FLAGS & RT_FLAG_RAY_CONES_ENABLED) != 0u && rt_ray_is_singular(payload.packed_bounces_flags);
}

// World-space edges p1 - p0 and p2 - p0 of the hit triangle.
void rt_hit_triangle_edges(GeometryData p_geom, uvec3 p_indices, out vec3 r_e1, out vec3 r_e2) {
#ifdef RT_RAY_CONE_POSITION_FETCH
	vec3 p0 = gl_HitTriangleVertexPositionsEXT[0];
	vec3 p1 = gl_HitTriangleVertexPositionsEXT[1];
	vec3 p2 = gl_HitTriangleVertexPositionsEXT[2];
#else
	vec3 p0 = fetch_position_vertex(p_geom, p_indices.x);
	vec3 p1 = fetch_position_vertex(p_geom, p_indices.y);
	vec3 p2 = fetch_position_vertex(p_geom, p_indices.z);
#endif
	mat3 model_rotation = mat3(gl_ObjectToWorldEXT);
	r_e1 = model_rotation * (p1 - p0);
	r_e2 = model_rotation * (p2 - p0);
}

// UV area per world area of a triangle. p_world_area is the length of its edges' cross product.
float rt_uv_density(vec2 p_uv_edge1, vec2 p_uv_edge2, float p_world_area) {
	return p_world_area > 0.0 ? abs(p_uv_edge1.x * p_uv_edge2.y - p_uv_edge1.y * p_uv_edge2.x) / p_world_area : 0.0;
}

float rt_triangle_uv_density(GeometryData p_geom, uvec3 p_indices, uint p_byte_offset, uint p_scale_packed, float p_world_area) {
	if (p_byte_offset == OFFSET_NONE || p_geom.attribute_address == 0ul) {
		return 0.0;
	}
	vec2 uv0 = fetch_uv_vertex(p_geom, p_byte_offset, p_scale_packed, p_indices.x);
	return rt_uv_density(fetch_uv_vertex(p_geom, p_byte_offset, p_scale_packed, p_indices.y) - uv0,
			fetch_uv_vertex(p_geom, p_byte_offset, p_scale_packed, p_indices.z) - uv0, p_world_area);
}

// Width of the camera pixel cone at the hit. Mirrors are treated as flat (no curvature spread).
float rt_pixel_cone_width() {
	mat4 projection = scene_data_block.data.projection_matrix;
	float pixel_size = 2.0 / (float(gl_LaunchSizeEXT.y) * abs(projection[1][1]));
	if (projection[3][3] != 0.0) {
		return pixel_size; // Orthogonal: constant world size.
	}
	vec3 camera_pos = vec3(scene_data_block.data.inv_view_matrix[0].w, scene_data_block.data.inv_view_matrix[1].w, scene_data_block.data.inv_view_matrix[2].w);
	return pixel_size * (distance(gl_WorldRayOriginEXT, camera_pos) + gl_HitTEXT);
}

// UV footprint of the pixel cone for a mapping of p_density (UV area per world area), zero when inactive.
// Across the ray and stretched by 1 / cos along it; orientation in UV space is arbitrary.
void rt_ray_cone_gradients(float p_density, vec3 p_normal, out vec2 r_ddx, out vec2 r_ddy) {
	r_ddx = vec2(0.0);
	r_ddy = vec2(0.0);
	if (!rt_ray_cone_active() || p_density <= 0.0) {
		return;
	}
	float across = sqrt(p_density) * rt_pixel_cone_width();
	r_ddx.x = across;
	r_ddy.y = across / max(abs(dot(p_normal, gl_WorldRayDirectionEXT)), 1e-3);
}

// UV density of a material UV channel: mesh UV density times UV scale, or the scale alone for triplanar mapping.
float rt_channel_uv_density(MaterialUVChannel p_ch, float p_mesh_density) {
	float scale_area = abs(p_ch.scale.x * p_ch.scale.y);
	if (!p_ch.triplanar) {
		return p_mesh_density * scale_area;
	}
	return p_ch.object_space ? scale_area / pow(abs(determinant(mat3(gl_ObjectToWorldEXT))), 2.0 / 3.0) : scale_area;
}

// p_mesh_density must match the channel's mesh UV set.
void rt_material_uv_apply_cone(inout MaterialUV r_muv, MaterialUVChannel p_ch, float p_mesh_density, vec3 p_normal) {
	rt_ray_cone_gradients(rt_channel_uv_density(p_ch, p_mesh_density), p_normal, r_muv.uv_ddx, r_muv.uv_ddy);
}
