// The ray tracing scene for compute shaders that trace it with ray queries. Uses set 1, bindings 0 to 3, and the bindless
// block as set 2. The includer may use the other bindings of set 1.

#extension GL_EXT_ray_query : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_ARB_gpu_shader_int64 : require
#extension GL_EXT_nonuniform_qualifier : require

// Order matters: the second file uses definitions of the first. The formatter would also remove the semicolons of the
// unnamed blocks.
// clang-format off
#include "raytracing_inc.glsl"
#include "raytracing_hit_inc.glsl"

layout(set = 1, binding = 0) uniform accelerationStructureEXT tlas;

layout(set = 1, binding = 1, std430) readonly buffer GeometryBuffer {
	GeometryData geometries[];
};

layout(set = 1, binding = 2, std430) readonly buffer MaterialBuffer {
	MaterialData materials[];
};
// clang-format on

#include "raytracing_entry_material_inc.glsl"

layout(set = 1, binding = 3) uniform sampler SAMPLER_LINEAR_WITH_MIPMAPS_REPEAT;

layout(set = 2, binding = 4) uniform texture2D bindless_textures[];

#include "raytracing_shadow_query_inc.glsl"
