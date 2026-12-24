#[compute]

#version 450

#extension GL_EXT_samplerless_texture_functions : enable

#VERSION_DEFINES

// Builds the quadtree that raytracing_sky_inc.glsl draws sky directions from.
//
// A leaf weighs the radiance its cell adds to the sphere, minus the average radiance of the sky. Dim parts are left to
// the bounce rays (Karlik et al. 2019, "MIS Compensation"), and a uniform sky ends up with nothing to sample.

#define MODE_LEAVES 0u // Radiance times solid angle of every cell.
#define MODE_REDUCE 1u // Sums a level into the one above it.
#define MODE_COMPENSATE 2u // Subtracts the average.
#define MODE_FINISH 3u // Writes the header.

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform texture2D source_radiance; // Octahedral, with a border.

// Four header floats (total, levels, unused, unused), then the nodes with four floats each.
layout(set = 0, binding = 1, std430) restrict buffer Importance {
	float data[];
}
importance;

layout(push_constant, std430) uniform Params {
	uint mode;
	uint level; // MODE_REDUCE: the level to write.
	uint levels;
	uint cell_texels; // Texels per cell side.
}
params;

// Skies whose bright parts hold less than this share of the light are not sampled.
#define MIN_SHARE 0.001

#define PI 3.141592653589

// Index of the first weight stored in the nodes of p_level.
uint level_offset(uint p_level) {
	return 4u + 4u * (((1u << (2u * p_level)) - 1u) / 3u);
}

float node_sum(uint p_level, uint p_node) {
	uint first = level_offset(p_level) + p_node * 4u;
	return importance.data[first] + importance.data[first + 1u] + importance.data[first + 2u] + importance.data[first + 3u];
}

uint morton_compact(uint p_x) {
	p_x &= 0x5555u;
	p_x = (p_x | (p_x >> 1u)) & 0x3333u;
	p_x = (p_x | (p_x >> 2u)) & 0x0F0Fu;
	return (p_x | (p_x >> 4u)) & 0x00FFu;
}

uvec2 leaf_cell(uint p_leaf) {
	return uvec2(morton_compact(p_leaf), morton_compact(p_leaf >> 1u));
}

// Solid angle per unit of octahedral UV area at the center of a cell.
float cell_jacobian(uvec2 p_cell) {
	vec2 oct = (vec2(p_cell) + 0.5) / float(1u << params.levels) * 2.0 - 1.0;
	vec3 v = vec3(oct, 1.0 - abs(oct.x) - abs(oct.y));
	v.xy -= max(-v.z, 0.0) * sign(v.xy);
	float len = length(v);
	return 4.0 / (len * len * len);
}

// Average luminance over the cell and one texel around it, which filtering blends into its edges.
float cell_luminance(uvec2 p_cell) {
	ivec2 size = textureSize(source_radiance, 0);
	int border = (size.x - int(params.cell_texels << params.levels)) / 2;
	ivec2 first = border + ivec2(p_cell * params.cell_texels) - 1;
	int side = int(params.cell_texels) + 2;
	float sum = 0.0;
	for (int y = 0; y < side; y++) {
		for (int x = 0; x < side; x++) {
			ivec2 texel = clamp(first + ivec2(x, y), ivec2(0), size - 1);
			float luminance = dot(texelFetch(source_radiance, texel, 0).rgb, vec3(0.2126, 0.7152, 0.0722));
			sum += isnan(luminance) || isinf(luminance) ? 0.0 : max(luminance, 0.0);
		}
	}
	return sum / float(side * side);
}

void main() {
	uint index = gl_GlobalInvocationID.x;
	uint leaf_count = 1u << (2u * params.levels);

	if (params.mode == MODE_LEAVES) {
		if (index < leaf_count) {
			uvec2 cell = leaf_cell(index);
			importance.data[level_offset(params.levels - 1u) + index] = cell_luminance(cell) * cell_jacobian(cell);
		}
	} else if (params.mode == MODE_REDUCE) {
		if (index < 4u << (2u * params.level)) {
			importance.data[level_offset(params.level) + index] = node_sum(params.level + 1u, index);
		}
	} else if (params.mode == MODE_COMPENSATE) {
		float sum = node_sum(0u, 0u);
		if (index == 0u) {
			importance.data[0] = sum; // For MODE_FINISH.
		}
		if (index < leaf_count) {
			float average = sum / (4.0 * PI * float(leaf_count));
			uint leaf = level_offset(params.levels - 1u) + index;
			importance.data[leaf] = max(importance.data[leaf] - average * cell_jacobian(leaf_cell(index)), 0.0);
		}
	} else if (index == 0u) {
		float total = node_sum(0u, 0u);
		importance.data[0] = total > MIN_SHARE * importance.data[0] ? total : 0.0;
		importance.data[1] = float(params.levels);
		importance.data[2] = 0.0;
		importance.data[3] = 0.0;
	}
}
