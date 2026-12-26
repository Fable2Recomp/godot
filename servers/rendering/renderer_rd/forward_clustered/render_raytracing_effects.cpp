/**************************************************************************/
/*  render_raytracing_effects.cpp                                         */
/**************************************************************************/
/*                         This file is part of:                          */
/*                             GODOT ENGINE                               */
/*                        https://godotengine.org                         */
/**************************************************************************/
/* Copyright (c) 2014-present Godot Engine contributors (see AUTHORS.md). */
/* Copyright (c) 2007-2014 Juan Linietsky, Ariel Manzur.                  */
/*                                                                        */
/* Permission is hereby granted, free of charge, to any person obtaining  */
/* a copy of this software and associated documentation files (the        */
/* "Software"), to deal in the Software without restriction, including    */
/* without limitation the rights to use, copy, modify, merge, publish,    */
/* distribute, sublicense, and/or sell copies of the Software, and to     */
/* permit persons to whom the Software is furnished to do so, subject to  */
/* the following conditions:                                              */
/*                                                                        */
/* The above copyright notice and this permission notice shall be         */
/* included in all copies or substantial portions of the Software.        */
/*                                                                        */
/* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,        */
/* EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF     */
/* MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. */
/* IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY   */
/* CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,   */
/* TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE      */
/* SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.                 */
/**************************************************************************/

#include "render_raytracing_effects.h"

#include "servers/rendering/renderer_rd/bindless_block.h"
#include "servers/rendering/renderer_rd/forward_clustered/render_forward_clustered.h"
#include "servers/rendering/renderer_rd/forward_clustered/render_raytracing.h"
#include "servers/rendering/renderer_rd/storage_rd/light_storage.h"
#include "servers/rendering/renderer_rd/storage_rd/material_storage.h"
#include "servers/rendering/renderer_rd/storage_rd/mesh_storage.h"
#include "servers/rendering/renderer_rd/storage_rd/render_data_rd.h"
#include "servers/rendering/renderer_rd/uniform_set_cache_rd.h"

using namespace RendererSceneRenderImplementation;

void RTEffects::initialize() {
	if (shadow_version.is_valid() || !RD::get_singleton()->has_feature(RD::SUPPORTS_RAY_QUERY)) {
		return;
	}

	Vector<String> modes;
	modes.push_back("\n");
	modes.push_back("\n#define USE_MSAA\n");
	shadow_shader.initialize(modes);
	shadow_version = shadow_shader.version_create();

	for (uint32_t i = 0; i < SHADOW_VARIANT_MAX; i++) {
		if (_get_shadow_shader_rd(ShadowVariant(i)).is_null()) {
			shadow_shader.version_free(shadow_version);
			shadow_version = RID();
			return;
		}
	}
	for (uint32_t i = 0; i < SHADOW_VARIANT_MAX; i++) {
		shadow_pipelines[i].create_compute_pipeline(_get_shadow_shader_rd(ShadowVariant(i)));
	}
}

RTEffects::ShadowVariant RTEffects::_get_shadow_variant(const RenderDataRD *p_render_data) {
	return p_render_data->render_buffers->get_msaa_3d() == RSE::VIEWPORT_MSAA_DISABLED ? SHADOW_VARIANT_DEFAULT : SHADOW_VARIANT_MSAA;
}

RID RTEffects::_get_shadow_shader_rd(ShadowVariant p_variant) {
	return shadow_shader.version_get_shader(shadow_version, p_variant);
}

RID RTEffects::_update_bindless_uniform_set(RenderRaytracing *p_raytracing) {
	BindlessBlock *bindless_block = p_raytracing->get_bindless_block();
	if (!bindless_block || !bindless_block->is_initialized()) {
		return RID();
	}

	bool valid = bindless_uniform_set.is_valid() && RD::get_singleton()->uniform_set_is_valid(bindless_uniform_set);
	if (valid && bindless_version == bindless_block->get_version()) {
		return bindless_uniform_set;
	}
	if (valid) {
		RD::get_singleton()->free_rid(bindless_uniform_set);
	}
	bindless_uniform_set = bindless_block->create_uniform_set(_get_shadow_shader_rd(), 2);
	bindless_version = bindless_block->get_version();
	return bindless_uniform_set;
}

bool RTEffects::assign_directional_shadows(RenderDataRD *p_render_data) {
	RendererRD::LightStorage *light_storage = RendererRD::LightStorage::get_singleton();
	RaytracedShadowSlots &slots = p_render_data->raytraced_directional_shadows;
	slots.clear();
	for (uint32_t i = 0; i < uint32_t(p_render_data->lights->size()); i++) {
		const RID light_instance = (*p_render_data->lights)[i];
		// Culling only collects the scene when a light passes the same test.
		if (light_storage->light_directional_draws_shadow(light_storage->light_instance_get_base_light(light_instance))) {
			slots.add(light_instance);
		}
	}
	return slots.count > 0;
}

bool RTEffects::prepare_directional_shadows(RenderRaytracing *p_raytracing, RTViewportState *p_state, const RenderDataRD *p_render_data) {
	ERR_FAIL_NULL_V(p_raytracing, false);
	const ShadowVariant variant = _get_shadow_variant(p_render_data);
	if (!is_supported() || shadow_pipelines[variant].get_rid().is_null() || !p_state || p_state->tlas.is_null()) {
		return false;
	}
	if (_update_bindless_uniform_set(p_raytracing).is_null()) {
		return false;
	}

	const Ref<RenderSceneBuffersRD> &rb = p_render_data->render_buffers;
	const RenderSceneDataRD *scene_data = p_render_data->scene_data;
	const Size2i size = rb->get_internal_size();
	const uint32_t layers = p_render_data->raytraced_directional_shadows.count * scene_data->view_count;
	// With MSAA, up to two shadows and the exact depth between them, see raytraced_shadow.glsl.
	const RD::DataFormat format = variant == SHADOW_VARIANT_MSAA ? RD::DATA_FORMAT_R32G32_SFLOAT : RD::DATA_FORMAT_R8_UNORM;
	if (rb->has_texture(RB_SCOPE_RT_EFFECTS, RB_RT_SHADOW)) {
		const RD::TextureFormat current = rb->get_texture_format(RB_SCOPE_RT_EFFECTS, RB_RT_SHADOW);
		if (current.array_layers != layers || current.format != format) {
			rb->clear_context(RB_SCOPE_RT_EFFECTS);
		}
	}
	if (!rb->has_texture(RB_SCOPE_RT_EFFECTS, RB_RT_SHADOW)) {
		RD::TextureFormat tf;
		tf.format = format;
		tf.width = size.width;
		tf.height = size.height;
		tf.array_layers = layers;
		tf.texture_type = RD::TEXTURE_TYPE_2D_ARRAY;
		tf.usage_bits = RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_STORAGE_BIT;
		if (rb->create_texture_from_format(RB_SCOPE_RT_EFFECTS, RB_RT_SHADOW, tf).is_null()) {
			return false;
		}
	}

	if (p_state->effects_ubo.is_null()) {
		p_state->effects_ubo = RD::get_singleton()->uniform_buffer_create(sizeof(ParamsUBO));
		RD::get_singleton()->set_resource_name(p_state->effects_ubo, "RT Effects UBO");
	}
	ParamsUBO params = {};
	for (uint32_t v = 0; v < scene_data->view_count; v++) {
		RendererRD::MaterialStorage::store_camera(scene_data->get_view_projection(v).inverse(), params.inv_projection[v]);
	}
	RendererRD::MaterialStorage::store_transform(scene_data->cam_transform, params.view_to_world);
	params.screen_size[0] = size.width;
	params.screen_size[1] = size.height;
	params.lod_threshold = scene_data->screen_mesh_lod_threshold * size.width;
	params.sample_count = variant == SHADOW_VARIANT_MSAA ? 1 << int32_t(rb->get_msaa_3d()) : 1;
	RD::get_singleton()->buffer_update(p_state->effects_ubo, 0, sizeof(ParamsUBO), &params);

	if (p_state->effects_uniform_set.is_valid() && RD::get_singleton()->uniform_set_is_valid(p_state->effects_uniform_set)) {
		RD::get_singleton()->free_rid(p_state->effects_uniform_set);
	}
	RID default_buffer = RendererRD::MeshStorage::get_singleton()->get_default_rd_storage_buffer();
	const RID material_buffer = p_raytracing->get_material_buffer();
	Vector<RD::Uniform> uniforms;
	uniforms.push_back(RD::Uniform(RD::UNIFORM_TYPE_ACCELERATION_STRUCTURE, 0, p_state->tlas));
	uniforms.push_back(RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 1, p_state->geometry_buffer.is_valid() ? p_state->geometry_buffer : default_buffer));
	uniforms.push_back(RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 2, material_buffer.is_valid() ? material_buffer : default_buffer));
	uniforms.push_back(RD::Uniform(RD::UNIFORM_TYPE_SAMPLER, 3, RendererRD::MaterialStorage::get_singleton()->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_LINEAR_WITH_MIPMAPS, RSE::CANVAS_ITEM_TEXTURE_REPEAT_ENABLED)));
	uniforms.push_back(RD::Uniform(RD::UNIFORM_TYPE_UNIFORM_BUFFER, 4, p_state->effects_ubo));
	p_state->effects_uniform_set = RD::get_singleton()->uniform_set_create(uniforms, _get_shadow_shader_rd(), 1, true);
	return p_state->effects_uniform_set.is_valid();
}

void RTEffects::trace_directional_shadows(const RTViewportState *p_state, const RenderDataRD *p_render_data) {
	RendererRD::LightStorage *light_storage = RendererRD::LightStorage::get_singleton();
	const RaytracedShadowSlots &slots = p_render_data->raytraced_directional_shadows;
	const Ref<RenderSceneBuffersRD> &rb = p_render_data->render_buffers;
	const uint32_t view_count = p_render_data->scene_data->view_count;
	const Size2i size = rb->get_internal_size();
	const ShadowVariant variant = _get_shadow_variant(p_render_data);
	const RID shader_rd = _get_shadow_shader_rd(variant);
	const RID mask = rb->get_texture(RB_SCOPE_RT_EFFECTS, RB_RT_SHADOW);

	RD::get_singleton()->draw_command_begin_label("Ray Traced Directional Shadows");
	RD::ComputeListID compute_list = RD::get_singleton()->compute_list_begin();
	RD::get_singleton()->compute_list_bind_compute_pipeline(compute_list, shadow_pipelines[variant].get_rid());
	RD::get_singleton()->compute_list_bind_uniform_set(compute_list, p_state->effects_uniform_set, 1);
	RD::get_singleton()->compute_list_bind_uniform_set(compute_list, bindless_uniform_set, 2);
	for (uint32_t v = 0; v < view_count; v++) {
		RD::Uniform u_depth(RD::UNIFORM_TYPE_TEXTURE, 0, variant == SHADOW_VARIANT_MSAA ? rb->get_depth_msaa(v) : rb->get_depth_texture(v));
		RD::Uniform u_mask(RD::UNIFORM_TYPE_IMAGE, 1, mask);
		RD::get_singleton()->compute_list_bind_uniform_set(compute_list, UniformSetCacheRD::get_singleton()->get_cache(shader_rd, 0, u_depth, u_mask), 0);
		for (uint32_t s = 0; s < slots.count; s++) {
			const RID light_instance = slots.light_instances[s];
			const RID light = light_storage->light_instance_get_base_light(light_instance);
			const Vector3 direction = light_storage->light_instance_get_base_transform(light_instance).basis.xform(Vector3(0, 0, 1)).normalized();

			ShadowPushConstant push_constant = {};
			push_constant.direction[0] = direction.x;
			push_constant.direction[1] = direction.y;
			push_constant.direction[2] = direction.z;
			// Like shadow maps, without the casters that only shadow each other when path tracing (SELF_SHADOWING).
			push_constant.mask = p_state->shadow_groups.ray_mask_for_caster_mask(light_storage->light_get_shadow_caster_mask(light)) & ~uint32_t(p_state->shadow_groups.self_shadow_bit);
			push_constant.view = v;
			push_constant.layer = RaytracedShadowSlots::get_layer(s, v, view_count);
			RD::get_singleton()->compute_list_set_push_constant(compute_list, &push_constant, sizeof(ShadowPushConstant));
			RD::get_singleton()->compute_list_dispatch_threads(compute_list, size.width, size.height, 1);
		}
	}
	RD::get_singleton()->compute_list_end();
	RD::get_singleton()->draw_command_end_label();
}

RTEffects::~RTEffects() {
	for (PipelineDeferredRD &pipeline : shadow_pipelines) {
		pipeline.free();
	}
	if (bindless_uniform_set.is_valid() && RD::get_singleton()->uniform_set_is_valid(bindless_uniform_set)) {
		RD::get_singleton()->free_rid(bindless_uniform_set);
	}
	if (shadow_version.is_valid()) {
		shadow_shader.version_free(shadow_version);
	}
}
