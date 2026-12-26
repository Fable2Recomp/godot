/**************************************************************************/
/*  render_forward_clustered_pt.cpp                                       */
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

// ---------------------------------------------------------------------------
// Path tracer synchronization
// ---------------------------------------------------------------------------
//
// Most of the path traced scene is read through raw device addresses: the hit shaders and the RT fog shadows fetch
// vertices, indices, attributes, instance data and material uniforms from the addresses in RT_GeometryData and
// RT_MaterialData, and BLAS builds read their vertex and index buffers the same way. The draw graph only sees
// resources bound through uniform sets, vertex and index bindings and RD calls, so it can't order these accesses.
// Instead of tracking them one by one, every view runs in fixed phases separated by full barriers. A full barrier
// orders every command recorded before it, including those of earlier views and frames, ahead of every command
// recorded after it. No dependency has to be declared anywhere.
//
// The phases of one view, as recorded by _render_scene():
//
//   1. Captures and merges. _record_rt_captures() draws deformed surfaces into the capture arena. build_tlas() then
//      copies them into their cache entries and bakes MultiMesh and particle surfaces into merged buffers. Everything
//      this phase reads and writes is bound or copied through RD, so the graph orders it. Only this phase writes data
//      that is later read through device addresses.
//   -- barrier --  (recorded by RD::acceleration_structure_build_batch())
//   2. Builds. One batch: all dirty BLAS builds, then all BLAS refits, then both TLASes of the view. The batch adds
//      barriers of its own: one before the TLAS builds, which read the BLASes, and one each time the shared scratch
//      buffer is full at its maximum size. The work recorded after the batch overlaps it: the geometry and material
//      tables, decal volumes, scene UBO, sky setup, pre-opaque compositor effects, lights and clusters. None of it may
//      read what the batch builds or write what the batch reads.
//   -- barrier --  (untracked_barrier() before the volumetric fog)
//   3. Readers. The volumetric fog, the trace and the copies of its output. Nothing here may write a buffer that is
//      read through a device address.
//   -- barrier --  (untracked_barrier() after the trace, when the view has an rt_state)
//
// Each barrier protects:
//   - Before the builds: they read, through device addresses, the vertices phase 1 wrote and the mesh data other
//     systems wrote earlier. It also keeps them behind earlier batches, which used the same scratch memory and BLASes.
//   - Before the readers: the fog and the trace read the structures just built. The batch is untracked, so binding
//     the TLAS in a uniform set doesn't order the trace after its build. It also keeps the reads of the batch ahead of
//     the writes of later views and frames.
//   - After the trace: the captures and merges of later views, and other systems in later frames (particles,
//     MultiMesh buffers, mesh surface updates), rewrite buffers the fog and the trace read through device addresses.
//     Their writes are tracked, but the graph doesn't know those buffers were read.
//
// Phase 1 needs no barrier in front of it: earlier batches are behind the barrier before their readers, and earlier
// fog and traces behind the barrier after their trace.
//
// What doesn't need a barrier:
//   - Initial buffer contents. Buffers created with data are uploaded by transfer workers, and
//     RD::buffer_get_device_address() makes the frame wait for that upload. Taking the address is enough.
//   - TLAS instances. The CPU writes them into mapped buffers that aren't reused until their frame is done.
//   - Anything bound through a uniform set (tables, lights, decals, params, textures): the graph orders it as usual.
//
// Acceleration structures don't reference each other: unlike RD::tlas_build(), the batch adds no BLAS to TLAS links.
// Rebuilding or refitting a BLAS leaves every TLAS built from it stale until that TLAS is rebuilt. That's safe because
// every view rebuilds both of its TLASes in its own batch, after its BLAS updates and before its trace, so a BLAS
// updated by a later view only affects TLASes that were already traced. A BLAS may appear only once per batch, since
// the builds of a batch run concurrently. The decal TLAS is the exception: build_decal_volumes() uses the tracked
// RD::blas_build() and RD::tlas_build(), which the graph orders by itself.
//
// Views that are rasterized with ray traced effects run the same phases, spread over the raster frame by three hooks:
//
//   1. and 2. _raytraced_effects_begin(), before the depth prepass. What overlaps the builds is the rest of the raster
//      frame up to the effects: sky, depth prepass, shadow maps, GI and screen-space effects. It only reads the mesh and
//      instance buffers the builds read, and writes none that is read through a device address.
//   -- barrier --  (untracked_barrier() at the start of _raytraced_effects_render(), before the light buffers)
//   3. The effects, which read the scene with ray queries from compute shaders. What they write is bound through
//      uniform sets, so the graph orders the opaque pass after them.
//   -- barrier --  (untracked_barrier() after the effects, when there are any)
//
// Nothing after the last barrier may trace the scene or follow device addresses. An effect that traces from the opaque
// pass has to move that barrier to _raytraced_effects_end(). Without any effect no hook records anything.
//
// Cost: three full barriers per view plus the ones in the batch. Each drains the queue; only the work recorded between
// the batch and the barrier before the readers overlaps the builds.
//
// Checks: in DEV builds, rendering/pathtracing/debug/strict_validation verifies the addresses in the tables and that
// no TLAS is traced after a BLAS it references was freed, rebuilt or refit (render_raytracing_validation.h). Missing
// barriers are not detected. A new pass belongs in the phase matching what it reads and writes; otherwise it needs a
// barrier of its own.

#include "render_forward_clustered_pt.h"

#include "core/config/project_settings.h"
#include "servers/rendering/renderer_rd/environment/fog.h"
#include "servers/rendering/renderer_rd/forward_clustered/scene_shader_raytracing.h"
#include "servers/rendering/renderer_rd/storage_rd/light_storage.h"
#include "servers/rendering/renderer_rd/storage_rd/mesh_storage.h"
#include "servers/rendering/renderer_rd/storage_rd/particles_storage.h"
#include "servers/rendering/renderer_rd/storage_rd/texture_storage.h"
#include "servers/rendering/renderer_rd/uniform_set_cache_rd.h"
#include "servers/rendering/rendering_device.h"
#include "servers/rendering/rendering_server_default.h" // IWYU pragma: keep. RENDER_TIMESTAMP macro uses RSG.

using namespace RendererSceneRenderImplementation;

#define RB_DATA_PATH_TRACING SNAME("path_tracing")

void RenderForwardClusteredPT::_render_scene(RenderDataRD *p_render_data, const Color &p_default_bg_color) {
	ERR_FAIL_NULL(p_render_data);

	Ref<RenderSceneBuffersRD> rb = p_render_data->render_buffers;
	ERR_FAIL_COND(rb.is_null());
	Ref<RenderBufferDataForwardClustered> rb_data;
	if (rb->has_custom_data(RB_SCOPE_FORWARD_CLUSTERED)) {
		// Our forward clustered custom data buffer will only be available when we're rendering our normal view.
		// This will not be available when rendering reflection probes.
		rb_data = rb->get_custom_data(RB_SCOPE_FORWARD_CLUSTERED);
	}
	bool is_reflection_probe = p_render_data->reflection_probe.is_valid();

	bool use_rt = !is_reflection_probe && pathtracing_is_used(p_render_data->environment, p_render_data->viewport) && _setup_rt();
	Ref<RenderBufferDataPathTracing> pt_data;
	bool preparing = false;
	if (use_rt && rb_data.is_valid()) {
		// Culling made the same check, and only gathered what this view needs.
		preparing = pathtracing_is_preparing(rb);
		if (rb->has_custom_data(RB_DATA_PATH_TRACING)) {
			pt_data = rb->get_custom_data(RB_DATA_PATH_TRACING);
		} else {
			pt_data.instantiate();
			rb->set_custom_data(RB_DATA_PATH_TRACING, pt_data);
		}
		pt_data->preparing = preparing;
		pt_data->last_used_frame = RSG::rasterizer->get_frame_number();
		if (preparing) {
			// Culling gathered what either renderer needs, so trace right away if nothing has to be compiled.
			preparing = _prepare_path_tracing(p_render_data, pt_data.ptr());
			use_rt = !preparing;
		}
		pt_data->traced = use_rt;
	}
	const bool timing_enabled = use_rt &&
			RendererEnvironmentStorage::get_singleton()->environment_get_pathtracing_debug_mode(p_render_data->environment) == SceneShaderRaytracing::RT_DEBUG_TIMING_HEATMAP &&
			RD::get_singleton()->has_feature(RD::SUPPORTS_SHADER_DEVICE_CLOCK);
	if (!use_rt) {
		if (!preparing) {
			_clear_shader_request(rb); // Path tracing is off.
		}
		rb->clear_context(RB_SCOPE_RT_TIMING); // Otherwise update_uniform_set() does it, once the pipeline doesn't use it anymore.
		_age_out_motion_vectors(p_render_data);

		// Path tracing is off for this view: drop any denoiser state
		if (rb_data.is_valid()) {
			if (raytracing && raytracing->dlss_rr_has_buffers(rb.ptr())) {
				raytracing->dlss_rr_free_buffers(rb.ptr());
			}
			rb->clear_context(RB_SCOPE_PT_DENOISER);
			RendererRD::OIDN2Denoiser::free_viewport_data(rb.ptr());
			RendererRD::OIDN3Denoiser::free_viewport_data(rb.ptr());
			rb->set_depth_reconstruct_requested(false);
		}
		if (preparing && !global_pipeline_data_required.use_motion_vectors) {
			// Nothing was rasterized with motion vectors yet. Compiling those shaders just for the time until path tracing is
			// ready would stop the game for seconds, so do without the effects that need them.
			skip_temporal_effects = true;
			rb->set_upscaler_ready(false);
			p_render_data->scene_data->taa_jitter = Vector2();
			p_render_data->scene_data->prev_taa_jitter = Vector2();
		}
		RenderForwardClustered::_render_scene(p_render_data, p_default_bg_color);
		skip_temporal_effects = false;
		return;
	}

	rb->clear_context(RB_SCOPE_RT_EFFECTS);

	scene_state.used_uniform_buffer_count = 0;

	static const int texture_multisamples[RSE::VIEWPORT_MSAA_MAX] = { 1, 2, 4, 8 };

	RENDER_TIMESTAMP("Prepare 3D Scene");

	// Compositor effect requirements.
	bool ce_needs_motion_vectors = _compositor_effects_has_flag(p_render_data, RSE::COMPOSITOR_EFFECT_FLAG_NEEDS_MOTION_VECTORS);
	bool ce_needs_normal_roughness = _compositor_effects_has_flag(p_render_data, RSE::COMPOSITOR_EFFECT_FLAG_NEEDS_ROUGHNESS);

	current_cluster_builder = rb_data->cluster_builder;
	p_render_data->voxel_gi_count = 0;

	ERR_FAIL_NULL(current_cluster_builder);

	p_render_data->cluster_buffer = current_cluster_builder->get_cluster_buffer();
	p_render_data->cluster_size = current_cluster_builder->get_cluster_size();
	p_render_data->cluster_max_elements = current_cluster_builder->get_max_cluster_elements();

	_update_vrs(rb);

	RENDER_TIMESTAMP("Setup 3D Scene");

	bool using_debug_mvs = get_debug_draw_mode() == RSE::VIEWPORT_DEBUG_DRAW_MOTION_VECTORS;
	bool using_taa = rb->get_use_taa();

	Scale3DMode scale_type = _resolve_scale_3d_mode(rb);
	bool using_upscaling = scale_type != SCALE_3D_NONE;

	// Motion vectors are produced by the path tracer (rt_velocity_image)
	bool motion_vectors_required = using_debug_mvs || ce_needs_motion_vectors || using_taa || using_upscaling || _uses_fsr3_frame_generation(p_render_data, scale_type == SCALE_3D_DLSS);

	p_render_data->scene_data->calculate_motion_vectors = motion_vectors_required;
	p_render_data->scene_data->directional_light_count = 0;
	p_render_data->scene_data->opaque_prepass_threshold = 0.99f;

	uint32_t color_pass_flags = 0;
	bool reverse_cull = p_render_data->scene_data->cam_transform.basis.determinant() < 0;

	Size2i screen_size = rb->get_internal_size();

	// Otherwise blend surfaces are path traced through the unified TLAS and the raster alpha overlay is skipped.
	const bool pt_transparency = rb_data.is_valid() && raytracing && raytracing->get_shader() && !pathtracing_uses_raster_list();

	if (p_render_data->scene_data->calculate_motion_vectors) {
		color_pass_flags |= COLOR_PASS_FLAG_MOTION_VECTORS;
		if (!pt_transparency) {
			// Nothing is rasterized otherwise, and compiling these for every material can take many seconds.
			scene_shader.enable_advanced_shader_group();
			global_pipeline_data_required.use_motion_vectors = true;
		}
	}

	// Free GPU resources for the screen-space effects the path tracer replaces.
	rb->clear_context(RB_SCOPE_SSIL);
	rb->clear_context(RB_SCOPE_SSAO);
	rb->clear_context(RB_SCOPE_SSR);

	if (p_render_data->scene_data->view_count > 1) {
		color_pass_flags |= COLOR_PASS_FLAG_MULTIVIEW;
		scene_shader.shader.enable_group(SceneShaderForwardClustered::SHADER_GROUP_MULTIVIEW);
		global_pipeline_data_required.use_multiview = true;
	}

	RID color_only_framebuffer = rb_data->get_color_only_fb();
	RendererRD::MaterialStorage::Samplers samplers = rb->get_samplers();

	p_render_data->scene_data->emissive_exposure_normalization = -1.0;

	RD::get_singleton()->draw_command_begin_label("Render Setup");

	_setup_lightmaps(p_render_data, *p_render_data->lightmaps, p_render_data->scene_data->cam_transform);

	p_render_data->scene_data->directional_light_count = _count_directional_lights(p_render_data);

	const uint32_t scene_uniform_buffer_index = _setup_environment(p_render_data, false, screen_size, screen_size, p_default_bg_color, false);

	// May have changed due to the above (light buffer enlarged, as an example).
	_update_render_base_uniform_set();

	_age_out_motion_vectors(p_render_data);

	RENDER_TIMESTAMP("Fill Render Lists");

	if (pt_transparency) {
		// _fill_render_list is skipped, but the TLAS build still needs fresh
		// surface caches.
		_update_dirty_geometry_instances();
		render_list[RENDER_LIST_ALPHA].clear();
	} else {
		// TLAS is built from rt_instances and the path tracer writes velocity itself,
		// so this collapses to populating the ALPHA (transparent) list only.
		_fill_render_list(RENDER_LIST_OPAQUE, p_render_data, PASS_MODE_COLOR, false, false, false, false, true);

		int *render_info = p_render_data->render_info ? p_render_data->render_info->info[RSE::VIEWPORT_RENDER_INFO_TYPE_VISIBLE] : (int *)nullptr;

		render_list[RENDER_LIST_ALPHA].sort_by_reverse_depth_and_priority();
		_fill_instance_data(RENDER_LIST_ALPHA, render_info);
	}

	// RT pipeline flags (packed with sample count / max bounces). Computed once
	// here and reused at trace-dispatch time below so the uniform set and the
	// pipeline agree on spec-constant values.
	uint32_t rt_flags = SceneShaderRaytracing::RT_FLAG_NONE;
	// Captured from build_tlas/update_uniform_set so the trace-dispatch block
	// below can bind without RenderRaytracing keeping hidden "current" state.
	RID rt_uniform_set;
	RTViewportState *rt_state = nullptr;
	bool using_depth_reconstruct = false;
	// Set below and consumed by the sky block further down, which draws the real
	// sky shader into the RT sky texture before the trace dispatch.
	bool pt_sky_screen = false;
	RSE::PathtracingDenoiser denoiser = RSE::PT_DENOISER_NONE;

	const bool rt_available = rb_data.is_valid() && raytracing && raytracing->get_shader();
	if (rt_available) {
		RENDER_TIMESTAMP("Build Acceleration Structures");
		RID rt_environment = p_render_data->environment.is_valid() ? p_render_data->environment : RID();
		denoiser = _get_used_denoiser(p_render_data, scale_type);
		rt_flags = _get_wanted_rt_flags(p_render_data, denoiser);
		const uint32_t wanted_rt_flags = rt_flags;
		const RSE::PathtracingDenoiser wanted_denoiser = denoiser;

		if ((rt_flags != pt_data->rt_flags || denoiser != pt_data->denoiser) && GLOBAL_GET_CACHED(bool, "rendering/pathtracing/async_shader_compilation")) {
			bool ready = _prepare_denoiser(denoiser, rb->get_internal_size());
			if (ready) {
				raytracing->get_shader()->request_pipeline_bundle(rt_flags);
				ready = raytracing->get_shader()->is_pipeline_bundle_complete(rt_flags);
			}
			if (!ready) {
				// Objects would be missing until the shaders are compiled, so keep tracing with the previous ones. Their
				// guides decide which denoiser can run.
				if (!raytracing->get_shader()->has_pipeline_bundle_failed(rt_flags)) {
					raytracing->flag_waiting_for_shaders();
				}
				rt_flags = pt_data->rt_flags;
				if (denoiser == RSE::PT_DENOISER_NONE) {
					// Works with any guides.
				} else if (rt_flags & SceneShaderRaytracing::RT_FLAG_DLSS_RR_ENABLED) {
					const bool can_use_rr = scale_type == SCALE_3D_DLSS && RendererRD::DLSSEffect::is_ray_reconstruction_available();
					denoiser = can_use_rr ? RSE::PT_DENOISER_DLSS_RAY_RECONSTRUCTION : (RendererRD::OIDN2Denoiser::is_available() ? RSE::PT_DENOISER_OIDN : RSE::PT_DENOISER_NONE);
				} else if (!(rt_flags & SceneShaderRaytracing::RT_FLAG_DENOISER_GUIDES)) {
					denoiser = RSE::PT_DENOISER_NONE;
				} else if (pt_data->denoiser != RSE::PT_DENOISER_OIDN_TEMPORAL || !_get_oidn_temporal_problem(p_render_data, scale_type)) {
					denoiser = pt_data->denoiser;
				} else {
					denoiser = RSE::PT_DENOISER_OIDN;
				}
			}
		}
		pt_data->rt_flags = rt_flags;
		pt_data->denoiser = denoiser;

		using_depth_reconstruct = denoiser == RSE::PT_DENOISER_DLSS_RAY_RECONSTRUCTION;
		if (rt_flags & SceneShaderRaytracing::RT_FLAG_DLSS_RR_ENABLED) {
			raytracing->dlss_rr_ensure_buffers(rb.ptr());
		} else if (raytracing->dlss_rr_has_buffers(rb.ptr())) {
			raytracing->dlss_rr_free_buffers(rb.ptr());
		}
		if (rt_flags & SceneShaderRaytracing::RT_FLAG_DENOISER_GUIDES) {
			raytracing->denoiser_ensure_buffers(rb.ptr());
		} else {
			rb->clear_context(RB_SCOPE_PT_DENOISER);
		}
		if (denoiser != RSE::PT_DENOISER_OIDN) {
			RendererRD::OIDN2Denoiser::free_viewport_data(rb.ptr());
		}
		if (denoiser != RSE::PT_DENOISER_OIDN_TEMPORAL) {
			RendererRD::OIDN3Denoiser::free_viewport_data(rb.ptr());
		}

		// The uniform set is built here, ahead of the sky block, so the sky texture
		// has to exist by now even though it is drawn into later this frame. Only
		// worth it when the sky is actually the background: everything else already
		// resolves correctly through the octmap.
		pt_sky_screen = rt_environment.is_valid() &&
				environment_get_pathtracing_sky_shader_enabled(rt_environment) &&
				!p_render_data->transparent_bg &&
				environment_get_background(rt_environment) == RSE::ENV_BG_SKY &&
				environment_get_sky(rt_environment).is_valid();
		if (pt_sky_screen) {
			raytracing->rt_ensure_sky_texture(rb.ptr());
			pt_sky_screen = raytracing->rt_has_sky_texture(rb.ptr());
		}

		_record_rt_captures(p_render_data, rt_flags, samplers, scene_uniform_buffer_index);
		rt_state = raytracing->build_tlas(p_render_data, rt_flags, rt_capture_requests);
		// Once build_tlas() registered what appeared this frame.
		_set_shader_request(rb, wanted_rt_flags, wanted_denoiser);
		if (rt_state) {
			// After loading a level, for example. Rasterize it until its shaders are compiled.
			pt_data->preparing = rt_state->mostly_pending && !raytracing->get_shader()->is_pipeline_bundle_complete(rt_flags);
			if (rt_flags & SceneShaderRaytracing::RT_FLAG_DECALS_ENABLED) {
				raytracing->build_decal_volumes(rt_state, p_render_data);
			}
			rt_state->sky_screen_enabled = pt_sky_screen;
			rt_state->sky_octmap_enabled = false; // Set once the sky is drawn below.
			raytracing->update_scene_ubo(rt_state, p_render_data, screen_size, p_default_bg_color);
		}
	} else if (rb_data.is_valid() && raytracing && raytracing->dlss_rr_has_buffers(rb.ptr())) {
		// No RT shader available: free DLSS RR buffers so DLSS falls back to SR.
		raytracing->dlss_rr_free_buffers(rb.ptr());
	}

	RD::get_singleton()->draw_command_end_label();

	// Transparent geometry can still use lightmaps; make sure the matching shader
	// group and pipeline requirements are live before we (re)compile pipelines.
	if (scene_state.used_lightmap || scene_state.lightmaps_used > 0) {
		scene_shader.enable_advanced_shader_group(p_render_data->scene_data->view_count > 1);
		global_pipeline_data_required.use_lightmaps = true;
	}

	// Recompile pipelines if any of the requirements changed this frame.
	_update_dirty_geometry_pipelines();

	RID radiance_texture;
	bool draw_sky = false;
	bool draw_sky_fog_only = false;
	// We invert luminance_multiplier for sky so that we can combine it with exposure value.
	float sky_luminance_multiplier = 1.0 / rb->get_luminance_multiplier();
	float sky_brightness_multiplier = 1.0;

	Color clear_color;

	if (get_debug_draw_mode() == RSE::VIEWPORT_DEBUG_DRAW_OVERDRAW) {
		clear_color = Color(0, 0, 0, 1); //in overdraw mode, BG should always be black
	} else if (is_environment(p_render_data->environment)) {
		RSE::EnvironmentBG bg_mode = environment_get_background(p_render_data->environment);
		float bg_energy_multiplier = environment_get_bg_energy_multiplier(p_render_data->environment);
		bg_energy_multiplier *= environment_get_bg_intensity(p_render_data->environment);
		RSE::EnvironmentReflectionSource reflection_source = environment_get_reflection_source(p_render_data->environment);

		if (p_render_data->camera_attributes.is_valid()) {
			bg_energy_multiplier *= RSG::camera_attributes->camera_attributes_get_exposure_normalization_factor(p_render_data->camera_attributes);
		}

		switch (bg_mode) {
			case RSE::ENV_BG_CLEAR_COLOR:
			case RSE::ENV_BG_COLOR: {
				clear_color = bg_mode == RSE::ENV_BG_CLEAR_COLOR ? p_default_bg_color : environment_get_bg_color(p_render_data->environment);

				if (!p_render_data->transparent_bg && (RendererRD::Fog::get_active(rb.ptr(), p_render_data->environment).is_valid() || environment_get_fog_enabled(p_render_data->environment))) {
					draw_sky_fog_only = true;
					RendererRD::MaterialStorage::get_singleton()->material_set_param(sky.sky_scene_state.fog_material, "clear_color", Variant(clear_color));
				}

				clear_color = clear_color.srgb_to_linear();
				clear_color.r *= bg_energy_multiplier;
				clear_color.g *= bg_energy_multiplier;
				clear_color.b *= bg_energy_multiplier;
			} break;
			case RSE::ENV_BG_SKY: {
				draw_sky = !p_render_data->transparent_bg;
			} break;
			case RSE::ENV_BG_CANVAS: {
				RID texture = RendererRD::TextureStorage::get_singleton()->render_target_get_rd_texture(rb->get_render_target());
				bool convert_to_linear = !RendererRD::TextureStorage::get_singleton()->render_target_is_using_hdr(rb->get_render_target());
				copy_effects->copy_to_fb_rect(texture, color_only_framebuffer, Rect2i(), false, false, false, false, RID(), false, false, convert_to_linear);
			} break;
			case RSE::ENV_BG_KEEP: {
			} break;
			case RSE::ENV_BG_CAMERA_FEED: {
			} break;
			default: {
			}
		}

		// setup sky if used for ambient, reflections, or background
		if (draw_sky || draw_sky_fog_only || (reflection_source == RSE::ENV_REFLECTION_SOURCE_BG && bg_mode == RSE::ENV_BG_SKY) || reflection_source == RSE::ENV_REFLECTION_SOURCE_SKY || environment_get_ambient_source(p_render_data->environment) == RSE::ENV_AMBIENT_SOURCE_SKY) {
			RENDER_TIMESTAMP("Setup Sky");
			RD::get_singleton()->draw_command_begin_label("Setup Sky");

			// Setup our sky render information for this frame/viewport
			sky.setup_sky(p_render_data, screen_size);

			sky_brightness_multiplier *= bg_energy_multiplier;

			RID sky_rid = environment_get_sky(p_render_data->environment);
			if (sky_rid.is_valid()) {
				sky.update_radiance_buffers(rb, p_render_data->environment, p_render_data->scene_data->cam_transform.origin, time, sky_luminance_multiplier, sky_brightness_multiplier);
				radiance_texture = sky.sky_get_radiance_texture_rd(sky_rid);
				if (rt_state) {
					rt_state->sky_octmap_enabled = true;
					if (GLOBAL_GET_CACHED(bool, "rendering/pathtracing/sky_importance_sampling")) {
						sky.sky_update_importance(sky_rid);
					}
				}
			} else {
				// do not try to draw sky if invalid
				draw_sky = false;
			}

			if (draw_sky || draw_sky_fog_only) {
				// update sky half/quarter res buffers (if required)
				sky.update_res_buffers(rb, p_render_data->environment, time, sky_luminance_multiplier, sky_brightness_multiplier);
			}

			RD::get_singleton()->draw_command_end_label();
		}

		if (bg_mode != RSE::ENV_BG_CLEAR_COLOR && bg_mode != RSE::ENV_BG_COLOR) {
			clear_color = clear_color.srgb_to_linear();
		}
	} else {
		clear_color = p_default_bg_color.srgb_to_linear();
	}

	// After this point clear_color has linear encoding.
	RSE::ViewportMSAA msaa = rb->get_msaa_3d();
	bool use_msaa = msaa != RSE::VIEWPORT_MSAA_DISABLED;

	bool ce_pre_opaque_wants_resolved = use_msaa &&
			(_compositor_effects_has_flag(p_render_data, RSE::COMPOSITOR_EFFECT_FLAG_ACCESS_RESOLVED_COLOR, RSE::COMPOSITOR_EFFECT_CALLBACK_TYPE_PRE_OPAQUE) ||
					_compositor_effects_has_flag(p_render_data, RSE::COMPOSITOR_EFFECT_FLAG_ACCESS_RESOLVED_DEPTH, RSE::COMPOSITOR_EFFECT_CALLBACK_TYPE_PRE_OPAQUE));
	bool ce_post_opaque_resolved_depth = use_msaa && _compositor_effects_has_flag(p_render_data, RSE::COMPOSITOR_EFFECT_FLAG_ACCESS_RESOLVED_DEPTH, RSE::COMPOSITOR_EFFECT_CALLBACK_TYPE_POST_OPAQUE);
	bool ce_pre_transparent_resolved_depth = use_msaa && _compositor_effects_has_flag(p_render_data, RSE::COMPOSITOR_EFFECT_FLAG_ACCESS_RESOLVED_DEPTH, RSE::COMPOSITOR_EFFECT_CALLBACK_TYPE_PRE_TRANSPARENT);

	SceneShaderForwardClustered::ShaderSpecialization base_specialization = scene_shader.default_specialization;
	base_specialization.use_depth_fog = p_render_data->environment.is_valid() && environment_get_fog_mode(p_render_data->environment) == RSE::EnvironmentFogMode::ENV_FOG_MODE_DEPTH;

	{
		if (ce_pre_opaque_wants_resolved) {
			// The path tracer hasn't produced color/depth yet at this point.
			WARN_PRINT_ONCE("Pre opaque rendering effects can't access resolved color/depth buffers when path tracing.");
		}

		RENDER_TIMESTAMP("Process Pre Opaque Compositor Effects");
		_process_compositor_effects(RSE::COMPOSITOR_EFFECT_CALLBACK_TYPE_PRE_OPAQUE, p_render_data);
	}

	// Sky (sun disk), volumetric fog and the remaining raster passes still read
	// the light UBOs and cluster grid, so this runs even with pathtraced transparency.
	{
		p_render_data->shadows_from_ray_queries = rt_state != nullptr;
		// Ray-queried fog shadows stand in for path-traced media; the shadow map fallback needs the raster toggle.
		p_render_data->shadow_renderer = rt_state != nullptr ? RSE::SHADOW_RENDERER_PATH_TRACER : RSE::SHADOW_RENDERER_RASTERIZER;
		uint32_t pt_directional_light_count = 0;
		uint32_t pt_positional_light_count = 0;
		// Pathtraced transparency leaves no raster surface to receive decals.
		_setup_lights_cluster_decals(p_render_data, pt_directional_light_count, pt_positional_light_count, !pt_transparency);

		if (rt_available) {
			// The fog and the trace read what the batch built. Recorded this late so the work above can overlap the builds.
			RD::get_singleton()->untracked_barrier();
		}
		RENDER_TIMESTAMP("Update Volumetric Fog");
		_update_pt_volumetric_fog(p_render_data, rt_state, pt_directional_light_count, pt_positional_light_count);
	}

	// Built after the fog update, which the trace samples.
	if (rt_state) {
		rt_uniform_set = raytracing->update_uniform_set(rt_state, p_render_data, rt_flags);
	}

	// Run the sky shader per pixel into its own target. The trace below reads
	// it for primary-ray misses, so the background matches the raster sky
	// exactly (and stays inside the denoiser's input, unlike a post-trace
	// composite). Indirect rays keep using the octmap.
	if (pt_sky_screen && draw_sky) {
		RID sky_fb = raytracing->rt_get_sky_framebuffer(rb.ptr());
		if (sky_fb.is_valid()) {
			RENDER_TIMESTAMP("Render Sky (Pathtraced Primary Rays)");
			RD::get_singleton()->draw_command_begin_label("Draw Sky (Pathtraced Primary Rays)");
			RD::DrawListID sky_draw_list = RD::get_singleton()->draw_list_begin(sky_fb, RD::DRAW_IGNORE_COLOR_ALL);
			sky.draw_sky(sky_draw_list, rb, p_render_data->environment, sky_fb, time, sky_luminance_multiplier, sky_brightness_multiplier);
			RD::get_singleton()->draw_list_end();
			RD::get_singleton()->draw_command_end_label();
		}
	}

	// Execute raytracing (replaces the opaque + motion vector pass). Without a built TLAS and its uniform set there is nothing valid to trace.
	bool trace = rb_data.is_valid() && raytracing && raytracing->get_shader() && rt_state && rt_uniform_set.is_valid();
#ifdef RT_VALIDATION_ENABLED
	trace = trace && raytracing->rtv_validate_trace(rt_state);
#endif
	if (trace) {
		RD::get_singleton()->draw_command_begin_label("Raytracing");
		RENDER_TIMESTAMP("TLAS Build");

		// Ensure raytracing output textures exist.
		raytracing->rt_ensure_textures(rb.ptr());

		RENDER_TIMESTAMP("Pathtracer");

		// rt_flags was computed at TLAS-build time above and matches what
		// update_uniform_set used, so pipeline + uniform set stay in sync.
		RID rt_pipeline = raytracing->get_shader()->get_raytracing_pipeline(rt_flags);
		if (!rt_pipeline.is_valid()) {
			ERR_PRINT_ONCE_ED("Failed to get raytracing pipeline. Aborting render.");
			RD::get_singleton()->draw_command_end_label();
			return;
		}

		// The trace pipeline always reads set 1. Without a live bindless set the dispatch would bind
		// nothing there and dereference a missing uniform set, so the frame is not traced instead.
		RID bindless_set = raytracing->get_bindless_uniform_set();
		if (!bindless_set.is_valid() || !RD::get_singleton()->uniform_set_is_valid(bindless_set)) {
			ERR_PRINT_ONCE("Raytracing: no valid bindless texture set this frame; skipping the trace.");
			RD::get_singleton()->draw_command_end_label();
			return;
		}
		RD::RaytracingListID raytracing_list = RD::get_singleton()->raytracing_list_begin();
		RD::get_singleton()->raytracing_list_bind_raytracing_pipeline(raytracing_list, rt_pipeline);
		RD::get_singleton()->raytracing_list_bind_uniform_set(raytracing_list, rt_uniform_set, 0);

		RD::get_singleton()->raytracing_list_bind_uniform_set(raytracing_list, bindless_set, 1);

		// Raytracing dispatches at internal (pre-upscale) size
		Size2i rt_size = rb->get_internal_size();
		RD::get_singleton()->raytracing_list_trace_rays(raytracing_list, 0, raytracing->get_shader()->get_hit_sbt(rt_flags), rt_size.width, rt_size.height, 1);
		RD::get_singleton()->raytracing_list_end();

		RD::get_singleton()->draw_command_end_label();

		// Copy RT depth (R32F storage image) to D32F depth buffer after tracing.
		if (rb_data.is_valid() && raytracing->rt_has_depth_texture(rb.ptr())) {
			RENDER_TIMESTAMP("Copy RT Depth (R32F -> D32F)");
			RD::get_singleton()->draw_command_begin_label("Copy RT Depth");
			copy_effects->copy_r32f_to_depth_fb(raytracing->rt_get_depth_texture(rb.ptr()), rb_data->get_depth_fb(), Rect2i(0, 0, rb->get_internal_size().x, rb->get_internal_size().y));
			RD::get_singleton()->draw_command_end_label();
		}

		if (denoiser == RSE::PT_DENOISER_OIDN) {
			_denoise_with_oidn(p_render_data, (rt_flags & SceneShaderRaytracing::RT_FLAG_DLSS_RR_ENABLED) ? RB_SCOPE_DLSS_RR : RB_SCOPE_PT_DENOISER);
		} else {
			raytracing->copy_output_texture(p_render_data);
		}
	}

	if (rt_state) {
		// The captures and merges of later views, and other systems in later frames (particles, MultiMeshes, mesh
		// updates), rewrite buffers the fog and the trace read through device addresses.
		RD::get_singleton()->untracked_barrier();
	}

	{
		// RT output is already in internal_texture, so the color MSAA resolve is
		// skipped; only depth is resolved for compositor effects that need it.
		if (ce_post_opaque_resolved_depth) {
			for (uint32_t v = 0; v < rb->get_view_count(); v++) {
				resolve_effects->resolve_depth(rb->get_depth_msaa(v), rb->get_depth_texture(v), rb->get_internal_size(), texture_multisamples[msaa]);
			}
		}

		RENDER_TIMESTAMP("Process Post Opaque Compositor Effects");
		_process_compositor_effects(RSE::COMPOSITOR_EFFECT_CALLBACK_TYPE_POST_OPAQUE, p_render_data);
	}

	if (use_msaa) {
		RENDER_TIMESTAMP("Resolve MSAA");

		// RT writes internal_texture, so only depth is resolved here.
		if (scene_state.used_depth_texture || scene_state.used_normal_texture || ce_needs_normal_roughness || ce_pre_transparent_resolved_depth) {
			for (uint32_t v = 0; v < rb->get_view_count(); v++) {
				resolve_effects->resolve_depth(rb->get_depth_msaa(v), rb->get_depth_texture(v), rb->get_internal_size(), texture_multisamples[msaa]);
			}
		}
	}

	{
		RENDER_TIMESTAMP("Process Post Sky Compositor Effects");
		// Don't need to check for depth or color resolve here, we've already triggered it.
		_process_compositor_effects(RSE::COMPOSITOR_EFFECT_CALLBACK_TYPE_POST_SKY, p_render_data);
	}

	if (using_upscaling) {
		// Make sure the upscaled texture is initialized, but not necessarily filled, before running screen copies
		// so it properly detect if a dedicated copy texture should be used.
		rb->ensure_upscaled();
	}

	if (scene_state.used_screen_texture || global_surface_data.screen_texture_used) {
		RENDER_TIMESTAMP("Copy Screen Texture");

		_render_buffers_ensure_screen_texture(p_render_data);

		if (scene_state.used_screen_texture) {
			// Copy screen texture to backbuffer so we can read from it
			_render_buffers_copy_screen_texture(p_render_data);
		}
	}

	if (scene_state.used_depth_texture || global_surface_data.depth_texture_used) {
		RENDER_TIMESTAMP("Copy Depth Texture");

		_render_buffers_ensure_depth_texture(p_render_data);

		if (scene_state.used_depth_texture) {
			// Copy depth texture to backbuffer so we can read from it
			_render_buffers_copy_depth_texture(p_render_data);
		}
	}

	{
		RENDER_TIMESTAMP("Process Pre Transparent Compositor Effects");
		_process_compositor_effects(RSE::COMPOSITOR_EFFECT_CALLBACK_TYPE_PRE_TRANSPARENT, p_render_data);
	}

	if (!pt_transparency) {
		RENDER_TIMESTAMP("Render 3D Transparent Pass");

		RD::get_singleton()->draw_command_begin_label("Render 3D Transparent Pass");

		uint32_t transparent_pass_uniform_buffer_index = _setup_environment(p_render_data, false, screen_size, screen_size, p_default_bg_color, false);

		RID rp_uniform_set = _setup_render_pass_uniform_set(RENDER_LIST_ALPHA, p_render_data, rb->get_view_count() > 1, radiance_texture, samplers, transparent_pass_uniform_buffer_index, true);

		{
			uint32_t transparent_color_pass_flags = (color_pass_flags | uint32_t(COLOR_PASS_FLAG_TRANSPARENT)) & ~uint32_t(COLOR_PASS_FLAG_SEPARATE_SPECULAR);
			// Motion vectors should not be overwritten by transparent objects.
			transparent_color_pass_flags &= ~uint32_t(COLOR_PASS_FLAG_MOTION_VECTORS);

			RID alpha_framebuffer = rb_data->get_color_pass_fb(transparent_color_pass_flags);
			RenderListParameters render_list_params(render_list[RENDER_LIST_ALPHA].elements.ptr(), render_list[RENDER_LIST_ALPHA].element_info.ptr(), render_list[RENDER_LIST_ALPHA].elements.size(), reverse_cull, PASS_MODE_COLOR, transparent_color_pass_flags, rb_data.is_null(), p_render_data->directional_light_soft_shadows, rp_uniform_set, get_debug_draw_mode() == RSE::VIEWPORT_DEBUG_DRAW_WIREFRAME, Vector2(), p_render_data->scene_data->lod_distance_multiplier, p_render_data->scene_data->screen_mesh_lod_threshold, p_render_data->scene_data->view_count, 0, base_specialization);
			_render_list_with_draw_list(&render_list_params, alpha_framebuffer, RD::DRAW_DEFAULT_ALL, Vector<Color>(), 0.0f, 0u, p_render_data->render_region);
		}

		RD::get_singleton()->draw_command_end_label();
	}

	RENDER_TIMESTAMP("Resolve");

	RD::get_singleton()->draw_command_begin_label("Resolve");

	if (use_msaa) {
		// RT writes internal_texture and the path tracer writes velocity itself, so
		// only depth needs resolving.
		for (uint32_t v = 0; v < rb->get_view_count(); v++) {
			resolve_effects->resolve_depth(rb->get_depth_msaa(v), rb->get_depth_texture(v), rb->get_internal_size(), texture_multisamples[msaa]);
		}
	}

	RD::get_singleton()->draw_command_end_label();

	{
		RENDER_TIMESTAMP("Process Post Transparent Compositor Effects");
		_process_compositor_effects(RSE::COMPOSITOR_EFFECT_CALLBACK_TYPE_POST_TRANSPARENT, p_render_data);
	}

	rb->set_depth_reconstruct_requested(using_depth_reconstruct);

	bool using_dlss = false;
	if (using_upscaling || using_taa) {
		DLSSRRGuideBuffers dlss_rr_guides;
		if (denoiser == RSE::PT_DENOISER_DLSS_RAY_RECONSTRUCTION && raytracing->dlss_rr_has_buffers(rb.ptr())) {
			dlss_rr_guides.active = true;
			dlss_rr_guides.diffuse_albedo = raytracing->dlss_rr_get_diffuse_albedo(rb.ptr());
			dlss_rr_guides.specular_albedo = raytracing->dlss_rr_get_specular_albedo(rb.ptr());
			dlss_rr_guides.normal_roughness = raytracing->dlss_rr_get_normal_roughness(rb.ptr());
			dlss_rr_guides.specular_motion_vectors = raytracing->dlss_rr_get_specular_motion_vectors(rb.ptr());
			_split_dlss_rr_sky(p_render_data, pt_sky_screen && draw_sky, dlss_rr_guides);
		}
		// The temporal denoiser takes the place of the upscaler or TAA, which only run while it loads.
		if (denoiser != RSE::PT_DENOISER_OIDN_TEMPORAL || !_denoise_and_upscale_with_oidn(p_render_data, using_upscaling)) {
			_render_3d_upscaling(p_render_data, scale_type, using_taa, time_step, dlss_rr_guides);
			using_dlss = scale_type == SCALE_3D_DLSS;
		}
	}

	_debug_draw_cluster(rb);

	RENDER_TIMESTAMP("Tonemap");

	_render_buffers_post_process_and_tonemap(p_render_data);

	if (timing_enabled && (rt_flags & SceneShaderRaytracing::RT_FLAG_TIMING_ENABLED) && rb->has_texture(RB_SCOPE_RT_TIMING, RB_TEX_RT_TIMING)) {
		// Overlay after denoising, exposure and tone mapping, keeping their inputs and history unchanged.
		RendererRD::TextureStorage *texture_storage = RendererRD::TextureStorage::get_singleton();
		RID render_target = rb->get_render_target();
		copy_effects->copy_timing_heatmap_to_fb(rb->get_texture(RB_SCOPE_RT_TIMING, RB_TEX_RT_TIMING),
				texture_storage->render_target_get_rd_framebuffer(render_target),
				Rect2i(Point2i(), texture_storage->render_target_get_size(render_target)),
				GLOBAL_GET("rendering/pathtracing/debug_heatmap_max_ticks"),
				GLOBAL_GET("rendering/pathtracing/debug_heatmap_opacity"),
				texture_storage->render_target_is_using_hdr(render_target));
	}

	_render_buffers_debug_draw(p_render_data);

	_prepare_frame_generation(p_render_data, using_dlss);
}

// Raytracing methods

BitField<RSE::RenderingNotReadyReason> RenderForwardClusteredPT::get_not_ready_reasons() {
	BitField<RSE::RenderingNotReadyReason> reasons = RenderForwardClustered::get_not_ready_reasons();
	if (raytracing) {
		reasons.set_flag(raytracing->get_not_ready_reasons());
	}
	return reasons;
}

RenderingServerTypes::PathtracingShaderStatus RenderForwardClusteredPT::pathtracing_get_shader_status() {
	if (!raytracing) {
		return RenderingServerTypes::PathtracingShaderStatus();
	}
	RenderingServerTypes::PathtracingShaderStatus status = raytracing->get_shader_status();
	// Views and precompilations that still wait, also for the denoiser's shaders.
	status.compiling = status.compiling || !shader_requests.is_empty();
	status.used = status.used || status.compiling;
	return status;
}

// What _get_used_denoiser() will answer for a view that doesn't exist yet. Both Open Image Denoise versions trace with the
// same shaders, so only Ray Reconstruction has to be told apart, and a wrong guess costs one more build later.
RSE::PathtracingDenoiser RenderForwardClusteredPT::_get_precompiled_denoiser(RID p_environment, const Ref<RenderSceneBuffersRD> &p_render_buffers, RSE::ViewportScaling3DMode p_scaling_3d_mode) const {
	if (SceneShaderRaytracing::is_debug_vis_mode(environment_get_pathtracing_debug_mode(p_environment))) {
		return RSE::PT_DENOISER_NONE;
	}
	RSE::PathtracingDenoiser denoiser = environment_get_pathtracing_denoiser(p_environment);
	if (denoiser == RSE::PT_DENOISER_DLSS_RAY_RECONSTRUCTION) {
		const bool scaled_with_dlss = p_render_buffers.is_valid() ? _resolve_scale_3d_mode(p_render_buffers) == SCALE_3D_DLSS : p_scaling_3d_mode == RSE::VIEWPORT_SCALING_3D_MODE_DLSS;
		if (scaled_with_dlss && RendererRD::DLSSEffect::is_ray_reconstruction_available()) {
			return denoiser;
		}
		const bool falls_back = GLOBAL_GET_CACHED(int, "rendering/pathtracing/denoiser_fallback") == 1 && RendererRD::OIDN2Denoiser::is_available() && RendererRD::NNConvolution::is_accelerated();
		return falls_back ? RSE::PT_DENOISER_OIDN : RSE::PT_DENOISER_NONE;
	}
	if (denoiser == RSE::PT_DENOISER_OIDN_TEMPORAL && !RendererRD::OIDN3Denoiser::is_available()) {
		denoiser = RSE::PT_DENOISER_OIDN;
	}
	if (denoiser == RSE::PT_DENOISER_OIDN && !RendererRD::OIDN2Denoiser::is_available()) {
		return RSE::PT_DENOISER_NONE;
	}
	return denoiser;
}

void RenderForwardClusteredPT::pathtracing_precompile_shaders(const LocalVector<RenderGeometryInstance *> &p_instances, RID p_environment, const Ref<RenderSceneBuffers> &p_render_buffers, RSE::ViewportScaling3DMode p_scaling_3d_mode) {
	if (!RD::get_singleton()->has_feature(RD::SUPPORTS_RAYTRACING_PIPELINE) || !_setup_rt()) {
		return; // Nothing to build, and the state stays "unused".
	}
	// Surfaces and their materials are set up here for instances that were never drawn.
	_update_dirty_geometry_instances();
	raytracing->register_instance_materials(p_instances.span());

	const Ref<RenderSceneBuffersRD> rb = p_render_buffers;
	PathTracingShaderRequest request;
	request.denoiser = _get_precompiled_denoiser(p_environment, rb, p_scaling_3d_mode);
	request.rt_flags = SceneShaderRaytracing::compute_rt_flags(p_environment, request.denoiser, environment_get_fog_enabled(p_environment), environment_get_volumetric_fog_enabled(p_environment));
	// The spatial denoiser is set up for a size. Without one it is prepared by the first view, within seconds.
	if (rb.is_valid()) {
		request.size = rb->get_internal_size();
	} else if (request.denoiser == RSE::PT_DENOISER_OIDN) {
		request.denoiser = RSE::PT_DENOISER_NONE;
	}

	for (const PathTracingShaderRequest &other : shader_requests) {
		if (other.render_buffers.is_null() && other.rt_flags == request.rt_flags && other.denoiser == request.denoiser && other.size == request.size) {
			return; // Already waiting; the new materials are registered and join its build.
		}
	}
	shader_requests.push_back(request);
	// Started right away, the next frame's update() goes on from here.
	_update_shader_requests();
}

bool RenderForwardClusteredPT::pathtracing_is_used(RID p_env, RID p_viewport) const {
	return p_env.is_valid() && environment_get_pathtracing_enabled(p_env) &&
			(p_viewport.is_null() || RSG::viewport->viewport_get_use_pathtracing(p_viewport)) &&
			RD::get_singleton()->has_feature(RD::SUPPORTS_RAYTRACING_PIPELINE);
}

bool RenderForwardClusteredPT::pathtracing_is_preparing(const Ref<RenderSceneBuffers> &p_render_buffers) const {
	Ref<RenderSceneBuffersRD> rb = p_render_buffers;
	if (rb.is_null() || !GLOBAL_GET_CACHED(bool, "rendering/pathtracing/async_shader_compilation")) {
		return false;
	}
	if (!rb->has_custom_data(RB_DATA_PATH_TRACING)) {
		return true;
	}
	Ref<RenderBufferDataPathTracing> data = rb->get_custom_data(RB_DATA_PATH_TRACING);
	if (data->preparing) {
		return true;
	}
	// The shaders of what appeared while the view was rasterized or not drawn may be missing.
	return data->last_used_frame + 1 < RSG::rasterizer->get_frame_number() && !raytracing->get_shader()->is_pipeline_bundle_complete(data->rt_flags);
}

bool RenderForwardClusteredPT::pathtracing_was_traced(const Ref<RenderSceneBuffers> &p_render_buffers) const {
	Ref<RenderSceneBuffersRD> rb = p_render_buffers;
	if (rb.is_null() || !rb->has_custom_data(RB_DATA_PATH_TRACING)) {
		return false;
	}
	Ref<RenderBufferDataPathTracing> data = rb->get_custom_data(RB_DATA_PATH_TRACING);
	return data->traced && data->last_used_frame == RSG::rasterizer->get_frame_number();
}

uint32_t RenderForwardClusteredPT::raytraced_effects_get_used(RID p_env, RID p_viewport) const {
	uint32_t used = 0;
	if (GLOBAL_GET_CACHED(bool, "rendering/raytraced_effects/debug/force_scene")) {
		used |= RAYTRACED_EFFECT_SCENE_ONLY;
	}
	if (p_env.is_valid() && environment_get_raytraced_directional_shadows_enabled(p_env)) {
		used |= RAYTRACED_EFFECT_DIRECTIONAL_SHADOWS;
	}
	// Path tracing replaces the effects, also while its shaders compile: both would build a scene for the same view.
	if (used == 0 || p_viewport.is_null() || pathtracing_is_used(p_env, p_viewport)) {
		return 0;
	}
	if (!RD::get_singleton()->has_feature(RD::SUPPORTS_RAY_QUERY)) {
		WARN_PRINT_ONCE("Ray traced effects need ray queries, which this GPU or rendering driver doesn't support. Rasterizing without them.");
		return 0;
	}
	return used;
}

void RenderForwardClusteredPT::_raytraced_effects_begin(RenderDataRD *p_render_data, const RendererRD::MaterialStorage::Samplers &p_samplers, uint32_t p_uniform_buffer_index) {
	effects_view = RaytracedEffectsView();
	Ref<RenderSceneBuffersRD> rb = p_render_data->render_buffers;
	if (p_render_data->reflection_probe.is_valid() || !rb->has_custom_data(RB_SCOPE_FORWARD_CLUSTERED)) {
		return;
	}
	// Culling made the same check.
	const uint32_t used = raytraced_effects_get_used(p_render_data->environment, p_render_data->viewport);
	if (used == 0) {
		if (raytracing) {
			raytracing->free_query_viewport_state(rb.ptr());
			rb->clear_context(RB_SCOPE_RT_EFFECTS);
		}
		return;
	}
	if (!p_render_data->rt_instances) {
		return; // Nothing to trace, for example at night. RenderRaytracing frees the scene if that lasts.
	}

	const bool trace_shadows = (used & RAYTRACED_EFFECT_DIRECTIONAL_SHADOWS) && RTEffects::assign_directional_shadows(p_render_data);
	if (!trace_shadows) {
		rb->clear_context(RB_SCOPE_RT_EFFECTS);
	}

	_setup_ray_scene();
	if (!effects) {
		effects = memnew(RTEffects);
		effects->initialize();
	}

	RENDER_TIMESTAMP("Build Acceleration Structures");
	RD::get_singleton()->draw_command_begin_label("Build Ray Tracing Scene");
	const uint32_t rt_flags = SceneShaderRaytracing::get_scene_query_rt_flags();
	_record_rt_captures(p_render_data, rt_flags, p_samplers, p_uniform_buffer_index);
	effects_view.rt_state = raytracing->build_tlas(p_render_data, rt_flags, rt_capture_requests);
	effects_view.used = effects_view.rt_state ? used : 0;
	// From here on the frame relies on the shadows being traced, so everything that can fail is done now.
	if (!trace_shadows || !effects->prepare_directional_shadows(raytracing, effects_view.rt_state, p_render_data)) {
		p_render_data->raytraced_directional_shadows.clear();
	}
	RD::get_singleton()->draw_command_end_label();
}

void RenderForwardClusteredPT::_raytraced_effects_render(RenderDataRD *p_render_data) {
	if (effects_view.used == 0) {
		return;
	}
	// See "Path tracer synchronization" at the top of this file. Also recorded when nothing is traced: it keeps the reads
	// of the builds ahead of the writes of later views and frames.
	RD::get_singleton()->untracked_barrier();
	if (p_render_data->raytraced_directional_shadows.count == 0) {
		return;
	}
	RENDER_TIMESTAMP("Ray Traced Directional Shadows");
	effects->trace_directional_shadows(effects_view.rt_state, p_render_data);
	RD::get_singleton()->untracked_barrier();
}

void RenderForwardClusteredPT::_raytraced_effects_end(RenderDataRD *p_render_data) {
	effects_view = RaytracedEffectsView();
}

uint32_t RenderForwardClusteredPT::_get_wanted_rt_flags(const RenderDataRD *p_render_data, RSE::PathtracingDenoiser p_denoiser) const {
	const RID env = p_render_data->environment;
	return SceneShaderRaytracing::compute_rt_flags(env, p_denoiser, env.is_valid() && environment_get_fog_enabled(env), env.is_valid() && environment_get_volumetric_fog_enabled(env));
}

static RendererRD::OIDN2Denoiser::Quality _get_oidn_quality() {
	return RendererRD::OIDN2Denoiser::Quality(CLAMP(GLOBAL_GET_CACHED(int, "rendering/pathtracing/denoiser_quality"), 0, RendererRD::OIDN2Denoiser::QUALITY_MAX - 1));
}

// Gets a view that is still rasterized ready, so that no objects are missing when it switches to path tracing. Returns whether
// shaders are still compiling.
bool RenderForwardClusteredPT::_prepare_path_tracing(const RenderDataRD *p_render_data, RenderBufferDataPathTracing *p_data) {
	_update_dirty_geometry_instances();
	_update_rt_capture_preloads();

	p_data->denoiser = _get_used_denoiser(p_render_data, _resolve_scale_3d_mode(p_render_data->render_buffers));
	p_data->rt_flags = _get_wanted_rt_flags(p_render_data, p_data->denoiser);
	// Always register the materials, as a view that is drawn only once doesn't get another chance.
	raytracing->register_materials(p_render_data);
	p_data->preparing = !_prepare_denoiser(p_data->denoiser, p_render_data->render_buffers->get_internal_size()) || !raytracing->prepare_pipeline(p_data->rt_flags);
	_set_shader_request(p_render_data->render_buffers, p_data->rt_flags, p_data->denoiser);
	if (p_data->preparing && !raytracing->get_shader()->has_pipeline_bundle_failed(p_data->rt_flags)) {
		raytracing->flag_waiting_for_shaders();
	}
	return p_data->preparing;
}

void RenderForwardClusteredPT::_set_shader_request(const Ref<RenderSceneBuffersRD> &p_render_buffers, uint32_t p_rt_flags, RSE::PathtracingDenoiser p_denoiser) {
	_clear_shader_request(p_render_buffers);
	SceneShaderRaytracing *shader = raytracing->get_shader();
	if (!GLOBAL_GET_CACHED(bool, "rendering/pathtracing/async_shader_compilation") || shader->has_pipeline_bundle_failed(p_rt_flags)) {
		return;
	}
	// Both, as different denoisers can share a pipeline.
	if (shader->is_pipeline_bundle_complete(p_rt_flags) && _prepare_denoiser(p_denoiser, p_render_buffers->get_internal_size())) {
		return;
	}
	PathTracingShaderRequest request;
	request.render_buffers = p_render_buffers->get_instance_id();
	request.rt_flags = p_rt_flags;
	request.denoiser = p_denoiser;
	request.size = p_render_buffers->get_internal_size();
	shader_requests.push_back(request);
}

void RenderForwardClusteredPT::_clear_shader_request(const Ref<RenderSceneBuffersRD> &p_render_buffers) {
	const ObjectID id = p_render_buffers->get_instance_id();
	for (uint32_t i = 0; i < shader_requests.size(); i++) {
		if (shader_requests[i].render_buffers == id) {
			shader_requests.remove_at_unordered(i);
			return;
		}
	}
}

void RenderForwardClusteredPT::_update_shader_requests() {
	SceneShaderRaytracing *shader = raytracing->get_shader();
	for (uint32_t i = 0; i < shader_requests.size();) {
		const PathTracingShaderRequest &request = shader_requests[i];
		bool waiting = request.render_buffers.is_null() || ObjectDB::get_instance(request.render_buffers) != nullptr;
		if (waiting && _prepare_denoiser(request.denoiser, request.size)) {
			shader->request_pipeline_bundle(request.rt_flags);
			waiting = !shader->is_pipeline_bundle_complete(request.rt_flags) && !shader->has_pipeline_bundle_failed(request.rt_flags);
		}
		if (waiting) {
			i++;
		} else {
			shader_requests.remove_at_unordered(i);
		}
	}
	if (!shader_requests.is_empty()) {
		shader->finalize_custom_shaders();
	}
	if (raytracing->update_waiting_for_shaders(!shader_requests.is_empty())) {
		RenderingServerDefault::redraw_request(); // Low processor mode would stop drawing, and this with it.
	}
}

bool RenderForwardClusteredPT::environment_requests_dlss_ray_reconstruction(RID p_env, RID p_viewport) const {
	return pathtracing_is_used(p_env, p_viewport) &&
			environment_get_pathtracing_denoiser(p_env) == RSE::PT_DENOISER_DLSS_RAY_RECONSTRUCTION;
}

// The denoiser's shaders compile within seconds, but not while the ray tracing shaders do. So they go first.
bool RenderForwardClusteredPT::_prepare_denoiser(RSE::PathtracingDenoiser p_denoiser, const Size2i &p_size) {
	if (p_denoiser == RSE::PT_DENOISER_OIDN) {
		if (!oidn2_denoiser) {
			oidn2_denoiser = memnew(RendererRD::OIDN2Denoiser);
		}
		return oidn2_denoiser->prepare(_get_oidn_quality(), p_size);
	}
	if (p_denoiser == RSE::PT_DENOISER_OIDN_TEMPORAL) {
		if (!oidn3_denoiser) {
			oidn3_denoiser = memnew(RendererRD::OIDN3Denoiser);
		}
		return oidn3_denoiser->prepare();
	}
	return true;
}

// Returns nullptr if the temporal version can run.
const char *RenderForwardClusteredPT::_get_oidn_temporal_problem(const RenderDataRD *p_render_data, Scale3DMode p_scale_type) {
	Ref<RenderSceneBuffersRD> rb = p_render_data->render_buffers;
	const bool using_upscaling = p_scale_type != SCALE_3D_NONE;
	if (!RendererRD::OIDN3Denoiser::is_available()) {
		return "needs an engine built with its weights and a GPU with support for cooperative matrices";
	}
	if (!using_upscaling && !rb->get_use_taa()) {
		return "needs TAA or a temporal 3D scaling mode";
	}
	if (!RendererRD::OIDN3Denoiser::is_size_supported(rb->get_internal_size(), using_upscaling ? rb->get_target_size() : rb->get_internal_size())) {
		return "needs a 3D scale between 0.33 and 1.0, and an output of at most 5120x2880 pixels";
	}
	if (rb->get_view_count() > 1) {
		return "does not support stereo rendering";
	}
	if (p_render_data->scene_data->cam_orthogonal) {
		return "needs a perspective camera";
	}
	return nullptr;
}

// Only settings and device support count, never whether a denoiser finished loading, or the ray tracing shaders would switch
// during start-up.
RSE::PathtracingDenoiser RenderForwardClusteredPT::_get_used_denoiser(const RenderDataRD *p_render_data, Scale3DMode p_scale_type) const {
	const RID env = p_render_data->environment;
	if (env.is_null() || SceneShaderRaytracing::is_debug_vis_mode(environment_get_pathtracing_debug_mode(env))) {
		return RSE::PT_DENOISER_NONE;
	}
	RSE::PathtracingDenoiser denoiser = environment_get_pathtracing_denoiser(env);
	if (denoiser == RSE::PT_DENOISER_DLSS_RAY_RECONSTRUCTION && (p_scale_type != SCALE_3D_DLSS || !RendererRD::DLSSEffect::is_ray_reconstruction_available())) {
		if (GLOBAL_GET_CACHED(int, "rendering/pathtracing/denoiser_fallback") == 1 && RendererRD::OIDN2Denoiser::is_available() && RendererRD::NNConvolution::is_accelerated()) {
			return RSE::PT_DENOISER_OIDN;
		}
		WARN_PRINT_ONCE("The path traced image is not denoised. DLSS Ray Reconstruction needs an NVIDIA RTX GPU, an engine build with DLSS, the project setting \"rendering/streamline/enable_dlss\" and the DLSS libraries beside the executable. It does not run with other temporal upscalers, nearest-neighbor scaling, a 3D scale above 1.0 or stereo rendering.");
		return RSE::PT_DENOISER_NONE;
	}
	if (denoiser == RSE::PT_DENOISER_OIDN_TEMPORAL) {
		const char *problem = _get_oidn_temporal_problem(p_render_data, p_scale_type);
		if (!problem) {
			return denoiser;
		}
		WARN_PRINT_ONCE(vformat("Temporal Open Image Denoise %s. The version without accumulation is used instead.", problem));
		denoiser = RSE::PT_DENOISER_OIDN;
	}
	if (denoiser == RSE::PT_DENOISER_OIDN && !RendererRD::OIDN2Denoiser::is_available()) {
		WARN_PRINT_ONCE("The path traced image is not denoised. This engine was built without the Open Image Denoise weights.");
		return RSE::PT_DENOISER_NONE;
	}
	return denoiser;
}

// Ray Reconstruction takes stars for noise and removes them. The sky has no noise, so it gets it as a separate layer to upscale
// only, and the image without it.
void RenderForwardClusteredPT::_split_dlss_rr_sky(const RenderDataRD *p_render_data, bool p_has_sky_texture, DLSSRRGuideBuffers &r_buffers) {
	Ref<RenderSceneBuffersRD> rb = p_render_data->render_buffers;

	if (dlss_rr_sky_layer.pipeline.is_null()) {
		Vector<String> modes;
		modes.push_back("\n");
		dlss_rr_sky_layer.shader.initialize(modes);
		dlss_rr_sky_layer.version = dlss_rr_sky_layer.shader.version_create();
		dlss_rr_sky_layer.pipeline = RD::get_singleton()->compute_pipeline_create(dlss_rr_sky_layer.shader.version_get_shader(dlss_rr_sky_layer.version, 0));
		ERR_FAIL_COND(dlss_rr_sky_layer.pipeline.is_null());
	}

	RID shader = dlss_rr_sky_layer.shader.version_get_shader(dlss_rr_sky_layer.version, 0);
	r_buffers.transparency_layer = rb->get_texture(RB_SCOPE_DLSS_RR, RB_TEX_DLSS_RR_SKY_LAYER);
	r_buffers.color = rb->get_texture(RB_SCOPE_DLSS_RR, RB_TEX_DLSS_RR_COLOR);
	const RID sky_texture = p_has_sky_texture ? raytracing->rt_get_sky_texture(rb.ptr()) : RendererRD::TextureStorage::get_singleton()->texture_rd_get_default(RendererRD::TextureStorage::DEFAULT_RD_TEXTURE_BLACK);
	RID uniform_set = UniformSetCacheRD::get_singleton()->get_cache(shader, 0,
			RD::Uniform(RD::UNIFORM_TYPE_TEXTURE, 0, rb->get_internal_texture()),
			RD::Uniform(RD::UNIFORM_TYPE_TEXTURE, 1, raytracing->dlss_rr_get_diffuse_albedo(rb.ptr())),
			RD::Uniform(RD::UNIFORM_TYPE_TEXTURE, 2, sky_texture),
			RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 3, r_buffers.transparency_layer),
			RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 4, r_buffers.color));
	const uint32_t push_constant[4] = { p_has_sky_texture ? 1u : 0u, 0, 0, 0 };

	RD::get_singleton()->draw_command_begin_label("DLSS Ray Reconstruction Sky Layer");
	RD::ComputeListID compute_list = RD::get_singleton()->compute_list_begin();
	RD::get_singleton()->compute_list_bind_compute_pipeline(compute_list, dlss_rr_sky_layer.pipeline);
	RD::get_singleton()->compute_list_bind_uniform_set(compute_list, uniform_set, 0);
	RD::get_singleton()->compute_list_set_push_constant(compute_list, push_constant, sizeof(push_constant));
	RD::get_singleton()->compute_list_dispatch_threads(compute_list, rb->get_internal_size().x, rb->get_internal_size().y, 1);
	RD::get_singleton()->compute_list_end();
	RD::get_singleton()->draw_command_end_label();
}

void RenderForwardClusteredPT::_denoise_with_oidn(const RenderDataRD *p_render_data, const StringName &p_guide_scope) {
	Ref<RenderSceneBuffersRD> rb = p_render_data->render_buffers;
	ERR_FAIL_COND(rb.is_null());

	if (!oidn2_denoiser) {
		oidn2_denoiser = memnew(RendererRD::OIDN2Denoiser);
	}

	RendererRD::OIDN2Denoiser::Parameters params;
	params.quality = _get_oidn_quality();
	params.size = rb->get_internal_size();
	params.color = raytracing->rt_get_texture(rb.ptr());
	params.diffuse_albedo = rb->get_texture(p_guide_scope, RB_TEX_DLSS_RR_DIFFUSE_ALBEDO);
	params.specular_albedo = rb->get_texture(p_guide_scope, RB_TEX_DLSS_RR_SPECULAR_ALBEDO);
	params.normal = rb->get_texture(p_guide_scope, RB_TEX_DLSS_RR_NORMAL_ROUGHNESS);
	for (uint32_t v = 0; v < rb->get_view_count(); v++) {
		params.outputs.push_back(rb->get_internal_texture(v));
	}
	params.output_alpha = raytracing->is_alpha_reactive_mask(rb.ptr()) ? 0.0f : 1.0f;

	if (!oidn2_denoiser->denoise(rb.ptr(), params)) {
		raytracing->copy_output_texture(p_render_data);
	}
}

// Returns false if the image was not written.
bool RenderForwardClusteredPT::_denoise_and_upscale_with_oidn(const RenderDataRD *p_render_data, bool p_using_upscaling) {
	Ref<RenderSceneBuffersRD> rb = p_render_data->render_buffers;
	ERR_FAIL_COND_V(rb.is_null(), false);

	if (!oidn3_denoiser) {
		oidn3_denoiser = memnew(RendererRD::OIDN3Denoiser);
	}

	RendererRD::OIDN3Denoiser::Parameters params;
	params.render_size = rb->get_internal_size();
	params.output_size = p_using_upscaling ? rb->get_target_size() : params.render_size;
	params.jitter = p_render_data->scene_data->taa_jitter * Vector2(params.render_size) * 0.5f;
	params.color = rb->get_internal_texture();
	params.diffuse_albedo = rb->get_texture(RB_SCOPE_PT_DENOISER, RB_TEX_DLSS_RR_DIFFUSE_ALBEDO);
	params.specular_albedo = rb->get_texture(RB_SCOPE_PT_DENOISER, RB_TEX_DLSS_RR_SPECULAR_ALBEDO);
	params.normal_roughness = rb->get_texture(RB_SCOPE_PT_DENOISER, RB_TEX_DLSS_RR_NORMAL_ROUGHNESS);
	params.linear_depth = rb->get_texture(RB_SCOPE_PT_DENOISER, RB_TEX_PT_DENOISER_LINEAR_DEPTH);
	params.velocity = rb->get_velocity_buffer(false);
	params.reset = rb->get_temporal_history_reset();

	const RID result = oidn3_denoiser->denoise(rb.ptr(), params, p_using_upscaling ? rb->get_upscaled_texture() : RID());
	if (result.is_null()) {
		return false;
	}
	if (p_using_upscaling) {
		rb->set_upscaler_ready(true);
	} else {
		copy_effects->copy_to_rect(result, params.color, Rect2i(Point2i(), params.output_size));
	}
	return true;
}

void RenderForwardClusteredPT::update() {
	RenderForwardClustered::update();
	if (raytracing) {
		raytracing->free_unused_query_scene();
	}
	if (oidn2_denoiser) {
		oidn2_denoiser->update();
	}
	if (oidn3_denoiser) {
		oidn3_denoiser->update();
	}
	if (raytracing) {
		// There may be no path traced view that does it.
		raytracing->get_shader()->drain_completed_compiles();
		_update_shader_requests();
	}
}

// A zero transparency budget falls back to the raster alpha overlay.
bool RenderForwardClusteredPT::pathtracing_uses_raster_list() const {
	return GLOBAL_GET_CACHED(int, "rendering/pathtracing/max_transparency_layers") <= 0;
}

// The scene itself works with ray queries alone. Its materials need the shader object, which compiles no pipeline here.
void RenderForwardClusteredPT::_setup_ray_scene() {
	if (raytracing) {
		return;
	}
	raytracing = memnew(RenderRaytracing);
	raytracing->initialize(this);
	raytracing->shader = SceneShaderRaytracing::get_singleton();
	String rt_defines;
	rt_defines += "\n#define RT 1\n";
	rt_defines += "\n#define MAX_ROUGHNESS_LOD " + itos(get_roughness_layers() - 1) + ".0\n";
	rt_defines += "\n#define RT_PARAM_COUNT " + itos(SceneShaderRaytracing::RT_PARAM_COUNT) + "\n";
	if (is_using_radiance_octmap_array()) {
		rt_defines += "\n#define USE_RADIANCE_OCTMAP_ARRAY \n";
	}
	raytracing->shader->init(rt_defines);
}

bool RenderForwardClusteredPT::_setup_rt() {
	if (!RD::get_singleton()->has_feature(RD::SUPPORTS_RAYTRACING_PIPELINE)) {
		WARN_PRINT_ONCE("Raytracing not supported on this device.");
		return false;
	}

	_setup_ray_scene();

	if (!fog_shadows) {
		fog_shadows = memnew(RTFogShadows);
		fog_shadows->initialize();
	}

	return true;
}

void RenderForwardClusteredPT::_record_rt_captures(const RenderDataRD *p_render_data, uint32_t p_rt_flags, const RendererRD::MaterialStorage::Samplers &p_samplers, uint32_t p_uniform_buffer_index) {
	raytracing->prepare_vertex_captures(p_render_data, p_rt_flags, rt_capture_requests);
	_update_rt_capture_preloads();
	if (rt_capture_requests.is_empty()) {
		return;
	}

	RENDER_TIMESTAMP("RT Vertex Capture");
	RD::get_singleton()->draw_command_begin_label("RT Vertex Capture");

	// The instance data index of request i is i: it selects the request's draw parameters in the capture shader.
	RenderList &capture_list = render_list[RENDER_LIST_SECONDARY];
	capture_list.clear();
	for (const RTCaptureRequest &request : rt_capture_requests) {
		capture_list.add_element(const_cast<GeometryInstanceSurfaceDataCache *>(static_cast<const GeometryInstanceSurfaceDataCache *>(request.surf)));
	}
	_fill_instance_data(RENDER_LIST_SECONDARY);
	RID render_pass_uniform_set = _setup_render_pass_uniform_set(RENDER_LIST_SECONDARY, p_render_data, false, RID(), p_samplers, p_uniform_buffer_index);

	if (rt_capture_framebuffer.is_null()) {
		rt_capture_framebuffer = RD::get_singleton()->framebuffer_create_empty(Size2i(1, 1), RD::TEXTURE_SAMPLES_1, RD::get_singleton()->framebuffer_format_create_empty());
		RD::get_singleton()->set_resource_name(rt_capture_framebuffer, "RT Vertex Capture Framebuffer");
	}

	RD::DrawListID draw_list = RD::get_singleton()->draw_list_begin(rt_capture_framebuffer);
	RD::get_singleton()->draw_list_bind_uniform_set(draw_list, render_base_uniform_set, SCENE_UNIFORM_SET);
	RD::get_singleton()->draw_list_bind_uniform_set(draw_list, render_pass_uniform_set, RENDER_PASS_UNIFORM_SET);
	for (uint32_t i = 0; i < rt_capture_requests.size(); i++) {
		rt_capture_requests[i].recorded = _record_rt_capture(draw_list, i);
	}
	RD::get_singleton()->draw_list_end();
	RD::get_singleton()->draw_command_end_label();
}

bool RenderForwardClusteredPT::_rt_capture_variant_ready(const SceneShaderForwardClustered::ShaderData *p_shader) {
	return p_shader->version.is_valid() && scene_shader.shader.version_is_group_compiled(p_shader->version, SceneShaderForwardClustered::SHADER_GROUP_RT_CAPTURE);
}

// Blocks until the capture variant is compiled; call only once _rt_capture_variant_ready() returned true.
uint64_t RenderForwardClusteredPT::_rt_capture_input_mask(SceneShaderForwardClustered::ShaderData *p_shader) {
	return p_shader->get_vertex_input_mask(SceneShaderForwardClustered::PIPELINE_VERSION_RT_CAPTURE, 0, false);
}

// Key of the capture pipeline of a surface for p_vertex_format; preloads and draws must agree on it.
// Instanced surfaces need the raster draw's multimesh specialization to read their instance records.
SceneShaderForwardClustered::ShaderData::PipelineKey RenderForwardClusteredPT::_rt_capture_pipeline_key(const GeometryInstanceSurfaceDataCache *p_surface_cache, RD::VertexFormatID p_vertex_format) const {
	const uint32_t base_flags = p_surface_cache->owner->base_flags;
	SceneShaderForwardClustered::ShaderData::PipelineKey pipeline_key;
	pipeline_key.vertex_format_id = p_vertex_format;
	pipeline_key.framebuffer_format_id = RD::get_singleton()->framebuffer_format_create_empty();
	pipeline_key.cull_mode = RD::POLYGON_CULL_DISABLED;
	pipeline_key.primitive_type = RSE::PRIMITIVE_POINTS;
	pipeline_key.version = SceneShaderForwardClustered::PIPELINE_VERSION_RT_CAPTURE;
	pipeline_key.shader_specialization = scene_shader.default_specialization;
	pipeline_key.shader_specialization.multimesh = bool(base_flags & INSTANCE_DATA_FLAG_MULTIMESH);
	pipeline_key.shader_specialization.multimesh_format_2d = bool(base_flags & INSTANCE_DATA_FLAG_MULTIMESH_FORMAT_2D);
	pipeline_key.shader_specialization.multimesh_has_color = bool(base_flags & INSTANCE_DATA_FLAG_MULTIMESH_HAS_COLOR);
	pipeline_key.shader_specialization.multimesh_has_custom_data = bool(base_flags & INSTANCE_DATA_FLAG_MULTIMESH_HAS_CUSTOM_DATA);
	return pipeline_key;
}

// Queues the capture pipeline of a surface captured under p_mode. False when the capture variant isn't compiled yet.
bool RenderForwardClusteredPT::_preload_rt_capture_pipeline(const GeometryInstanceSurfaceDataCache *p_surface_cache, RTVertexCapture::Mode p_mode) {
	if (!RenderRaytracing::is_capture_surface(p_surface_cache, p_mode)) {
		return true;
	}
	SceneShaderForwardClustered::ShaderData *shader = p_surface_cache->shader;
	if (!_rt_capture_variant_ready(shader)) {
		return false;
	}
	const uint64_t input_mask = _rt_capture_input_mask(shader);
	const RD::VertexFormatID vertex_format = RendererRD::MeshStorage::get_singleton()->mesh_surface_get_vertex_format(
			p_surface_cache->surface, input_mask, p_surface_cache->owner->mesh_instance.is_valid(), false, false);
	const SceneShaderForwardClustered::ShaderData::PipelineKey pipeline_key = _rt_capture_pipeline_key(p_surface_cache, vertex_format);
	shader->pipeline_hash_map.compile_pipeline(pipeline_key, pipeline_key.hash(), RSE::PIPELINE_SOURCE_SURFACE, false);
	return true;
}

// Queues capture pipelines of every surface once per capture mode, retrying while capture variants still compile.
void RenderForwardClusteredPT::_update_rt_capture_preloads() {
	const uint32_t mode_version = raytracing->get_capture_mode_version();
	if (mode_version == rt_capture_preload_version) {
		return;
	}
	const RTVertexCapture::Mode mode = RenderRaytracing::read_capture_mode();
	if (mode == RTVertexCapture::MODE_DISABLED || !RD::get_singleton()->has_feature(RD::SUPPORTS_VERTEX_PIPELINE_STORES)) {
		rt_capture_preload_version = mode_version;
		return;
	}
	scene_shader.shader.enable_group(SceneShaderForwardClustered::SHADER_GROUP_RT_CAPTURE);
	bool complete = true;
	for (SelfList<GeometryInstanceSurfaceDataCache> *element = geometry_surface_compilation_all_list.first(); element; element = element->next()) {
		complete = _preload_rt_capture_pipeline(element->self(), mode) && complete;
	}
	if (complete) {
		rt_capture_preload_version = mode_version;
	}
}

void RenderForwardClusteredPT::_mesh_generate_extra_pipelines_for_surface_cache(GeometryInstanceSurfaceDataCache *p_surface_cache) {
	if (rt_capture_preload_version != 0) {
		_preload_rt_capture_pipeline(p_surface_cache, RenderRaytracing::read_capture_mode());
	}
}

// Records the capture draw of request p_element: a non-indexed point draw of every vertex of every instance.
// False while its shader variant or pipeline is still compiling; the surface is then skipped for this frame.
bool RenderForwardClusteredPT::_record_rt_capture(RD::DrawListID p_draw_list, uint32_t p_element) {
	RendererRD::MeshStorage *mesh_storage = RendererRD::MeshStorage::get_singleton();
	const RTCaptureRequest &request = rt_capture_requests[p_element];
	const GeometryInstanceSurfaceDataCache *surf = static_cast<const GeometryInstanceSurfaceDataCache *>(request.surf);
	SceneShaderForwardClustered::ShaderData *shader = surf->shader;
	const SceneShaderForwardClustered::PipelineVersion version = SceneShaderForwardClustered::PIPELINE_VERSION_RT_CAPTURE;
	if (!_rt_capture_variant_ready(shader)) {
		return false;
	}

	const uint64_t input_mask = _rt_capture_input_mask(shader);
	RID vertex_array;
	RD::VertexFormatID vertex_format = 0;
	if (surf->owner->mesh_instance.is_valid()) {
		mesh_storage->mesh_instance_surface_get_vertex_arrays_and_format(surf->owner->mesh_instance, surf->surface_index, input_mask, false, false, vertex_array, vertex_format);
	} else {
		mesh_storage->mesh_surface_get_vertex_arrays_and_format(surf->surface, input_mask, false, false, vertex_array, vertex_format);
	}

	const SceneShaderForwardClustered::ShaderData::PipelineKey pipeline_key = _rt_capture_pipeline_key(surf, vertex_format);
	const RID pipeline = shader->pipeline_hash_map.get_pipeline(pipeline_key, pipeline_key.hash(), false, RSE::PIPELINE_SOURCE_SPECIALIZATION);
	if (pipeline.is_null()) {
		return false;
	}

	RD *rd = RD::get_singleton();
	rd->draw_list_bind_render_pipeline(p_draw_list, pipeline);
	rd->draw_list_bind_vertex_array(p_draw_list, vertex_array);
	rd->draw_list_bind_uniform_set(p_draw_list, surf->owner->transforms_uniform_set.is_valid() ? surf->owner->transforms_uniform_set : scene_shader.default_vec4_xform_uniform_set, TRANSFORMS_UNIFORM_SET);
	if (surf->material_uniform_set.is_valid() && rd->uniform_set_is_valid(surf->material_uniform_set)) {
		rd->draw_list_bind_uniform_set(p_draw_list, surf->material_uniform_set, MATERIAL_UNIFORM_SET);
	}
	const RID capture_uniform_set = UniformSetCacheRD::get_singleton()->get_cache(shader->get_shader_variant(version, 0, false), RT_CAPTURE_UNIFORM_SET,
			RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 0, raytracing->get_capture_params_buffer()),
			RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 1, raytracing->get_capture_arena()));
	rd->draw_list_bind_uniform_set(p_draw_list, capture_uniform_set, RT_CAPTURE_UNIFORM_SET);

	SceneState::PushConstant push_constant = {};
	push_constant.base_index = p_element;
	if (surf->owner->base_flags & INSTANCE_DATA_FLAG_PARTICLES) {
		RendererRD::ParticlesStorage::get_singleton()->particles_get_instance_buffer_motion_vectors_offsets(surf->owner->data->base, push_constant.multimesh_motion_vectors_current_offset, push_constant.multimesh_motion_vectors_previous_offset);
	} else if (surf->owner->base_flags & INSTANCE_DATA_FLAG_MULTIMESH) {
		mesh_storage->_multimesh_get_motion_vectors_offsets(surf->owner->data->base, push_constant.multimesh_motion_vectors_current_offset, push_constant.multimesh_motion_vectors_previous_offset);
	}
	rd->draw_list_set_push_constant(p_draw_list, &push_constant, sizeof(SceneState::PushConstant) - sizeof(SceneState::PushConstantUbershader));
	rd->draw_list_draw(p_draw_list, false, request.layout.instance_count, request.layout.vertex_count);
	return true;
}

void RenderForwardClusteredPT::_update_pt_volumetric_fog(RenderDataRD *p_render_data, RTViewportState *p_rt_state, uint32_t p_directional_light_count, uint32_t p_positional_light_count) {
	// Like raster, keep the froxels when fog is off: a shared viewport without fog renders
	// into the same buffers, and freeing them would reset the temporal history every frame.
	if (p_render_data->environment.is_null() || !environment_get_volumetric_fog_enabled(p_render_data->environment)) {
		return;
	}

	Ref<RenderSceneBuffersRD> rb = p_render_data->render_buffers;

	// Shadow maps aren't rendered when path tracing, so there is no raster fallback.
	RendererRD::Fog::VolumetricFogRayQueryShadows ray_query_shadows;
	if (!fog_shadows->prepare(raytracing, p_rt_state, p_render_data, ray_query_shadows)) {
		rb->set_custom_data(RB_SCOPE_FOG, Ref<RenderBufferCustomDataRD>());
		return;
	}

	gi.setup_voxel_gi_instances(p_render_data, rb, p_render_data->scene_data->cam_transform, *p_render_data->voxel_gi_instances, p_render_data->voxel_gi_count);

	_update_volumetric_fog(rb, p_render_data->environment, p_render_data->scene_data->cam_projection, p_render_data->scene_data->cam_transform, p_render_data->scene_data->prev_cam_transform.affine_inverse(), RID(), p_directional_light_count, false, p_positional_light_count, p_render_data->voxel_gi_count, *p_render_data->fog_volumes, &ray_query_shadows);
}

void RenderForwardClusteredPT::_age_out_motion_vectors(const RenderDataRD *p_render_data) {
	if (!p_render_data) {
		return;
	}
	const uint64_t frame = RSG::rasterizer->get_frame_number();

	// Process RT-only instances
	if (p_render_data->rt_instances) {
		for (uint32_t i = 0; i < (uint32_t)p_render_data->rt_instances->size(); i++) {
			GeometryInstanceForwardClustered *inst =
					static_cast<GeometryInstanceForwardClustered *>((*p_render_data->rt_instances)[i]);
			if (inst) {
				inst->age_out_motion(frame);
			}
		}
	}

	// Process raster instances
	if (p_render_data->instances) {
		for (uint32_t i = 0; i < (uint32_t)p_render_data->instances->size(); i++) {
			GeometryInstanceForwardClustered *inst =
					static_cast<GeometryInstanceForwardClustered *>((*p_render_data->instances)[i]);
			if (inst) {
				inst->age_out_motion(frame);
			}
		}
	}
}

void RenderForwardClusteredPT::_free_rt_viewport_state(RenderSceneBuffersRD *p_render_buffers) {
	ERR_FAIL_NULL(p_render_buffers);
	p_render_buffers->clear_context(RB_SCOPE_DLSS_RR);
	p_render_buffers->clear_context(RB_SCOPE_PT_DENOISER);
	RendererRD::OIDN2Denoiser::free_viewport_data(p_render_buffers);
	if (raytracing) {
		raytracing->free_viewport_state(p_render_buffers);
	}
}

void RenderForwardClusteredPT::_render_buffers_debug_draw(const RenderDataRD *p_render_data) {
	RenderForwardClustered::_render_buffers_debug_draw(p_render_data);

	RendererRD::TextureStorage *texture_storage = RendererRD::TextureStorage::get_singleton();

	Ref<RenderSceneBuffersRD> rb = p_render_data->render_buffers;
	ERR_FAIL_COND(rb.is_null());

	Ref<RenderBufferDataForwardClustered> rb_data = rb->get_custom_data(RB_SCOPE_FORWARD_CLUSTERED);
	ERR_FAIL_COND(rb_data.is_null());

	RID render_target = rb->get_render_target();

	// Denoiser guide debug views
	const StringName guide_scope = raytracing && raytracing->dlss_rr_has_buffers(rb.ptr()) ? RB_SCOPE_DLSS_RR : RB_SCOPE_PT_DENOISER;
	if (rb->has_texture(guide_scope, RB_TEX_DLSS_RR_DIFFUSE_ALBEDO)) {
		Size2i rtsize = texture_storage->render_target_get_size(render_target);
		RID fb = texture_storage->render_target_get_rd_framebuffer(render_target);

		if (get_debug_draw_mode() == RSE::VIEWPORT_DEBUG_DRAW_DLSS_RR_DIFFUSE_ALBEDO) {
			copy_effects->copy_to_fb_rect(rb->get_texture(guide_scope, RB_TEX_DLSS_RR_DIFFUSE_ALBEDO), fb, Rect2(Vector2(), rtsize), false, false);
		}

		if (get_debug_draw_mode() == RSE::VIEWPORT_DEBUG_DRAW_DLSS_RR_SPECULAR_ALBEDO) {
			copy_effects->copy_to_fb_rect(rb->get_texture(guide_scope, RB_TEX_DLSS_RR_SPECULAR_ALBEDO), fb, Rect2(Vector2(), rtsize), false, false);
		}

		if (get_debug_draw_mode() == RSE::VIEWPORT_DEBUG_DRAW_DLSS_RR_NORMAL_ROUGHNESS) {
			copy_effects->copy_to_fb_rect(rb->get_texture(guide_scope, RB_TEX_DLSS_RR_NORMAL_ROUGHNESS), fb, Rect2(Vector2(), rtsize), false, false);
		}

		if (get_debug_draw_mode() == RSE::VIEWPORT_DEBUG_DRAW_DLSS_RR_SPECULAR_MOTION_VECTORS && guide_scope == RB_SCOPE_DLSS_RR) {
			const RenderSceneDataRD *scene_data = p_render_data->scene_data;
			debug_effects->draw_motion_vectors(raytracing->dlss_rr_get_specular_motion_vectors(rb.ptr()), rb->get_depth_texture(), fb,
					scene_data->cam_projection, scene_data->cam_transform, scene_data->prev_cam_projection, scene_data->prev_cam_transform, rb->get_internal_size(),
					_render_buffers_get_velocity_texture(rb));
		}
	}

	if (get_debug_draw_mode() == RSE::VIEWPORT_DEBUG_DRAW_RECONSTRUCTED_DEPTH && rb->has_texture(RB_SCOPE_BUFFERS, RB_TEX_RECONSTRUCTED_DEPTH)) {
		Size2i rtsize = texture_storage->render_target_get_size(render_target);
		RID fb = texture_storage->render_target_get_rd_framebuffer(render_target);
		RID depth_tex = rb->get_texture(RB_SCOPE_BUFFERS, RB_TEX_RECONSTRUCTED_DEPTH);
		copy_effects->copy_to_fb_rect(depth_tex, fb, Rect2(Vector2(), rtsize), false, true, false, false, RID(), false, false, false, false, Rect2(), 1.0, true, RendererRD::CopyEffects::COPY_TO_FB_FLAG_MODE_LOG_LUMINANCE);
	}
}

RenderForwardClusteredPT::RenderForwardClusteredPT() {
}

RenderForwardClusteredPT::~RenderForwardClusteredPT() {
	if (rt_capture_framebuffer.is_valid()) {
		RD::get_singleton()->free_rid(rt_capture_framebuffer);
	}
	if (fog_shadows) {
		memdelete(fog_shadows);
	}
	if (effects) {
		memdelete(effects);
	}
	if (dlss_rr_sky_layer.version.is_valid()) {
		dlss_rr_sky_layer.shader.version_free(dlss_rr_sky_layer.version); // Frees its pipeline as well.
	}
	if (oidn2_denoiser) {
		memdelete(oidn2_denoiser);
	}
	if (oidn3_denoiser) {
		memdelete(oidn3_denoiser);
	}
	if (raytracing) {
		memdelete(raytracing);
	}
}
