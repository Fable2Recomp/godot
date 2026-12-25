/**************************************************************************/
/*  fsr3_frame_generation.cpp                                             */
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

#include "fsr3_frame_generation.h"

#include "core/os/os.h"
#include "servers/rendering/renderer_compositor.h"
#include "servers/rendering/renderer_rd/storage_rd/material_storage.h"
#include "servers/rendering/renderer_rd/storage_rd/render_scene_buffers_rd.h"
#include "servers/rendering/renderer_rd/storage_rd/texture_storage.h"
#include "servers/rendering/renderer_rd/uniform_set_cache_rd.h"
#include "servers/rendering/rendering_server_globals.h"

using namespace RendererRD;

#define RB_FSR3_FRAME_GENERATION SNAME("fsr3_frame_generation")

// Used by all frame interpolation passes. The one of the upscaler is taken by a mipmap of the pyramids here.
static constexpr uint32_t LINEAR_CLAMP_SAMPLER_BINDING = 18;

static constexpr int32_t FLOW_BLOCK_SIZE = 8;
static constexpr uint32_t SCD_HISTOGRAM_BINS = 256;
static constexpr uint32_t SCD_HISTOGRAMS_PER_DIMENSION = 3;
static constexpr uint32_t SCD_HISTOGRAM_COUNT = SCD_HISTOGRAMS_PER_DIMENSION * SCD_HISTOGRAMS_PER_DIMENSION;
static constexpr uint32_t SCD_HISTOGRAM_SHIFTS = 3;

// The optical flow reads four pixels at a time from the last level of its pyramid.
static constexpr Size2i MIN_DISPLAY_SIZE = Size2i(256, 64);

// Longer frames are too far apart to generate something between them.
static constexpr uint64_t MAX_FRAME_USEC = 100000;

static uint32_t group_count(int32_t p_size, int32_t p_group_size) {
	return uint32_t((p_size + p_group_size - 1) / p_group_size);
}

static RD::Uniform sampled(uint32_t p_binding, RID p_texture) {
	return RD::Uniform(RD::UNIFORM_TYPE_TEXTURE, p_binding, p_texture);
}

static RD::Uniform storage(uint32_t p_binding, RID p_texture) {
	return RD::Uniform(RD::UNIFORM_TYPE_IMAGE, p_binding, p_texture);
}

static RD::Uniform storage_buffer(uint32_t p_binding, RID p_buffer) {
	return RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, p_binding, p_buffer);
}

static RD::Uniform constant_buffer(uint32_t p_binding, RID p_buffer) {
	return RD::Uniform(RD::UNIFORM_TYPE_UNIFORM_BUFFER, p_binding, p_buffer);
}

/* CONTEXT */

RID FSR3FrameGenerationContext::_create_texture(const char *p_name, RD::DataFormat p_format, Size2i p_size, uint32_t p_mipmaps, BitField<RD::TextureUsageBits> p_extra_usage) {
	RD::TextureFormat tf;
	tf.texture_type = RD::TEXTURE_TYPE_2D;
	tf.format = p_format;
	tf.width = p_size.width;
	tf.height = p_size.height;
	tf.mipmaps = p_mipmaps;
	tf.usage_bits = RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_STORAGE_BIT | p_extra_usage;

	RID texture = RD::get_singleton()->texture_create(tf, RD::TextureView());
	owned.push_back(texture); // _allocate() checks for failures.
	if (texture.is_valid()) {
		RD::get_singleton()->set_resource_name(texture, String("FSR3 FG ") + p_name);
	}
	return texture;
}

RID FSR3FrameGenerationContext::_create_uniform_buffer(uint32_t p_size, const void *p_data) {
	RID buffer = RD::get_singleton()->uniform_buffer_create(p_size, p_data ? Span<uint8_t>((const uint8_t *)p_data, p_size) : Span<uint8_t>());
	owned.push_back(buffer);
	return buffer;
}

void FSR3FrameGenerationContext::_create_pyramid(const char *p_name, Size2i p_source_size, Pyramid &r_pyramid) {
	// The first mipmap has half the size of the source.
	const Size2i size = (p_source_size / 2).maxi(1);
	const uint32_t mipmaps = MIN(Math::get_num_bits(uint32_t(MAX(size.width, size.height))), uint32_t(PYRAMID_BOUND_MIPS));
	r_pyramid.texture = _create_texture(p_name, RD::DATA_FORMAT_R16G16B16A16_SFLOAT, size, mipmaps);
	if (r_pyramid.texture.is_null()) {
		return;
	}
	for (uint32_t i = 0; i < PYRAMID_BOUND_MIPS; i++) {
		// The slices are freed along with the texture.
		r_pyramid.slices[i] = i < mipmaps ? RD::get_singleton()->texture_create_shared_from_slice(RD::TextureView(), r_pyramid.texture, 0, i) : r_pyramid.slices[mipmaps - 1];
	}

	// The source is processed in tiles of 64x64 pixels.
	PyramidConstants pyramid_constants = {};
	pyramid_constants.mips = MIN(Math::get_num_bits(uint32_t(MAX(p_source_size.width, p_source_size.height))) - 1, 12u);
	pyramid_constants.work_group_count = group_count(p_source_size.width, 64) * group_count(p_source_size.height, 64);
	r_pyramid.constants_buffer = _create_uniform_buffer(sizeof(pyramid_constants), &pyramid_constants);
}

bool FSR3FrameGenerationContext::_allocate(Size2i p_render_size, Size2i p_display_size, RD::DataFormat p_format) {
	if (!owned.is_empty() && render_size == p_render_size && display_size == p_display_size && format == p_format) {
		return true;
	}
	free_data();
	render_size = p_render_size;
	display_size = p_display_size;
	format = p_format;

	const BitField<RD::TextureUsageBits> clear_usage = RD::TEXTURE_USAGE_CAN_COPY_TO_BIT;
	const BitField<RD::TextureUsageBits> atomic_usage = RD::TEXTURE_USAGE_STORAGE_ATOMIC_BIT | RD::TEXTURE_USAGE_CAN_COPY_TO_BIT;

	Size2i flow_size = Size2i(group_count(p_display_size.width, FLOW_BLOCK_SIZE), group_count(p_display_size.height, FLOW_BLOCK_SIZE));
	for (uint32_t i = 0; i < FLOW_LEVELS; i++) {
		const Size2i luma_size = Size2i(p_display_size.width >> i, p_display_size.height >> i);
		luma[0][i] = _create_texture("Luma", RD::DATA_FORMAT_R8_UINT, luma_size);
		luma[1][i] = _create_texture("Luma", RD::DATA_FORMAT_R8_UINT, luma_size);
		flow_search[i] = _create_texture("Flow Search", RD::DATA_FORMAT_R16G16_SINT, flow_size);
		flow_filtered[i] = _create_texture("Flow Filtered", RD::DATA_FORMAT_R16G16_SINT, flow_size);
		flow_size = (flow_size + Size2i(1, 1)) / 2;
		flow_constants_buffers[i] = _create_uniform_buffer(sizeof(FlowConstants));
	}

	const Size2i scd_histogram_size = Size2i(SCD_HISTOGRAM_BINS * SCD_HISTOGRAM_COUNT, 1);
	scd_histogram = _create_texture("Scene Change Histogram", RD::DATA_FORMAT_R32_UINT, scd_histogram_size, 1, atomic_usage);
	scd_temp = _create_texture("Scene Change Sums", RD::DATA_FORMAT_R32_UINT, Size2i(3, 1), 1, atomic_usage);
	scd_output = _create_texture("Scene Change Output", RD::DATA_FORMAT_R32_UINT, Size2i(3, 1), 1, atomic_usage);
	for (uint32_t i = 0; i < 2; i++) {
		scd_previous_histogram[i] = _create_texture("Scene Change Previous Histogram", RD::DATA_FORMAT_R32_SFLOAT, scd_histogram_size, 1, clear_usage);
		source[i] = _create_texture("Source", p_format, p_display_size, 1, clear_usage);
		game_field[i] = _create_texture("Game Motion Vector Field", RD::DATA_FORMAT_R32_UINT, p_render_size, 1, atomic_usage);
		flow_field[i] = _create_texture("Optical Flow Motion Vector Field", RD::DATA_FORMAT_R32_UINT, p_render_size, 1, atomic_usage);
	}

	reconstructed_previous_depth = _create_texture("Reconstructed Previous Depth", RD::DATA_FORMAT_R32_UINT, p_render_size, 1, atomic_usage);
	reconstructed_interpolated_depth = _create_texture("Reconstructed Interpolated Depth", RD::DATA_FORMAT_R32_UINT, p_render_size, 1, atomic_usage);
	dilated_motion_vectors = _create_texture("Dilated Motion Vectors", RD::DATA_FORMAT_R16G16_SFLOAT, p_render_size);
	dilated_depth = _create_texture("Dilated Depth", RD::DATA_FORMAT_R32_SFLOAT, p_render_size);
	disocclusion_mask = _create_texture("Disocclusion Mask", RD::DATA_FORMAT_R8G8_UNORM, p_render_size);
	_create_pyramid("Game Motion Vector Pyramid", p_render_size, game_pyramid);
	_create_pyramid("Inpainting Pyramid", p_display_size, inpainting_pyramid);
	output = _create_texture("Output", p_format, p_display_size, 1, RD::TEXTURE_USAGE_CAN_COPY_FROM_BIT);

	const uint32_t counters_data[2] = {};
	counters = RD::get_singleton()->storage_buffer_create(sizeof(counters_data), Span<uint8_t>((const uint8_t *)counters_data, sizeof(counters_data)));
	owned.push_back(counters);

	constants_buffer = _create_uniform_buffer(sizeof(Constants));
	FlowPyramidConstants flow_pyramid_constants = {};
	flow_pyramid_constants.mips = FLOW_LEVELS - 1;
	flow_pyramid_constants.work_group_count = group_count(p_display_size.width, 64) * group_count(p_display_size.height, 64);
	flow_pyramid_constants.input_pyramid_work_group_count = flow_pyramid_constants.work_group_count;
	flow_pyramid_constants_buffer = _create_uniform_buffer(sizeof(flow_pyramid_constants), &flow_pyramid_constants);

	for (const RID &rid : owned) {
		if (rid.is_null()) {
			free_data();
			ERR_FAIL_V_MSG(false, "FSR3 frame generation: Failed to create the resources.");
		}
	}

	// The scene change detection accumulates in these, starting with the first frame.
	RD::get_singleton()->texture_clear(scd_temp, Color(0, 0, 0, 0), 0, 1, 0, 1);
	RD::get_singleton()->texture_clear(scd_output, Color(0, 0, 0, 0), 0, 1, 0, 1);
	return true;
}

void FSR3FrameGenerationContext::configure(RenderSceneBuffersRD *p_render_buffers) {
	free_data();
}

void FSR3FrameGenerationContext::free_data() {
	for (const RID &rid : owned) {
		if (rid.is_valid()) {
			RD::get_singleton()->free_rid(rid);
		}
	}
	owned.clear();
	output = RID();
	last_generated_frame = UINT64_MAX; // Resets the history.
}

FSR3FrameGenerationContext::~FSR3FrameGenerationContext() {
	free_data();
}

/* EFFECT */

void FSR3FrameGeneration::_setup_pass(PassID p_pass, const char *p_name, ShaderRD *p_shader, bool p_writes_output) {
	const String general_defines =
			"\n#define FFX_GPU 1\n"
			"\n#define FFX_GLSL 1\n"
			"\n#define FFX_SPD_NO_WAVE_OPERATIONS 1\n"
			"\n#define FFX_FRAMEINTERPOLATION_OPTION_INVERTED_DEPTH 1\n"
			"\n#define FFX_FRAMEINTERPOLATION_OPTION_LOW_RES_MOTION_VECTORS 1\n"
			"\n#define FFX_FRAMEINTERPOLATION_OPTION_JITTERED_MOTION_VECTORS 0\n"
			"\n#define FFX_FRAMEINTERPOLATION_OPTION_GODOT_DERIVE_INVALID_MOTION_VECTORS 1\n";

	Vector<String> modes;
	if (p_writes_output) {
		// In the order of OutputVariant.
		modes.push_back("\n#define FFX_FRAMEINTERPOLATION_GODOT_OUTPUT_FORMAT rgba8\n");
		modes.push_back("\n#define FFX_FRAMEINTERPOLATION_GODOT_OUTPUT_FORMAT rgba16f\n");
	} else {
		modes.push_back("");
	}

	Pass &pass = passes[p_pass];
	pass.name = (String("FSR3 FG ") + p_name).utf8();
	pass.shader = p_shader;
	pass.shader->initialize(modes, general_defines);
	pass.shader_version = pass.shader->version_create();
	pass.variant_count = modes.size();
}

FSR3FrameGeneration::FSR3FrameGeneration() {
	_setup_pass(PASS_FLOW_PREPARE_LUMA, "Flow Prepare Luma", &shaders.flow_prepare_luma);
	_setup_pass(PASS_FLOW_LUMINANCE_PYRAMID, "Flow Luminance Pyramid", &shaders.flow_luminance_pyramid);
	_setup_pass(PASS_FLOW_SCD_HISTOGRAM, "Scene Change Histogram", &shaders.flow_scd_histogram);
	_setup_pass(PASS_FLOW_SCD_DIVERGENCE, "Scene Change Divergence", &shaders.flow_scd_divergence);
	_setup_pass(PASS_FLOW_SEARCH, "Flow Search", &shaders.flow_search);
	_setup_pass(PASS_FLOW_FILTER, "Flow Filter", &shaders.flow_filter);
	_setup_pass(PASS_FLOW_SCALE, "Flow Scale", &shaders.flow_scale);
	_setup_pass(PASS_RECONSTRUCT_AND_DILATE, "Reconstruct and Dilate", &shaders.reconstruct_and_dilate);
	_setup_pass(PASS_SETUP, "Setup", &shaders.setup);
	_setup_pass(PASS_RECONSTRUCT_PREVIOUS_DEPTH, "Reconstruct Previous Depth", &shaders.reconstruct_previous_depth);
	_setup_pass(PASS_GAME_MOTION_VECTOR_FIELD, "Game Motion Vector Field", &shaders.game_motion_vector_field);
	_setup_pass(PASS_GAME_VECTOR_FIELD_PYRAMID, "Game Vector Field Pyramid", &shaders.game_vector_field_pyramid);
	_setup_pass(PASS_OPTICAL_FLOW_VECTOR_FIELD, "Optical Flow Vector Field", &shaders.optical_flow_vector_field);
	_setup_pass(PASS_DISOCCLUSION_MASK, "Disocclusion Mask", &shaders.disocclusion_mask);
	_setup_pass(PASS_INTERPOLATION, "Interpolation", &shaders.interpolation, true);
	_setup_pass(PASS_INPAINTING_PYRAMID, "Inpainting Pyramid", &shaders.inpainting_pyramid);
	_setup_pass(PASS_INPAINTING, "Inpainting", &shaders.inpainting, true);
#ifdef DEV_ENABLED
	_setup_pass(PASS_DEBUG_VIEW, "Debug View", &shaders.debug_view, true);
#endif

	// The largest needs of all passes: a full pyramid, and the scene change histogram.
	const RD *rd = RD::get_singleton();
	available = rd->limit_get(RD::LIMIT_MAX_STORAGE_IMAGES_PER_SHADER_STAGE) >= FSR3FrameGenerationContext::PYRAMID_BOUND_MIPS &&
			rd->limit_get(RD::LIMIT_MAX_COMPUTE_WORKGROUP_INVOCATIONS) >= 256 &&
			rd->limit_get(RD::LIMIT_MAX_COMPUTE_WORKGROUP_SIZE_X) >= 256 &&
			rd->limit_get(RD::LIMIT_MAX_COMPUTE_SHARED_MEMORY_SIZE) >= 10240 &&
			rd->texture_is_format_supported_for_usage(RD::DATA_FORMAT_R32_UINT, RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_STORAGE_BIT | RD::TEXTURE_USAGE_STORAGE_ATOMIC_BIT);
	const RD::DataFormat storage_formats[] = {
		RD::DATA_FORMAT_R8_UINT,
		RD::DATA_FORMAT_R8G8_UNORM,
		RD::DATA_FORMAT_R16G16_SINT,
		RD::DATA_FORMAT_R16G16_SFLOAT,
		RD::DATA_FORMAT_R32_SFLOAT,
		RD::DATA_FORMAT_R8G8B8A8_UNORM,
		RD::DATA_FORMAT_R16G16B16A16_SFLOAT,
	};
	for (RD::DataFormat storage_format : storage_formats) {
		available = available && rd->texture_is_format_supported_for_usage(storage_format, RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_STORAGE_BIT);
	}
}

FSR3FrameGeneration::~FSR3FrameGeneration() {
	for (Pass &pass : passes) {
		// Pipelines are freed along with the shader they depend on.
		pass.shader->version_free(pass.shader_version);
	}

	const RID rids[] = { linear_clamp_sampler, default_distortion_field, default_flow_confidence };
	for (const RID &rid : rids) {
		if (rid.is_valid()) {
			RD::get_singleton()->free_rid(rid);
		}
	}
}

bool FSR3FrameGeneration::_ensure_pipelines() {
	// Created on first use, so projects that don't generate frames don't pay for it.
	for (Pass &pass : passes) {
		for (uint32_t i = 0; i < pass.variant_count; i++) {
			if (pass.pipelines[i].is_null()) {
				RID shader = pass.shader->version_get_shader(pass.shader_version, i);
				ERR_FAIL_COND_V_MSG(shader.is_null(), false, vformat("FSR3 frame generation: Failed to compile the shader of the \"%s\" pass.", String::utf8(pass.name.get_data())));
				pass.pipelines[i] = RD::get_singleton()->compute_pipeline_create(shader);
				ERR_FAIL_COND_V(pass.pipelines[i].is_null(), false);
			}
		}
	}

	if (linear_clamp_sampler.is_null()) {
		RD::SamplerState state;
		state.mag_filter = RD::SAMPLER_FILTER_LINEAR;
		state.min_filter = RD::SAMPLER_FILTER_LINEAR;
		state.mip_filter = RD::SAMPLER_FILTER_NEAREST;
		state.repeat_u = RD::SAMPLER_REPEAT_MODE_CLAMP_TO_EDGE;
		state.repeat_v = RD::SAMPLER_REPEAT_MODE_CLAMP_TO_EDGE;
		state.repeat_w = RD::SAMPLER_REPEAT_MODE_CLAMP_TO_EDGE;
		linear_clamp_sampler = RD::get_singleton()->sampler_create(state);
	}

	if (default_flow_confidence.is_null()) {
		// No lens distortion, and a confidence that the shaders load but don't use.
		RD::TextureFormat tf;
		tf.texture_type = RD::TEXTURE_TYPE_2D;
		tf.width = 1;
		tf.height = 1;
		tf.usage_bits = RD::TEXTURE_USAGE_SAMPLING_BIT;
		const Vector<uint8_t> zero = { 0, 0 };
		tf.format = RD::DATA_FORMAT_R8G8_UNORM;
		default_distortion_field = RD::get_singleton()->texture_create(tf, RD::TextureView(), { zero });
		tf.format = RD::DATA_FORMAT_R8G8_UINT;
		default_flow_confidence = RD::get_singleton()->texture_create(tf, RD::TextureView(), { zero });
		ERR_FAIL_COND_V(default_distortion_field.is_null() || default_flow_confidence.is_null(), false);
	}

	return true;
}

bool FSR3FrameGeneration::ensure_context(Ref<RenderSceneBuffersRD> p_render_buffers, Ref<FSR3FrameGenerationContext> &r_context) {
	ERR_FAIL_COND_V(p_render_buffers.is_null(), false);
	const Size2i display_size = p_render_buffers->get_target_size();
	if (!available || display_size.width < MIN_DISPLAY_SIZE.width || display_size.height < MIN_DISPLAY_SIZE.height) {
		return false;
	}
	// The field of the optical flow has the internal size, but is written with one texel per block of the display size.
	const Size2i internal_size = p_render_buffers->get_internal_size();
	if (internal_size.width * FLOW_BLOCK_SIZE < display_size.width || internal_size.height * FLOW_BLOCK_SIZE < display_size.height) {
		return false;
	}
	if (!_ensure_pipelines()) {
		return false;
	}

	if (p_render_buffers->has_custom_data(RB_FSR3_FRAME_GENERATION)) {
		r_context = p_render_buffers->get_custom_data(RB_FSR3_FRAME_GENERATION);
	} else {
		r_context.instantiate();
		p_render_buffers->set_custom_data(RB_FSR3_FRAME_GENERATION, r_context);
	}
	return true;
}

bool FSR3FrameGeneration::is_running(const Ref<FSR3FrameGenerationContext> &p_context) const {
	return p_context->last_generated_frame != UINT64_MAX && p_context->last_generated_frame + 1 == RSG::rasterizer->get_frame_number();
}

void FSR3FrameGeneration::_dispatch(const FSR3FrameGenerationContext &p_context, PassID p_pass, LocalVector<RD::Uniform> &p_uniforms, uint32_t p_groups_x, uint32_t p_groups_y, uint32_t p_groups_z) {
	const Pass &pass = passes[p_pass];
	const uint32_t variant = (pass.variant_count == OUTPUT_MAX && p_context.format == RD::DATA_FORMAT_R16G16B16A16_SFLOAT) ? OUTPUT_RGBA16F : OUTPUT_RGBA8;
	RID shader = pass.shader->version_get_shader(pass.shader_version, variant);
	ERR_FAIL_COND(shader.is_null());

	if (p_pass >= PASS_RECONSTRUCT_AND_DILATE) {
		p_uniforms.push_back(RD::Uniform(RD::UNIFORM_TYPE_SAMPLER, LINEAR_CLAMP_SAMPLER_BINDING, linear_clamp_sampler));
	}

	RD::get_singleton()->draw_command_begin_label(pass.name);
	RD::ComputeListID compute_list = RD::get_singleton()->compute_list_begin();
	RD::get_singleton()->compute_list_bind_compute_pipeline(compute_list, pass.pipelines[variant]);
	RD::get_singleton()->compute_list_bind_uniform_set(compute_list, UniformSetCacheRD::get_singleton()->get_cache_vec(shader, 0, p_uniforms), 0);
	RD::get_singleton()->compute_list_dispatch(compute_list, p_groups_x, p_groups_y, p_groups_z);
	RD::get_singleton()->compute_list_end();
	RD::get_singleton()->draw_command_end_label();
}

void FSR3FrameGeneration::prepare(const PrepareParameters &p_params) {
	ERR_FAIL_COND(p_params.context.is_null());
	FSR3FrameGenerationContext &ctx = **p_params.context;
	const Size2i render_size = p_params.internal_size;
	const Size2i display_size = p_params.display_size;
	ERR_FAIL_COND(render_size.width < 1 || render_size.height < 1);

	// With 2D MSAA, the 3D scene was drawn to the multisampled texture that the 2D content is added to next.
	TextureStorage::get_singleton()->render_target_do_msaa_resolve(p_params.render_target);
	const RID picture = TextureStorage::get_singleton()->render_target_get_rd_texture(p_params.render_target);
	ERR_FAIL_COND(picture.is_null());
	const RD::TextureFormat picture_format = RD::get_singleton()->texture_get_format(picture);
	ERR_FAIL_COND(picture_format.format != RD::DATA_FORMAT_R8G8B8A8_UNORM && picture_format.format != RD::DATA_FORMAT_R16G16B16A16_SFLOAT);
	ERR_FAIL_COND(Size2i(picture_format.width, picture_format.height) != display_size);
	if (!ctx._allocate(render_size, display_size, picture_format.format)) {
		return;
	}

	// Measured here, because the frame step of the engine depends on the time scale.
	const uint64_t now_usec = OS::get_singleton()->get_ticks_usec();
	const uint64_t frame_usec = now_usec - ctx.last_prepare_usec;
	ctx.last_prepare_usec = now_usec;
	ctx.reset = p_params.reset || !is_running(p_params.context) || frame_usec > MAX_FRAME_USEC;
	ctx.current = 1 - ctx.current;

	// Update constants.
	{
		FSR3FrameGenerationContext::Constants &constants = ctx.constants;
		constants = {};
		constants.render_size[0] = render_size.width;
		constants.render_size[1] = render_size.height;
		constants.max_render_size[0] = render_size.width;
		constants.max_render_size[1] = render_size.height;
		constants.display_size[0] = display_size.width;
		constants.display_size[1] = display_size.height;
		constants.display_size_rcp[0] = 1.0f / display_size.width;
		constants.display_size_rcp[1] = 1.0f / display_size.height;
		constants.upscaler_target_size[0] = display_size.width;
		constants.upscaler_target_size[1] = display_size.height;
		constants.interpolation_rect_size[0] = display_size.width;
		constants.interpolation_rect_size[1] = display_size.height;
		constants.distortion_field_size[0] = 1;
		constants.distortion_field_size[1] = 1;
		constants.reset = ctx.reset;
		constants.delta_time = float(frame_usec / 1000000.0);
		constants.hudless_attached_factor = 1; // The UI is only in the finished picture.
		constants.optical_flow_scale[0] = constants.display_size_rcp[0];
		constants.optical_flow_scale[1] = constants.display_size_rcp[1];
		constants.optical_flow_block_size = FLOW_BLOCK_SIZE;

		// Reversed depth with a finite far plane: view_depth = [1] / (device_depth - [0]).
		const float z_near = MIN(p_params.z_near, p_params.z_far);
		const float z_far = MAX(p_params.z_near, p_params.z_far);
		const float q = z_near / (z_far - z_near);
		const float aspect = float(render_size.width) / float(render_size.height);
		const float tan_half_fovy = Math::tan(Math::deg_to_rad(p_params.fovy) * 0.5f);
		constants.camera_near = z_near;
		constants.camera_far = z_far;
		constants.device_to_view_depth[0] = -q;
		constants.device_to_view_depth[1] = q * z_far;
		constants.device_to_view_depth[2] = tan_half_fovy * aspect;
		constants.device_to_view_depth[3] = tan_half_fovy;
		constants.tan_half_fov = tan_half_fovy * aspect; // Horizontal.

		// Godot's motion vectors are already in UV space and don't include the jitter.
		constants.motion_vector_scale[0] = 1.0f;
		constants.motion_vector_scale[1] = 1.0f;
		// Vectors of -1 stand for no own motion. Resolving MSAA averages them with those of other samples.
		constants.invalid_motion_vector_threshold = p_params.msaa_resolved ? -0.1f : -1.0f;
		constants.jitter[0] = p_params.jitter.x;
		constants.jitter[1] = p_params.jitter.y;
		MaterialStorage::store_camera(p_params.reprojection, constants.reprojection);

		// 0 is sRGB, 2 is linear with 1.0 at 80 nits. generate() sets the luminance range.
		constants.back_buffer_transfer_function = ctx.format == RD::DATA_FORMAT_R16G16B16A16_SFLOAT ? 2 : 0;

		RD::get_singleton()->buffer_update(ctx.constants_buffer, 0, sizeof(constants), &constants);
	}

	RD::get_singleton()->draw_command_begin_label("FSR3 Frame Generation Prepare");

	RD::get_singleton()->texture_clear(ctx.reconstructed_previous_depth, Color(0, 0, 0, 0), 0, 1, 0, 1); // Farthest value when using reversed depth.

	// The bindings here and below match the *_BIND_* macros at the top of each pass in thirdparty/amd-fsr3/shaders.
	{
		LocalVector<RD::Uniform> uniforms = {
			sampled(0, p_params.velocity),
			sampled(1, p_params.depth),
			storage(2, ctx.reconstructed_previous_depth),
			storage(3, ctx.dilated_motion_vectors),
			storage(4, ctx.dilated_depth),
			constant_buffer(5, ctx.constants_buffer),
		};
		_dispatch(ctx, PASS_RECONSTRUCT_AND_DILATE, uniforms, group_count(render_size.width, 8), group_count(render_size.height, 8));
	}

	RD::get_singleton()->texture_copy(picture, ctx.source[ctx.current], Vector3(), Vector3(), Vector3(display_size.width, display_size.height, 1), 0, 0, 0, 0);

	RD::get_singleton()->draw_command_end_label();

	prepared[p_params.render_target] = p_params.context;
}

void FSR3FrameGeneration::_compute_optical_flow(FSR3FrameGenerationContext &p_context) {
	FSR3FrameGenerationContext &ctx = p_context;
	const Size2i size = ctx.display_size;
	const RID *luma = ctx.luma[ctx.current];
	const RID *previous_luma = ctx.luma[1 - ctx.current];

	// The flow is zero for the first frames after a reset, so the previous pyramid is not read before it's valid.
	ctx.flow_frame_index = ctx.reset ? 0 : ctx.flow_frame_index + 1;
	for (uint32_t i = 0; i < FSR3FrameGenerationContext::FLOW_LEVELS; i++) {
		FSR3FrameGenerationContext::FlowConstants constants = {};
		constants.input_luma_resolution[0] = size.width;
		constants.input_luma_resolution[1] = size.height;
		constants.pyramid_level = i;
		constants.pyramid_level_count = FSR3FrameGenerationContext::FLOW_LEVELS;
		constants.frame_index = ctx.flow_frame_index;
		constants.back_buffer_transfer_function = ctx.constants.back_buffer_transfer_function;
		constants.min_max_luminance[0] = ctx.constants.min_max_luminance[0];
		constants.min_max_luminance[1] = ctx.constants.min_max_luminance[1];
		RD::get_singleton()->buffer_update(ctx.flow_constants_buffers[i], 0, sizeof(constants), &constants);
	}

	{
		LocalVector<RD::Uniform> uniforms = {
			sampled(0, ctx.source[ctx.current]),
			storage(1, luma[0]),
			constant_buffer(2, ctx.flow_constants_buffers[0]),
		};
		// Each thread handles 2x2 pixels.
		_dispatch(ctx, PASS_FLOW_PREPARE_LUMA, uniforms, group_count(size.width, 32), group_count(size.height, 32));
	}

	{
		LocalVector<RD::Uniform> uniforms = {
			constant_buffer(7, ctx.flow_constants_buffers[0]),
			constant_buffer(8, ctx.flow_pyramid_constants_buffer),
		};
		for (uint32_t i = 0; i < FSR3FrameGenerationContext::FLOW_LEVELS; i++) {
			uniforms.push_back(storage(i, luma[i]));
		}
		_dispatch(ctx, PASS_FLOW_LUMINANCE_PYRAMID, uniforms, group_count(size.width, 64), group_count(size.height, 64));
	}

	// Scene change detection.
	const RID previous_histogram = ctx.scd_previous_histogram[1 - ctx.current];
	RD::get_singleton()->texture_clear(ctx.scd_histogram, Color(0, 0, 0, 0), 0, 1, 0, 1);
	if (ctx.reset) {
		// The result is discarded below, this only avoids a division by zero.
		RD::get_singleton()->texture_clear(previous_histogram, Color(1.0f / SCD_HISTOGRAM_BINS, 0, 0, 0), 0, 1, 0, 1);
	}

	{
		LocalVector<RD::Uniform> uniforms = {
			sampled(0, luma[0]),
			storage(1, ctx.scd_histogram),
			constant_buffer(2, ctx.flow_constants_buffers[0]),
		};
		_dispatch(ctx, PASS_FLOW_SCD_HISTOGRAM, uniforms, group_count(size.width / 4 / SCD_HISTOGRAMS_PER_DIMENSION, 32), 16, SCD_HISTOGRAM_COUNT);
	}

	{
		LocalVector<RD::Uniform> uniforms = {
			storage(0, ctx.scd_histogram),
			storage(1, previous_histogram),
			storage(2, ctx.scd_temp),
			storage(3, ctx.scd_output),
			constant_buffer(4, ctx.flow_constants_buffers[0]),
			storage(5, ctx.scd_previous_histogram[ctx.current]),
		};
		_dispatch(ctx, PASS_FLOW_SCD_DIVERGENCE, uniforms, SCD_HISTOGRAM_COUNT, SCD_HISTOGRAM_SHIFTS);
	}

	if (ctx.reset) {
		RD::get_singleton()->texture_clear(ctx.scd_output, Color(0, 0, 0, 0), 0, 1, 0, 1);
	}

	// From the coarsest level to the finest one.
	for (int32_t level = FSR3FrameGenerationContext::FLOW_LEVELS - 1; level >= 0; level--) {
		const Size2i luma_size = Size2i(size.width >> level, size.height >> level);
		const Size2i flow_size = Size2i(group_count(size.width, FLOW_BLOCK_SIZE << level), group_count(size.height, FLOW_BLOCK_SIZE << level));

		{
			LocalVector<RD::Uniform> uniforms = {
				sampled(0, luma[level]),
				sampled(1, previous_luma[level]),
				storage(2, ctx.flow_search[level]),
				storage(3, ctx.scd_output),
				constant_buffer(4, ctx.flow_constants_buffers[level]),
			};
			_dispatch(ctx, PASS_FLOW_SEARCH, uniforms, group_count(luma_size.width, 16), group_count(luma_size.height, 16));
		}

		{
			LocalVector<RD::Uniform> uniforms = {
				sampled(0, ctx.flow_search[level]),
				storage(1, ctx.flow_filtered[level]),
				constant_buffer(2, ctx.flow_constants_buffers[level]),
			};
			_dispatch(ctx, PASS_FLOW_FILTER, uniforms, group_count(flow_size.width, 16), group_count(flow_size.height, 4));
		}

		if (level > 0) {
			// Start the next level with this one's result.
			const Size2i next_flow_size = Size2i(group_count(size.width, FLOW_BLOCK_SIZE << (level - 1)), group_count(size.height, FLOW_BLOCK_SIZE << (level - 1)));
			LocalVector<RD::Uniform> uniforms = {
				sampled(0, luma[level]),
				sampled(1, previous_luma[level]),
				sampled(2, ctx.flow_filtered[level]),
				storage(3, ctx.flow_search[level - 1]),
				storage(4, ctx.scd_output),
				constant_buffer(5, ctx.flow_constants_buffers[level]),
			};
			_dispatch(ctx, PASS_FLOW_SCALE, uniforms, group_count(next_flow_size.width, 4), group_count(next_flow_size.height, 4));
		}
	}
}

void FSR3FrameGeneration::_interpolate(FSR3FrameGenerationContext &p_context, RID p_finished_picture) {
	FSR3FrameGenerationContext &ctx = p_context;
	const RID source = ctx.source[ctx.current];
	const RID previous_source = ctx.source[1 - ctx.current];
	const uint32_t render_groups_x = group_count(ctx.render_size.width, 8);
	const uint32_t render_groups_y = group_count(ctx.render_size.height, 8);
	const uint32_t display_groups_x = group_count(ctx.display_size.width, 8);
	const uint32_t display_groups_y = group_count(ctx.display_size.height, 8);

	{
		LocalVector<RD::Uniform> uniforms = {
			sampled(0, ctx.scd_output),
			storage(1, ctx.game_field[0]),
			storage(2, ctx.game_field[1]),
			storage(3, ctx.flow_field[0]),
			storage(4, ctx.flow_field[1]),
			storage(5, ctx.disocclusion_mask),
			storage_buffer(6, ctx.counters),
			constant_buffer(7, ctx.constants_buffer),
		};
		_dispatch(ctx, PASS_SETUP, uniforms, render_groups_x, render_groups_y);
	}

	// The interpolation pass only copies the current picture after a reset.
	if (!ctx.reset) {
		RD::get_singleton()->texture_clear(ctx.reconstructed_interpolated_depth, Color(0, 0, 0, 0), 0, 1, 0, 1); // Farthest value when using reversed depth.

		{
			LocalVector<RD::Uniform> uniforms = {
				sampled(0, ctx.dilated_motion_vectors),
				sampled(1, ctx.dilated_depth),
				sampled(2, source),
				sampled(3, default_distortion_field),
				storage(4, ctx.reconstructed_interpolated_depth),
				constant_buffer(5, ctx.constants_buffer),
			};
			_dispatch(ctx, PASS_RECONSTRUCT_PREVIOUS_DEPTH, uniforms, render_groups_x, render_groups_y);
		}

		{
			LocalVector<RD::Uniform> uniforms = {
				sampled(0, ctx.dilated_motion_vectors),
				sampled(1, ctx.dilated_depth),
				sampled(2, previous_source),
				sampled(3, source),
				sampled(4, default_distortion_field),
				storage(5, ctx.game_field[0]),
				storage(6, ctx.game_field[1]),
				constant_buffer(7, ctx.constants_buffer),
			};
			_dispatch(ctx, PASS_GAME_MOTION_VECTOR_FIELD, uniforms, render_groups_x, render_groups_y);
		}

		{
			LocalVector<RD::Uniform> uniforms = {
				sampled(0, ctx.game_field[0]),
				sampled(1, ctx.game_field[1]),
				storage_buffer(2, ctx.counters),
				constant_buffer(16, ctx.constants_buffer),
				constant_buffer(17, ctx.game_pyramid.constants_buffer),
			};
			for (uint32_t i = 0; i < FSR3FrameGenerationContext::PYRAMID_BOUND_MIPS; i++) {
				uniforms.push_back(storage(3 + i, ctx.game_pyramid.slices[i]));
			}
			_dispatch(ctx, PASS_GAME_VECTOR_FIELD_PYRAMID, uniforms, group_count(ctx.render_size.width, 64), group_count(ctx.render_size.height, 64));
		}

		{
			LocalVector<RD::Uniform> uniforms = {
				sampled(0, ctx.flow_filtered[0]),
				sampled(1, default_flow_confidence),
				sampled(2, ctx.dilated_depth),
				sampled(3, previous_source),
				sampled(4, source),
				storage(6, ctx.flow_field[0]),
				storage(7, ctx.flow_field[1]),
				constant_buffer(8, ctx.constants_buffer),
			};
			_dispatch(ctx, PASS_OPTICAL_FLOW_VECTOR_FIELD, uniforms, group_count(ctx.display_size.width, FLOW_BLOCK_SIZE * 8), group_count(ctx.display_size.height, FLOW_BLOCK_SIZE * 8));
		}

		{
			LocalVector<RD::Uniform> uniforms = {
				sampled(0, ctx.game_field[0]),
				sampled(1, ctx.game_field[1]),
				sampled(2, ctx.reconstructed_previous_depth),
				sampled(3, ctx.dilated_depth),
				sampled(4, ctx.reconstructed_interpolated_depth),
				sampled(5, ctx.game_pyramid.texture),
				sampled(6, default_distortion_field),
				storage(7, ctx.disocclusion_mask),
				constant_buffer(8, ctx.constants_buffer),
			};
			_dispatch(ctx, PASS_DISOCCLUSION_MASK, uniforms, render_groups_x, render_groups_y);
		}
	}

	{
		LocalVector<RD::Uniform> uniforms = {
			sampled(0, ctx.game_field[0]),
			sampled(1, ctx.game_field[1]),
			sampled(2, ctx.flow_field[0]),
			sampled(3, ctx.flow_field[1]),
			sampled(4, previous_source),
			sampled(5, source),
			sampled(6, ctx.disocclusion_mask),
			sampled(7, ctx.game_pyramid.texture),
			storage_buffer(8, ctx.counters),
			storage(9, ctx.output),
			constant_buffer(10, ctx.constants_buffer),
		};
		_dispatch(ctx, PASS_INTERPOLATION, uniforms, display_groups_x, display_groups_y);
	}

	{
		LocalVector<RD::Uniform> uniforms = {
			sampled(0, ctx.output),
			storage_buffer(1, ctx.counters),
			constant_buffer(15, ctx.constants_buffer),
			constant_buffer(16, ctx.inpainting_pyramid.constants_buffer),
		};
		for (uint32_t i = 0; i < FSR3FrameGenerationContext::PYRAMID_BOUND_MIPS; i++) {
			uniforms.push_back(storage(2 + i, ctx.inpainting_pyramid.slices[i]));
		}
		_dispatch(ctx, PASS_INPAINTING_PYRAMID, uniforms, group_count(ctx.display_size.width, 64), group_count(ctx.display_size.height, 64));
	}

	{
		LocalVector<RD::Uniform> uniforms = {
			sampled(0, ctx.scd_output),
			sampled(1, ctx.inpainting_pyramid.texture),
			sampled(2, p_finished_picture),
			sampled(3, source),
			storage(7, ctx.output),
			constant_buffer(8, ctx.constants_buffer),
		};
		_dispatch(ctx, PASS_INPAINTING, uniforms, display_groups_x, display_groups_y);
	}

#ifdef DEV_ENABLED
	if (debug_view) {
		LocalVector<RD::Uniform> uniforms = {
			sampled(0, ctx.game_field[0]),
			sampled(1, ctx.game_field[1]),
			sampled(2, ctx.flow_field[0]),
			sampled(3, ctx.flow_field[1]),
			sampled(4, ctx.disocclusion_mask),
			sampled(5, p_finished_picture),
			sampled(6, ctx.game_pyramid.texture),
			sampled(7, source),
			sampled(8, default_distortion_field),
			storage(9, ctx.output),
			constant_buffer(10, ctx.constants_buffer),
		};
		_dispatch(ctx, PASS_DEBUG_VIEW, uniforms, display_groups_x, display_groups_y);
	}
#endif
}

RID FSR3FrameGeneration::generate(RID p_render_target, float p_output_max_linear_value) {
	HashMap<RID, Ref<FSR3FrameGenerationContext>>::Iterator E = prepared.find(p_render_target);
	if (!E) {
		return RID();
	}
	FSR3FrameGenerationContext &ctx = **E->value;
	const uint64_t frame = RSG::rasterizer->get_frame_number();
	if (ctx.owned.is_empty() || ctx.last_generated_frame == frame) {
		return ctx.output; // Freed in the meantime, or already done.
	}

	const RID picture = TextureStorage::get_singleton()->render_target_get_rd_texture(p_render_target);
	ERR_FAIL_COND_V(picture.is_null(), RID());

	RD::get_singleton()->draw_command_begin_label("FSR3 Frame Generation");

	if (ctx.format == RD::DATA_FORMAT_R16G16B16A16_SFLOAT) {
		// The shaders divide by 80 nits.
		ctx.constants.min_max_luminance[1] = 80.0f * MAX(p_output_max_linear_value, 1.0f);
		RD::get_singleton()->buffer_update(ctx.constants_buffer, offsetof(FSR3FrameGenerationContext::Constants, min_max_luminance), sizeof(ctx.constants.min_max_luminance), ctx.constants.min_max_luminance);
	}

	_compute_optical_flow(ctx);
	_interpolate(ctx, picture);
	ctx.last_generated_frame = frame;

	RD::get_singleton()->draw_command_end_label();
	return ctx.output;
}

void FSR3FrameGeneration::end_frame() {
	prepared.clear();
}
