/**************************************************************************/
/*  fsr3.cpp                                                              */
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

#include "fsr3.h"

#include "servers/rendering/renderer_rd/storage_rd/material_storage.h"
#include "servers/rendering/renderer_rd/uniform_set_cache_rd.h"

using namespace RendererRD;

// Bindings of the samplers, shared by all passes.
static constexpr uint32_t POINT_CLAMP_SAMPLER_BINDING = 13;
static constexpr uint32_t LINEAR_CLAMP_SAMPLER_BINDING = 14;

static RID create_texture(const char *p_name, RD::DataFormat p_format, Size2i p_size, uint32_t p_mipmaps = 1, BitField<RD::TextureUsageBits> p_extra_usage = 0, const Vector<Vector<uint8_t>> &p_data = Vector<Vector<uint8_t>>()) {
	RD::TextureFormat tf;
	tf.texture_type = RD::TEXTURE_TYPE_2D;
	tf.format = p_format;
	tf.width = p_size.width;
	tf.height = p_size.height;
	tf.mipmaps = p_mipmaps;
	tf.usage_bits = RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_CAN_COPY_TO_BIT | p_extra_usage;

	RID texture = RD::get_singleton()->texture_create(tf, RD::TextureView(), p_data);
	ERR_FAIL_COND_V_MSG(texture.is_null(), RID(), vformat("FSR3: Failed to create texture \"%s\".", p_name));
	RD::get_singleton()->set_resource_name(texture, String("FSR3 ") + p_name);
	return texture;
}

static void clear_texture(RID p_texture, const Color &p_color = Color(0, 0, 0, 0), uint32_t p_mipmaps = 1) {
	RD::get_singleton()->texture_clear(p_texture, p_color, 0, p_mipmaps, 0, 1);
}

static uint32_t group_count(int32_t p_size, int32_t p_group_size) {
	return uint32_t((p_size + p_group_size - 1) / p_group_size);
}

static RD::Uniform sampled(uint32_t p_binding, RID p_texture) {
	return RD::Uniform(RD::UNIFORM_TYPE_TEXTURE, p_binding, p_texture);
}

static RD::Uniform storage(uint32_t p_binding, RID p_texture) {
	return RD::Uniform(RD::UNIFORM_TYPE_IMAGE, p_binding, p_texture);
}

static RD::Uniform constant_buffer(uint32_t p_binding, RID p_buffer) {
	return RD::Uniform(RD::UNIFORM_TYPE_UNIFORM_BUFFER, p_binding, p_buffer);
}

FSR3Context::~FSR3Context() {
	// The mipmap slices are freed along with the texture they belong to.
	const RID rids[] = {
		constants_buffer, spd_constants_buffer, rcas_constants_buffer,
		accumulation[0], accumulation[1], luma[0], luma[1], luma_history[0], luma_history[1], internal_upscaled[0], internal_upscaled[1], frame_info,
		dilated_depth, dilated_motion_vectors, reconstructed_prev_nearest_depth, dilated_reactive_masks, intermediate_fp16,
		farthest_depth_mip1, shading_change, new_locks, spd_atomic, spd_mips
	};
	for (const RID &rid : rids) {
		if (rid.is_valid()) {
			RD::get_singleton()->free_rid(rid);
		}
	}
}

void FSR3Effect::_setup_pass(PassID p_pass, const char *p_name, ShaderRD *p_shader, const Vector<String> &p_modes, const String &p_general_defines, uint32_t p_variant) {
	Pass &pass = passes[p_pass];
	pass.name = String(p_name).utf8();
	pass.shader = p_shader;
	pass.shader->initialize(p_modes, p_general_defines);
	pass.shader_version = pass.shader->version_create();
	pass.shader_variant = p_variant;
}

FSR3Effect::FSR3Effect() {
	const bool fp16_supported = RD::get_singleton()->has_feature(RD::Features::SUPPORTS_HALF_FLOAT);

	const String general_defines =
			"\n#define FFX_GPU 1\n"
			"\n#define FFX_GLSL 1\n"
			"\n#define FFX_FSR3UPSCALER_OPTION_UPSAMPLE_SAMPLERS_USE_DATA_HALF 0\n"
			"\n#define FFX_FSR3UPSCALER_OPTION_ACCUMULATE_SAMPLERS_USE_DATA_HALF 0\n"
			"\n#define FFX_FSR3UPSCALER_OPTION_REPROJECT_SAMPLERS_USE_DATA_HALF 1\n"
			"\n#define FFX_FSR3UPSCALER_OPTION_POSTPROCESSLOCKSTATUS_SAMPLERS_USE_DATA_HALF 0\n"
			"\n#define FFX_FSR3UPSCALER_OPTION_UPSAMPLE_USE_LANCZOS_TYPE 2\n"
			"\n#define FFX_FSR3UPSCALER_OPTION_REPROJECT_USE_LANCZOS_TYPE 1\n"
			"\n#define FFX_FSR3UPSCALER_OPTION_HDR_COLOR_INPUT 1\n"
			"\n#define FFX_FSR3UPSCALER_OPTION_LOW_RESOLUTION_MOTION_VECTORS 1\n"
			"\n#define FFX_FSR3UPSCALER_OPTION_JITTERED_MOTION_VECTORS 0\n"
			"\n#define FFX_FSR3UPSCALER_OPTION_INVERTED_DEPTH 1\n"
			"\n#define FFX_FSR3UPSCALER_OPTION_GODOT_DERIVE_INVALID_MOTION_VECTORS 1\n";

	const Vector<String> modes_single = { "\n#define FFX_FSR3UPSCALER_OPTION_APPLY_SHARPENING 0\n" };
	const Vector<String> modes_with_fp16 = {
		"\n#define FFX_FSR3UPSCALER_OPTION_APPLY_SHARPENING 0\n",
		"\n#define FFX_FSR3UPSCALER_OPTION_APPLY_SHARPENING 0\n#define FFX_HALF 1\n",
	};
	const Vector<String> accumulate_modes = {
		"\n#define FFX_FSR3UPSCALER_OPTION_APPLY_SHARPENING 0\n",
		"\n#define FFX_FSR3UPSCALER_OPTION_APPLY_SHARPENING 1\n",
		"\n#define FFX_FSR3UPSCALER_OPTION_APPLY_SHARPENING 0\n#define FFX_HALF 1\n",
		"\n#define FFX_FSR3UPSCALER_OPTION_APPLY_SHARPENING 1\n#define FFX_HALF 1\n",
	};

	const uint32_t fp16_variant = fp16_supported ? 1 : 0;
	_setup_pass(PASS_PREPARE_INPUTS, "Prepare Inputs", &shaders.prepare_inputs, modes_with_fp16, general_defines, fp16_variant);
	// The half precision versions of the pyramid functions are only stubs in FSR3, so these always use full precision.
	_setup_pass(PASS_LUMA_PYRAMID, "Luma Pyramid", &shaders.luma_pyramid, modes_single, general_defines, 0);
	_setup_pass(PASS_SHADING_CHANGE_PYRAMID, "Shading Change Pyramid", &shaders.shading_change_pyramid, modes_single, general_defines, 0);
	_setup_pass(PASS_SHADING_CHANGE, "Shading Change", &shaders.shading_change, modes_with_fp16, general_defines, fp16_variant);
	_setup_pass(PASS_PREPARE_REACTIVITY, "Prepare Reactivity", &shaders.prepare_reactivity, modes_with_fp16, general_defines, fp16_variant);
	_setup_pass(PASS_LUMA_INSTABILITY, "Luma Instability", &shaders.luma_instability, modes_with_fp16, general_defines, fp16_variant);

	// Like in FSR2, half precision is slower than full precision on NVIDIA for the accumulate pass.
	const bool accumulate_fp16 = fp16_supported && RD::get_singleton()->get_device_vendor_name() != "NVIDIA";
	_setup_pass(PASS_ACCUMULATE, "Accumulate", &shaders.accumulate, accumulate_modes, general_defines, accumulate_fp16 ? 2 : 0);

	// The sharpen pass is a variant of the accumulate pass that leaves writing the output to RCAS.
	passes[PASS_ACCUMULATE_SHARPEN] = passes[PASS_ACCUMULATE];
	passes[PASS_ACCUMULATE_SHARPEN].name = String("Accumulate (Sharpen)").utf8();
	passes[PASS_ACCUMULATE_SHARPEN].shader_variant++;

	_setup_pass(PASS_RCAS, "RCAS", &shaders.rcas, modes_single, general_defines, 0);
}

FSR3Effect::~FSR3Effect() {
	for (uint32_t i = 0; i < PASS_COUNT; i++) {
		if (i != PASS_ACCUMULATE_SHARPEN) { // Shares its version with the accumulate pass.
			// Pipelines are freed along with the shader they depend on.
			passes[i].shader->version_free(passes[i].shader_version);
		}
	}

	const RID rids[] = { point_clamp_sampler, linear_clamp_sampler, lanczos_lut, default_reactivity, default_exposure };
	for (const RID &rid : rids) {
		if (rid.is_valid()) {
			RD::get_singleton()->free_rid(rid);
		}
	}
}

bool FSR3Effect::_ensure_pipelines() {
	// Created on first use, so projects that don't use FSR3 don't pay for it.
	for (Pass &pass : passes) {
		if (pass.pipeline.is_null()) {
			RID shader = pass.shader->version_get_shader(pass.shader_version, pass.shader_variant);
			ERR_FAIL_COND_V_MSG(shader.is_null(), false, vformat("FSR3: Failed to compile the shader of the \"%s\" pass.", String::utf8(pass.name.get_data())));
			pass.pipeline = RD::get_singleton()->compute_pipeline_create(shader);
			ERR_FAIL_COND_V(pass.pipeline.is_null(), false);
		}
	}

	if (point_clamp_sampler.is_null()) {
		RD::SamplerState state;
		state.mag_filter = RD::SAMPLER_FILTER_NEAREST;
		state.min_filter = RD::SAMPLER_FILTER_NEAREST;
		state.mip_filter = RD::SAMPLER_FILTER_NEAREST;
		state.repeat_u = RD::SAMPLER_REPEAT_MODE_CLAMP_TO_EDGE;
		state.repeat_v = RD::SAMPLER_REPEAT_MODE_CLAMP_TO_EDGE;
		state.repeat_w = RD::SAMPLER_REPEAT_MODE_CLAMP_TO_EDGE;
		point_clamp_sampler = RD::get_singleton()->sampler_create(state);

		state.mag_filter = RD::SAMPLER_FILTER_LINEAR;
		state.min_filter = RD::SAMPLER_FILTER_LINEAR;
		linear_clamp_sampler = RD::get_singleton()->sampler_create(state);
	}

	if (lanczos_lut.is_null()) {
		constexpr uint32_t LUT_WIDTH = 128;
		Vector<uint8_t> lut_data;
		lut_data.resize(LUT_WIDTH * sizeof(int16_t));
		int16_t *lut = reinterpret_cast<int16_t *>(lut_data.ptrw());
		for (uint32_t i = 0; i < LUT_WIDTH; i++) {
			const float x = 2.0f * i / float(LUT_WIDTH - 1);
			const float weight = Math::abs(x) < 1e-6f ? 1.0f : (Math::sin(float(Math::PI) * x) / (float(Math::PI) * x)) * (Math::sin(0.5f * float(Math::PI) * x) / (0.5f * float(Math::PI) * x));
			lut[i] = int16_t(Math::round(weight * 32767.0f));
		}
		lanczos_lut = create_texture("Lanczos LUT", RD::DATA_FORMAT_R16_SNORM, Size2i(LUT_WIDTH, 1), 1, 0, { lut_data });

		default_reactivity = create_texture("Default Reactivity", RD::DATA_FORMAT_R8_UNORM, Size2i(1, 1));
		default_exposure = create_texture("Default Exposure", RD::DATA_FORMAT_R32G32_SFLOAT, Size2i(1, 1));
		ERR_FAIL_COND_V(lanczos_lut.is_null() || default_reactivity.is_null() || default_exposure.is_null(), false);
		clear_texture(default_reactivity);
		clear_texture(default_exposure); // The shaders use an exposure of 1.0 if it's zero.
	}

	return true;
}

FSR3Context *FSR3Effect::create_context(Size2i p_internal_size, Size2i p_target_size) {
	ERR_FAIL_COND_V(p_internal_size.width < 1 || p_internal_size.height < 1 || p_target_size.width < 1 || p_target_size.height < 1, nullptr);
	if (!_ensure_pipelines()) {
		return nullptr;
	}

	FSR3Context *context = memnew(FSR3Context);
	context->max_render_size = p_internal_size;
	context->upscale_size = p_target_size;

	context->constants_buffer = RD::get_singleton()->uniform_buffer_create(sizeof(FSR3Context::Constants));
	context->spd_constants_buffer = RD::get_singleton()->uniform_buffer_create(sizeof(FSR3Context::SPDConstants));
	context->rcas_constants_buffer = RD::get_singleton()->uniform_buffer_create(sizeof(FSR3Context::RCASConstants));

	const BitField<RD::TextureUsageBits> storage_usage = RD::TEXTURE_USAGE_STORAGE_BIT;
	const BitField<RD::TextureUsageBits> atomic_usage = RD::TEXTURE_USAGE_STORAGE_BIT | RD::TEXTURE_USAGE_STORAGE_ATOMIC_BIT;
	const Size2i half_size = (p_internal_size / 2).maxi(1);

	for (uint32_t i = 0; i < 2; i++) {
		context->accumulation[i] = create_texture("Accumulation", RD::DATA_FORMAT_R8_UNORM, p_internal_size, 1, storage_usage);
		context->luma[i] = create_texture("Luma", RD::DATA_FORMAT_R16_SFLOAT, p_internal_size, 1, storage_usage);
		context->luma_history[i] = create_texture("Luma History", RD::DATA_FORMAT_R16G16B16A16_SFLOAT, p_internal_size, 1, storage_usage);
		context->internal_upscaled[i] = create_texture("Internal Upscaled", RD::DATA_FORMAT_R16G16B16A16_SFLOAT, p_target_size, 1, storage_usage);
	}
	context->frame_info = create_texture("Frame Info", RD::DATA_FORMAT_R32G32B32A32_SFLOAT, Size2i(1, 1), 1, storage_usage);

	context->dilated_depth = create_texture("Dilated Depth", RD::DATA_FORMAT_R32_SFLOAT, p_internal_size, 1, storage_usage);
	context->dilated_motion_vectors = create_texture("Dilated Motion Vectors", RD::DATA_FORMAT_R16G16_SFLOAT, p_internal_size, 1, storage_usage);
	context->reconstructed_prev_nearest_depth = create_texture("Reconstructed Previous Nearest Depth", RD::DATA_FORMAT_R32_UINT, p_internal_size, 1, atomic_usage);
	context->dilated_reactive_masks = create_texture("Dilated Reactive Masks", RD::DATA_FORMAT_R8G8B8A8_UNORM, p_internal_size, 1, storage_usage);
	context->intermediate_fp16 = create_texture("Intermediate FP16", RD::DATA_FORMAT_R16_SFLOAT, p_internal_size, 1, storage_usage);
	context->farthest_depth_mip1 = create_texture("Farthest Depth Mip 1", RD::DATA_FORMAT_R16_SFLOAT, half_size, 1, storage_usage);
	context->shading_change = create_texture("Shading Change", RD::DATA_FORMAT_R8_UNORM, half_size, 1, storage_usage);
	context->new_locks = create_texture("New Locks", RD::DATA_FORMAT_R8_UNORM, p_target_size, 1, storage_usage);
	context->spd_atomic = create_texture("SPD Atomic Counter", RD::DATA_FORMAT_R32_UINT, Size2i(1, 1), 1, atomic_usage);

	// The shaders always bind six mipmaps, so make sure they exist on tiny viewports as well.
	const Size2i spd_size = half_size.maxi(1 << (FSR3Context::SPD_BOUND_MIPS - 1));
	context->spd_mips = create_texture("SPD Mips", RD::DATA_FORMAT_R16G16_SFLOAT, spd_size, FSR3Context::SPD_BOUND_MIPS, storage_usage);

	const RID textures[] = {
		context->accumulation[0], context->accumulation[1], context->luma[0], context->luma[1], context->luma_history[0], context->luma_history[1],
		context->internal_upscaled[0], context->internal_upscaled[1], context->frame_info, context->dilated_depth, context->dilated_motion_vectors,
		context->reconstructed_prev_nearest_depth, context->dilated_reactive_masks, context->intermediate_fp16, context->farthest_depth_mip1,
		context->shading_change, context->new_locks, context->spd_atomic, context->spd_mips
	};
	for (const RID &texture : textures) {
		if (texture.is_null()) {
			memdelete(context);
			ERR_FAIL_V_MSG(nullptr, "FSR3: Failed to create the resources needed for upscaling.");
		}
	}

	for (uint32_t i = 0; i < FSR3Context::SPD_BOUND_MIPS; i++) {
		context->spd_mip_slices[i] = RD::get_singleton()->texture_create_shared_from_slice(RD::TextureView(), context->spd_mips, 0, i);
	}

	return context;
}

void FSR3Effect::_dispatch(PassID p_pass, LocalVector<RD::Uniform> &p_uniforms, uint32_t p_groups_x, uint32_t p_groups_y) {
	const Pass &pass = passes[p_pass];
	RID shader = pass.shader->version_get_shader(pass.shader_version, pass.shader_variant);
	ERR_FAIL_COND(shader.is_null());

	p_uniforms.push_back(RD::Uniform(RD::UNIFORM_TYPE_SAMPLER, POINT_CLAMP_SAMPLER_BINDING, point_clamp_sampler));
	p_uniforms.push_back(RD::Uniform(RD::UNIFORM_TYPE_SAMPLER, LINEAR_CLAMP_SAMPLER_BINDING, linear_clamp_sampler));

	RD::get_singleton()->draw_command_begin_label(pass.name);
	RD::ComputeListID compute_list = RD::get_singleton()->compute_list_begin();
	RD::get_singleton()->compute_list_bind_compute_pipeline(compute_list, pass.pipeline);
	RD::get_singleton()->compute_list_bind_uniform_set(compute_list, UniformSetCacheRD::get_singleton()->get_cache_vec(shader, 0, p_uniforms), 0);
	RD::get_singleton()->compute_list_dispatch(compute_list, p_groups_x, p_groups_y, 1);
	RD::get_singleton()->compute_list_end();
	RD::get_singleton()->draw_command_end_label();
}

void FSR3Effect::upscale(const Parameters &p_params) {
	ERR_FAIL_NULL(p_params.context);
	FSR3Context &ctx = *p_params.context;
	FSR3Context::Constants &constants = ctx.constants;
	const Size2i render_size = p_params.internal_size;
	const Size2i upscale_size = ctx.upscale_size;
	ERR_FAIL_COND(render_size.width < 1 || render_size.height < 1 || render_size.width > ctx.max_render_size.width || render_size.height > ctx.max_render_size.height);

	const bool reset = p_params.reset_accumulation || ctx.first_execution;
	const bool sharpen = p_params.sharpness > 1e-6f;

	// Update constants.
	{
		const float aspect = float(render_size.width) / float(render_size.height);
		const float tan_half_fovy = Math::tan(Math::deg_to_rad(p_params.fovy) * 0.5f);

		constants.previous_jitter[0] = constants.jitter[0];
		constants.previous_jitter[1] = constants.jitter[1];
		constants.jitter[0] = p_params.jitter.x;
		constants.jitter[1] = p_params.jitter.y;

		// There is no previous frame on the first one, so use the current size to avoid dividing by zero in the shaders.
		constants.previous_render_size[0] = ctx.first_execution ? render_size.width : constants.render_size[0];
		constants.previous_render_size[1] = ctx.first_execution ? render_size.height : constants.render_size[1];
		constants.render_size[0] = render_size.width;
		constants.render_size[1] = render_size.height;
		constants.max_render_size[0] = ctx.max_render_size.width;
		constants.max_render_size[1] = ctx.max_render_size.height;
		constants.previous_upscale_size[0] = upscale_size.width;
		constants.previous_upscale_size[1] = upscale_size.height;
		constants.upscale_size[0] = upscale_size.width;
		constants.upscale_size[1] = upscale_size.height;
		constants.max_upscale_size[0] = upscale_size.width;
		constants.max_upscale_size[1] = upscale_size.height;

		// Reversed depth with a finite far plane: view_depth = [1] / (device_depth - [0]).
		const float z_near = MIN(p_params.z_near, p_params.z_far);
		const float z_far = MAX(p_params.z_near, p_params.z_far);
		const float q = z_near / (z_far - z_near);
		constants.device_to_view_depth[0] = -q;
		constants.device_to_view_depth[1] = q * z_far;
		constants.device_to_view_depth[2] = tan_half_fovy * aspect;
		constants.device_to_view_depth[3] = tan_half_fovy;
		constants.tan_half_fov = tan_half_fovy * aspect; // Horizontal.
		constants.view_space_to_meters_factor = 1.0f;

		// Godot's motion vectors are already in UV space and don't include the jitter.
		constants.motion_vector_scale[0] = 1.0f;
		constants.motion_vector_scale[1] = 1.0f;
		constants.motion_vector_jitter_cancellation[0] = 0.0f;
		constants.motion_vector_jitter_cancellation[1] = 0.0f;
		constants.downscale_factor[0] = float(render_size.width) / float(upscale_size.width);
		constants.downscale_factor[1] = float(render_size.height) / float(upscale_size.height);

		// Move gradually towards the new phase count when the resolution changes.
		const float upscale_ratio = float(upscale_size.width) / float(render_size.width);
		const float jitter_phase_count = float(int32_t(8.0f * upscale_ratio * upscale_ratio));
		if (reset || constants.jitter_phase_count == 0.0f) {
			constants.jitter_phase_count = jitter_phase_count;
		} else if (jitter_phase_count > constants.jitter_phase_count) {
			constants.jitter_phase_count += 1.0f;
		} else if (jitter_phase_count < constants.jitter_phase_count) {
			constants.jitter_phase_count -= 1.0f;
		}

		constants.delta_time = CLAMP(p_params.delta_time, 0.0f, 1.0f);
		constants.delta_pre_exposure = 1.0f;
		constants.frame_index = reset ? 0.0f : constants.frame_index + 1.0f;

		// Defaults of the FidelityFX SDK.
		constants.velocity_factor = 1.0f;
		constants.reactiveness_scale = 1.0f;
		constants.shading_change_scale = 1.0f;
		constants.accumulation_added_per_frame = 1.0f / 3.0f;
		constants.min_disocclusion_accumulation = -1.0f / 3.0f;

		RendererRD::MaterialStorage::store_camera(p_params.reprojection, constants.reprojection);
		RD::get_singleton()->buffer_update(ctx.constants_buffer, 0, sizeof(constants), &constants);
	}

	// The pyramids process the image in tiles of 64x64 pixels.
	const uint32_t spd_groups_x = group_count(render_size.width, 64);
	const uint32_t spd_groups_y = group_count(render_size.height, 64);
	{
		FSR3Context::SPDConstants spd_constants = {};
		spd_constants.mips = CLAMP(uint32_t(Math::floor(Math::log2(float(MAX(render_size.width, render_size.height))))), 1u, 12u);
		spd_constants.work_group_count = spd_groups_x * spd_groups_y;
		spd_constants.render_size[0] = render_size.width;
		spd_constants.render_size[1] = render_size.height;
		RD::get_singleton()->buffer_update(ctx.spd_constants_buffer, 0, sizeof(spd_constants), &spd_constants);
	}

	if (sharpen) {
		// Same as FsrRcasCon() in ffx_fsr1.h. The sharpness is given in stops there, with 0.0 being the sharpest.
		const float sharpness = Math::pow(2.0f, -(2.0f - 2.0f * CLAMP(p_params.sharpness, 0.0f, 1.0f)));
		const uint32_t half = Math::make_half_float(sharpness);
		union {
			float f;
			uint32_t u;
		} bits;
		bits.f = sharpness;
		FSR3Context::RCASConstants rcas_constants = { { bits.u, half | (half << 16), 0, 0 } };
		RD::get_singleton()->buffer_update(ctx.rcas_constants_buffer, 0, sizeof(rcas_constants), &rcas_constants);
	}

	// Resources that swap their roles every frame.
	const uint32_t read = ctx.history_index;
	const uint32_t write = 1 - read;
	const RID current_luma = ctx.luma[read];
	const RID previous_luma = ctx.luma[write];

	// Clear resources.
	if (ctx.first_execution) {
		clear_texture(ctx.accumulation[write]);
		clear_texture(ctx.luma[0]);
		clear_texture(ctx.luma[1]);
		clear_texture(ctx.luma_history[0]);
		clear_texture(ctx.luma_history[1]);
		clear_texture(ctx.internal_upscaled[0]);
		clear_texture(ctx.internal_upscaled[1]);
		clear_texture(ctx.new_locks);
	}
	if (reset) {
		clear_texture(ctx.accumulation[read]);
		clear_texture(ctx.frame_info, Color(-1, 1, 0, 0));
	}
	clear_texture(ctx.reconstructed_prev_nearest_depth); // Farthest value when using reversed depth.
	clear_texture(ctx.spd_atomic);
	clear_texture(ctx.spd_mips, Color(0, 0, 0, 0), FSR3Context::SPD_BOUND_MIPS);

	const RID exposure = p_params.auto_exposure ? ctx.frame_info : default_exposure;
	const RID reactive = p_params.reactive.is_valid() ? p_params.reactive : default_reactivity;
	const uint32_t render_groups_x = group_count(render_size.width, 8);
	const uint32_t render_groups_y = group_count(render_size.height, 8);

	// The bindings below match the FSR3UPSCALER_BIND_* macros at the top of each pass in thirdparty/amd-fsr3/shaders.
	{
		LocalVector<RD::Uniform> uniforms = {
			sampled(0, p_params.velocity),
			sampled(1, p_params.depth),
			sampled(2, p_params.color),
			storage(3, ctx.dilated_motion_vectors),
			storage(4, ctx.dilated_depth),
			storage(5, ctx.reconstructed_prev_nearest_depth),
			storage(6, ctx.intermediate_fp16),
			storage(7, current_luma),
			constant_buffer(8, ctx.constants_buffer),
		};
		_dispatch(PASS_PREPARE_INPUTS, uniforms, render_groups_x, render_groups_y);
	}

	{
		LocalVector<RD::Uniform> uniforms = {
			sampled(0, current_luma),
			sampled(1, ctx.intermediate_fp16),
			storage(2, ctx.spd_atomic),
			storage(3, ctx.frame_info),
			storage(10, ctx.farthest_depth_mip1),
			constant_buffer(11, ctx.constants_buffer),
			constant_buffer(12, ctx.spd_constants_buffer),
		};
		for (uint32_t i = 0; i < FSR3Context::SPD_BOUND_MIPS; i++) {
			uniforms.push_back(storage(4 + i, ctx.spd_mip_slices[i]));
		}
		_dispatch(PASS_LUMA_PYRAMID, uniforms, spd_groups_x, spd_groups_y);
	}

	{
		LocalVector<RD::Uniform> uniforms = {
			sampled(0, current_luma),
			sampled(1, previous_luma),
			sampled(2, ctx.dilated_motion_vectors),
			sampled(3, exposure),
			storage(4, ctx.spd_atomic),
			constant_buffer(11, ctx.constants_buffer),
			constant_buffer(12, ctx.spd_constants_buffer),
		};
		for (uint32_t i = 0; i < FSR3Context::SPD_BOUND_MIPS; i++) {
			uniforms.push_back(storage(5 + i, ctx.spd_mip_slices[i]));
		}
		_dispatch(PASS_SHADING_CHANGE_PYRAMID, uniforms, spd_groups_x, spd_groups_y);
	}

	{
		LocalVector<RD::Uniform> uniforms = {
			sampled(0, ctx.spd_mips),
			storage(1, ctx.shading_change),
			constant_buffer(2, ctx.constants_buffer),
		};
		_dispatch(PASS_SHADING_CHANGE, uniforms, group_count(MAX(render_size.width / 2, 1), 8), group_count(MAX(render_size.height / 2, 1), 8));
	}

	{
		LocalVector<RD::Uniform> uniforms = {
			sampled(0, ctx.reconstructed_prev_nearest_depth),
			sampled(1, ctx.dilated_motion_vectors),
			sampled(2, ctx.dilated_depth),
			sampled(3, reactive),
			sampled(4, default_reactivity), // TODO: Transparency & Composition mask is not implemented.
			sampled(5, ctx.accumulation[read]),
			sampled(6, ctx.shading_change),
			sampled(7, current_luma),
			sampled(8, exposure),
			storage(9, ctx.dilated_reactive_masks),
			storage(10, ctx.new_locks),
			storage(11, ctx.accumulation[write]),
			constant_buffer(12, ctx.constants_buffer),
		};
		_dispatch(PASS_PREPARE_REACTIVITY, uniforms, render_groups_x, render_groups_y);
	}

	{
		LocalVector<RD::Uniform> uniforms = {
			sampled(0, exposure),
			sampled(1, ctx.dilated_reactive_masks),
			sampled(2, ctx.dilated_motion_vectors),
			sampled(3, ctx.frame_info),
			sampled(4, ctx.luma_history[read]),
			sampled(5, ctx.farthest_depth_mip1),
			sampled(6, current_luma),
			storage(7, ctx.luma_history[write]),
			storage(8, ctx.intermediate_fp16),
			constant_buffer(9, ctx.constants_buffer),
		};
		_dispatch(PASS_LUMA_INSTABILITY, uniforms, render_groups_x, render_groups_y);
	}

	{
		LocalVector<RD::Uniform> uniforms = {
			sampled(0, exposure),
			sampled(1, ctx.dilated_reactive_masks),
			sampled(2, ctx.dilated_motion_vectors),
			sampled(3, ctx.internal_upscaled[read]),
			sampled(4, lanczos_lut),
			sampled(5, ctx.farthest_depth_mip1),
			sampled(6, current_luma),
			sampled(7, ctx.intermediate_fp16),
			sampled(8, p_params.color),
			storage(9, ctx.internal_upscaled[write]),
			storage(10, p_params.output),
			storage(11, ctx.new_locks),
			constant_buffer(12, ctx.constants_buffer),
		};
		_dispatch(sharpen ? PASS_ACCUMULATE_SHARPEN : PASS_ACCUMULATE, uniforms, group_count(upscale_size.width, 8), group_count(upscale_size.height, 8));
	}

	if (sharpen) {
		LocalVector<RD::Uniform> uniforms = {
			sampled(0, exposure),
			sampled(1, ctx.internal_upscaled[write]),
			storage(2, p_params.output),
			constant_buffer(3, ctx.constants_buffer),
			constant_buffer(4, ctx.rcas_constants_buffer),
		};
		_dispatch(PASS_RCAS, uniforms, group_count(upscale_size.width, 16), group_count(upscale_size.height, 16));
	}

	ctx.first_execution = false;
	ctx.history_index = write;
}
