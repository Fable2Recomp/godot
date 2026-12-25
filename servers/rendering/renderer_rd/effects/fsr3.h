/**************************************************************************/
/*  fsr3.h                                                                */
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

#pragma once

#include "core/math/projection.h"
#include "servers/rendering/renderer_rd/shaders/effects/fsr3/fsr3_accumulate_pass.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/fsr3/fsr3_luma_instability_pass.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/fsr3/fsr3_luma_pyramid_pass.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/fsr3/fsr3_prepare_inputs_pass.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/fsr3/fsr3_prepare_reactivity_pass.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/fsr3/fsr3_rcas_pass.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/fsr3/fsr3_shading_change_pass.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/fsr3/fsr3_shading_change_pyramid_pass.glsl.gen.h"

namespace RendererRD {

// AMD FidelityFX Super Resolution 3.1 upscaler.
//
// Only the shaders of the FidelityFX SDK are used. The host side is implemented here directly on top of RenderingDevice,
// as the SDK's own C++ framework can't be linked along with the one FSR2 uses (both define the same symbols and types).
// The logic follows ffx_fsr3upscaler.cpp, so it must be reviewed when the shaders are updated.

// History and intermediate resources. Each view needs its own context.
class FSR3Context {
	friend class FSR3Effect;

	enum {
		SPD_BOUND_MIPS = 6,
	};

	// Matches cbFSR3UPSCALER_t in ffx_fsr3upscaler_callbacks_glsl.h (std140).
	struct Constants {
		int32_t render_size[2];
		int32_t previous_render_size[2];
		int32_t upscale_size[2];
		int32_t previous_upscale_size[2];
		int32_t max_render_size[2];
		int32_t max_upscale_size[2];
		float device_to_view_depth[4];
		float jitter[2];
		float previous_jitter[2];
		float motion_vector_scale[2];
		float downscale_factor[2];
		float motion_vector_jitter_cancellation[2];
		float tan_half_fov;
		float jitter_phase_count;
		float delta_time;
		float delta_pre_exposure;
		float view_space_to_meters_factor;
		float frame_index;
		float velocity_factor;
		float reactiveness_scale;
		float shading_change_scale;
		float accumulation_added_per_frame;
		float min_disocclusion_accumulation;
		float pad[3];
		float reprojection[16];
	};
	static_assert(sizeof(Constants) == 224, "FSR3 constants must match the std140 layout used by the shaders.");

	// Matches cbSPD_t.
	struct SPDConstants {
		uint32_t mips;
		uint32_t work_group_count;
		uint32_t work_group_offset[2];
		uint32_t render_size[2];
		uint32_t pad[2];
	};
	static_assert(sizeof(SPDConstants) == 32, "FSR3 SPD constants must match the std140 layout used by the shaders.");

	// Matches cbRCAS_t.
	struct RCASConstants {
		uint32_t config[4];
	};

	Size2i max_render_size;
	Size2i upscale_size;
	Constants constants = {};
	bool first_execution = true;
	uint32_t history_index = 0; // Alternates between 0 and 1.

	RID constants_buffer;
	RID spd_constants_buffer;
	RID rcas_constants_buffer;

	// Persistent resources, read on the frame after they've been written.
	RID accumulation[2];
	RID luma[2];
	RID luma_history[2];
	RID internal_upscaled[2];
	RID frame_info;

	// Resources only used within a frame.
	RID dilated_depth;
	RID dilated_motion_vectors;
	RID reconstructed_prev_nearest_depth;
	RID dilated_reactive_masks;
	RID intermediate_fp16; // Holds the farthest depth first, then the luma instability.
	RID farthest_depth_mip1;
	RID shading_change;
	RID new_locks;
	RID spd_atomic;
	RID spd_mips;
	RID spd_mip_slices[SPD_BOUND_MIPS];

public:
	~FSR3Context();
};

class FSR3Effect {
public:
	struct Parameters {
		FSR3Context *context = nullptr;
		Size2i internal_size;
		RID color;
		RID depth;
		RID velocity;
		RID reactive;
		RID output;
		float z_near = 0.0f;
		float z_far = 0.0f;
		float fovy = 0.0f; // Vertical field of view, in degrees.
		Vector2 jitter; // In pixels at the internal resolution.
		float delta_time = 0.0f; // In seconds.
		float sharpness = 0.0f; // From 0.0 (no sharpening pass) to 1.0.
		bool auto_exposure = false; // Use the exposure FSR computes from the scene's luminance.
		bool reset_accumulation = false;
		Projection reprojection;
	};

	FSR3Effect();
	~FSR3Effect();

	FSR3Context *create_context(Size2i p_internal_size, Size2i p_target_size);
	void upscale(const Parameters &p_params);

private:
	enum PassID {
		PASS_PREPARE_INPUTS,
		PASS_LUMA_PYRAMID,
		PASS_SHADING_CHANGE_PYRAMID,
		PASS_SHADING_CHANGE,
		PASS_PREPARE_REACTIVITY,
		PASS_LUMA_INSTABILITY,
		PASS_ACCUMULATE,
		PASS_ACCUMULATE_SHARPEN,
		PASS_RCAS,
		PASS_COUNT,
	};

	struct Pass {
		CharString name;
		ShaderRD *shader = nullptr;
		RID shader_version;
		uint32_t shader_variant = 0;
		RID pipeline;
	};

	struct {
		Fsr3PrepareInputsPassShaderRD prepare_inputs;
		Fsr3LumaPyramidPassShaderRD luma_pyramid;
		Fsr3ShadingChangePyramidPassShaderRD shading_change_pyramid;
		Fsr3ShadingChangePassShaderRD shading_change;
		Fsr3PrepareReactivityPassShaderRD prepare_reactivity;
		Fsr3LumaInstabilityPassShaderRD luma_instability;
		Fsr3AccumulatePassShaderRD accumulate;
		Fsr3RcasPassShaderRD rcas;
	} shaders;

	Pass passes[PASS_COUNT];
	RID point_clamp_sampler;
	RID linear_clamp_sampler;
	RID lanczos_lut;
	RID default_reactivity;
	RID default_exposure;

	void _setup_pass(PassID p_pass, const char *p_name, ShaderRD *p_shader, const Vector<String> &p_modes, const String &p_general_defines, uint32_t p_variant);
	bool _ensure_pipelines();
	void _dispatch(PassID p_pass, LocalVector<RD::Uniform> &p_uniforms, uint32_t p_groups_x, uint32_t p_groups_y);
};

} // namespace RendererRD
