/**************************************************************************/
/*  fsr3_frame_generation.h                                               */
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
#include "core/templates/hash_map.h"
#include "servers/rendering/renderer_rd/shaders/effects/fsr3/fsr3_fi_debug_view_pass.glsl.gen.h" // IWYU pragma: keep // Used with DEV_ENABLED.
#include "servers/rendering/renderer_rd/shaders/effects/fsr3/fsr3_fi_disocclusion_mask_pass.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/fsr3/fsr3_fi_game_motion_vector_field_pass.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/fsr3/fsr3_fi_game_vector_field_pyramid_pass.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/fsr3/fsr3_fi_inpainting_pass.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/fsr3/fsr3_fi_inpainting_pyramid_pass.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/fsr3/fsr3_fi_interpolation_pass.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/fsr3/fsr3_fi_optical_flow_vector_field_pass.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/fsr3/fsr3_fi_reconstruct_and_dilate_pass.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/fsr3/fsr3_fi_reconstruct_previous_depth_pass.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/fsr3/fsr3_fi_setup_pass.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/fsr3/fsr3_of_filter_pass.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/fsr3/fsr3_of_luminance_pyramid_pass.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/fsr3/fsr3_of_prepare_luma_pass.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/fsr3/fsr3_of_scale_pass.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/fsr3/fsr3_of_scd_divergence_pass.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/fsr3/fsr3_of_scd_histogram_pass.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/fsr3/fsr3_of_search_pass.glsl.gen.h"
#include "servers/rendering/renderer_rd/storage_rd/render_buffer_custom_data_rd.h"

class RenderSceneBuffersRD;

namespace RendererRD {

// AMD FidelityFX Super Resolution 3.1 frame generation: optical flow and frame interpolation.
//
// Like for the upscaler in fsr3.h, only the shaders of the FidelityFX SDK are used. The host side follows ffx_opticalflow.cpp
// and ffx_frameinterpolation.cpp, so it must be reviewed when the shaders are updated.

// History and intermediate resources of a viewport.
class FSR3FrameGenerationContext : public RenderBufferCustomDataRD {
	GDCLASS(FSR3FrameGenerationContext, RenderBufferCustomDataRD);

	friend class FSR3FrameGeneration;

	enum {
		FLOW_LEVELS = 7,
		PYRAMID_BOUND_MIPS = 13,
	};

	// Matches cbFI_t in ffx_frameinterpolation_callbacks_glsl.h (std140).
	struct Constants {
		int32_t render_size[2];
		int32_t display_size[2];
		float display_size_rcp[2];
		float camera_near;
		float camera_far;
		int32_t upscaler_target_size[2];
		int32_t mode;
		int32_t reset;
		float device_to_view_depth[4];
		float delta_time;
		int32_t hudless_attached_factor;
		int32_t distortion_field_size[2];
		float optical_flow_scale[2];
		int32_t optical_flow_block_size;
		uint32_t dispatch_flags;
		int32_t max_render_size[2];
		int32_t optical_flow_half_res_mode;
		int32_t num_instances;
		int32_t interpolation_rect_base[2];
		int32_t interpolation_rect_size[2];
		float debug_bar_color[3];
		uint32_t back_buffer_transfer_function;
		float min_max_luminance[2];
		float tan_half_fov;
		float invalid_motion_vector_threshold;
		float jitter[2];
		float motion_vector_scale[2];
		float reprojection[16];
	};
	static_assert(sizeof(Constants) == 240, "Frame interpolation constants must match the std140 layout used by the shaders.");

	// Matches cbInpaintingPyramid_t.
	struct PyramidConstants {
		uint32_t mips;
		uint32_t work_group_count;
		uint32_t work_group_offset[2];
	};
	static_assert(sizeof(PyramidConstants) == 16, "Pyramid constants must match the std140 layout used by the shaders.");

	// Matches cbOF_t in ffx_opticalflow_callbacks_glsl.h.
	struct FlowConstants {
		int32_t input_luma_resolution[2];
		uint32_t pyramid_level;
		uint32_t pyramid_level_count;
		uint32_t frame_index;
		uint32_t back_buffer_transfer_function;
		float min_max_luminance[2];
	};
	static_assert(sizeof(FlowConstants) == 32, "Optical flow constants must match the std140 layout used by the shaders.");

	// Matches cbOF_SPD_t.
	struct FlowPyramidConstants {
		uint32_t mips;
		uint32_t work_group_count;
		uint32_t work_group_offset[2];
		uint32_t input_pyramid_work_group_count;
		uint32_t pad[3];
	};
	static_assert(sizeof(FlowPyramidConstants) == 32, "Optical flow pyramid constants must match the std140 layout used by the shaders.");

	struct Pyramid {
		RID texture;
		RID slices[PYRAMID_BOUND_MIPS]; // The last mipmap is repeated for the bindings that are not used.
		RID constants_buffer;
	};

	Size2i render_size;
	Size2i display_size;
	RD::DataFormat format = RD::DATA_FORMAT_MAX;

	Constants constants = {};
	uint32_t flow_frame_index = 0; // Since the last reset.
	uint32_t current = 0; // Alternates between 0 and 1.
	uint64_t last_generated_frame = UINT64_MAX;
	uint64_t last_prepare_usec = 0;
	bool reset = true;

	LocalVector<RID> owned; // Everything that has to be freed.

	RID constants_buffer;
	RID flow_constants_buffers[FLOW_LEVELS];
	RID flow_pyramid_constants_buffer;

	// Persistent resources, read on the frame after they've been written.
	RID source[2]; // The picture without the UI.
	RID luma[2][FLOW_LEVELS];
	RID scd_histogram;
	RID scd_previous_histogram[2];
	RID scd_temp;
	RID scd_output;
	RID counters;

	// Resources only used within a frame.
	RID reconstructed_previous_depth;
	RID reconstructed_interpolated_depth;
	RID dilated_motion_vectors;
	RID dilated_depth;
	RID game_field[2];
	RID flow_field[2];
	RID disocclusion_mask;
	Pyramid game_pyramid;
	Pyramid inpainting_pyramid;
	RID flow_search[FLOW_LEVELS];
	RID flow_filtered[FLOW_LEVELS];
	RID output;

	RID _create_texture(const char *p_name, RD::DataFormat p_format, Size2i p_size, uint32_t p_mipmaps = 1, BitField<RD::TextureUsageBits> p_extra_usage = 0);
	RID _create_uniform_buffer(uint32_t p_size, const void *p_data = nullptr);
	void _create_pyramid(const char *p_name, Size2i p_source_size, Pyramid &r_pyramid);
	bool _allocate(Size2i p_render_size, Size2i p_display_size, RD::DataFormat p_format);

public:
	virtual void configure(RenderSceneBuffersRD *p_render_buffers) override; // Drops everything, as the sizes may have changed.
	virtual void free_data() override;

	~FSR3FrameGenerationContext();
};

class FSR3FrameGeneration {
public:
	struct PrepareParameters {
		Ref<FSR3FrameGenerationContext> context;
		RID render_target; // Tonemapped, before the UI is drawn. Also the key for generate().
		RID depth; // Depth and velocity have the internal size and must be resolved.
		RID velocity;
		Size2i internal_size;
		Size2i display_size;
		float z_near = 0.0f;
		float z_far = 0.0f;
		float fovy = 0.0f; // Vertical field of view, in degrees.
		bool msaa_resolved = false; // Whether the velocity was resolved from a multisampled texture.
		Vector2 jitter; // In pixels at the internal resolution.
		Projection reprojection;
		bool reset = false; // For known cuts. Others have to be found by the scene change detection of the optical flow.
	};

	FSR3FrameGeneration();
	~FSR3FrameGeneration();

	// Whether the device can run the shaders. Presenting is up to RenderingDevice::screen_supports_generated_frame().
	bool is_available() const { return available; }
	// Returns false if there can't be generated frames for these buffers.
	bool ensure_context(Ref<RenderSceneBuffersRD> p_render_buffers, Ref<FSR3FrameGenerationContext> &r_context);

	// Call after tonemapping, before the UI is drawn.
	void prepare(const PrepareParameters &p_params);
	// Whether there was a generated frame for these buffers in the previous frame.
	bool is_running(const Ref<FSR3FrameGenerationContext> &p_context) const;
	bool is_prepared(RID p_render_target) const { return prepared.has(p_render_target); }
	// Call when the render target is finished. Returns the picture between the previous frame and this one, with the size and format
	// of the render target, or a null RID if nothing was prepared. It's valid until the next frame.
	// A null RID also must be handled as "present the rendered frame only".
	RID generate(RID p_render_target, float p_output_max_linear_value);
	// Call once per frame, after all windows are drawn.
	void end_frame();

#ifdef DEV_ENABLED
	bool debug_view = false; // Shows the motion vector fields and the disocclusion mask in place of the generated picture.
#endif

private:
	enum PassID {
		PASS_FLOW_PREPARE_LUMA,
		PASS_FLOW_LUMINANCE_PYRAMID,
		PASS_FLOW_SCD_HISTOGRAM,
		PASS_FLOW_SCD_DIVERGENCE,
		PASS_FLOW_SEARCH,
		PASS_FLOW_FILTER,
		PASS_FLOW_SCALE,
		PASS_RECONSTRUCT_AND_DILATE,
		PASS_SETUP,
		PASS_RECONSTRUCT_PREVIOUS_DEPTH,
		PASS_GAME_MOTION_VECTOR_FIELD,
		PASS_GAME_VECTOR_FIELD_PYRAMID,
		PASS_OPTICAL_FLOW_VECTOR_FIELD,
		PASS_DISOCCLUSION_MASK,
		PASS_INTERPOLATION,
		PASS_INPAINTING_PYRAMID,
		PASS_INPAINTING,
#ifdef DEV_ENABLED
		PASS_DEBUG_VIEW,
#endif
		PASS_COUNT,
	};

	enum OutputVariant {
		OUTPUT_RGBA8,
		OUTPUT_RGBA16F,
		OUTPUT_MAX,
	};

	struct Pass {
		CharString name;
		ShaderRD *shader = nullptr;
		RID shader_version;
		uint32_t variant_count = 1; // OUTPUT_MAX if the pass writes the output.
		RID pipelines[OUTPUT_MAX];
	};

	struct {
		Fsr3OfPrepareLumaPassShaderRD flow_prepare_luma;
		Fsr3OfLuminancePyramidPassShaderRD flow_luminance_pyramid;
		Fsr3OfScdHistogramPassShaderRD flow_scd_histogram;
		Fsr3OfScdDivergencePassShaderRD flow_scd_divergence;
		Fsr3OfSearchPassShaderRD flow_search;
		Fsr3OfFilterPassShaderRD flow_filter;
		Fsr3OfScalePassShaderRD flow_scale;
		Fsr3FiReconstructAndDilatePassShaderRD reconstruct_and_dilate;
		Fsr3FiSetupPassShaderRD setup;
		Fsr3FiReconstructPreviousDepthPassShaderRD reconstruct_previous_depth;
		Fsr3FiGameMotionVectorFieldPassShaderRD game_motion_vector_field;
		Fsr3FiGameVectorFieldPyramidPassShaderRD game_vector_field_pyramid;
		Fsr3FiOpticalFlowVectorFieldPassShaderRD optical_flow_vector_field;
		Fsr3FiDisocclusionMaskPassShaderRD disocclusion_mask;
		Fsr3FiInterpolationPassShaderRD interpolation;
		Fsr3FiInpaintingPyramidPassShaderRD inpainting_pyramid;
		Fsr3FiInpaintingPassShaderRD inpainting;
#ifdef DEV_ENABLED
		Fsr3FiDebugViewPassShaderRD debug_view;
#endif
	} shaders;

	Pass passes[PASS_COUNT];
	bool available = false;
	RID linear_clamp_sampler;
	RID default_distortion_field;
	RID default_flow_confidence;

	HashMap<RID, Ref<FSR3FrameGenerationContext>> prepared; // In this frame, by render target.

	void _setup_pass(PassID p_pass, const char *p_name, ShaderRD *p_shader, bool p_writes_output = false);
	bool _ensure_pipelines();
	void _dispatch(const FSR3FrameGenerationContext &p_context, PassID p_pass, LocalVector<RD::Uniform> &p_uniforms, uint32_t p_groups_x, uint32_t p_groups_y, uint32_t p_groups_z = 1);
	void _compute_optical_flow(FSR3FrameGenerationContext &p_context);
	void _interpolate(FSR3FrameGenerationContext &p_context, RID p_finished_picture);
};

} // namespace RendererRD
