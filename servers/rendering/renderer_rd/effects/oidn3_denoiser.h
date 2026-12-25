/**************************************************************************/
/*  oidn3_denoiser.h                                                      */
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

#include "servers/rendering/renderer_rd/effects/nn_work_buffer.h"
#include "servers/rendering/renderer_rd/effects/oidn3_unet.h"
#include "servers/rendering/renderer_rd/pipeline_deferred_rd.h"
#include "servers/rendering/renderer_rd/shaders/effects/oidn/oidn3_add.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/oidn/oidn3_conv.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/oidn/oidn3_disocclusion.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/oidn/oidn3_embed.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/oidn/oidn3_filter.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/oidn/oidn3_pointwise.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/oidn/oidn3_pyramid.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/oidn/oidn_autoexposure.glsl.gen.h"
#include "servers/rendering/renderer_rd/storage_rd/render_buffer_custom_data_rd.h"

namespace RendererRD {

// Denoises path traced images and upscales them, with the trained network of Intel Open Image Denoise 3. It accumulates
// information across frames. Only the weights are used: the network runs in our own compute shaders, within the frame.
// Needs cooperative matrices.
class OIDN3Denoiser {
public:
	struct Parameters {
		Size2i render_size;
		Size2i output_size;
		Vector2 jitter; // In render pixels.
		RID color;
		RID diffuse_albedo;
		RID specular_albedo;
		RID normal_roughness;
		RID linear_depth; // And how much it changed since the previous frame. 0 is sky.
		RID velocity;
		bool reset = false; // Don't blend with the history: the previous frames show something else.
	};

private:
	static constexpr int MAX_COMPILING_PIPELINES = 2;
	static constexpr int EXPOSURE_BIN_SIZE = 16;
	static constexpr int64_t MAX_OUTPUT_PIXELS = 5120 * 2880; // Takes 2 GB of video memory. More needs too large a buffer soon.

	enum Pass {
		PASS_EXPOSURE_BIN,
		PASS_EXPOSURE_REDUCE,
		PASS_DISOCCLUSION,
		PASS_EMBED,
		PASS_ADD,
		PASS_RESAMPLE,
		PASS_POOL,
		PASS_FILTER_COARSEST,
		PASS_FILTER_MIDDLE,
		PASS_FILTER_FINEST,
		PASS_COUNT,
	};

	class OIDN3ViewportData : public RenderBufferCustomDataRD {
		GDCLASS(OIDN3ViewportData, RenderBufferCustomDataRD)

	public:
		Size2i render_size;
		Size2i output_size;
		OIDN3UNet unet;
		RID exposure;
		RID bins;
		RID disocclusion;
		RID output; // Only if the caller has none.
		// Swapped every frame.
		RID history[2];
		RID hidden[2];
		RID depth[2];
		int current = 0;
		Vector2 previous_jitter;
		bool reset = true;

		virtual void configure(RenderSceneBuffersRD *p_render_buffers) override {}
		virtual void free_data() override;
		~OIDN3ViewportData();
	};

	struct {
		OidnAutoexposureShaderRD autoexposure;
		Oidn3DisocclusionShaderRD disocclusion;
		Oidn3EmbedShaderRD embed;
		Oidn3ConvShaderRD conv;
		Oidn3PointwiseShaderRD pointwise;
		Oidn3AddShaderRD add;
		Oidn3PyramidShaderRD pyramid;
		Oidn3FilterShaderRD filter;
	} shaders;

	RID autoexposure_version;
	RID disocclusion_version;
	RID embed_version;
	RID conv_version;
	RID pointwise_version;
	RID add_version;
	RID pyramid_version;
	RID filter_version;

	RID pass_shaders[PASS_COUNT];
	PipelineDeferredRD pass_pipelines[PASS_COUNT];
	PipelineDeferredRD layer_pipelines[OIDN3UNet::LAYER_COUNT]; // Only for the first layer of every specialization.
	int layer_pipeline_indices[OIDN3UNet::LAYER_COUNT];
	int coopmat_rows = 0;
	int started_pipelines = 0;
	bool failed = false;
	bool ready = false;

	OIDN3UNet unet; // Without a size.
	RID weights;
	NNWorkBuffer arena;

	bool _load_network();
	bool _prepare_pipelines();
	bool _prepare_viewport(OIDN3ViewportData *p_data, const Parameters &p_params, bool p_create_output);
	RID _get_layer_shader(int p_layer);
	void _dispatch(RD::ComputeListID p_compute_list, Pass p_pass, const LocalVector<RD::Uniform> &p_uniforms, const void *p_push_constant, uint32_t p_push_constant_size, Size2i p_threads);

public:
	// Whether the engine was built with the weights and the GPU can run the network.
	static bool is_available();
	static bool is_size_supported(const Size2i &p_render_size, const Size2i &p_output_size);

	// Call once per frame, also when nothing is denoised.
	void update();
	// Compiles the shaders in the background and returns false until that is done. A failure also counts as done.
	bool prepare() { return _prepare_pipelines() || failed; }
	// Writes to a texture of the output size and returns it, or an own one if there is none. Returns an invalid RID if the
	// image can't be denoised, or not yet.
	RID denoise(RenderSceneBuffersRD *p_render_buffers, const Parameters &p_params, RID p_output);
	// Frees the state of a viewport that isn't denoised anymore.
	static void free_viewport_data(RenderSceneBuffersRD *p_render_buffers);

	OIDN3Denoiser();
	~OIDN3Denoiser();
};

} // namespace RendererRD
