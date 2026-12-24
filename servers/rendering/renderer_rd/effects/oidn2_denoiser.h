/**************************************************************************/
/*  oidn2_denoiser.h                                                      */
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

#include "servers/rendering/renderer_rd/effects/nn_convolution.h"
#include "servers/rendering/renderer_rd/shaders/effects/oidn/oidn_autoexposure.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/oidn/oidn_input.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/oidn/oidn_output.glsl.gen.h"
#include "servers/rendering/renderer_rd/storage_rd/render_buffer_custom_data_rd.h"

namespace RendererRD {

// Denoises path traced images with the trained networks of Intel Open Image Denoise 2. Only its weights are used: the network
// runs in our own compute shaders, within the frame and without copies to the CPU.
class OIDN2Denoiser {
public:
	enum Quality {
		QUALITY_FAST,
		QUALITY_BALANCED,
		QUALITY_MAX,
	};

	struct Parameters {
		Quality quality = QUALITY_FAST;
		Size2i size;
		RID color;
		RID diffuse_albedo; // An alpha of 0 marks pure sky, which is left as it is.
		RID specular_albedo;
		RID normal;
		LocalVector<RID> outputs; // All get the same image.
		float output_alpha = 1.0f;
	};

private:
	static constexpr uint64_t ARENA_REALLOCATION_FRAMES = 5; // Buffers are freed a few frames late. Avoids having both.
	static constexpr uint64_t ARENA_UNUSED_USEC = 5000000;
	static constexpr double PORTABLE_LIMIT_MSEC = 25.0;
	static constexpr int SPEED_CHECK_FIRST_LAYER = 12; // Includes the layer with the most work.
	static constexpr int SPEED_CHECK_LAYER_COUNT = 2;
	static constexpr int SPEED_CHECK_SAMPLES = 5;
	static constexpr int SPEED_CHECK_MAX_FRAMES = 60;

	struct Network {
		bool failed = false;
		NNUNet unet; // Without a size.
		RID weights;
	};

	class ViewportData : public RenderBufferCustomDataRD {
		GDCLASS(ViewportData, RenderBufferCustomDataRD)

	public:
		RID exposure;
		RID bins;
		Size2i size;
		int quality = -1;
		NNUNet unet;
		bool reset_exposure = true;

		virtual void configure(RenderSceneBuffersRD *p_render_buffers) override {}
		virtual void free_data() override;
		~ViewportData();
	};

	struct {
		OidnAutoexposureShaderRD autoexposure;
		OidnInputShaderRD input;
		OidnOutputShaderRD output;
	} shaders;

	enum {
		AUTOEXPOSURE_BIN,
		AUTOEXPOSURE_REDUCE,
	};

	RID autoexposure_version;
	RID input_version;
	RID output_version;
	RID bin_pipeline;
	RID reduce_pipeline;
	RID input_pipeline;
	RID output_pipeline;

	NNConvolution convolution;
	Network networks[QUALITY_MAX];

	// The working memory of the network is only used within a pass, so all viewports share it.
	RID arena;
	uint64_t arena_size = 0;
	uint64_t arena_failed_size = UINT64_MAX;
	uint64_t arena_allocation_frame = 0;
	uint64_t last_used_usec = 0;

	// Speed of the portable shaders, in nanoseconds per multiplication.
	double portable_speed = 0.0;
	double speed_check_best = 0.0;
	uint64_t speed_check_last_frame = 0;
	int speed_check_samples = 0;
	int speed_check_frames = 0;
	bool speed_check_done = false;

	bool _load_network(Quality p_quality);
	bool _prepare_viewport(ViewportData *p_data, const Parameters &p_params);
	bool _prepare_arena(uint64_t p_size);
	static uint64_t _get_multiplications(const NNUNet &p_unet, int p_first_layer = 0, int p_layer_count = NNUNet::LAYER_COUNT);
	bool _is_portable_allowed(const NNUNet &p_unet, RID p_weights);

public:
	// Whether the engine was built with the weights.
	static bool is_available();

	// Call once per frame, also when nothing is denoised.
	void update();
	// Returns false if the image can't be denoised, or not yet. The outputs are not written in that case.
	bool denoise(RenderSceneBuffersRD *p_render_buffers, const Parameters &p_params);
	// Frees the state of a viewport that isn't denoised anymore.
	static void free_viewport_data(RenderSceneBuffersRD *p_render_buffers);

	OIDN2Denoiser();
	~OIDN2Denoiser();
};

} // namespace RendererRD
