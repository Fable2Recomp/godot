/**************************************************************************/
/*  oidn3_unet.h                                                          */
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

#include "core/error/error_list.h"
#include "core/math/vector2i.h"
#include "core/math/vector3i.h"
#include "core/templates/vector.h"
#include "servers/rendering/renderer_rd/effects/oidn_weights.h"

namespace RendererRD {

// CPU description of the network of OIDN 3 (RTViewportTemporalDenoiseUpscale), with everything needed to dispatch it.
//
// The network runs at 1/2 (level 0) to 1/32 (level 4) of the padded output size. All offsets are in groups of four half
// floats and point at pixel (0, 0). Activations have the tensor layout of nn_tensor_inc.glsl. Features, the color pyramid
// and the filtered images have neither padding pixels nor padding channels.
class OIDN3UNet {
public:
	static constexpr int SIZE_ALIGNMENT = 32; // The input has half the output size, and there are four 2x2 max pools.
	static constexpr int MIN_WIDTH = 64;
	static constexpr int MAX_SIZE = 16384;
	static constexpr int LAYER_COUNT = 26;
	static constexpr int PYRAMID_LEVEL_COUNT = 5;
	static constexpr int EMBED_INPUT_CHANNELS = 26;
	static constexpr int EMBED_HIDDEN_CHANNELS = 64;
	static constexpr int EMBED_OUTPUT_CHANNELS = 32; // Before moving 2x2 pixels to one with four times the channels.

	enum TensorID {
		TENSOR_INPUT, // Written by the embed pass.
		TENSOR_ENC0_SPATIAL,
		TENSOR_ENC0,
		TENSOR_ENC1_SPATIAL,
		TENSOR_ENC1,
		TENSOR_ENC2_SPATIAL,
		TENSOR_ENC2,
		TENSOR_ENC3_SPATIAL,
		TENSOR_ENC3,
		TENSOR_ENC4A,
		TENSOR_ENC4B,
		TENSOR_DEC3_SPATIAL,
		TENSOR_DEC3,
		TENSOR_DEC2_SPATIAL,
		TENSOR_DEC2,
		TENSOR_DEC1_SPATIAL,
		TENSOR_DEC1,
		TENSOR_DEC0_SPATIAL,
		// Outputs of the network for each level of the pyramid. They hold 2x2 pixels in each, as consecutive channels.
		TENSOR_FEATURES_0,
		TENSOR_FEATURES_1,
		TENSOR_FEATURES_2,
		TENSOR_FEATURES_3,
		TENSOR_FEATURES_4,
		// Only used by the filter passes.
		TENSOR_PYRAMID_0,
		TENSOR_PYRAMID_1,
		TENSOR_PYRAMID_2,
		TENSOR_PYRAMID_3,
		TENSOR_PYRAMID_4,
		TENSOR_FILTERED_1,
		TENSOR_FILTERED_2,
		TENSOR_FILTERED_3,
		TENSOR_FILTERED_4,
		TENSOR_COUNT,
	};

	// Everything that uses the arena, in order. Memory is shared by tensors that no step needs at the same time.
	enum Step {
		STEP_EMBED,
		STEP_FIRST_LAYER,
		STEP_PYRAMID = STEP_FIRST_LAYER + LAYER_COUNT,
		STEP_FILTER_4,
		STEP_FILTER_3,
		STEP_FILTER_2,
		STEP_FILTER_1,
		STEP_FILTER_0,
	};

	enum Shader {
		SHADER_CONV, // 3x3 convolution.
		SHADER_POINTWISE, // One or two 1x1 convolutions.
		SHADER_ADD, // Adds the upsampled source to the destination.
		SHADER_MAX,
	};

	// The modes of the pointwise shader.
	enum Mode {
		MODE_PLAIN,
		MODE_POOL,
		MODE_FEATURES,
	};

	// Matches the first specialization constants of the convolution shaders. Also identifies the pipeline.
	struct Specialization {
		int32_t input_channels = 0;
		int32_t hidden_channels = 0;
		int32_t output_channels = 0;
		int32_t mode = MODE_PLAIN;
	};

	// Matches the push constant of the convolution shaders.
	struct PushConstant {
		int32_t width = 0;
		int32_t height = 0;
		int32_t source_offset = 0;
		int32_t destination_offset = 0;
		int32_t hidden_weights_offset = 0;
		int32_t hidden_scale_offset = 0;
		int32_t output_weights_offset = 0;
		int32_t output_scale_offset = 0;
		float residual_scale = 0.0f; // Set by load().
		int32_t destination_channels = 0;
		int32_t pad[2] = {};
	};

	// Matches the push constant of the shader that adds the skip connections.
	struct AddPushConstant {
		int32_t width = 0;
		int32_t height = 0;
		int32_t source_offset = 0;
		int32_t destination_offset = 0;
		int32_t channel_groups = 0;
		int32_t pad[3] = {};
	};

	struct LayerInfo {
		const char *block;
		Shader shader;
		Mode mode;
		TensorID source;
		TensorID destination;
		// Names of the convolutions in the file.
		const char *hidden_name;
		const char *output_name;
	};

	struct Layer {
		Specialization specialization;
		PushConstant push_constant;
		AddPushConstant add_push_constant;
	};

	struct Tensor {
		int channels = 0;
		int first_step = 0;
		int last_step = 0;
		// Set by set_size().
		Size2i size;
		uint32_t arena_offset = 0; // Start of the allocation.
		uint32_t arena_size = 0;
		uint32_t pixel_offset = 0;
	};

private:
	Layer layers[LAYER_COUNT];
	Tensor tensors[TENSOR_COUNT];
	Size2i padded_size;
	uint64_t arena_size = 0;
	uint64_t weight_count = 0;
	uint32_t embed_weights_offset = 0;
	uint32_t embed_output_weights_offset = 0;
	float accumulation_scale = 0.0f;
	float disocclusion_threshold = 0.0f;

public:
	static const LayerInfo &get_layer_info(int p_layer);
	// Whether a tensor has zero padding pixels.
	static bool is_activation(int p_tensor) { return p_tensor < TENSOR_FEATURES_0; }

	// Reads the numbers that aren't part of the weight buffer, and fills that one. Only accepts the network above.
	Error load(const TZAReader &p_reader, Vector<uint8_t> &r_packed_weights);
	// Plans the arena for an output size.
	Error set_size(const Size2i &p_size, bool p_aliasing = true);

	const Layer &get_layer(int p_layer) const;
	const Tensor &get_tensor(int p_tensor) const;
	Size2i get_padded_size() const { return padded_size; }
	uint64_t get_arena_size() const { return arena_size * 8; } // In bytes.
	uint64_t get_weights_size() const { return weight_count * 8; } // In bytes.

	// Constants for the filter passes, from the file.
	float get_accumulation_scale() const { return accumulation_scale; }
	float get_disocclusion_threshold() const { return disocclusion_threshold; }

	// The weights of the embed pass: [64 / 16][32][16] half floats, of which 26 inputs are used, then 64 biases as 32 bit
	// floats. The second convolution follows in the same way with [32 / 16][64][16] half floats and 32 biases.
	uint32_t get_embed_weights_offset() const { return embed_weights_offset; }

	// Work groups of a layer, where p_rows is the M dimension of the cooperative matrices. It must be 4, 8 or 16.
	Vector3i get_dispatch(int p_layer, int p_rows) const;

	OIDN3UNet();
};

static_assert(sizeof(OIDN3UNet::Specialization) == 16);
static_assert(sizeof(OIDN3UNet::PushConstant) == 48);
static_assert(sizeof(OIDN3UNet::AddPushConstant) == 32);

} // namespace RendererRD
