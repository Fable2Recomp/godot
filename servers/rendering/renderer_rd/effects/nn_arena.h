/**************************************************************************/
/*  nn_arena.h                                                            */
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
#include "core/templates/local_vector.h"

namespace RendererRD {

// Places tensors in one shared buffer so that tensors which are never alive together can overlap.
class NNArenaPlanner {
public:
	struct Tensor {
		uint64_t size = 0;
		// Steps are inclusive. A tensor read by a step can't share memory with one written by it.
		int first_step = 0;
		int last_step = 0;
		uint64_t offset = 0;
	};

	// Both set the offsets and return the size of the arena, in the unit used for the tensor sizes.
	static uint64_t plan(LocalVector<Tensor> &r_tensors);
	static uint64_t plan_without_aliasing(LocalVector<Tensor> &r_tensors);
};

// CPU description of the OIDN 2 U-Net (small and base), with everything needed to dispatch it.
//
// Tensors are HWC half floats, with channels padded to 16. A row has width + 1 pixels: the last one is always zero and
// so is the pixel before the tensor, which gives zero padding without branches. Offsets are in vec4 units and point at
// pixel (0, 0).
//
// Weights are [oc / 16][ky][kx][ic][16] half floats. Bias is one block of 256 values per 16 outputs, with 16 used.
class NNUNet {
public:
	static constexpr int LAYER_COUNT = 16;
	static constexpr int TENSOR_COUNT = LAYER_COUNT + 1; // Tensor 0 is the network input, tensor i + 1 the output of layer i.
	static constexpr int CHANNEL_ALIGNMENT = 16;
	static constexpr int SIZE_ALIGNMENT = 16; // Four 2x2 max pools.
	static constexpr int MAX_CHANNELS = 1024;
	static constexpr int MAX_SIZE = 16384;
	static constexpr int BIAS_BLOCK_SIZE = 256;

	enum Mode {
		MODE_PLAIN,
		MODE_MAX_POOL, // 2x2 max pool of the output.
		MODE_UPSAMPLE, // Source A is upsampled 2x, source B is the skip connection.
	};

	struct LayerInfo {
		const char *name;
		int source_a;
		int source_b; // -1 if unused.
		Mode mode;
		int level; // The layer runs at the network size divided by 2^level.
	};

	// Matches the push constant of the convolution shaders.
	struct PushConstant {
		int32_t width = 0;
		int32_t height = 0;
		int32_t source_a_offset = 0;
		int32_t source_b_offset = 0;
		int32_t destination_offset = 0;
		int32_t weights_offset = 0; // In half floats.
		int32_t bias_offset = 0; // In half floats.
		int32_t pad = 0;
	};

	// Matches the first specialization constants of the convolution shaders. Also identifies the pipeline.
	struct Specialization {
		int32_t source_a_channels = 0;
		int32_t source_b_channels = 0;
		int32_t output_channels = 0;
		int32_t mode = MODE_PLAIN;
	};

	struct Layer {
		int input_channels = 0; // Not padded.
		int output_channels = 0; // Not padded.
		Specialization specialization;
		PushConstant push_constant;
	};

	struct Tensor {
		int channels = 0;
		int padded_channels = 0;
		int level = 0;
		int first_layer = 0;
		int last_layer = 0;
		// Set by set_size().
		Size2i size;
		uint32_t arena_offset = 0; // Start of the allocation, in vec4 units.
		uint32_t arena_size = 0; // In vec4 units.
		uint32_t pixel_offset = 0; // Pixel (0, 0), in vec4 units.
	};

private:
	Layer layers[LAYER_COUNT];
	Tensor tensors[TENSOR_COUNT];
	Size2i padded_size;
	uint64_t weight_count = 0;
	uint64_t arena_size = 0;

public:
	static const LayerInfo &get_layer_info(int p_layer);

	// Sets the channel counts and the layout of the weights, which don't depend on the resolution.
	Error set_channels(int p_input_channels, const int (&p_output_channels)[LAYER_COUNT]);
	// Plans the arena. The size is rounded up to a multiple of SIZE_ALIGNMENT.
	Error set_size(const Size2i &p_size, bool p_aliasing = true);

	const Layer &get_layer(int p_layer) const;
	const Tensor &get_tensor(int p_tensor) const;
	const Tensor &get_input() const { return tensors[0]; }
	const Tensor &get_output() const { return tensors[TENSOR_COUNT - 1]; }

	Size2i get_padded_size() const { return padded_size; }
	uint64_t get_weight_count() const { return weight_count; } // In half floats, bias included.
	uint64_t get_weights_size() const { return weight_count * sizeof(uint16_t); } // In bytes.
	uint64_t get_arena_size() const { return arena_size * sizeof(uint16_t) * 4; } // In bytes.

	// Work groups of the portable shader, which handles 16x8 pixels and 16 output channels per group.
	Vector3i get_portable_dispatch(int p_layer) const;
	// Work groups of the cooperative matrix shader, where p_rows is the M dimension.
	Vector3i get_coopmat_dispatch(int p_layer, int p_rows) const;
	bool can_use_coopmat(int p_rows) const;
};

static_assert(sizeof(NNUNet::PushConstant) == 32);
static_assert(sizeof(NNUNet::Specialization) == 16);

} // namespace RendererRD
