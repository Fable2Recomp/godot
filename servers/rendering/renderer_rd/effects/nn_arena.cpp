/**************************************************************************/
/*  nn_arena.cpp                                                          */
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

#include "nn_arena.h"

#include "core/error/error_macros.h"
#include "core/math/math_funcs.h"

using namespace RendererRD;

uint64_t NNArenaPlanner::plan(LocalVector<Tensor> &r_tensors) {
	const uint32_t count = r_tensors.size();
	LocalVector<bool> placed;
	placed.resize_initialized(count);
	uint64_t arena_size = 0;

	for (uint32_t step = 0; step < count; step++) {
		// Largest first. On a tie, the earliest tensor.
		uint32_t current = count;
		for (uint32_t i = 0; i < count; i++) {
			if (!placed[i] && (current == count || r_tensors[i].size > r_tensors[current].size)) {
				current = i;
			}
		}
		Tensor &tensor = r_tensors[current];

		// Move past every conflicting tensor until none is left, which finds the lowest free offset.
		uint64_t offset = 0;
		bool moved = true;
		while (moved) {
			moved = false;
			for (uint32_t i = 0; i < count; i++) {
				const Tensor &other = r_tensors[i];
				if (!placed[i] || tensor.first_step > other.last_step || other.first_step > tensor.last_step) {
					continue;
				}
				if (other.offset < offset + tensor.size && offset < other.offset + other.size) {
					offset = other.offset + other.size;
					moved = true;
				}
			}
		}

		tensor.offset = offset;
		placed[current] = true;
		arena_size = MAX(arena_size, offset + tensor.size);
	}

	return arena_size;
}

uint64_t NNArenaPlanner::plan_without_aliasing(LocalVector<Tensor> &r_tensors) {
	uint64_t arena_size = 0;
	for (Tensor &tensor : r_tensors) {
		tensor.offset = arena_size;
		arena_size += tensor.size;
	}
	return arena_size;
}

static constexpr uint64_t _align_up(uint64_t p_value, uint64_t p_alignment) {
	return Math::division_round_up(p_value, p_alignment) * p_alignment;
}

// The upsampled source comes before the skip connection. The last skip connection is the network input.
static constexpr NNUNet::LayerInfo unet_layer_infos[NNUNet::LAYER_COUNT] = {
	{ "enc_conv0", 0, -1, NNUNet::MODE_PLAIN, 0 },
	{ "enc_conv1", 1, -1, NNUNet::MODE_MAX_POOL, 0 },
	{ "enc_conv2", 2, -1, NNUNet::MODE_MAX_POOL, 1 },
	{ "enc_conv3", 3, -1, NNUNet::MODE_MAX_POOL, 2 },
	{ "enc_conv4", 4, -1, NNUNet::MODE_MAX_POOL, 3 },
	{ "enc_conv5a", 5, -1, NNUNet::MODE_PLAIN, 4 },
	{ "enc_conv5b", 6, -1, NNUNet::MODE_PLAIN, 4 },
	{ "dec_conv4a", 7, 4, NNUNet::MODE_UPSAMPLE, 3 },
	{ "dec_conv4b", 8, -1, NNUNet::MODE_PLAIN, 3 },
	{ "dec_conv3a", 9, 3, NNUNet::MODE_UPSAMPLE, 2 },
	{ "dec_conv3b", 10, -1, NNUNet::MODE_PLAIN, 2 },
	{ "dec_conv2a", 11, 2, NNUNet::MODE_UPSAMPLE, 1 },
	{ "dec_conv2b", 12, -1, NNUNet::MODE_PLAIN, 1 },
	{ "dec_conv1a", 13, 0, NNUNet::MODE_UPSAMPLE, 0 },
	{ "dec_conv1b", 14, -1, NNUNet::MODE_PLAIN, 0 },
	{ "dec_conv0", 15, -1, NNUNet::MODE_PLAIN, 0 },
};

const NNUNet::LayerInfo &NNUNet::get_layer_info(int p_layer) {
	CRASH_BAD_INDEX(p_layer, LAYER_COUNT);
	return unet_layer_infos[p_layer];
}

const NNUNet::Layer &NNUNet::get_layer(int p_layer) const {
	CRASH_BAD_INDEX(p_layer, LAYER_COUNT);
	return layers[p_layer];
}

const NNUNet::Tensor &NNUNet::get_tensor(int p_tensor) const {
	CRASH_BAD_INDEX(p_tensor, TENSOR_COUNT);
	return tensors[p_tensor];
}

Error NNUNet::set_channels(int p_input_channels, const int (&p_output_channels)[LAYER_COUNT]) {
	*this = NNUNet();

	if (p_input_channels < 1 || p_input_channels > MAX_CHANNELS) {
		return ERR_INVALID_PARAMETER;
	}
	for (int channels : p_output_channels) {
		if (channels < 1 || channels > MAX_CHANNELS) {
			return ERR_INVALID_PARAMETER;
		}
	}

	tensors[0].channels = p_input_channels;
	tensors[0].padded_channels = _align_up(p_input_channels, CHANNEL_ALIGNMENT);

	for (int i = 0; i < LAYER_COUNT; i++) {
		const LayerInfo &info = unet_layer_infos[i];
		Layer &layer = layers[i];

		Tensor &output = tensors[i + 1];
		output.channels = p_output_channels[i];
		output.padded_channels = _align_up(p_output_channels[i], CHANNEL_ALIGNMENT);
		output.level = info.level + (info.mode == MODE_MAX_POOL ? 1 : 0);
		output.first_layer = i;
		output.last_layer = i;

		Tensor &source_a = tensors[info.source_a];
		source_a.last_layer = i;
		layer.input_channels = source_a.channels;
		layer.output_channels = output.channels;
		layer.specialization.source_a_channels = source_a.padded_channels;
		if (info.source_b >= 0) {
			Tensor &source_b = tensors[info.source_b];
			source_b.last_layer = i;
			layer.input_channels += source_b.channels;
			layer.specialization.source_b_channels = source_b.padded_channels;
		}
		layer.specialization.output_channels = output.padded_channels;
		layer.specialization.mode = info.mode;

		const uint64_t padded_inputs = layer.specialization.source_a_channels + layer.specialization.source_b_channels;
		layer.push_constant.weights_offset = weight_count;
		weight_count += padded_inputs * output.padded_channels * 9;
		layer.push_constant.bias_offset = weight_count;
		weight_count += uint64_t(output.padded_channels / 16) * BIAS_BLOCK_SIZE;
	}

	return OK;
}

Error NNUNet::set_size(const Size2i &p_size, bool p_aliasing) {
	ERR_FAIL_COND_V_MSG(weight_count == 0, ERR_UNCONFIGURED, "The channel counts must be set first.");
	padded_size = Size2i();
	arena_size = 0;

	if (p_size.x < 1 || p_size.y < 1 || p_size.x > MAX_SIZE || p_size.y > MAX_SIZE) {
		return ERR_INVALID_PARAMETER;
	}
	const Size2i size = Size2i(_align_up(p_size.x, SIZE_ALIGNMENT), _align_up(p_size.y, SIZE_ALIGNMENT));

	LocalVector<NNArenaPlanner::Tensor> allocations;
	allocations.resize(TENSOR_COUNT);
	for (int i = 0; i < TENSOR_COUNT; i++) {
		const Tensor &tensor = tensors[i];
		// One pixel in front, one per row, and room for reads that start at the last one.
		const uint64_t pixels = uint64_t((size.x >> tensor.level) + 1) * (size.y >> tensor.level) + 3;
		// The shaders index the half floats of a tensor with 32 bit integers.
		if (pixels * tensor.padded_channels > INT32_MAX) {
			return ERR_OUT_OF_MEMORY;
		}
		allocations[i].size = _align_up(pixels * tensor.padded_channels / 4, 32);
		allocations[i].first_step = tensor.first_layer;
		allocations[i].last_step = tensor.last_layer;
	}

	const uint64_t total = p_aliasing ? NNArenaPlanner::plan(allocations) : NNArenaPlanner::plan_without_aliasing(allocations);
	if (total > INT32_MAX) {
		return ERR_OUT_OF_MEMORY;
	}

	for (int i = 0; i < TENSOR_COUNT; i++) {
		Tensor &tensor = tensors[i];
		tensor.size = Size2i(size.x >> tensor.level, size.y >> tensor.level);
		tensor.arena_offset = allocations[i].offset;
		tensor.arena_size = allocations[i].size;
		tensor.pixel_offset = tensor.arena_offset + tensor.padded_channels / 4;
	}
	for (int i = 0; i < LAYER_COUNT; i++) {
		const LayerInfo &info = unet_layer_infos[i];
		PushConstant &push_constant = layers[i].push_constant;
		push_constant.width = size.x >> info.level;
		push_constant.height = size.y >> info.level;
		push_constant.source_a_offset = tensors[info.source_a].pixel_offset;
		push_constant.source_b_offset = info.source_b >= 0 ? tensors[info.source_b].pixel_offset : 0;
		push_constant.destination_offset = tensors[i + 1].pixel_offset;
	}

	padded_size = size;
	arena_size = total;
	return OK;
}

Vector3i NNUNet::get_portable_dispatch(int p_layer) const {
	const Layer &layer = get_layer(p_layer);
	return Vector3i(
			Math::division_round_up(layer.push_constant.width, 16),
			Math::division_round_up(layer.push_constant.height, 8),
			layer.specialization.output_channels / 16);
}

Vector3i NNUNet::get_coopmat_dispatch(int p_layer, int p_rows) const {
	ERR_FAIL_COND_V(p_rows < 1, Vector3i());
	const Layer &layer = get_layer(p_layer);
	const int width = layer.push_constant.width;
	const int height = layer.push_constant.height;
	switch (layer.specialization.mode) {
		case MODE_MAX_POOL:
			return Vector3i(Math::division_round_up(width, p_rows), height / 2, 1);
		case MODE_UPSAMPLE:
			// Even and odd columns are separate groups, because a matrix row step covers one upsampled source pixel.
			return Vector3i(Math::division_round_up(width, p_rows * 2) * 2, height, 1);
		default:
			return Vector3i(Math::division_round_up(width, p_rows), height, 1);
	}
}

bool NNUNet::can_use_coopmat(int p_rows) const {
	// The last group of a row is moved left to fit, so the smallest level must hold a full matrix.
	return p_rows > 0 && padded_size.x / SIZE_ALIGNMENT >= p_rows;
}
