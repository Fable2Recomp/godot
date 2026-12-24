/**************************************************************************/
/*  oidn3_unet.cpp                                                        */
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

#include "oidn3_unet.h"

#include "core/error/error_macros.h"
#include "core/math/math_funcs.h"
#include "servers/rendering/renderer_rd/effects/nn_arena.h"

#include <cstdio>
#include <cstring>

using namespace RendererRD;

using UNet = OIDN3UNet;

static constexpr int VEC4_SIZE = 8; // In bytes.
// 4 GiB. The shaders index the half floats of a tensor with 32 bit integers, and no storage buffer range is larger.
static constexpr uint64_t MAX_ARENA_SIZE = (uint64_t(1) << 32) / VEC4_SIZE;

static constexpr uint64_t _align_up(uint64_t p_value, uint64_t p_alignment) {
	return Math::division_round_up(p_value, p_alignment) * p_alignment;
}

struct OIDN3TensorInfo {
	int channels;
	int size_shift; // The tensor has the padded output size divided by 2^size_shift.
};

static constexpr OIDN3TensorInfo tensor_infos[UNet::TENSOR_COUNT] = {
	{ 128, 1 }, // Input
	{ 96, 1 }, // Encoder 0
	{ 96, 2 },
	{ 96, 2 }, // Encoder 1
	{ 96, 3 },
	{ 128, 3 }, // Encoder 2
	{ 128, 4 },
	{ 128, 4 }, // Encoder 3
	{ 128, 5 },
	{ 192, 5 }, // Encoder 4
	{ 128, 5 },
	{ 96, 4 }, // Decoder 3
	{ 96, 4 },
	{ 96, 3 }, // Decoder 2
	{ 96, 3 },
	{ 128, 2 }, // Decoder 1
	{ 128, 2 },
	{ 128, 1 }, // Decoder 0
	{ 120, 1 }, // Features
	{ 56, 2 },
	{ 56, 3 },
	{ 56, 4 },
	{ 36, 5 },
	{ 4, 0 }, // Pyramid
	{ 4, 1 },
	{ 4, 2 },
	{ 4, 3 },
	{ 4, 4 },
	{ 4, 1 }, // Filtered
	{ 4, 2 },
	{ 4, 3 },
	{ 4, 4 },
};

// The pooled output of each encoder block is also the skip connection, to which the decoder adds in place.
static constexpr UNet::LayerInfo layer_infos[UNet::LAYER_COUNT] = {
	{ "enc0", UNet::SHADER_CONV, UNet::MODE_PLAIN, UNet::TENSOR_INPUT, UNet::TENSOR_ENC0_SPATIAL, nullptr, "spat_conv" },
	{ "enc0", UNet::SHADER_POINTWISE, UNet::MODE_POOL, UNet::TENSOR_ENC0_SPATIAL, UNet::TENSOR_ENC0, "expd_conv", "proj_conv" },
	{ "enc1", UNet::SHADER_CONV, UNet::MODE_PLAIN, UNet::TENSOR_ENC0, UNet::TENSOR_ENC1_SPATIAL, nullptr, "spat_conv" },
	{ "enc1", UNet::SHADER_POINTWISE, UNet::MODE_POOL, UNet::TENSOR_ENC1_SPATIAL, UNet::TENSOR_ENC1, "expd_conv", "proj_conv" },
	{ "enc2", UNet::SHADER_CONV, UNet::MODE_PLAIN, UNet::TENSOR_ENC1, UNet::TENSOR_ENC2_SPATIAL, nullptr, "spat_conv" },
	{ "enc2", UNet::SHADER_POINTWISE, UNet::MODE_POOL, UNet::TENSOR_ENC2_SPATIAL, UNet::TENSOR_ENC2, "expd_conv", "proj_conv" },
	{ "enc3", UNet::SHADER_CONV, UNet::MODE_PLAIN, UNet::TENSOR_ENC2, UNet::TENSOR_ENC3_SPATIAL, nullptr, "spat_conv" },
	{ "enc3", UNet::SHADER_POINTWISE, UNet::MODE_POOL, UNet::TENSOR_ENC3_SPATIAL, UNet::TENSOR_ENC3, "expd_conv", "proj_conv" },
	{ "enc4a", UNet::SHADER_CONV, UNet::MODE_PLAIN, UNet::TENSOR_ENC3, UNet::TENSOR_ENC4A, nullptr, "spat_conv" },
	{ "enc4b", UNet::SHADER_CONV, UNet::MODE_PLAIN, UNet::TENSOR_ENC4A, UNet::TENSOR_ENC4B, nullptr, "spat_conv" },
	{ "enc4b", UNet::SHADER_POINTWISE, UNet::MODE_FEATURES, UNet::TENSOR_ENC4B, UNet::TENSOR_FEATURES_4, nullptr, "fe_conv" },
	{ "dec_add3", UNet::SHADER_ADD, UNet::MODE_PLAIN, UNet::TENSOR_ENC4B, UNet::TENSOR_ENC2, nullptr, nullptr },
	{ "dec3", UNet::SHADER_CONV, UNet::MODE_PLAIN, UNet::TENSOR_ENC2, UNet::TENSOR_DEC3_SPATIAL, nullptr, "spat_conv" },
	{ "dec3", UNet::SHADER_POINTWISE, UNet::MODE_PLAIN, UNet::TENSOR_DEC3_SPATIAL, UNet::TENSOR_DEC3, "expd_conv", "proj_conv" },
	{ "dec3", UNet::SHADER_POINTWISE, UNet::MODE_FEATURES, UNet::TENSOR_DEC3, UNet::TENSOR_FEATURES_3, nullptr, "fe_conv" },
	{ "dec_add2", UNet::SHADER_ADD, UNet::MODE_PLAIN, UNet::TENSOR_DEC3, UNet::TENSOR_ENC1, nullptr, nullptr },
	{ "dec2", UNet::SHADER_CONV, UNet::MODE_PLAIN, UNet::TENSOR_ENC1, UNet::TENSOR_DEC2_SPATIAL, nullptr, "spat_conv" },
	{ "dec2", UNet::SHADER_POINTWISE, UNet::MODE_PLAIN, UNet::TENSOR_DEC2_SPATIAL, UNet::TENSOR_DEC2, "expd_conv", "proj_conv" },
	{ "dec2", UNet::SHADER_POINTWISE, UNet::MODE_FEATURES, UNet::TENSOR_DEC2, UNet::TENSOR_FEATURES_2, nullptr, "fe_conv" },
	{ "dec_add1", UNet::SHADER_ADD, UNet::MODE_PLAIN, UNet::TENSOR_DEC2, UNet::TENSOR_ENC0, nullptr, nullptr },
	{ "dec1", UNet::SHADER_CONV, UNet::MODE_PLAIN, UNet::TENSOR_ENC0, UNet::TENSOR_DEC1_SPATIAL, nullptr, "spat_conv" },
	{ "dec1", UNet::SHADER_POINTWISE, UNet::MODE_PLAIN, UNet::TENSOR_DEC1_SPATIAL, UNet::TENSOR_DEC1, "expd_conv", "proj_conv" },
	{ "dec1", UNet::SHADER_POINTWISE, UNet::MODE_FEATURES, UNet::TENSOR_DEC1, UNet::TENSOR_FEATURES_1, nullptr, "fe_conv" },
	{ "dec_add0", UNet::SHADER_ADD, UNet::MODE_PLAIN, UNet::TENSOR_DEC1, UNet::TENSOR_INPUT, nullptr, nullptr },
	{ "dec0", UNet::SHADER_CONV, UNet::MODE_PLAIN, UNet::TENSOR_INPUT, UNet::TENSOR_DEC0_SPATIAL, nullptr, "spat_conv" },
	{ "dec0", UNet::SHADER_POINTWISE, UNet::MODE_FEATURES, UNet::TENSOR_DEC0_SPATIAL, UNet::TENSOR_FEATURES_0, "expd_conv", "fe_conv" },
};

static constexpr int HIDDEN_CHANNEL_FACTOR = 2;

const OIDN3UNet::LayerInfo &OIDN3UNet::get_layer_info(int p_layer) {
	CRASH_BAD_INDEX(p_layer, LAYER_COUNT);
	return layer_infos[p_layer];
}

const OIDN3UNet::Layer &OIDN3UNet::get_layer(int p_layer) const {
	CRASH_BAD_INDEX(p_layer, LAYER_COUNT);
	return layers[p_layer];
}

const OIDN3UNet::Tensor &OIDN3UNet::get_tensor(int p_tensor) const {
	CRASH_BAD_INDEX(p_tensor, TENSOR_COUNT);
	return tensors[p_tensor];
}

OIDN3UNet::OIDN3UNet() {
	for (int i = 0; i < TENSOR_COUNT; i++) {
		tensors[i].channels = tensor_infos[i].channels;
		tensors[i].first_step = INT32_MAX;
	}
	auto use = [&](int p_tensor, int p_step) {
		tensors[p_tensor].first_step = MIN(tensors[p_tensor].first_step, p_step);
		tensors[p_tensor].last_step = MAX(tensors[p_tensor].last_step, p_step);
	};
	auto allocate_weights = [&](uint64_t p_inputs, uint64_t p_outputs, int p_kernel_size) {
		const uint64_t offset = weight_count;
		weight_count += p_inputs * p_outputs * p_kernel_size * p_kernel_size / 4;
		return offset;
	};
	auto allocate_floats = [&](uint64_t p_count) {
		const uint64_t offset = weight_count;
		weight_count += p_count / 2;
		return offset;
	};

	use(TENSOR_INPUT, STEP_EMBED);
	embed_weights_offset = allocate_weights(_align_up(EMBED_INPUT_CHANNELS, 16), EMBED_HIDDEN_CHANNELS, 1);
	allocate_floats(EMBED_HIDDEN_CHANNELS);
	embed_output_weights_offset = allocate_weights(EMBED_HIDDEN_CHANNELS, EMBED_OUTPUT_CHANNELS, 1);
	allocate_floats(EMBED_OUTPUT_CHANNELS);

	for (int i = 0; i < LAYER_COUNT; i++) {
		const LayerInfo &info = layer_infos[i];
		use(info.source, STEP_FIRST_LAYER + i);
		use(info.destination, STEP_FIRST_LAYER + i);

		Layer &layer = layers[i];
		const int input_channels = tensors[info.source].channels;
		if (info.shader == SHADER_ADD) {
			layer.add_push_constant.channel_groups = input_channels / 4;
			continue;
		}
		layer.specialization.input_channels = input_channels;
		layer.specialization.output_channels = _align_up(tensors[info.destination].channels, 16);
		layer.specialization.mode = info.mode;
		layer.push_constant.destination_channels = tensors[info.destination].channels;

		int last_channels = input_channels;
		if (info.hidden_name) {
			last_channels = input_channels * HIDDEN_CHANNEL_FACTOR;
			layer.specialization.hidden_channels = last_channels;
			layer.push_constant.hidden_weights_offset = allocate_weights(input_channels, last_channels, 1);
			layer.push_constant.hidden_scale_offset = allocate_floats(last_channels * 2);
		}
		layer.push_constant.output_weights_offset = allocate_weights(last_channels, layer.specialization.output_channels, info.shader == SHADER_CONV ? 3 : 1);
		layer.push_constant.output_scale_offset = allocate_floats(layer.specialization.output_channels * 2);
	}

	for (int i = 0; i < PYRAMID_LEVEL_COUNT; i++) {
		const int filter_step = STEP_FILTER_0 - i;
		use(TENSOR_PYRAMID_0 + i, STEP_PYRAMID);
		use(TENSOR_PYRAMID_0 + i, filter_step);
		use(TENSOR_FEATURES_0 + i, filter_step);
		if (i > 0) {
			use(TENSOR_FILTERED_1 + i - 1, filter_step);
			use(TENSOR_FILTERED_1 + i - 1, filter_step + 1);
		}
	}
}

Error OIDN3UNet::set_size(const Size2i &p_size, bool p_aliasing) {
	padded_size = Size2i();
	arena_size = 0;

	if (p_size.x < 1 || p_size.y < 1 || p_size.x > MAX_SIZE || p_size.y > MAX_SIZE) {
		return ERR_INVALID_PARAMETER;
	}
	const Size2i size = Size2i(MAX(int(_align_up(p_size.x, SIZE_ALIGNMENT)), MIN_WIDTH), _align_up(p_size.y, SIZE_ALIGNMENT));

	LocalVector<NNArenaPlanner::Tensor> allocations;
	allocations.resize(TENSOR_COUNT);
	for (int i = 0; i < TENSOR_COUNT; i++) {
		const uint64_t width = size.x >> tensor_infos[i].size_shift;
		const uint64_t height = size.y >> tensor_infos[i].size_shift;
		uint64_t pixels = width * height;
		if (is_activation(i)) {
			// One zero pixel in front, one per row, and room for matrices that start at the last pixels.
			pixels = (width + 1) * height + 1 + 17;
		}
		allocations[i].size = _align_up(pixels * tensors[i].channels / 4, 32);
		allocations[i].first_step = tensors[i].first_step;
		allocations[i].last_step = tensors[i].last_step;
	}

	const uint64_t total = p_aliasing ? NNArenaPlanner::plan(allocations) : NNArenaPlanner::plan_without_aliasing(allocations);
	if (total >= MAX_ARENA_SIZE) {
		return ERR_OUT_OF_MEMORY;
	}

	for (int i = 0; i < TENSOR_COUNT; i++) {
		Tensor &tensor = tensors[i];
		tensor.size = Size2i(size.x >> tensor_infos[i].size_shift, size.y >> tensor_infos[i].size_shift);
		tensor.arena_offset = allocations[i].offset;
		tensor.arena_size = allocations[i].size;
		tensor.pixel_offset = tensor.arena_offset + (is_activation(i) ? tensor.channels / 4 : 0);
	}
	for (int i = 0; i < LAYER_COUNT; i++) {
		const LayerInfo &info = layer_infos[i];
		const Tensor &source = tensors[info.source];
		const Tensor &destination = tensors[info.destination];
		if (info.shader == SHADER_ADD) {
			AddPushConstant &push_constant = layers[i].add_push_constant;
			push_constant.width = destination.size.x;
			push_constant.height = destination.size.y;
			push_constant.source_offset = source.pixel_offset;
			push_constant.destination_offset = destination.pixel_offset;
		} else {
			PushConstant &push_constant = layers[i].push_constant;
			push_constant.width = source.size.x;
			push_constant.height = source.size.y;
			push_constant.source_offset = source.pixel_offset;
			push_constant.destination_offset = destination.pixel_offset;
		}
	}

	padded_size = size;
	arena_size = total;
	return OK;
}

Vector3i OIDN3UNet::get_dispatch(int p_layer, int p_rows) const {
	ERR_FAIL_COND_V(p_rows < 4, Vector3i());
	const LayerInfo &info = get_layer_info(p_layer);
	const Size2i size = tensors[info.shader == SHADER_ADD ? info.destination : info.source].size;
	if (info.shader == SHADER_ADD) {
		return Vector3i(Math::division_round_up(size.x, 8), Math::division_round_up(size.y, 8), 1);
	} else if (info.mode == MODE_POOL) {
		return Vector3i(Math::division_round_up(size.x, p_rows / 2), size.y / 2, 1);
	} else if (info.shader == SHADER_CONV) {
		// A group computes two rows and 64 or 48 channels.
		const int output_channels = layers[p_layer].specialization.output_channels;
		return Vector3i(Math::division_round_up(size.x, p_rows), Math::division_round_up(size.y, 2), output_channels / (output_channels % 64 == 0 ? 64 : 48));
	}
	return Vector3i(Math::division_round_up(size.x, p_rows), size.y, 1);
}

static const TZAReader::Tensor *_find_tensor(const TZAReader &p_reader, const char *p_block, const char *p_convolution, const char *p_type) {
	char name[64];
	const int length = snprintf(name, sizeof(name), "%s.%s.%s", p_block, p_convolution, p_type);
	CRASH_COND(length >= int(sizeof(name)));
	return p_reader.find(Span<char>(name, length));
}

// Copies 32 bit floats. The missing ones stay zero.
static bool _pack_floats(const TZAReader::Tensor *p_tensor, int p_count, uint8_t *r_packed, uint64_t p_offset) {
	if (!p_tensor || p_tensor->data_type != TZAReader::DATA_TYPE_FLOAT32 || p_tensor->dimension_count != 1 || p_tensor->dimensions[0] != p_count) {
		return false;
	}
	memcpy(r_packed + p_offset, p_tensor->data.ptr(), p_count * sizeof(float));
	return true;
}

// Stores the weights as [out / 16][kernel y][kernel x][in][16] half floats. The missing ones stay zero.
static bool _pack_weights(const TZAReader::Tensor *p_tensor, TZAReader::DataType p_type, int p_inputs, int p_outputs, int p_kernel_size, uint8_t *r_packed, uint64_t p_offset) {
	if (!p_tensor || p_tensor->data_type != p_type || p_tensor->dimension_count != 4 ||
			p_tensor->dimensions[0] != p_outputs || p_tensor->dimensions[1] != p_inputs ||
			p_tensor->dimensions[2] != p_kernel_size || p_tensor->dimensions[3] != p_kernel_size) {
		return false;
	}
	const uint8_t *data = p_tensor->data.ptr();
	const int kernel_area = p_kernel_size * p_kernel_size;
	const int padded_inputs = _align_up(p_inputs, 16);
	for (int o = 0; o < p_outputs; o++) {
		for (int i = 0; i < p_inputs; i++) {
			for (int k = 0; k < kernel_area; k++) {
				const int source = (o * p_inputs + i) * kernel_area + k;
				const int destination = ((o / 16 * kernel_area + k) * padded_inputs + i) * 16 + o % 16;
				uint16_t value = 0;
				if (p_type == TZAReader::DATA_TYPE_INT8) {
					value = Math::make_half_float(int8_t(data[source]));
				} else {
					memcpy(&value, data + source * 2, 2);
				}
				memcpy(r_packed + p_offset + destination * 2, &value, 2);
			}
		}
	}
	return true;
}

// Reads a single number.
static bool _read_float(const TZAReader::Tensor *p_tensor, float &r_value) {
	uint8_t data[sizeof(float)];
	if (!_pack_floats(p_tensor, 1, data, 0)) {
		return false;
	}
	memcpy(&r_value, data, sizeof(float));
	return Math::is_finite(r_value);
}

Error OIDN3UNet::load(const TZAReader &p_reader, Vector<uint8_t> &r_packed_weights) {
	OIDN3UNet result = *this;
	Vector<uint8_t> packed_weights;
	packed_weights.resize_initialized(get_weights_size());
	uint8_t *packed = packed_weights.ptrw();

	if (!_read_float(p_reader.find(Span<char>("accum_scale", 11)), result.accumulation_scale) ||
			!_read_float(p_reader.find(Span<char>("disocclusion_threshold", 22)), result.disocclusion_threshold)) {
		return ERR_INVALID_DATA;
	}

	struct {
		const char *name;
		int inputs;
		int outputs;
		uint64_t offset;
	} const embed[] = {
		{ "conv_a", EMBED_INPUT_CHANNELS, EMBED_HIDDEN_CHANNELS, embed_weights_offset },
		{ "conv_b", EMBED_HIDDEN_CHANNELS, EMBED_OUTPUT_CHANNELS, embed_output_weights_offset },
	};
	for (const auto &conv : embed) {
		const uint64_t bias_offset = conv.offset + _align_up(conv.inputs, 16) * conv.outputs / 4;
		if (!_pack_weights(_find_tensor(p_reader, "embed", conv.name, "weight"), TZAReader::DATA_TYPE_FLOAT16, conv.inputs, conv.outputs, 1, packed, conv.offset * VEC4_SIZE) ||
				!_pack_floats(_find_tensor(p_reader, "embed", conv.name, "bias"), conv.outputs, packed, bias_offset * VEC4_SIZE)) {
			return ERR_INVALID_DATA;
		}
	}

	for (int i = 0; i < LAYER_COUNT; i++) {
		const LayerInfo &info = layer_infos[i];
		const PushConstant &push_constant = layers[i].push_constant;

		if (info.shader == SHADER_ADD) {
			// The shader has no scales, because both are always 1.
			for (const char *type : { "up_scale", "skip_scale" }) {
				char name[32];
				const int length = snprintf(name, sizeof(name), "%s.%s", info.block, type);
				float scale = 0.0f;
				if (!_read_float(p_reader.find(Span<char>(name, length)), scale) || scale != 1.0f) {
					return ERR_INVALID_DATA;
				}
			}
			continue;
		}

		auto pack_convolution = [&](const char *p_name, int p_inputs, int p_outputs, int p_padded_outputs, int p_kernel_size, uint64_t p_weights_offset, uint64_t p_scale_offset) {
			return _pack_weights(_find_tensor(p_reader, info.block, p_name, "weight"), TZAReader::DATA_TYPE_INT8, p_inputs, p_outputs, p_kernel_size, packed, p_weights_offset * VEC4_SIZE) &&
					_pack_floats(_find_tensor(p_reader, info.block, p_name, "scale"), p_outputs, packed, p_scale_offset * VEC4_SIZE) &&
					_pack_floats(_find_tensor(p_reader, info.block, p_name, "bias"), p_outputs, packed, p_scale_offset * VEC4_SIZE + p_padded_outputs * sizeof(float));
		};
		int inputs = tensors[info.source].channels;
		if (info.hidden_name) {
			const int hidden_channels = layers[i].specialization.hidden_channels;
			if (!pack_convolution(info.hidden_name, inputs, hidden_channels, hidden_channels, 1, push_constant.hidden_weights_offset, push_constant.hidden_scale_offset)) {
				return ERR_INVALID_DATA;
			}
			inputs = hidden_channels;
		}
		if (!pack_convolution(info.output_name, inputs, tensors[info.destination].channels, layers[i].specialization.output_channels, info.shader == SHADER_CONV ? 3 : 1, push_constant.output_weights_offset, push_constant.output_scale_offset)) {
			return ERR_INVALID_DATA;
		}
		if (info.hidden_name && info.mode != MODE_FEATURES && !_read_float(_find_tensor(p_reader, info.block, info.output_name, "residual_scale"), result.layers[i].push_constant.residual_scale)) {
			return ERR_INVALID_DATA;
		}
	}

	*this = result;
	r_packed_weights = packed_weights;
	return OK;
}
