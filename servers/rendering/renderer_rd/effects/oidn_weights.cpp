/**************************************************************************/
/*  oidn_weights.cpp                                                      */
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

// The TZA parser is derived from Intel Open Image Denoise 2.5.1 and 3.0.0-alpha (core/tza.cpp).
// Copyright 2018 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
// Changed for Godot, see the header.

#include "oidn_weights.h"

#ifdef OIDN_WEIGHTS_ENABLED
#include "servers/rendering/renderer_rd/effects/oidn_weights.gen.h"
#endif

#include "core/error/error_macros.h"
#include "core/io/compression.h"

#include <cstring>

using namespace RendererRD;

// Reads a value and advances the offset, which is always inside the buffer.
template <typename T>
static bool _tza_read(Span<uint8_t> p_buffer, uint64_t &r_offset, T &r_value) {
	if (sizeof(T) > p_buffer.size() - r_offset) {
		return false;
	}
	memcpy(&r_value, p_buffer.ptr() + r_offset, sizeof(T));
	r_offset += sizeof(T);
	return true;
}

Error TZAReader::parse(Span<uint8_t> p_buffer) {
	const Error err = _parse(p_buffer);
	if (err != OK) {
		tensors.clear();
		version = 0;
	}
	return err;
}

Error TZAReader::_parse(Span<uint8_t> p_buffer) {
	tensors.clear();
	uint64_t offset = 0;

	uint16_t magic = 0;
	uint8_t major_version = 0;
	uint8_t minor_version = 0;
	uint64_t table_offset = 0;
	if (!_tza_read(p_buffer, offset, magic) || magic != 0x41D7) {
		return ERR_FILE_UNRECOGNIZED;
	}
	if (!_tza_read(p_buffer, offset, major_version) || !_tza_read(p_buffer, offset, minor_version) || !_tza_read(p_buffer, offset, table_offset)) {
		return ERR_FILE_CORRUPT;
	}
	if (major_version != 2 && major_version != 3) {
		return ERR_FILE_UNRECOGNIZED;
	}
	version = major_version;

	// Checked before use, because a large offset could wrap around.
	if (table_offset > p_buffer.size()) {
		return ERR_FILE_CORRUPT;
	}
	offset = table_offset;

	// The count isn't used to reserve memory, since it can't be trusted. Every entry takes some bytes of the file.
	uint32_t tensor_count = 0;
	if (!_tza_read(p_buffer, offset, tensor_count)) {
		return ERR_FILE_CORRUPT;
	}

	for (uint32_t i = 0; i < tensor_count; i++) {
		Tensor tensor;

		uint16_t name_length = 0;
		if (!_tza_read(p_buffer, offset, name_length) || name_length > p_buffer.size() - offset) {
			return ERR_FILE_CORRUPT;
		}
		tensor.name = Span<char>(reinterpret_cast<const char *>(p_buffer.ptr() + offset), name_length);
		offset += name_length;

		uint8_t dimension_count = 0;
		if (!_tza_read(p_buffer, offset, dimension_count) || (dimension_count != 1 && dimension_count != 4)) {
			return ERR_FILE_CORRUPT;
		}
		tensor.dimension_count = dimension_count;

		uint64_t element_count = 1;
		for (int j = 0; j < dimension_count; j++) {
			uint32_t dimension = 0;
			if (!_tza_read(p_buffer, offset, dimension) || dimension == 0) {
				return ERR_FILE_CORRUPT;
			}
			// The elements take at least a byte each, so this can't reject a valid file. It also prevents overflows.
			if (dimension > INT32_MAX || dimension > p_buffer.size() / element_count) {
				return ERR_FILE_CORRUPT;
			}
			element_count *= dimension;
			tensor.dimensions[j] = dimension;
		}

		char layout[4] = {};
		for (int j = 0; j < dimension_count; j++) {
			if (!_tza_read(p_buffer, offset, layout[j])) {
				return ERR_FILE_CORRUPT;
			}
		}
		if (memcmp(layout, dimension_count == 1 ? "x" : "oihw", dimension_count) != 0) {
			return ERR_FILE_CORRUPT;
		}

		char data_type = 0;
		if (!_tza_read(p_buffer, offset, data_type)) {
			return ERR_FILE_CORRUPT;
		}
		uint64_t element_size = 1;
		if (data_type == 'f') {
			tensor.data_type = DATA_TYPE_FLOAT32;
			element_size = 4;
		} else if (data_type == 'h') {
			tensor.data_type = DATA_TYPE_FLOAT16;
			element_size = 2;
		} else if (data_type == 'b' && version >= 3) {
			tensor.data_type = DATA_TYPE_INT8;
		} else if (data_type == 'B' && version >= 3) {
			tensor.data_type = DATA_TYPE_UINT8;
		} else {
			return ERR_FILE_CORRUPT;
		}
		const uint64_t data_size = element_count * element_size;

		if (version >= 3) {
			// Compressed tensors are only used by the training tools.
			char compression = 0;
			if (!_tza_read(p_buffer, offset, compression) || compression != 0) {
				return ERR_FILE_CORRUPT;
			}
		}

		uint64_t data_offset = 0;
		if (!_tza_read(p_buffer, offset, data_offset) || data_offset > p_buffer.size() || data_size > p_buffer.size() - data_offset) {
			return ERR_FILE_CORRUPT;
		}
		if (version >= 3) {
			uint64_t stored_size = 0;
			if (!_tza_read(p_buffer, offset, stored_size) || stored_size != data_size) {
				return ERR_FILE_CORRUPT;
			}
		}
		tensor.data = Span<uint8_t>(p_buffer.ptr() + data_offset, data_size);

		tensors.push_back(tensor);
	}

	return OK;
}

const TZAReader::Tensor *TZAReader::find(Span<char> p_name) const {
	for (const Tensor &tensor : tensors) {
		if (tensor.name.size() == p_name.size() && memcmp(tensor.name.ptr(), p_name.ptr(), p_name.size()) == 0) {
			return &tensor;
		}
	}
	return nullptr;
}

#ifdef OIDN_WEIGHTS_ENABLED
static const _OIDNWeightsFile *_find_oidn_weights_file(const char *p_name) {
	for (const _OIDNWeightsFile &file : _oidn_weights_files) {
		if (strcmp(file.name, p_name) == 0) {
			return &file;
		}
	}
	return nullptr;
}
#endif

bool OIDNWeights::has_builtin(const char *p_name) {
#ifdef OIDN_WEIGHTS_ENABLED
	return _find_oidn_weights_file(p_name) != nullptr;
#else
	return false;
#endif
}

Vector<uint8_t> OIDNWeights::get_builtin(const char *p_name) {
	Vector<uint8_t> buffer;
#ifdef OIDN_WEIGHTS_ENABLED
	const _OIDNWeightsFile *file = _find_oidn_weights_file(p_name);
	if (file) {
		buffer.resize_uninitialized(file->uncompressed_size);
		const int64_t size = Compression::decompress(buffer.ptrw(), file->uncompressed_size, file->compressed, file->compressed_size, Compression::MODE_ZSTD);
		ERR_FAIL_COND_V(size != file->uncompressed_size, Vector<uint8_t>());
	}
#endif
	return buffer;
}

struct OIDNLayerTensors {
	const TZAReader::Tensor *weight = nullptr;
	const TZAReader::Tensor *bias = nullptr;
};

static bool _find_oidn_layer_tensors(const TZAReader &p_reader, int p_layer, OIDNLayerTensors &r_tensors) {
	const char *layer_name = NNUNet::get_layer_info(p_layer).name;
	const size_t length = strlen(layer_name);
	char name[32];
	CRASH_COND(length + sizeof(".weight") > sizeof(name));
	memcpy(name, layer_name, length);

	memcpy(name + length, ".weight", 7);
	r_tensors.weight = p_reader.find(Span<char>(name, length + 7));
	memcpy(name + length, ".bias", 5);
	r_tensors.bias = p_reader.find(Span<char>(name, length + 5));
	if (!r_tensors.weight || !r_tensors.bias) {
		return false;
	}

	const TZAReader::Tensor &weight = *r_tensors.weight;
	const TZAReader::Tensor &bias = *r_tensors.bias;
	return weight.data_type == TZAReader::DATA_TYPE_FLOAT16 && weight.dimension_count == 4 && weight.dimensions[2] == 3 && weight.dimensions[3] == 3 &&
			bias.data_type == TZAReader::DATA_TYPE_FLOAT16 && bias.dimension_count == 1 && bias.dimensions[0] == weight.dimensions[0];
}

Error OIDNWeights::setup_unet(const TZAReader &p_reader, NNUNet &r_unet) {
	int input_channels = 0;
	int output_channels[NNUNet::LAYER_COUNT];
	OIDNLayerTensors layer_tensors[NNUNet::LAYER_COUNT];
	for (int i = 0; i < NNUNet::LAYER_COUNT; i++) {
		if (!_find_oidn_layer_tensors(p_reader, i, layer_tensors[i])) {
			return ERR_INVALID_DATA;
		}
		output_channels[i] = layer_tensors[i].weight->dimensions[0];
	}
	input_channels = layer_tensors[0].weight->dimensions[1];

	NNUNet unet;
	const Error err = unet.set_channels(input_channels, output_channels);
	if (err != OK) {
		return ERR_INVALID_DATA;
	}
	for (int i = 0; i < NNUNet::LAYER_COUNT; i++) {
		if (layer_tensors[i].weight->dimensions[1] != unet.get_layer(i).input_channels) {
			return ERR_INVALID_DATA;
		}
	}

	r_unet = unet;
	return OK;
}

Error OIDNWeights::pack_unet(const TZAReader &p_reader, const NNUNet &p_unet, Vector<uint8_t> &r_packed) {
	ERR_FAIL_COND_V(p_unet.get_weight_count() == 0, ERR_UNCONFIGURED);

	Vector<uint8_t> packed;
	packed.resize_initialized(p_unet.get_weights_size());
	uint8_t *packed_ptr = packed.ptrw();

	for (int i = 0; i < NNUNet::LAYER_COUNT; i++) {
		const NNUNet::Layer &layer = p_unet.get_layer(i);
		OIDNLayerTensors layer_tensors;
		if (!_find_oidn_layer_tensors(p_reader, i, layer_tensors) ||
				layer_tensors.weight->dimensions[0] != layer.output_channels ||
				layer_tensors.weight->dimensions[1] != layer.input_channels) {
			return ERR_INVALID_DATA;
		}
		const uint8_t *weight_ptr = layer_tensors.weight->data.ptr();
		const uint8_t *bias_ptr = layer_tensors.bias->data.ptr();

		// Source A is padded, so the channels of source B move back by the padding.
		const int source_a_channels = p_unet.get_tensor(NNUNet::get_layer_info(i).source_a).channels;
		const int source_a_padding = layer.specialization.source_a_channels - source_a_channels;
		const uint64_t padded_inputs = layer.specialization.source_a_channels + layer.specialization.source_b_channels;

		for (int o = 0; o < layer.output_channels; o++) {
			for (int c = 0; c < layer.input_channels; c++) {
				const uint64_t padded_c = c < source_a_channels ? c : c + source_a_padding;
				for (int k = 0; k < 9; k++) {
					const uint64_t src = (uint64_t(o) * layer.input_channels + c) * 9 + k;
					const uint64_t dst = layer.push_constant.weights_offset + (((o / 16) * 9 + k) * padded_inputs + padded_c) * 16 + o % 16;
					memcpy(packed_ptr + dst * 2, weight_ptr + src * 2, 2);
				}
			}
			const uint64_t dst = layer.push_constant.bias_offset + (o / 16) * NNUNet::BIAS_BLOCK_SIZE + o % 16;
			memcpy(packed_ptr + dst * 2, bias_ptr + o * 2, 2);
		}
	}

	r_packed = packed;
	return OK;
}
