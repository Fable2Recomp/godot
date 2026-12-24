/**************************************************************************/
/*  test_oidn.cpp                                                         */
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

#include "tests/test_macros.h"

TEST_FORCE_LINK(test_oidn)

#ifdef RD_ENABLED

#include "core/math/math_funcs.h"
#include "servers/rendering/renderer_rd/effects/nn_arena.h"
#include "servers/rendering/renderer_rd/effects/oidn_weights.h"

#include <cstring>

namespace TestOIDN {

using namespace RendererRD;

constexpr double MIB = 1024.0 * 1024.0;

// The channel counts of the OIDN 2 networks.
constexpr int SMALL_CHANNELS[NNUNet::LAYER_COUNT] = { 32, 32, 32, 32, 32, 32, 32, 64, 64, 64, 64, 64, 32, 32, 32, 3 };
constexpr int BASE_CHANNELS[NNUNet::LAYER_COUNT] = { 32, 32, 48, 64, 80, 96, 96, 112, 112, 96, 96, 64, 64, 64, 32, 3 };

struct WeightsFile {
	const char *name;
	const int (&channels)[NNUNet::LAYER_COUNT];
};

// Files that aren't part of the build are skipped.
constexpr WeightsFile WEIGHTS_FILES[] = {
	{ "rt_hdr_calb_cnrm_small", SMALL_CHANNELS },
	{ "rt_hdr_calb_cnrm", BASE_CHANNELS },
	{ "rt_hdr_alb_nrm_small", SMALL_CHANNELS },
	{ "rt_hdr_alb_nrm", BASE_CHANNELS },
};

class TZAWriter {
	Vector<uint8_t> buffer;

public:
	template <typename T>
	void write(T p_value) {
		const int64_t offset = buffer.size();
		buffer.resize(offset + sizeof(T));
		memcpy(buffer.ptrw() + offset, &p_value, sizeof(T));
	}

	void write_string(const char *p_string) {
		for (const char *c = p_string; *c; c++) {
			write(*c);
		}
	}

	const Vector<uint8_t> &get_buffer() const { return buffer; }
};

struct TZAOptions {
	uint8_t version = 2;
	uint64_t table_offset = 16;
	uint32_t tensor_count = 1;
	uint16_t name_length = 1;
	uint32_t dimension = 2;
	char layout = 'x';
	char data_type = 'h';
	char compression = 0;
	uint64_t data_offset = 12;
	uint64_t data_size = 4;
};

// An archive with one tensor "t", which holds two half floats.
static Vector<uint8_t> make_tza(const TZAOptions &p_options) {
	TZAWriter writer;
	writer.write<uint16_t>(0x41D7);
	writer.write<uint8_t>(p_options.version);
	writer.write<uint8_t>(0);
	writer.write(p_options.table_offset);
	writer.write<uint16_t>(0x3C00);
	writer.write<uint16_t>(0x4000);

	writer.write(p_options.tensor_count);
	writer.write(p_options.name_length);
	writer.write_string("t");
	writer.write<uint8_t>(1);
	writer.write(p_options.dimension);
	writer.write(p_options.layout);
	writer.write(p_options.data_type);
	if (p_options.version >= 3) {
		writer.write(p_options.compression);
	}
	writer.write(p_options.data_offset);
	if (p_options.version >= 3) {
		writer.write(p_options.data_size);
	}
	return writer.get_buffer();
}

static Error parse_tza(const TZAOptions &p_options) {
	const Vector<uint8_t> buffer = make_tza(p_options);
	TZAReader reader;
	return reader.parse(buffer.span());
}

TEST_CASE("[OIDN] TZA parsing") {
	for (uint8_t version = 2; version <= 3; version++) {
		CAPTURE(version);
		TZAOptions options;
		options.version = version;
		const Vector<uint8_t> buffer = make_tza(options);

		TZAReader reader;
		REQUIRE(reader.parse(buffer.span()) == OK);
		CHECK(reader.get_version() == version);
		CHECK(reader.get_tensors().size() == 1);
		CHECK(reader.find("missing") == nullptr);
		const TZAReader::Tensor *tensor = reader.find("t");
		REQUIRE(tensor != nullptr);
		CHECK(tensor->data_type == TZAReader::DATA_TYPE_FLOAT16);
		CHECK(tensor->dimension_count == 1);
		CHECK(tensor->dimensions[0] == 2);
		CHECK(tensor->data.ptr() == buffer.ptr() + 12);
		CHECK(tensor->data.size() == 4);

		for (int64_t size = 0; size < buffer.size(); size++) {
			CAPTURE(size);
			CHECK(reader.parse(Span<uint8_t>(buffer.ptr(), size)) != OK);
			CHECK(reader.get_tensors().is_empty());
		}
	}
}

TEST_CASE("[OIDN] TZA parsing rejects corrupted archives") {
	TZAOptions options;
	REQUIRE(parse_tza(options) == OK);

	SUBCASE("Version") {
		options.version = 4;
		CHECK(parse_tza(options) == ERR_FILE_UNRECOGNIZED);
	}
	SUBCASE("Table offset") {
		for (uint64_t offset : { uint64_t(1000), uint64_t(INT64_MAX), UINT64_MAX, UINT64_MAX - 3 }) {
			options.table_offset = offset;
			CHECK(parse_tza(options) == ERR_FILE_CORRUPT);
		}
	}
	SUBCASE("Tensor count") {
		options.tensor_count = UINT32_MAX;
		CHECK(parse_tza(options) == ERR_FILE_CORRUPT);
	}
	SUBCASE("Name length") {
		options.name_length = UINT16_MAX;
		CHECK(parse_tza(options) == ERR_FILE_CORRUPT);
	}
	SUBCASE("Dimension") {
		for (uint32_t dimension : { uint32_t(0), uint32_t(1000), uint32_t(INT32_MAX), UINT32_MAX }) {
			options.dimension = dimension;
			CHECK(parse_tza(options) == ERR_FILE_CORRUPT);
		}
	}
	SUBCASE("Layout") {
		options.layout = 'y';
		CHECK(parse_tza(options) == ERR_FILE_CORRUPT);
	}
	SUBCASE("Data type") {
		options.data_type = 'q';
		CHECK(parse_tza(options) == ERR_FILE_CORRUPT);
		options.data_type = 'b'; // Only in version 3.
		CHECK(parse_tza(options) == ERR_FILE_CORRUPT);
	}
	SUBCASE("Data offset") {
		for (uint64_t offset : { uint64_t(1000), uint64_t(INT64_MAX), UINT64_MAX, UINT64_MAX - 3 }) {
			options.data_offset = offset;
			CHECK(parse_tza(options) == ERR_FILE_CORRUPT);
		}
	}
	SUBCASE("Compression and data size") {
		options.version = 3;
		REQUIRE(parse_tza(options) == OK);
		options.compression = 'z';
		CHECK(parse_tza(options) == ERR_FILE_CORRUPT);
		options.compression = 0;
		options.data_size = 5;
		CHECK(parse_tza(options) == ERR_FILE_CORRUPT);
	}
}

TEST_CASE("[OIDN] Built-in weights") {
	CHECK_FALSE(OIDNWeights::has_builtin("missing"));
	CHECK(OIDNWeights::get_builtin("missing").is_empty());

	for (const WeightsFile &file : WEIGHTS_FILES) {
		if (!OIDNWeights::has_builtin(file.name)) {
			continue;
		}
		CAPTURE(file.name);

		const Vector<uint8_t> buffer = OIDNWeights::get_builtin(file.name);
		TZAReader reader;
		REQUIRE(reader.parse(buffer.span()) == OK);
		CHECK(reader.get_version() == 2);
		CHECK(reader.get_tensors().size() == 2 * NNUNet::LAYER_COUNT);

		NNUNet unet;
		REQUIRE(OIDNWeights::setup_unet(reader, unet) == OK);
		CHECK(unet.get_input().channels == 9);
		for (int i = 0; i < NNUNet::LAYER_COUNT; i++) {
			CHECK(unet.get_layer(i).output_channels == file.channels[i]);
		}

		Vector<uint8_t> packed;
		REQUIRE(OIDNWeights::pack_unet(reader, unet, packed) == OK);
		CHECK(uint64_t(packed.size()) == unet.get_weights_size());

		// dec_conv1a, whose input is the upsampled tensor, then the 9 channel network input padded to 16.
		const int layer_index = 13;
		const NNUNet::Layer &layer = unet.get_layer(layer_index);
		const TZAReader::Tensor *weight = reader.find("dec_conv1a.weight");
		const TZAReader::Tensor *bias = reader.find("dec_conv1a.bias");
		REQUIRE(weight != nullptr);
		REQUIRE(bias != nullptr);
		const int padded_inputs = layer.specialization.source_a_channels + layer.specialization.source_b_channels;
		CHECK(padded_inputs == layer.input_channels + 7);

		int mismatches = 0;
		for (int o = 0; o < layer.output_channels; o++) {
			for (int c = 0; c < padded_inputs; c++) {
				for (int k = 0; k < 9; k++) {
					uint16_t expected = 0;
					if (c < layer.input_channels) {
						memcpy(&expected, weight->data.ptr() + ((o * layer.input_channels + c) * 9 + k) * 2, 2);
					}
					uint16_t value = 0;
					const int64_t offset = layer.push_constant.weights_offset + ((o / 16 * 9 + k) * padded_inputs + c) * 16 + o % 16;
					memcpy(&value, packed.ptr() + offset * 2, 2);
					mismatches += value != expected;
				}
			}
			const int64_t offset = layer.push_constant.bias_offset + o / 16 * 256 + o % 16;
			mismatches += memcmp(packed.ptr() + offset * 2, bias->data.ptr() + o * 2, 2) != 0;
		}
		CHECK(mismatches == 0);

		// A network of another shape must not be packed.
		int channels[NNUNet::LAYER_COUNT];
		memcpy(channels, file.channels, sizeof(channels));
		channels[4] += 16;
		NNUNet other;
		REQUIRE(other.set_channels(9, channels) == OK);
		CHECK(OIDNWeights::pack_unet(reader, other, packed) == ERR_INVALID_DATA);
	}
}

TEST_CASE("[OIDN] Networks with missing tensors are rejected") {
	const Vector<uint8_t> buffer = make_tza(TZAOptions());
	TZAReader reader;
	REQUIRE(reader.parse(buffer.span()) == OK);
	NNUNet unet;
	CHECK(OIDNWeights::setup_unet(reader, unet) == ERR_INVALID_DATA);
	CHECK(unet.get_weight_count() == 0);
}

TEST_CASE("[OIDN] Arena size") {
	NNUNet unet;
	REQUIRE(unet.set_channels(9, SMALL_CHANNELS) == OK);
	REQUIRE(unet.set_size(Size2i(1920, 1088)) == OK);
	CHECK(unet.get_arena_size() / MIB == doctest::Approx(255.1).epsilon(0.01));
	CHECK(unet.get_weights_size() / MIB == doctest::Approx(0.64).epsilon(0.01));

	REQUIRE(unet.set_channels(9, BASE_CHANNELS) == OK);
	REQUIRE(unet.set_size(Size2i(1920, 1088)) == OK);
	CHECK(unet.get_arena_size() / MIB == doctest::Approx(382.7).epsilon(0.01));
	CHECK(unet.get_weights_size() / MIB == doctest::Approx(1.80).epsilon(0.01));
}

TEST_CASE("[OIDN] Arena layout") {
	for (const WeightsFile &file : WEIGHTS_FILES) {
		for (const Size2i &size : { Size2i(1, 1), Size2i(256, 144), Size2i(333, 203), Size2i(1920, 1080), Size2i(3840, 2160) }) {
			for (bool aliasing : { true, false }) {
				CAPTURE(size.x);
				CAPTURE(size.y);
				CAPTURE(aliasing);
				NNUNet unet;
				REQUIRE(unet.set_channels(9, file.channels) == OK);
				REQUIRE(unet.set_size(size, aliasing) == OK);

				const Size2i padded_size = unet.get_padded_size();
				CHECK(padded_size.x % 16 == 0);
				CHECK(padded_size.y % 16 == 0);
				CHECK((padded_size.x >= size.x && padded_size.x < size.x + 16));
				CHECK((padded_size.y >= size.y && padded_size.y < size.y + 16));

				for (int i = 0; i < NNUNet::TENSOR_COUNT; i++) {
					const NNUNet::Tensor &a = unet.get_tensor(i);
					const uint64_t pixel_size = a.padded_channels / 4;
					CHECK(a.size == Size2i(padded_size.x >> a.level, padded_size.y >> a.level));
					CHECK(a.pixel_offset == a.arena_offset + pixel_size);
					CHECK(a.pixel_offset + uint64_t(a.size.x + 1) * a.size.y * pixel_size <= uint64_t(a.arena_offset) + a.arena_size);
					CHECK((uint64_t(a.arena_offset) + a.arena_size) * 8 <= unet.get_arena_size());

					for (int j = 0; j < i; j++) {
						const NNUNet::Tensor &b = unet.get_tensor(j);
						const bool alive_together = a.first_layer <= b.last_layer && b.first_layer <= a.last_layer;
						const bool overlap = a.arena_offset < b.arena_offset + b.arena_size && b.arena_offset < a.arena_offset + a.arena_size;
						CHECK_FALSE((overlap && (alive_together || !aliasing)));
					}
				}
			}
		}
	}
}

TEST_CASE("[OIDN] Network graph") {
	NNUNet unet;
	REQUIRE(unet.set_channels(9, BASE_CHANNELS) == OK);
	REQUIRE(unet.set_size(Size2i(333, 203)) == OK);

	for (int i = 0; i < NNUNet::LAYER_COUNT; i++) {
		CAPTURE(i);
		const NNUNet::LayerInfo &info = NNUNet::get_layer_info(i);
		const NNUNet::Layer &layer = unet.get_layer(i);
		const NNUNet::Tensor &source_a = unet.get_tensor(info.source_a);
		const NNUNet::Tensor &destination = unet.get_tensor(i + 1);
		const Size2i size(layer.push_constant.width, layer.push_constant.height);

		CHECK((info.source_a <= i && info.source_b <= i));
		CHECK((source_a.first_layer <= i && source_a.last_layer >= i));
		CHECK(source_a.size * (info.mode == NNUNet::MODE_UPSAMPLE ? 2 : 1) == size);
		CHECK(destination.size * (info.mode == NNUNet::MODE_MAX_POOL ? 2 : 1) == size);
		CHECK(uint32_t(layer.push_constant.source_a_offset) == source_a.pixel_offset);
		CHECK(uint32_t(layer.push_constant.destination_offset) == destination.pixel_offset);
		if (info.source_b >= 0) {
			const NNUNet::Tensor &source_b = unet.get_tensor(info.source_b);
			CHECK((source_b.first_layer <= i && source_b.last_layer >= i));
			CHECK(source_b.size == size);
			CHECK(uint32_t(layer.push_constant.source_b_offset) == source_b.pixel_offset);
		}
	}
	CHECK(unet.get_input().last_layer == 13);
	CHECK(unet.get_output().channels == 3);

	// 336x208 at the first level, 42x26 at the level of dec_conv4a.
	CHECK(unet.get_portable_dispatch(0) == Vector3i(21, 26, 2));
	CHECK(unet.get_portable_dispatch(7) == Vector3i(3, 4, 7));
	CHECK(unet.get_coopmat_dispatch(0, 16) == Vector3i(21, 208, 1));
	CHECK(unet.get_coopmat_dispatch(1, 16) == Vector3i(21, 104, 1));
	CHECK(unet.get_coopmat_dispatch(7, 16) == Vector3i(4, 26, 1));
	CHECK(unet.can_use_coopmat(16));
	REQUIRE(unet.set_size(Size2i(240, 1000)) == OK);
	CHECK_FALSE(unet.can_use_coopmat(16));
	CHECK(unet.can_use_coopmat(8));
}

TEST_CASE("[OIDN] Network limits") {
	NNUNet unet;
	CHECK(unet.set_channels(0, SMALL_CHANNELS) == ERR_INVALID_PARAMETER);
	CHECK(unet.set_channels(NNUNet::MAX_CHANNELS + 1, SMALL_CHANNELS) == ERR_INVALID_PARAMETER);
	ERR_PRINT_OFF;
	CHECK(unet.set_size(Size2i(256, 256)) == ERR_UNCONFIGURED);
	ERR_PRINT_ON;

	REQUIRE(unet.set_channels(9, BASE_CHANNELS) == OK);
	CHECK(unet.set_size(Size2i(0, 256)) == ERR_INVALID_PARAMETER);
	CHECK(unet.set_size(Size2i(256, NNUNet::MAX_SIZE + 1)) == ERR_INVALID_PARAMETER);
	CHECK(unet.set_size(Size2i(NNUNet::MAX_SIZE, NNUNet::MAX_SIZE)) == ERR_OUT_OF_MEMORY);
	CHECK(unet.get_arena_size() == 0);

	// A failed call must not mix the new sizes with the old offsets.
	REQUIRE(unet.set_size(Size2i(256, 256)) == OK);
	CHECK(unet.set_size(Size2i(NNUNet::MAX_SIZE, NNUNet::MAX_SIZE)) == ERR_OUT_OF_MEMORY);
	CHECK(unet.get_arena_size() == 0);
	CHECK(unet.get_padded_size() == Size2i());
	CHECK(unet.get_input().size == Size2i(256, 256));
}

// The transfer function of the networks, as in oidn_color_inc.glsl.
// Derived from Intel Open Image Denoise 2.5.1 (core/color.h), changed to use Godot's math functions.
// Copyright 2018 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
static float pu_forward(float p_value) {
	if (p_value <= 1.57945760e-06f) {
		return 1.41283765e+03f * p_value;
	} else if (p_value <= 3.22087631e-02f) {
		return 1.64593172e+00f * Math::pow(p_value, 4.31384981e-01f) - 2.94139609e-03f;
	}
	return 1.92653254e-01f * Math::log(p_value + 6.26026094e-03f) + 9.98620152e-01f;
}

static float pu_inverse(float p_value) {
	if (p_value <= 2.23151711e-03f) {
		return p_value / 1.41283765e+03f;
	} else if (p_value <= 3.70974749e-01f) {
		return Math::pow((p_value + 2.94139609e-03f) / 1.64593172e+00f, 1.0f / 4.31384981e-01f);
	}
	return Math::exp((p_value - 9.98620152e-01f) / 1.92653254e-01f) - 6.26026094e-03f;
}

TEST_CASE("[OIDN] PU transfer function round trip") {
	float max_error = 0.0f;
	float previous = 0.0f;
	bool increasing = true;
	for (float value = 1e-8f; value <= 65504.0f; value *= 1.01f) {
		const float encoded = pu_forward(value);
		increasing = increasing && encoded > previous;
		previous = encoded;
		max_error = MAX(max_error, Math::abs(pu_inverse(encoded) - value) / value);
	}
	CHECK(increasing);
	CHECK(max_error < 1e-5f);
	CHECK(pu_inverse(pu_forward(0.0f)) == 0.0f);
}

} // namespace TestOIDN

#endif // RD_ENABLED
