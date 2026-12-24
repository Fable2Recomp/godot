/**************************************************************************/
/*  test_oidn3.cpp                                                        */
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

TEST_FORCE_LINK(test_oidn3)

#ifdef RD_ENABLED

#include "core/math/math_funcs.h"
#include "servers/rendering/renderer_rd/effects/oidn3_unet.h"

#include <cstring>

namespace TestOIDN3 {

using namespace RendererRD;

constexpr const char *WEIGHTS_FILE = "rtvtdu_col_dsalb_nrm_rgh_z_mvzb_i8";

TEST_CASE("[OIDN3] Arena layout") {
	for (const Size2i &size : { Size2i(1, 1), Size2i(64, 64), Size2i(333, 203), Size2i(480, 272), Size2i(1920, 1080), Size2i(2560, 1440), Size2i(3840, 2160) }) {
		for (bool aliasing : { true, false }) {
			CAPTURE(size.x);
			CAPTURE(size.y);
			CAPTURE(aliasing);
			OIDN3UNet unet;
			REQUIRE(unet.set_size(size, aliasing) == OK);

			const Size2i padded_size = unet.get_padded_size();
			CHECK(padded_size.x % 32 == 0);
			CHECK(padded_size.y % 32 == 0);
			CHECK((padded_size.x >= size.x && padded_size.x < MAX(size.x + 32, 65)));
			CHECK((padded_size.y >= size.y && padded_size.y < size.y + 32));

			for (int i = 0; i < OIDN3UNet::TENSOR_COUNT; i++) {
				CAPTURE(i);
				const OIDN3UNet::Tensor &a = unet.get_tensor(i);
				const uint64_t pixel_size = a.channels / 4;
				uint64_t end = uint64_t(a.pixel_offset) + uint64_t(a.size.x) * a.size.y * pixel_size;
				if (OIDN3UNet::is_activation(i)) {
					// The shaders also read up to 16 pixels past the last row and one before the tensor.
					CHECK(a.pixel_offset == a.arena_offset + pixel_size);
					end = uint64_t(a.pixel_offset) + (uint64_t(a.size.x + 1) * a.size.y + 16) * pixel_size;
				} else {
					CHECK(a.pixel_offset == a.arena_offset);
				}
				CHECK(a.arena_offset % 32 == 0);
				CHECK(end <= uint64_t(a.arena_offset) + a.arena_size);
				CHECK((uint64_t(a.arena_offset) + a.arena_size) * 8 <= unet.get_arena_size());

				for (int j = 0; j < i; j++) {
					const OIDN3UNet::Tensor &b = unet.get_tensor(j);
					const bool alive_together = a.first_step <= b.last_step && b.first_step <= a.last_step;
					const bool overlap = a.arena_offset < b.arena_offset + b.arena_size && b.arena_offset < a.arena_offset + a.arena_size;
					CHECK_FALSE((overlap && (alive_together || !aliasing)));
				}
			}
		}
	}
}

TEST_CASE("[OIDN3] Arena size") {
	OIDN3UNet unet;
	REQUIRE(unet.set_size(Size2i(1920, 1080)) == OK);
	CHECK(unet.get_padded_size() == Size2i(1920, 1088));
	CHECK(unet.get_arena_size() / (1024.0 * 1024.0) == doctest::Approx(273.7).epsilon(0.01));
	CHECK(unet.get_weights_size() / (1024.0 * 1024.0) == doctest::Approx(3.44).epsilon(0.01));
}

TEST_CASE("[OIDN3] Network graph") {
	OIDN3UNet unet;
	REQUIRE(unet.set_size(Size2i(320, 160)) == OK);

	for (int i = 0; i < OIDN3UNet::LAYER_COUNT; i++) {
		CAPTURE(i);
		const OIDN3UNet::LayerInfo &info = OIDN3UNet::get_layer_info(i);
		const OIDN3UNet::Layer &layer = unet.get_layer(i);
		const OIDN3UNet::Tensor &source = unet.get_tensor(info.source);
		const OIDN3UNet::Tensor &destination = unet.get_tensor(info.destination);
		const int step = OIDN3UNet::STEP_FIRST_LAYER + i;
		CHECK((source.first_step < step && source.last_step >= step));
		CHECK((destination.first_step <= step && destination.last_step >= step));

		if (info.shader == OIDN3UNet::SHADER_ADD) {
			CHECK(destination.first_step < step);
			CHECK(source.channels == destination.channels);
			CHECK(source.size * 2 == destination.size);
			CHECK(Size2i(layer.add_push_constant.width, layer.add_push_constant.height) == destination.size);
			CHECK(uint32_t(layer.add_push_constant.source_offset) == source.pixel_offset);
			CHECK(uint32_t(layer.add_push_constant.destination_offset) == destination.pixel_offset);
			CHECK(layer.add_push_constant.channel_groups * 4 == source.channels);
			continue;
		}
		CHECK(destination.first_step == step);
		CHECK(source.size == destination.size * (info.mode == OIDN3UNet::MODE_POOL ? 2 : 1));
		CHECK(Size2i(layer.push_constant.width, layer.push_constant.height) == source.size);
		CHECK(uint32_t(layer.push_constant.source_offset) == source.pixel_offset);
		CHECK(uint32_t(layer.push_constant.destination_offset) == destination.pixel_offset);
		CHECK(layer.specialization.input_channels == source.channels);
		CHECK(layer.specialization.input_channels % 16 == 0);
		CHECK(layer.specialization.output_channels % 16 == 0);
		CHECK((layer.specialization.output_channels >= destination.channels && layer.specialization.output_channels < destination.channels + 16));
	}

	const int feature_channels[] = { 120, 56, 56, 56, 36 };
	for (int i = 0; i < OIDN3UNet::PYRAMID_LEVEL_COUNT; i++) {
		CAPTURE(i);
		const OIDN3UNet::Tensor &features = unet.get_tensor(OIDN3UNet::TENSOR_FEATURES_0 + i);
		CHECK(features.channels == feature_channels[i]);
		CHECK(features.size * 2 == unet.get_tensor(OIDN3UNet::TENSOR_PYRAMID_0 + i).size);
		CHECK(features.last_step == OIDN3UNet::STEP_FILTER_0 - i);
	}

	// 160x80 at the first level, 10x5 at the last one.
	CHECK(unet.get_dispatch(0, 16) == Vector3i(10, 40, 2)); // 96 channels.
	CHECK(unet.get_dispatch(1, 16) == Vector3i(20, 40, 1)); // Pooled.
	CHECK(unet.get_dispatch(8, 16) == Vector3i(1, 3, 3)); // 192 channels.
	CHECK(unet.get_dispatch(10, 16) == Vector3i(1, 5, 1));
	CHECK(unet.get_dispatch(10, 8) == Vector3i(2, 5, 1));
	CHECK(unet.get_dispatch(23, 16) == Vector3i(20, 10, 1)); // Skip connection.
}

TEST_CASE("[OIDN3] Network limits") {
	OIDN3UNet unet;
	CHECK(unet.set_size(Size2i(0, 256)) == ERR_INVALID_PARAMETER);
	CHECK(unet.set_size(Size2i(256, OIDN3UNet::MAX_SIZE + 1)) == ERR_INVALID_PARAMETER);

	// A failed call must not leave a usable size behind.
	REQUIRE(unet.set_size(Size2i(256, 256)) == OK);
	CHECK(unet.set_size(Size2i(OIDN3UNet::MAX_SIZE, OIDN3UNet::MAX_SIZE)) == ERR_OUT_OF_MEMORY);
	CHECK(unet.get_arena_size() == 0);
	CHECK(unet.get_padded_size() == Size2i());

	// At this size the shaders would overflow 32 bit integers inside of the largest tensor.
	CHECK(unet.set_size(Size2i(8192, 8192)) == ERR_OUT_OF_MEMORY);
	REQUIRE(unet.set_size(Size2i(5120, 2880)) == OK);
	CHECK(unet.get_arena_size() < uint64_t(1) << 32);
}

static float read_packed_float(const Vector<uint8_t> &p_packed, int64_t p_offset, int p_index) {
	float value;
	memcpy(&value, p_packed.ptr() + p_offset * 8 + p_index * 4, 4);
	return value;
}

static float read_packed_half(const Vector<uint8_t> &p_packed, int64_t p_offset, int p_index) {
	uint16_t value;
	memcpy(&value, p_packed.ptr() + p_offset * 8 + p_index * 2, 2);
	return Math::half_to_float(value);
}

TEST_CASE("[OIDN3] Weights") {
	// Not every build has them.
	if (!OIDNWeights::has_builtin(WEIGHTS_FILE)) {
		return;
	}
	Vector<uint8_t> buffer = OIDNWeights::get_builtin(WEIGHTS_FILE);
	TZAReader reader;
	REQUIRE(reader.parse(buffer.span()) == OK);
	CHECK(reader.get_version() == 3);

	OIDN3UNet unet;
	Vector<uint8_t> packed;
	REQUIRE(unet.load(reader, packed) == OK);
	CHECK(uint64_t(packed.size()) == unet.get_weights_size());
	CHECK(unet.get_accumulation_scale() == 0.96875f);
	CHECK(unet.get_disocclusion_threshold() == doctest::Approx(0.0125));
	CHECK(unet.get_layer(1).push_constant.residual_scale == doctest::Approx(0.8749276));

	SUBCASE("Layout") {
		// The first 3x3 convolution of the last block, with 128 inputs and outputs.
		const OIDN3UNet::PushConstant &conv = unet.get_layer(24).push_constant;
		const TZAReader::Tensor *weight = reader.find(Span<char>("dec0.spat_conv.weight", 21));
		REQUIRE(weight != nullptr);
		int mismatches = 0;
		for (int o = 0; o < 128; o++) {
			for (int i = 0; i < 128; i++) {
				for (int k = 0; k < 9; k++) {
					const float expected = int8_t(weight->data[(o * 128 + i) * 9 + k]);
					mismatches += read_packed_half(packed, conv.output_weights_offset, ((o / 16 * 9 + k) * 128 + i) * 16 + o % 16) != expected;
				}
			}
		}
		CHECK(mismatches == 0);

		// The last feature head has 120 outputs padded to 128.
		const OIDN3UNet::PushConstant &head = unet.get_layer(25).push_constant;
		const TZAReader::Tensor *scale = reader.find(Span<char>("dec0.fe_conv.scale", 18));
		const TZAReader::Tensor *bias = reader.find(Span<char>("dec0.fe_conv.bias", 17));
		REQUIRE((scale != nullptr && bias != nullptr));
		for (int o = 0; o < 128; o++) {
			float expected[2] = {};
			if (o < 120) {
				memcpy(&expected[0], scale->data.ptr() + o * 4, 4);
				memcpy(&expected[1], bias->data.ptr() + o * 4, 4);
			}
			mismatches += read_packed_float(packed, head.output_scale_offset, o) != expected[0];
			mismatches += read_packed_float(packed, head.output_scale_offset, 128 + o) != expected[1];
		}
		CHECK(mismatches == 0);

		// The embed pass has 26 inputs padded to 32.
		weight = reader.find(Span<char>("embed.conv_a.weight", 19));
		REQUIRE(weight != nullptr);
		for (int o = 0; o < 64; o++) {
			for (int i = 0; i < 32; i++) {
				uint16_t expected = 0;
				if (i < 26) {
					memcpy(&expected, weight->data.ptr() + (o * 26 + i) * 2, 2);
				}
				mismatches += read_packed_half(packed, unet.get_embed_weights_offset(), (o / 16 * 32 + i) * 16 + o % 16) != Math::half_to_float(expected);
			}
		}
		CHECK(mismatches == 0);
	}

	SUBCASE("Other networks are rejected") {
		// Rename each tensor in turn.
		for (const TZAReader::Tensor &tensor : reader.get_tensors()) {
			uint8_t *name = buffer.ptrw() + (reinterpret_cast<const uint8_t *>(tensor.name.ptr()) - buffer.ptr());
			name[0] ^= 1;
			OIDN3UNet other;
			Vector<uint8_t> other_packed;
			CHECK(other.load(reader, other_packed) == ERR_INVALID_DATA);
			CHECK(other_packed.is_empty());
			name[0] ^= 1;
		}
	}
}

} // namespace TestOIDN3

#endif // RD_ENABLED
