/**************************************************************************/
/*  oidn2_denoiser.cpp                                                    */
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

#include "oidn2_denoiser.h"

#include "core/config/project_settings.h"
#include "core/os/os.h"
#include "servers/rendering/renderer_rd/effects/oidn_weights.h"
#include "servers/rendering/renderer_rd/storage_rd/material_storage.h"
#include "servers/rendering/renderer_rd/storage_rd/render_scene_buffers_rd.h"
#include "servers/rendering/renderer_rd/uniform_set_cache_rd.h"
#include "servers/rendering/rendering_server_default.h" // IWYU pragma: keep. RENDER_TIMESTAMP macro uses RSG.

using namespace RendererRD;

#define RB_DATA_OIDN2 SNAME("oidn2")

static constexpr const char *network_names[OIDN2Denoiser::QUALITY_MAX] = { "rt_hdr_calb_cnrm_small", "rt_hdr_calb_cnrm" };
static constexpr int EXPOSURE_BIN_SIZE = 16;

bool OIDN2Denoiser::is_available() {
	return OIDNWeights::has_builtin(network_names[QUALITY_FAST]);
}

void OIDN2Denoiser::ViewportData::free_data() {
	for (RID *rid : { &exposure, &bins }) {
		if (rid->is_valid()) {
			RD::get_singleton()->free_rid(*rid);
			*rid = RID();
		}
	}
	size = Size2i();
	quality = -1;
	reset_exposure = true;
}

OIDN2Denoiser::ViewportData::~ViewportData() {
	free_data();
}

void OIDN2Denoiser::free_viewport_data(RenderSceneBuffersRD *p_render_buffers) {
	p_render_buffers->set_custom_data(RB_DATA_OIDN2, Ref<RenderBufferCustomDataRD>());
}

bool OIDN2Denoiser::_load_network(Quality p_quality) {
	Network &network = networks[p_quality];
	if (network.weights.is_valid()) {
		return true;
	}
	if (network.failed) {
		return false;
	}
	network.failed = true; // Until everything succeeded.

	const Vector<uint8_t> file = OIDNWeights::get_builtin(network_names[p_quality]);
	TZAReader reader;
	Vector<uint8_t> packed;
	ERR_FAIL_COND_V(reader.parse(file) != OK, false);
	ERR_FAIL_COND_V(OIDNWeights::setup_unet(reader, network.unet) != OK, false);
	ERR_FAIL_COND_V(OIDNWeights::pack_unet(reader, network.unet, packed) != OK, false);

	network.weights = RD::get_singleton()->storage_buffer_create(packed.size(), packed);
	ERR_FAIL_COND_V(network.weights.is_null(), false);
	RD::get_singleton()->set_resource_name(network.weights, String("OIDN Weights ") + network_names[p_quality]);
	network.failed = false;
	return true;
}

bool OIDN2Denoiser::_prepare_viewport(ViewportData *p_data, const Parameters &p_params) {
	const int padded_width = Math::division_round_up(p_params.size.x, NNUNet::SIZE_ALIGNMENT) * NNUNet::SIZE_ALIGNMENT;

	// While another quality compiles, keep using the previous one.
	int quality = -1;
	for (int candidate : { int(p_params.quality), p_data->quality }) {
		if (candidate >= 0 && _load_network(Quality(candidate)) && convolution.prepare(networks[candidate].unet, padded_width)) {
			quality = candidate;
			break;
		}
	}
	if (quality < 0) {
		return false;
	}

	if (p_data->quality != quality || p_data->size != p_params.size) {
		p_data->unet = networks[quality].unet;
		if (p_data->unet.set_size(p_params.size) != OK) {
			p_data->quality = -1; // The plan is unusable now.
			return false;
		}
		p_data->quality = quality;
	}

	if (p_data->size != p_params.size || p_data->exposure.is_null()) {
		const Size2i bin_count = (p_params.size + Size2i(EXPOSURE_BIN_SIZE - 1, EXPOSURE_BIN_SIZE - 1)) / EXPOSURE_BIN_SIZE;
		for (RID *rid : { &p_data->exposure, &p_data->bins }) {
			if (rid->is_valid()) {
				RD::get_singleton()->free_rid(*rid);
			}
		}
		p_data->exposure = RD::get_singleton()->storage_buffer_create(sizeof(float) * 2);
		p_data->bins = RD::get_singleton()->storage_buffer_create(sizeof(float) * bin_count.x * bin_count.y);
		p_data->reset_exposure = true;
		p_data->size = p_params.size;
	}
	return true;
}

bool OIDN2Denoiser::_prepare_arena(uint64_t p_size) {
	if (arena_size >= p_size) {
		return true;
	}

	const uint64_t frame = RSG::rasterizer->get_frame_number();
	if (arena.is_valid()) {
		RD::get_singleton()->free_rid(arena);
		arena = RID();
		arena_size = 0;
		arena_allocation_frame = frame + ARENA_REALLOCATION_FRAMES;
	}
	if (frame < arena_allocation_frame || p_size >= arena_failed_size) {
		return false;
	}

	if (p_size <= MIN(RD::get_singleton()->limit_get(RD::LIMIT_MAX_STORAGE_BUFFER_SIZE), uint64_t(UINT32_MAX))) {
		arena = RD::get_singleton()->storage_buffer_create(p_size);
	}
	if (arena.is_null()) {
		arena_failed_size = p_size;
		WARN_PRINT(vformat("The path traced image is not denoised. Open Image Denoise needs %s of video memory at this resolution, which this GPU can't provide.", String::humanize_size(p_size)));
		return false;
	}
	RD::get_singleton()->set_resource_name(arena, "OIDN Arena");
	arena_size = p_size;
	return true;
}

uint64_t OIDN2Denoiser::_get_multiplications(const NNUNet &p_unet, int p_first_layer, int p_layer_count) {
	uint64_t count = 0;
	for (int i = p_first_layer; i < p_first_layer + p_layer_count; i++) {
		const NNUNet::Layer &layer = p_unet.get_layer(i);
		const uint64_t input_channels = layer.specialization.source_a_channels + layer.specialization.source_b_channels;
		count += uint64_t(layer.push_constant.width) * layer.push_constant.height * 9 * input_channels * layer.specialization.output_channels;
	}
	return count;
}

// A GPU without cooperative matrices can take most of a second per frame, so estimate the time from two of the layers.
bool OIDN2Denoiser::_is_portable_allowed(const NNUNet &p_unet, RID p_weights) {
	if (GLOBAL_GET_CACHED(bool, "rendering/pathtracing/denoiser_allow_slow")) {
		return true;
	}

	RD *rd = RD::get_singleton();
	if (!speed_check_done) {
		const uint64_t captured_frame = rd->get_captured_timestamps_frame();
		if (captured_frame != speed_check_last_frame) {
			speed_check_last_frame = captured_frame;
			uint64_t begin = 0;
			for (uint32_t i = 0; i < rd->get_captured_timestamps_count(); i++) {
				const String name = rd->get_captured_timestamp_name(i);
				if (name == "OIDN Speed Check Begin") {
					begin = rd->get_captured_timestamp_gpu_time(i);
				} else if (name.begins_with("OIDN Speed Check End ") && begin > 0) {
					// The size may have changed since, so the name holds the amount of work.
					const uint64_t end = rd->get_captured_timestamp_gpu_time(i);
					const double speed = double(end - MIN(begin, end)) / MAX(name.get_slicec(' ', 4).to_int(), 1);
					if (speed > 0.0) {
						speed_check_best = speed_check_samples == 0 ? speed : MIN(speed_check_best, speed);
						speed_check_samples++;
					}
					break;
				}
			}
		}
		if (speed_check_samples >= SPEED_CHECK_SAMPLES || speed_check_frames >= SPEED_CHECK_MAX_FRAMES) {
			// Without any result, the device doesn't support timestamps. Zero then allows everything.
			portable_speed = speed_check_best;
			speed_check_done = true;
		} else {
			speed_check_frames++;
			rd->capture_timestamp("OIDN Speed Check Begin");
			RD::ComputeListID compute_list = rd->compute_list_begin();
			convolution.dispatch(compute_list, p_unet, arena, p_weights, SPEED_CHECK_FIRST_LAYER, SPEED_CHECK_LAYER_COUNT);
			rd->compute_list_end();
			rd->capture_timestamp("OIDN Speed Check End " + itos(_get_multiplications(p_unet, SPEED_CHECK_FIRST_LAYER, SPEED_CHECK_LAYER_COUNT)));
			return false;
		}
	}

	const double msec = portable_speed * _get_multiplications(p_unet) / 1000000.0;
	if (msec > PORTABLE_LIMIT_MSEC) {
		WARN_PRINT_ONCE(vformat("The path traced image is not denoised. Open Image Denoise would take about %d ms per frame on this GPU, which has no usable support for cooperative matrices. Enable the project setting \"rendering/pathtracing/denoiser_allow_slow\" to use it anyway.", int(msec)));
		return false;
	}
	return true;
}

void OIDN2Denoiser::update() {
	if (arena.is_valid() && OS::get_singleton()->get_ticks_usec() - last_used_usec > ARENA_UNUSED_USEC) {
		RD::get_singleton()->free_rid(arena);
		arena = RID();
		arena_size = 0;
	}
}

bool OIDN2Denoiser::denoise(RenderSceneBuffersRD *p_render_buffers, const Parameters &p_params) {
	ERR_FAIL_NULL_V(p_render_buffers, false);
	ERR_FAIL_INDEX_V(p_params.quality, QUALITY_MAX, false);

	Ref<ViewportData> data;
	if (p_render_buffers->has_custom_data(RB_DATA_OIDN2)) {
		data = p_render_buffers->get_custom_data(RB_DATA_OIDN2);
	} else {
		data.instantiate();
		p_render_buffers->set_custom_data(RB_DATA_OIDN2, data);
	}

	if (!_prepare_viewport(data.ptr(), p_params)) {
		return false;
	}
	const NNUNet &unet = data->unet;
	const RID weights = networks[data->quality].weights;
	const Size2i padded_size = unet.get_padded_size();

	if (!_prepare_arena(unet.get_arena_size())) {
		return false;
	}
	last_used_usec = OS::get_singleton()->get_ticks_usec();
	if (!convolution.uses_coopmat(padded_size.x) && !_is_portable_allowed(unet, weights)) {
		return false;
	}

	RD *rd = RD::get_singleton();
	UniformSetCacheRD *uniform_set_cache = UniformSetCacheRD::get_singleton();
	const RID sampler = MaterialStorage::get_singleton()->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_NEAREST, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED);
	auto sampled = [&](uint32_t p_binding, RID p_texture) {
		return RD::Uniform(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, p_binding, Vector<RID>({ sampler, p_texture }));
	};
	auto buffer = [](uint32_t p_binding, RID p_buffer) {
		return RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, p_binding, p_buffer);
	};

	rd->draw_command_begin_label("OIDN Denoise");

	RENDER_TIMESTAMP("OIDN Exposure");
	{
		const Size2i bin_count = (p_params.size + Size2i(EXPOSURE_BIN_SIZE - 1, EXPOSURE_BIN_SIZE - 1)) / EXPOSURE_BIN_SIZE;
		const int32_t bin_push_constant[4] = { p_params.size.x, p_params.size.y, bin_count.x, bin_count.y };
		struct {
			int32_t bin_count;
			float blend;
			uint32_t reset;
			uint32_t pad;
		} reduce_push_constant;
		reduce_push_constant.bin_count = bin_count.x * bin_count.y;
		reduce_push_constant.blend = Math::pow(0.95, RSG::rasterizer->get_frame_delta_time() * 60.0);
		reduce_push_constant.reset = data->reset_exposure ? 1 : 0;
		reduce_push_constant.pad = 0;
		data->reset_exposure = false;

		const RID bin_shader = shaders.autoexposure.version_get_shader(autoexposure_version, AUTOEXPOSURE_BIN);
		const RID reduce_shader = shaders.autoexposure.version_get_shader(autoexposure_version, AUTOEXPOSURE_REDUCE);

		RD::ComputeListID compute_list = rd->compute_list_begin();
		rd->compute_list_bind_compute_pipeline(compute_list, bin_pipeline);
		rd->compute_list_bind_uniform_set(compute_list, uniform_set_cache->get_cache(bin_shader, 0, sampled(0, p_params.color), buffer(1, data->bins)), 0);
		rd->compute_list_set_push_constant(compute_list, bin_push_constant, sizeof(bin_push_constant));
		rd->compute_list_dispatch(compute_list, bin_count.x, bin_count.y, 1);
		rd->compute_list_add_barrier(compute_list);

		rd->compute_list_bind_compute_pipeline(compute_list, reduce_pipeline);
		rd->compute_list_bind_uniform_set(compute_list, uniform_set_cache->get_cache(reduce_shader, 0, buffer(1, data->bins), buffer(2, data->exposure)), 0);
		rd->compute_list_set_push_constant(compute_list, &reduce_push_constant, sizeof(reduce_push_constant));
		rd->compute_list_dispatch(compute_list, 1, 1, 1);
		rd->compute_list_end();
	}

	RENDER_TIMESTAMP("OIDN Input");
	{
		const int32_t push_constant[8] = { p_params.size.x, p_params.size.y, padded_size.x, padded_size.y, int32_t(unet.get_input().pixel_offset), 0, 0, 0 };
		const RID shader = shaders.input.version_get_shader(input_version, 0);

		RD::ComputeListID compute_list = rd->compute_list_begin();
		rd->compute_list_bind_compute_pipeline(compute_list, input_pipeline);
		rd->compute_list_bind_uniform_set(compute_list, uniform_set_cache->get_cache(shader, 0, sampled(0, p_params.color), sampled(1, p_params.diffuse_albedo), sampled(2, p_params.specular_albedo), sampled(3, p_params.normal), buffer(4, data->exposure), buffer(5, arena)), 0);
		rd->compute_list_set_push_constant(compute_list, push_constant, sizeof(push_constant));
		// One more column, which holds the zero padding.
		rd->compute_list_dispatch_threads(compute_list, padded_size.x + 1, padded_size.y, 1);
		rd->compute_list_end();
	}

	RENDER_TIMESTAMP("OIDN Network");
	{
		RD::ComputeListID compute_list = rd->compute_list_begin();
		convolution.dispatch(compute_list, unet, arena, weights);
		rd->compute_list_end();
	}

	RENDER_TIMESTAMP("OIDN Output");
	{
		struct {
			int32_t size[2];
			int32_t offset;
			float alpha;
		} push_constant;
		push_constant.size[0] = p_params.size.x;
		push_constant.size[1] = p_params.size.y;
		push_constant.offset = unet.get_output().pixel_offset;
		push_constant.alpha = p_params.output_alpha;
		const RID shader = shaders.output.version_get_shader(output_version, 0);

		RD::ComputeListID compute_list = rd->compute_list_begin();
		rd->compute_list_bind_compute_pipeline(compute_list, output_pipeline);
		for (const RID &output : p_params.outputs) {
			rd->compute_list_bind_uniform_set(compute_list, uniform_set_cache->get_cache(shader, 0, buffer(0, arena), buffer(1, data->exposure), sampled(2, p_params.color), sampled(3, p_params.diffuse_albedo), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 4, output)), 0);
			rd->compute_list_set_push_constant(compute_list, &push_constant, sizeof(push_constant));
			rd->compute_list_dispatch_threads(compute_list, p_params.size.x, p_params.size.y, 1);
		}
		rd->compute_list_end();
	}

	rd->draw_command_end_label();
	return true;
}

OIDN2Denoiser::OIDN2Denoiser() {
	RD *rd = RD::get_singleton();
	const Vector<String> tensor_modes = { rd->has_feature(RD::SUPPORTS_HALF_FLOAT) ? "" : "\n#define NN_PACKED_HALF\n" };

	shaders.autoexposure.initialize(Vector<String>({ "\n#define MODE_BIN\n", "\n#define MODE_REDUCE\n" }));
	autoexposure_version = shaders.autoexposure.version_create();
	bin_pipeline = rd->compute_pipeline_create(shaders.autoexposure.version_get_shader(autoexposure_version, AUTOEXPOSURE_BIN));
	reduce_pipeline = rd->compute_pipeline_create(shaders.autoexposure.version_get_shader(autoexposure_version, AUTOEXPOSURE_REDUCE));

	shaders.input.initialize(tensor_modes);
	input_version = shaders.input.version_create();
	input_pipeline = rd->compute_pipeline_create(shaders.input.version_get_shader(input_version, 0));

	shaders.output.initialize(tensor_modes);
	output_version = shaders.output.version_create();
	output_pipeline = rd->compute_pipeline_create(shaders.output.version_get_shader(output_version, 0));
}

OIDN2Denoiser::~OIDN2Denoiser() {
	if (arena.is_valid()) {
		RD::get_singleton()->free_rid(arena);
	}
	for (const Network &network : networks) {
		if (network.weights.is_valid()) {
			RD::get_singleton()->free_rid(network.weights);
		}
	}
	// The pipelines are freed along with their shaders.
	shaders.autoexposure.version_free(autoexposure_version);
	shaders.input.version_free(input_version);
	shaders.output.version_free(output_version);
}
