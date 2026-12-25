/**************************************************************************/
/*  oidn3_denoiser.cpp                                                    */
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

#include "oidn3_denoiser.h"

#include "servers/rendering/renderer_rd/effects/nn_convolution.h"
#include "servers/rendering/renderer_rd/storage_rd/material_storage.h"
#include "servers/rendering/renderer_rd/storage_rd/render_scene_buffers_rd.h"
#include "servers/rendering/renderer_rd/uniform_set_cache_rd.h"
#include "servers/rendering/rendering_server_default.h" // IWYU pragma: keep. RENDER_TIMESTAMP macro uses RSG.

using namespace RendererRD;

#define RB_DATA_OIDN3 SNAME("oidn3")

static constexpr const char *NETWORK_NAME = "rtvtdu_col_dsalb_nrm_rgh_z_mvzb_i8";

bool OIDN3Denoiser::is_available() {
	if (!OIDNWeights::has_builtin(NETWORK_NAME) || !NNConvolution::is_accelerated()) {
		return false;
	}
	for (RD::Limit limit : { RD::LIMIT_COOPERATIVE_MATRIX_M, RD::LIMIT_COOPERATIVE_MATRIX_N, RD::LIMIT_COOPERATIVE_MATRIX_K }) {
		const uint64_t size = RD::get_singleton()->limit_get(limit);
		if (size != 4 && size != 8 && size != 16) {
			return false;
		}
	}
	return true;
}

bool OIDN3Denoiser::is_size_supported(const Size2i &p_render_size, const Size2i &p_output_size) {
	// A scale of a third can be rounded down.
	const Size2i max_size = (p_render_size + Size2i(1, 1)) * 3;
	if (int64_t(p_output_size.x) * p_output_size.y > MAX_OUTPUT_PIXELS) {
		return false;
	}
	return p_output_size.x >= p_render_size.x && p_output_size.y >= p_render_size.y && p_output_size.x <= max_size.x && p_output_size.y <= max_size.y;
}

void OIDN3Denoiser::OIDN3ViewportData::free_data() {
	for (RID *rid : { &exposure, &bins, &disocclusion, &output, &history[0], &history[1], &hidden[0], &hidden[1], &depth[0], &depth[1] }) {
		if (rid->is_valid()) {
			RD::get_singleton()->free_rid(*rid);
			*rid = RID();
		}
	}
	render_size = Size2i();
	output_size = Size2i();
	reset = true;
}

OIDN3Denoiser::OIDN3ViewportData::~OIDN3ViewportData() {
	free_data();
}

void OIDN3Denoiser::free_viewport_data(RenderSceneBuffersRD *p_render_buffers) {
	p_render_buffers->set_custom_data(RB_DATA_OIDN3, Ref<RenderBufferCustomDataRD>());
}

bool OIDN3Denoiser::_load_network() {
	TZAReader reader;
	Vector<uint8_t> packed;
	const Vector<uint8_t> file = OIDNWeights::get_builtin(NETWORK_NAME);
	ERR_FAIL_COND_V(reader.parse(file) != OK, false);
	ERR_FAIL_COND_V(unet.load(reader, packed) != OK, false);
	weights = RD::get_singleton()->storage_buffer_create(packed.size(), packed);
	ERR_FAIL_COND_V(weights.is_null(), false);
	RD::get_singleton()->set_resource_name(weights, "OIDN Temporal Weights");
	return true;
}

RID OIDN3Denoiser::_get_layer_shader(int p_layer) {
	return OIDN3UNet::get_layer_info(p_layer).shader == OIDN3UNet::SHADER_CONV ? shaders.conv.version_get_shader(conv_version, 0) : shaders.pointwise.version_get_shader(pointwise_version, 0);
}

// Compiles in the background, a few at a time, and returns whether everything is ready.
bool OIDN3Denoiser::_prepare_pipelines() {
	if (ready || failed) {
		return ready;
	}

	const int total = PASS_COUNT + OIDN3UNet::LAYER_COUNT;
	auto get_pipeline = [&](int p_index) -> PipelineDeferredRD * {
		if (p_index < PASS_COUNT) {
			return &pass_pipelines[p_index];
		}
		// Layers without a pipeline of their own share another one.
		const int layer = p_index - PASS_COUNT;
		return layer_pipeline_indices[layer] == layer ? &layer_pipelines[layer] : nullptr;
	};

	int compiling = 0;
	for (int i = 0; i < started_pipelines; i++) {
		PipelineDeferredRD *pipeline = get_pipeline(i);
		if (!pipeline) {
			continue;
		}
		if (!pipeline->is_ready()) {
			compiling++;
		} else if (pipeline->get_rid().is_null()) {
			WARN_PRINT("The path traced image is not denoised. The driver failed to compile the shaders of the temporal denoiser. Use the denoiser without accumulation instead.");
			failed = true;
			return false;
		}
	}

	while (started_pipelines < total && compiling < MAX_COMPILING_PIPELINES) {
		const int index = started_pipelines++;
		PipelineDeferredRD *pipeline = get_pipeline(index);
		if (!pipeline) {
			continue;
		}
		compiling++;
		if (index < PASS_COUNT) {
			pipeline->create_compute_pipeline(pass_shaders[index], Vector<RD::PipelineSpecializationConstant>(), 0, false);
			continue;
		}

		const RD *rd = RD::get_singleton();
		const OIDN3UNet::Specialization &specialization = unet.get_layer(index - PASS_COUNT).specialization;
		const int constants[] = {
			specialization.input_channels,
			specialization.hidden_channels,
			specialization.output_channels,
			specialization.mode,
			coopmat_rows,
			int(rd->limit_get(RD::LIMIT_COOPERATIVE_MATRIX_N)),
			int(rd->limit_get(RD::LIMIT_COOPERATIVE_MATRIX_K)),
		};
		Vector<RD::PipelineSpecializationConstant> specialization_constants;
		for (uint32_t i = 0; i < std_size(constants); i++) {
			RD::PipelineSpecializationConstant constant;
			constant.constant_id = i;
			constant.type = RD::PIPELINE_SPECIALIZATION_CONSTANT_TYPE_INT;
			constant.int_value = constants[i];
			specialization_constants.push_back(constant);
		}
		pipeline->create_compute_pipeline(_get_layer_shader(index - PASS_COUNT), specialization_constants, rd->limit_get(RD::LIMIT_SUBGROUP_SIZE), false);
	}

	ready = started_pipelines == total && compiling == 0;
	return ready;
}

bool OIDN3Denoiser::_prepare_viewport(OIDN3ViewportData *p_data, const Parameters &p_params, bool p_create_output) {
	RD *rd = RD::get_singleton();
	auto create_texture = [&](RD::DataFormat p_format, const Size2i &p_size) {
		RD::TextureFormat format;
		format.format = p_format;
		format.width = p_size.x;
		format.height = p_size.y;
		format.usage_bits = RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_STORAGE_BIT;
		return rd->texture_create(format, RD::TextureView());
	};

	if (p_data->render_size != p_params.render_size || p_data->output_size != p_params.output_size) {
		p_data->free_data();
		p_data->unet = unet;
		if (p_data->unet.set_size(p_params.output_size) != OK) {
			return false;
		}

		const Size2i bin_count = (p_params.render_size + Size2i(EXPOSURE_BIN_SIZE - 1, EXPOSURE_BIN_SIZE - 1)) / EXPOSURE_BIN_SIZE;
		p_data->exposure = rd->storage_buffer_create(sizeof(float) * 2);
		p_data->bins = rd->storage_buffer_create(sizeof(float) * bin_count.x * bin_count.y);
		p_data->disocclusion = create_texture(RD::DATA_FORMAT_R16G16B16A16_SFLOAT, p_params.render_size);
		for (int i = 0; i < 2; i++) {
			p_data->history[i] = create_texture(RD::DATA_FORMAT_R16G16B16A16_SFLOAT, p_params.output_size);
			p_data->hidden[i] = create_texture(RD::DATA_FORMAT_R16G16B16A16_SFLOAT, p_params.output_size);
			p_data->depth[i] = create_texture(RD::DATA_FORMAT_R32_SFLOAT, p_params.render_size);
		}
		for (RID rid : { p_data->exposure, p_data->bins, p_data->disocclusion, p_data->history[0], p_data->history[1], p_data->hidden[0], p_data->hidden[1], p_data->depth[0], p_data->depth[1] }) {
			ERR_FAIL_COND_V(rid.is_null(), false);
		}
		p_data->render_size = p_params.render_size;
		p_data->output_size = p_params.output_size;
	}

	if (p_create_output && p_data->output.is_null()) {
		p_data->output = create_texture(RD::DATA_FORMAT_R16G16B16A16_SFLOAT, p_params.output_size);
		ERR_FAIL_COND_V(p_data->output.is_null(), false);
	}
	return true;
}

void OIDN3Denoiser::_dispatch(RD::ComputeListID p_compute_list, Pass p_pass, const LocalVector<RD::Uniform> &p_uniforms, const void *p_push_constant, uint32_t p_push_constant_size, Size2i p_threads) {
	RD *rd = RD::get_singleton();
	rd->compute_list_bind_compute_pipeline(p_compute_list, pass_pipelines[p_pass].get_rid());
	rd->compute_list_bind_uniform_set(p_compute_list, UniformSetCacheRD::get_singleton()->get_cache_vec(pass_shaders[p_pass], 0, p_uniforms), 0);
	rd->compute_list_set_push_constant(p_compute_list, p_push_constant, p_push_constant_size);
	rd->compute_list_dispatch(p_compute_list, Math::division_round_up(p_threads.x, 8), Math::division_round_up(p_threads.y, 8), 1);
}

void OIDN3Denoiser::update() {
	arena.update();
}

RID OIDN3Denoiser::denoise(RenderSceneBuffersRD *p_render_buffers, const Parameters &p_params, RID p_output) {
	ERR_FAIL_NULL_V(p_render_buffers, RID());

	Ref<OIDN3ViewportData> data;
	if (p_render_buffers->has_custom_data(RB_DATA_OIDN3)) {
		data = p_render_buffers->get_custom_data(RB_DATA_OIDN3);
	} else {
		data.instantiate();
		p_render_buffers->set_custom_data(RB_DATA_OIDN3, data);
	}

	if (!_prepare_pipelines() || !_prepare_viewport(data.ptr(), p_params, p_output.is_null())) {
		data->reset = true;
		return RID();
	}
	const RID arena_buffer = arena.prepare(data->unet.get_arena_size());
	if (arena_buffer.is_null()) {
		data->reset = true; // The history would miss this frame.
		return RID();
	}

	RD *rd = RD::get_singleton();
	const RID sampler = MaterialStorage::get_singleton()->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_NEAREST, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED);
	auto sampled = [&](uint32_t p_binding, RID p_texture) {
		return RD::Uniform(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, p_binding, Vector<RID>({ sampler, p_texture }));
	};
	auto image = [](uint32_t p_binding, RID p_texture) {
		return RD::Uniform(RD::UNIFORM_TYPE_IMAGE, p_binding, p_texture);
	};
	auto buffer = [](uint32_t p_binding, RID p_buffer) {
		return RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, p_binding, p_buffer);
	};

	const OIDN3UNet &network = data->unet;
	const bool reset = data->reset || p_params.reset;
	const int current = data->current;
	const int previous = 1 - current;
	const RID output = p_output.is_valid() ? p_output : data->output;
	const Size2i render_size = p_params.render_size;
	const Size2i output_size = p_params.output_size;
	const Size2i padded_size = network.get_padded_size();
	const Vector2 jitter = p_params.jitter;
	const Vector2 previous_jitter = reset ? Vector2() : data->previous_jitter;
	const float inv_scale[2] = { float(render_size.x) / float(output_size.x), float(render_size.y) / float(output_size.y) };
	auto pixel_offset = [&](int p_tensor) {
		return int32_t(network.get_tensor(p_tensor).pixel_offset);
	};

	rd->draw_command_begin_label("OIDN Temporal Denoise");

	RENDER_TIMESTAMP("OIDN Exposure");
	{
		const Size2i bin_count = (render_size + Size2i(EXPOSURE_BIN_SIZE - 1, EXPOSURE_BIN_SIZE - 1)) / EXPOSURE_BIN_SIZE;
		const int32_t bin_push_constant[4] = { render_size.x, render_size.y, bin_count.x, bin_count.y };
		struct {
			int32_t bin_count;
			float blend;
			uint32_t reset;
			uint32_t pad;
		} reduce_push_constant;
		reduce_push_constant.bin_count = bin_count.x * bin_count.y;
		reduce_push_constant.blend = Math::pow(0.95, RSG::rasterizer->get_frame_delta_time() * 60.0);
		reduce_push_constant.reset = reset ? 1 : 0;
		reduce_push_constant.pad = 0;

		RD::ComputeListID compute_list = rd->compute_list_begin();
		// One work group per bin.
		_dispatch(compute_list, PASS_EXPOSURE_BIN, { sampled(0, p_params.color), buffer(1, data->bins) }, bin_push_constant, sizeof(bin_push_constant), bin_count * 8);
		rd->compute_list_add_barrier(compute_list);
		_dispatch(compute_list, PASS_EXPOSURE_REDUCE, { buffer(1, data->bins), buffer(2, data->exposure) }, &reduce_push_constant, sizeof(reduce_push_constant), Size2i(1, 1));
		rd->compute_list_end();
	}

	RENDER_TIMESTAMP("OIDN Disocclusion");
	{
		struct {
			float motion_scale[2];
			float jitter_delta[2];
			int32_t render_size[2];
			float threshold;
			uint32_t pad;
		} push_constant;
		push_constant.motion_scale[0] = reset ? 0.0f : float(render_size.x);
		push_constant.motion_scale[1] = reset ? 0.0f : float(render_size.y);
		push_constant.jitter_delta[0] = previous_jitter.x - jitter.x;
		push_constant.jitter_delta[1] = previous_jitter.y - jitter.y;
		push_constant.render_size[0] = render_size.x;
		push_constant.render_size[1] = render_size.y;
		push_constant.threshold = reset ? 0.0f : network.get_disocclusion_threshold();
		push_constant.pad = 0;

		RD::ComputeListID compute_list = rd->compute_list_begin();
		_dispatch(compute_list, PASS_DISOCCLUSION, { sampled(0, p_params.linear_depth), sampled(1, p_params.velocity), sampled(2, data->depth[previous]), image(3, data->disocclusion), image(4, data->depth[current]) }, &push_constant, sizeof(push_constant), render_size);
		rd->compute_list_end();
	}

	RENDER_TIMESTAMP("OIDN Embed");
	{
		struct {
			int32_t size[2];
			int32_t padded_size[2];
			int32_t render_size[2];
			float jitter[2];
			float inv_scale[2];
			int32_t offset;
			int32_t weights;
			uint32_t flags;
			uint32_t pad[3];
		} push_constant = {
			{ output_size.x, output_size.y },
			{ padded_size.x, padded_size.y },
			{ render_size.x, render_size.y },
			{ float(jitter.x), float(jitter.y) },
			{ inv_scale[0], inv_scale[1] },
			pixel_offset(OIDN3UNet::TENSOR_INPUT),
			int32_t(network.get_embed_weights_offset()),
			reset ? 1u : 0u,
			{},
		};
		static_assert(sizeof(push_constant) == 64);

		RD::ComputeListID compute_list = rd->compute_list_begin();
		_dispatch(compute_list, PASS_EMBED, {
													sampled(0, p_params.color),
													sampled(1, p_params.diffuse_albedo),
													sampled(2, p_params.specular_albedo),
													sampled(3, p_params.normal_roughness),
													sampled(4, p_params.velocity),
													sampled(5, data->disocclusion),
													sampled(6, data->history[previous]),
													sampled(7, data->hidden[previous]),
													buffer(8, data->exposure),
													buffer(9, arena_buffer),
													buffer(10, weights),
													// Hold the reprojected history until the later passes replace it.
													image(11, data->history[current]),
													image(12, data->hidden[current]),
											},
				&push_constant, sizeof(push_constant), Size2i(padded_size.x / 2 + 1, padded_size.y)); // One more column, which holds the zero padding.
		rd->compute_list_end();
	}

	RENDER_TIMESTAMP("OIDN Network");
	{
		RD::ComputeListID compute_list = rd->compute_list_begin();
		for (int i = 0; i < OIDN3UNet::LAYER_COUNT; i++) {
			if (i > 0) {
				rd->compute_list_add_barrier(compute_list);
			}
			const OIDN3UNet::Layer &layer = network.get_layer(i);
			if (OIDN3UNet::get_layer_info(i).shader == OIDN3UNet::SHADER_ADD) {
				_dispatch(compute_list, PASS_ADD, { buffer(0, arena_buffer) }, &layer.add_push_constant, sizeof(OIDN3UNet::AddPushConstant), Size2i(layer.add_push_constant.width, layer.add_push_constant.height));
				continue;
			}
			const Vector3i groups = network.get_dispatch(i, coopmat_rows);
			rd->compute_list_bind_compute_pipeline(compute_list, layer_pipelines[layer_pipeline_indices[i]].get_rid());
			rd->compute_list_bind_uniform_set(compute_list, UniformSetCacheRD::get_singleton()->get_cache(_get_layer_shader(i), 0, buffer(0, arena_buffer), buffer(1, weights)), 0);
			rd->compute_list_set_push_constant(compute_list, &layer.push_constant, sizeof(OIDN3UNet::PushConstant));
			rd->compute_list_dispatch(compute_list, groups.x, groups.y, groups.z);
		}
		rd->compute_list_end();
	}

	RENDER_TIMESTAMP("OIDN Filter");
	{
		RD::ComputeListID compute_list = rd->compute_list_begin();
		{
			struct {
				int32_t size[2];
				int32_t padded_size[2];
				int32_t render_size[2];
				float jitter[2];
				float inv_scale[2];
				int32_t features;
				int32_t dest;
				float history_scale;
				uint32_t pad[3];
			} push_constant = {
				{ output_size.x, output_size.y },
				{ padded_size.x, padded_size.y },
				{ render_size.x, render_size.y },
				{ float(jitter.x), float(jitter.y) },
				{ inv_scale[0], inv_scale[1] },
				pixel_offset(OIDN3UNet::TENSOR_FEATURES_0),
				pixel_offset(OIDN3UNet::TENSOR_PYRAMID_0),
				reset ? 0.0f : network.get_accumulation_scale(),
				{},
			};
			static_assert(sizeof(push_constant) == 64);
			_dispatch(compute_list, PASS_RESAMPLE, { buffer(0, arena_buffer), sampled(1, p_params.color), image(2, data->history[current]), image(3, data->hidden[current]) }, &push_constant, sizeof(push_constant), padded_size);
		}

		for (int i = 0; i < OIDN3UNet::PYRAMID_LEVEL_COUNT - 1; i++) {
			const Size2i level_size(padded_size.x >> (i + 1), padded_size.y >> (i + 1));
			const int32_t push_constant[4] = { level_size.x, level_size.y, pixel_offset(OIDN3UNet::TENSOR_PYRAMID_0 + i), pixel_offset(OIDN3UNet::TENSOR_PYRAMID_1 + i) };
			rd->compute_list_add_barrier(compute_list);
			_dispatch(compute_list, PASS_POOL, { buffer(0, arena_buffer) }, push_constant, sizeof(push_constant), level_size);
		}

		for (int level = OIDN3UNet::PYRAMID_LEVEL_COUNT - 1; level >= 0; level--) {
			const bool coarsest = level == OIDN3UNet::PYRAMID_LEVEL_COUNT - 1;
			const Size2i level_size(padded_size.x >> level, padded_size.y >> level);
			struct {
				int32_t level_size[2];
				int32_t fine;
				int32_t coarse;
				int32_t features;
				int32_t dest;
				int32_t size[2];
				float alpha;
				uint32_t pad[3];
			} push_constant = {
				{ level_size.x, level_size.y },
				pixel_offset(OIDN3UNet::TENSOR_PYRAMID_0 + level),
				coarsest ? 0 : pixel_offset(OIDN3UNet::TENSOR_FILTERED_1 + level),
				pixel_offset(OIDN3UNet::TENSOR_FEATURES_0 + level),
				level == 0 ? 0 : pixel_offset(OIDN3UNet::TENSOR_FILTERED_1 + level - 1),
				{ output_size.x, output_size.y },
				1.0f,
				{},
			};
			static_assert(sizeof(push_constant) == 48);

			rd->compute_list_add_barrier(compute_list);
			if (level > 0) {
				_dispatch(compute_list, coarsest ? PASS_FILTER_COARSEST : PASS_FILTER_MIDDLE, { buffer(0, arena_buffer) }, &push_constant, sizeof(push_constant), level_size);
			} else {
				_dispatch(compute_list, PASS_FILTER_FINEST, { buffer(0, arena_buffer), image(1, data->history[current]), image(2, output) }, &push_constant, sizeof(push_constant), output_size);
			}
		}
		rd->compute_list_end();
	}

	rd->draw_command_end_label();

	data->previous_jitter = jitter;
	data->current = previous;
	data->reset = false;
	return output;
}

OIDN3Denoiser::OIDN3Denoiser() {
	const RD *rd = RD::get_singleton();
	coopmat_rows = rd->limit_get(RD::LIMIT_COOPERATIVE_MATRIX_M);
	const Vector<String> no_defines = { "" };
	const Vector<String> subgroup_defines = { vformat("\n#define LOCAL_SIZE %d\n", rd->limit_get(RD::LIMIT_SUBGROUP_SIZE)) };

	shaders.autoexposure.initialize(Vector<String>({ "\n#define MODE_BIN\n", "\n#define MODE_REDUCE\n" }));
	autoexposure_version = shaders.autoexposure.version_create();
	shaders.disocclusion.initialize(no_defines);
	disocclusion_version = shaders.disocclusion.version_create();
	shaders.embed.initialize(no_defines);
	embed_version = shaders.embed.version_create();
	shaders.conv.initialize(subgroup_defines);
	conv_version = shaders.conv.version_create();
	shaders.pointwise.initialize(subgroup_defines);
	pointwise_version = shaders.pointwise.version_create();
	shaders.add.initialize(no_defines);
	add_version = shaders.add.version_create();
	shaders.pyramid.initialize(Vector<String>({ "\n#define MODE_RESAMPLE\n", "\n#define MODE_POOL\n" }));
	pyramid_version = shaders.pyramid.version_create();
	shaders.filter.initialize(Vector<String>({ "\n#define MODE_COARSEST\n", "\n#define MODE_MIDDLE\n", "\n#define MODE_FINEST\n" }));
	filter_version = shaders.filter.version_create();

	pass_shaders[PASS_EXPOSURE_BIN] = shaders.autoexposure.version_get_shader(autoexposure_version, 0);
	pass_shaders[PASS_EXPOSURE_REDUCE] = shaders.autoexposure.version_get_shader(autoexposure_version, 1);
	pass_shaders[PASS_DISOCCLUSION] = shaders.disocclusion.version_get_shader(disocclusion_version, 0);
	pass_shaders[PASS_EMBED] = shaders.embed.version_get_shader(embed_version, 0);
	pass_shaders[PASS_ADD] = shaders.add.version_get_shader(add_version, 0);
	pass_shaders[PASS_RESAMPLE] = shaders.pyramid.version_get_shader(pyramid_version, 0);
	pass_shaders[PASS_POOL] = shaders.pyramid.version_get_shader(pyramid_version, 1);
	pass_shaders[PASS_FILTER_COARSEST] = shaders.filter.version_get_shader(filter_version, 0);
	pass_shaders[PASS_FILTER_MIDDLE] = shaders.filter.version_get_shader(filter_version, 1);
	pass_shaders[PASS_FILTER_FINEST] = shaders.filter.version_get_shader(filter_version, 2);

	failed = !_load_network();

	// Layers with the same specialization share the pipeline of the first one.
	for (int i = 0; i < OIDN3UNet::LAYER_COUNT; i++) {
		const OIDN3UNet::Shader shader = OIDN3UNet::get_layer_info(i).shader;
		layer_pipeline_indices[i] = -1; // Skip connections use a pass.
		if (shader == OIDN3UNet::SHADER_ADD) {
			continue;
		}
		const OIDN3UNet::Specialization &specialization = unet.get_layer(i).specialization;
		for (int j = 0; j <= i; j++) {
			if (OIDN3UNet::get_layer_info(j).shader == shader && memcmp(&unet.get_layer(j).specialization, &specialization, sizeof(specialization)) == 0) {
				layer_pipeline_indices[i] = j;
				break;
			}
		}
	}
}

OIDN3Denoiser::~OIDN3Denoiser() {
	for (PipelineDeferredRD &pipeline : pass_pipelines) {
		pipeline.free();
	}
	for (PipelineDeferredRD &pipeline : layer_pipelines) {
		pipeline.free();
	}
	if (weights.is_valid()) {
		RD::get_singleton()->free_rid(weights);
	}
	shaders.autoexposure.version_free(autoexposure_version);
	shaders.disocclusion.version_free(disocclusion_version);
	shaders.embed.version_free(embed_version);
	shaders.conv.version_free(conv_version);
	shaders.pointwise.version_free(pointwise_version);
	shaders.add.version_free(add_version);
	shaders.pyramid.version_free(pyramid_version);
	shaders.filter.version_free(filter_version);
}
