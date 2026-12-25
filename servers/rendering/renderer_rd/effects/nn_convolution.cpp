/**************************************************************************/
/*  nn_convolution.cpp                                                    */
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

#include "nn_convolution.h"

#include "core/config/project_settings.h"
#include "servers/rendering/renderer_rd/uniform_set_cache_rd.h"

using namespace RendererRD;

bool NNConvolution::is_accelerated() {
	if (GLOBAL_GET("rendering/pathtracing/denoiser_force_portable")) {
		return false;
	}
	const RD *rd = RD::get_singleton();
	if (!rd->has_feature(RD::SUPPORTS_COOPERATIVE_MATRIX)) {
		return false;
	}
	// The shader has a variant for each of these sizes.
	const uint64_t size = rd->limit_get(RD::LIMIT_SUBGROUP_SIZE);
	return size == 8 || size == 16 || size == 32 || size == 64;
}

uint32_t NNConvolution::_get_pipeline_key(const NNUNet::Specialization &p_specialization) {
	static_assert(NNUNet::MAX_CHANNELS / NNUNet::CHANNEL_ALIGNMENT < 256);
	return uint32_t(p_specialization.source_a_channels / NNUNet::CHANNEL_ALIGNMENT) |
			uint32_t(p_specialization.source_b_channels / NNUNet::CHANNEL_ALIGNMENT) << 8 |
			uint32_t(p_specialization.output_channels / NNUNet::CHANNEL_ALIGNMENT) << 16 |
			uint32_t(p_specialization.mode) << 24;
}

NNConvolution::Path NNConvolution::_get_path(int p_padded_width) const {
	// Every level of the network must be at least as wide as a matrix.
	return coopmat_enabled && p_padded_width / NNUNet::SIZE_ALIGNMENT >= coopmat_rows ? PATH_COOPMAT : PATH_PORTABLE;
}

RID NNConvolution::_get_shader(Path p_path) {
	return p_path == PATH_COOPMAT ? shaders.coopmat.version_get_shader(shader_versions[p_path], 0) : shaders.portable.version_get_shader(shader_versions[p_path], 0);
}

void NNConvolution::_create_pipeline(Path p_path, const NNUNet::Specialization &p_specialization) {
	const int constants[] = {
		p_specialization.source_a_channels,
		p_specialization.source_b_channels,
		p_specialization.output_channels,
		p_specialization.mode,
		coopmat_rows,
		coopmat_columns,
		coopmat_inner,
	};
	const int constant_count = p_path == PATH_COOPMAT ? 7 : 4;

	Vector<RD::PipelineSpecializationConstant> specialization_constants;
	for (int i = 0; i < constant_count; i++) {
		RD::PipelineSpecializationConstant constant;
		constant.constant_id = i;
		constant.type = RD::PIPELINE_SPECIALIZATION_CONSTANT_TYPE_INT;
		constant.int_value = constants[i];
		specialization_constants.push_back(constant);
	}

	PipelineDeferredRD *pipeline = memnew(PipelineDeferredRD);
	pipeline->create_compute_pipeline(_get_shader(p_path), specialization_constants, p_path == PATH_COOPMAT ? subgroup_size : 0, false);
	pipelines[p_path].insert(_get_pipeline_key(p_specialization), pipeline);
}

bool NNConvolution::has_failed(const NNUNet &p_unet, int p_padded_width) const {
	const Path path = _get_path(p_padded_width);
	for (int i = 0; i < NNUNet::LAYER_COUNT; i++) {
		PipelineDeferredRD *const *pipeline = pipelines[path].getptr(_get_pipeline_key(p_unet.get_layer(i).specialization));
		if (pipeline && (*pipeline)->is_ready() && (*pipeline)->get_rid().is_null()) {
			return true;
		}
	}
	return false;
}

bool NNConvolution::prepare(const NNUNet &p_unet, int p_padded_width) {
	const Path path = _get_path(p_padded_width);

	// Compiling everything at once would take the CPU away from the game.
	int compiling = 0;
	for (const HashMap<uint32_t, PipelineDeferredRD *> &map : pipelines) {
		for (const KeyValue<uint32_t, PipelineDeferredRD *> &E : map) {
			compiling += E.value->is_ready() ? 0 : 1;
		}
	}

	bool ready = true;
	for (int i = 0; i < NNUNet::LAYER_COUNT; i++) {
		const NNUNet::Specialization &specialization = p_unet.get_layer(i).specialization;
		PipelineDeferredRD **pipeline = pipelines[path].getptr(_get_pipeline_key(specialization));
		if (pipeline == nullptr) {
			ready = false;
			if (compiling < MAX_COMPILING_PIPELINES) {
				_create_pipeline(path, specialization);
				compiling++;
			}
		} else if (!(*pipeline)->is_ready()) {
			ready = false;
		} else if ((*pipeline)->get_rid().is_null()) {
			ready = false;
			if (path == PATH_COOPMAT) {
				WARN_PRINT("The driver failed to compile the cooperative matrix shaders of the denoiser. Using the slower portable ones instead.");
				coopmat_enabled = false;
				return prepare(p_unet, p_padded_width);
			}
		}
	}
	return ready;
}

void NNConvolution::dispatch(RD::ComputeListID p_compute_list, const NNUNet &p_unet, RID p_arena, RID p_weights, int p_first_layer, int p_layer_count) {
	const Path path = _get_path(p_unet.get_padded_size().x);

	RID uniform_set = UniformSetCacheRD::get_singleton()->get_cache(
			_get_shader(path), 0,
			RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 0, p_arena),
			RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 1, p_weights));

	for (int i = p_first_layer; i < p_first_layer + p_layer_count; i++) {
		const NNUNet::Layer &layer = p_unet.get_layer(i);
		PipelineDeferredRD **pipeline = pipelines[path].getptr(_get_pipeline_key(layer.specialization));
		ERR_FAIL_NULL(pipeline);

		if (i > p_first_layer) {
			RD::get_singleton()->compute_list_add_barrier(p_compute_list);
		}
		const Vector3i groups = path == PATH_COOPMAT ? p_unet.get_coopmat_dispatch(i, coopmat_rows) : p_unet.get_portable_dispatch(i);
		RD::get_singleton()->compute_list_bind_compute_pipeline(p_compute_list, (*pipeline)->get_rid());
		RD::get_singleton()->compute_list_bind_uniform_set(p_compute_list, uniform_set, 0);
		RD::get_singleton()->compute_list_set_push_constant(p_compute_list, &layer.push_constant, sizeof(NNUNet::PushConstant));
		RD::get_singleton()->compute_list_dispatch(p_compute_list, groups.x, groups.y, groups.z);
	}
}

NNConvolution::NNConvolution() {
	const RD *rd = RD::get_singleton();

	shaders.portable.initialize({ rd->has_feature(RD::SUPPORTS_HALF_FLOAT) ? "" : "\n#define NN_PACKED_HALF\n" });
	shader_versions[PATH_PORTABLE] = shaders.portable.version_create();

	coopmat_enabled = is_accelerated();
	if (coopmat_enabled) {
		coopmat_rows = rd->limit_get(RD::LIMIT_COOPERATIVE_MATRIX_M);
		coopmat_columns = rd->limit_get(RD::LIMIT_COOPERATIVE_MATRIX_N);
		coopmat_inner = rd->limit_get(RD::LIMIT_COOPERATIVE_MATRIX_K);
		subgroup_size = rd->limit_get(RD::LIMIT_SUBGROUP_SIZE);
		shaders.coopmat.initialize({ vformat("\n#define LOCAL_SIZE %d\n", subgroup_size) });
		shader_versions[PATH_COOPMAT] = shaders.coopmat.version_create();
	}
}

NNConvolution::~NNConvolution() {
	for (HashMap<uint32_t, PipelineDeferredRD *> &map : pipelines) {
		for (KeyValue<uint32_t, PipelineDeferredRD *> &E : map) {
			E.value->free();
			memdelete(E.value);
		}
	}
	shaders.portable.version_free(shader_versions[PATH_PORTABLE]);
	if (shader_versions[PATH_COOPMAT].is_valid()) {
		shaders.coopmat.version_free(shader_versions[PATH_COOPMAT]);
	}
}
