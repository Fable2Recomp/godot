/**************************************************************************/
/*  nn_convolution.h                                                      */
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

#include "core/templates/hash_map.h"
#include "servers/rendering/renderer_rd/effects/nn_arena.h"
#include "servers/rendering/renderer_rd/pipeline_deferred_rd.h"
#include "servers/rendering/renderer_rd/shaders/effects/oidn/nn_conv_coopmat.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/oidn/nn_conv_portable.glsl.gen.h"

namespace RendererRD {

// Runs the layers of an NNUNet, with cooperative matrices where the device has them.
class NNConvolution {
	static constexpr int MAX_COMPILING_PIPELINES = 2;

	enum Path {
		PATH_PORTABLE,
		PATH_COOPMAT,
		PATH_COUNT,
	};

	struct {
		NnConvPortableShaderRD portable;
		NnConvCoopmatShaderRD coopmat;
	} shaders;

	RID shader_versions[PATH_COUNT];
	HashMap<uint32_t, PipelineDeferredRD *> pipelines[PATH_COUNT];
	bool coopmat_enabled = false;
	int coopmat_rows = 0;
	int coopmat_columns = 0;
	int coopmat_inner = 0;
	int subgroup_size = 0;

	static uint32_t _get_pipeline_key(const NNUNet::Specialization &p_specialization);
	Path _get_path(int p_padded_width) const;
	RID _get_shader(Path p_path);
	void _create_pipeline(Path p_path, const NNUNet::Specialization &p_specialization);

public:
	// Whether the device can use cooperative matrices, which are several times faster.
	static bool is_accelerated();

	// Whether images of this width use cooperative matrices. Very small ones can't.
	bool uses_coopmat(int p_padded_width) const { return _get_path(p_padded_width) == PATH_COOPMAT; }

	// Compiles the pipelines in the background without waiting for them, and returns whether all are ready.
	bool prepare(const NNUNet &p_unet, int p_padded_width);
	// Whether one of the pipelines can't be compiled, so prepare() never succeeds.
	bool has_failed(const NNUNet &p_unet, int p_padded_width) const;
	// The pipelines must be ready.
	void dispatch(RD::ComputeListID p_compute_list, const NNUNet &p_unet, RID p_arena, RID p_weights, int p_first_layer = 0, int p_layer_count = NNUNet::LAYER_COUNT);

	NNConvolution();
	~NNConvolution();
};

} // namespace RendererRD
