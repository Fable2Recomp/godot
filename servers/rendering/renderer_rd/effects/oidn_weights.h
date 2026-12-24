/**************************************************************************/
/*  oidn_weights.h                                                        */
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

// The TZA parser is derived from Intel Open Image Denoise 2.5.1 and 3.0.0-alpha (core/tza.cpp).
// Copyright 2018 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
// Changed for Godot: rewritten with Godot types and error codes, and reads both file versions.

#include "core/error/error_list.h"
#include "core/templates/local_vector.h"
#include "core/templates/span.h"
#include "core/templates/vector.h"
#include "servers/rendering/renderer_rd/effects/nn_arena.h"

namespace RendererRD {

// Reads a Tensor Archive (TZA), version 2 (OIDN 2) or 3 (OIDN 3).
class TZAReader {
public:
	enum DataType {
		DATA_TYPE_FLOAT32,
		DATA_TYPE_FLOAT16,
		DATA_TYPE_INT8,
		DATA_TYPE_UINT8,
	};

	struct Tensor {
		// Both point into the parsed buffer. The data isn't necessarily aligned.
		Span<char> name;
		Span<uint8_t> data;
		DataType data_type = DATA_TYPE_FLOAT32;
		int dimension_count = 0; // 1 for the "x" layout, 4 for "oihw".
		int32_t dimensions[4] = {};
	};

private:
	LocalVector<Tensor> tensors;
	int version = 0;

	Error _parse(Span<uint8_t> p_buffer);

public:
	// The buffer must stay valid for as long as the tensors are used. Never reads outside of it, whatever it contains.
	Error parse(Span<uint8_t> p_buffer);

	int get_version() const { return version; }
	const LocalVector<Tensor> &get_tensors() const { return tensors; }
	const Tensor *find(Span<char> p_name) const;
};

namespace OIDNWeights {

// The name is that of the file without extension, such as "rt_hdr_calb_cnrm_small".
bool has_builtin(const char *p_name);
Vector<uint8_t> get_builtin(const char *p_name);

// Reads the channel counts of a small or base OIDN 2 network, checking the shape of all its tensors.
Error setup_unet(const TZAReader &p_reader, NNUNet &r_unet);
// Fills the weight buffer that the convolution shaders read. The network must come from setup_unet() on the same file.
Error pack_unet(const TZAReader &p_reader, const NNUNet &p_unet, Vector<uint8_t> &r_packed);

} // namespace OIDNWeights

} // namespace RendererRD
