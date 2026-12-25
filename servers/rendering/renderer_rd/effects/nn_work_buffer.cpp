/**************************************************************************/
/*  nn_work_buffer.cpp                                                    */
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

#include "nn_work_buffer.h"

#include "core/os/os.h"
#include "servers/rendering/renderer_compositor.h"
#include "servers/rendering/rendering_device.h"
#include "servers/rendering/rendering_server_globals.h"

using namespace RendererRD;

void NNWorkBuffer::_free() {
	if (buffer.is_valid()) {
		RD::get_singleton()->free_rid(buffer);
		buffer = RID();
		buffer_size = 0;
	}
}

RID NNWorkBuffer::prepare(uint64_t p_size) {
	const uint64_t frame = RSG::rasterizer->get_frame_number();
	if (buffer_size < p_size) {
		if (buffer.is_valid()) {
			_free();
			allocation_frame = frame + REALLOCATION_FRAMES;
		}
		if (frame < allocation_frame || p_size >= failed_size) {
			return RID();
		}

		if (p_size <= MIN(RD::get_singleton()->limit_get(RD::LIMIT_MAX_STORAGE_BUFFER_SIZE), uint64_t(UINT32_MAX))) {
			buffer = RD::get_singleton()->storage_buffer_create(p_size);
		}
		if (buffer.is_null()) {
			failed_size = p_size;
			WARN_PRINT(vformat("The path traced image is not denoised. Open Image Denoise needs %s of video memory at this resolution, which this GPU can't provide.", String::humanize_size(p_size)));
			return RID();
		}
		RD::get_singleton()->set_resource_name(buffer, "OIDN Arena");
		buffer_size = p_size;
	}
	last_used_usec = OS::get_singleton()->get_ticks_usec();
	return buffer;
}

void NNWorkBuffer::update() {
	if (buffer.is_valid() && OS::get_singleton()->get_ticks_usec() - last_used_usec > UNUSED_USEC) {
		_free();
	}
}

NNWorkBuffer::~NNWorkBuffer() {
	_free();
}
