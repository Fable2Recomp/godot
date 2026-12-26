/**************************************************************************/
/*  test_renderer_compositor_rd.cpp                                       */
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

TEST_FORCE_LINK(test_renderer_compositor_rd)

#ifdef RD_ENABLED

#include "core/config/project_settings.h"
#include "servers/rendering/renderer_rd/renderer_compositor_rd.h"

namespace TestRendererCompositorRD {

TEST_CASE("[RendererCompositorRD] The final blit clips negative colors unless wide gamut output is asked for") {
	// Off: the lower bound is 0 whatever the display's range, so the picture stays inside Rec. 709.
	CHECK(RendererCompositorRD::compute_output_min_value(1.0f, false) == 0.0f);
	CHECK(RendererCompositorRD::compute_output_min_value(4.926f, false) == 0.0f);
	CHECK(RendererCompositorRD::compute_output_min_value(0.0f, false) == 0.0f);

	// On: the lower bound mirrors the upper one.
	CHECK(RendererCompositorRD::compute_output_min_value(1.0f, true) == -1.0f);
	CHECK(RendererCompositorRD::compute_output_min_value(4.926f, true) == -4.926f);
	CHECK(RendererCompositorRD::compute_output_min_value(0.0f, true) == 0.0f);

	// The lower bound is never above the upper one, which clamp() in the shader needs.
	CHECK(RendererCompositorRD::compute_output_min_value(-2.0f, true) == 0.0f);
}

TEST_CASE("[RendererCompositorRD] Wide gamut output is off unless the project turns it on") {
	CHECK(ProjectSettings::get_singleton()->has_setting("rendering/viewport/hdr_output_wide_gamut"));
	CHECK(bool(ProjectSettings::get_singleton()->get_setting("rendering/viewport/hdr_output_wide_gamut")) == false);
	CHECK(bool(ProjectSettings::get_singleton()->property_get_revert("rendering/viewport/hdr_output_wide_gamut")) == false);
}

} // namespace TestRendererCompositorRD

#endif // RD_ENABLED
