/**************************************************************************/
/*  test_render_forward_mobile.cpp                                        */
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

TEST_FORCE_LINK(test_render_forward_mobile)

#ifdef RD_ENABLED

#include "servers/rendering/renderer_rd/forward_mobile/render_forward_mobile.h"

namespace TestRenderForwardMobile {

using namespace RendererSceneRenderImplementation;

TEST_CASE("[RenderForwardMobile] Front-to-back bands are half octaves from 2 m") {
	// Band 0: everything up to 2 m, and distances that are not positive numbers.
	CHECK(RenderForwardMobile::front_to_back_band(-5.0f) == 0);
	CHECK(RenderForwardMobile::front_to_back_band(0.0f) == 0);
	CHECK(RenderForwardMobile::front_to_back_band(1.99f) == 0);
	CHECK(RenderForwardMobile::front_to_back_band(2.0f) == 0);
	CHECK(RenderForwardMobile::front_to_back_band(float(Math::NaN)) == 0);

	// Two bands to every doubling of the distance.
	CHECK(RenderForwardMobile::front_to_back_band(2.01f) == 1);
	CHECK(RenderForwardMobile::front_to_back_band(2.7f) == 1);
	CHECK(RenderForwardMobile::front_to_back_band(3.0f) == 2);
	CHECK(RenderForwardMobile::front_to_back_band(4.0f) == 3);
	CHECK(RenderForwardMobile::front_to_back_band(5.5f) == 3);
	CHECK(RenderForwardMobile::front_to_back_band(6.0f) == 4);
	CHECK(RenderForwardMobile::front_to_back_band(8.0f) == 5);
	CHECK(RenderForwardMobile::front_to_back_band(64.0f) == 11);
	CHECK(RenderForwardMobile::front_to_back_band(200.0f) == 14);

	// The last band takes everything from 256 m.
	CHECK(RenderForwardMobile::front_to_back_band(255.0f) == 14);
	CHECK(RenderForwardMobile::front_to_back_band(256.0f) == 15);
	CHECK(RenderForwardMobile::front_to_back_band(100000.0f) == 15);
	CHECK(RenderForwardMobile::front_to_back_band(float(Math::INF)) == 15);
}

TEST_CASE("[RenderForwardMobile] Front-to-back bands never decrease with distance") {
	uint32_t last_band = 0;
	for (float depth = 0.0f; depth < 600.0f; depth += 0.037f) {
		const uint32_t band = RenderForwardMobile::front_to_back_band(depth);
		CHECK(band <= 15);
		CHECK(band >= last_band);
		last_band = band;
	}
	CHECK(last_band == 15);
}

TEST_CASE("[RenderForwardMobile] Front-to-back reach puts the far field in the last band") {
	// No reach: the bands as they are.
	CHECK(RenderForwardMobile::front_to_back_band(30.0f, 0.0f) == RenderForwardMobile::front_to_back_band(30.0f));
	CHECK(RenderForwardMobile::front_to_back_band(30.0f, -1.0f) == RenderForwardMobile::front_to_back_band(30.0f));

	// Nearer than the reach: unchanged. From the reach on: the last band.
	CHECK(RenderForwardMobile::front_to_back_band(1.0f, 20.0f) == 0);
	CHECK(RenderForwardMobile::front_to_back_band(8.0f, 20.0f) == 5);
	CHECK(RenderForwardMobile::front_to_back_band(19.9f, 20.0f) == RenderForwardMobile::front_to_back_band(19.9f));
	CHECK(RenderForwardMobile::front_to_back_band(20.0f, 20.0f) == 15);
	CHECK(RenderForwardMobile::front_to_back_band(64.0f, 20.0f) == 15);

	// The band up to 2 m is never moved, even by a reach inside it.
	CHECK(RenderForwardMobile::front_to_back_band(1.5f, 1.0f) == 0);
	CHECK(RenderForwardMobile::front_to_back_band(2.5f, 1.0f) == 15);

	// The order still never decreases with distance.
	uint32_t last_band = 0;
	for (float depth = 0.0f; depth < 600.0f; depth += 0.037f) {
		const uint32_t band = RenderForwardMobile::front_to_back_band(depth, 37.5f);
		CHECK(band >= last_band);
		last_band = band;
	}
}

} // namespace TestRenderForwardMobile

#endif // RD_ENABLED
