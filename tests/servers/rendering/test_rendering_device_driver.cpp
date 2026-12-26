/**************************************************************************/
/*  test_rendering_device_driver.cpp                                      */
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

TEST_FORCE_LINK(test_rendering_device_driver)

#ifdef RD_ENABLED

#include "servers/rendering/rendering_device_driver.h"

namespace TestRenderingDeviceDriver {

TEST_CASE("[RenderingDeviceDriver] Frame pacing interval follows the frame rate cap") {
	const uint64_t refresh_60 = 16666666;
	const uint64_t refresh_120 = 8333333;

	// No cap: one refresh of the display.
	CHECK(RDD::frame_pacing_interval_ns(refresh_60, 0) == refresh_60);
	CHECK(RDD::frame_pacing_interval_ns(refresh_60, -1) == refresh_60);
	CHECK(RDD::frame_pacing_interval_ns(refresh_120, 0) == refresh_120);

	// A cap below the refresh rate: the cap's frame time.
	CHECK(RDD::frame_pacing_interval_ns(refresh_60, 30) == 33333333);
	CHECK(RDD::frame_pacing_interval_ns(refresh_120, 60) == 16666666);
	CHECK(RDD::frame_pacing_interval_ns(refresh_120, 40) == 25000000);

	// A cap at or above the refresh rate cannot shorten a frame below one refresh.
	CHECK(RDD::frame_pacing_interval_ns(refresh_60, 60) == refresh_60);
	CHECK(RDD::frame_pacing_interval_ns(refresh_60, 120) == refresh_60);
	CHECK(RDD::frame_pacing_interval_ns(refresh_60, 1000000) == refresh_60);

	// A refresh time that is not known yet (0) still honors the cap.
	CHECK(RDD::frame_pacing_interval_ns(0, 30) == 33333333);
	CHECK(RDD::frame_pacing_interval_ns(0, 0) == 0);
}

} // namespace TestRenderingDeviceDriver

#endif // RD_ENABLED
