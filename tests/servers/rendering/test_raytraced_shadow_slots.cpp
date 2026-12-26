/**************************************************************************/
/*  test_raytraced_shadow_slots.cpp                                       */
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

TEST_FORCE_LINK(test_raytraced_shadow_slots)

#ifdef RD_ENABLED

#include "servers/rendering/renderer_rd/storage_rd/raytraced_shadow_slots.h"
#include "servers/rendering/storage/light_storage.h"

namespace TestRaytracedShadowSlots {

TEST_CASE("[RaytracedShadowSlots] Lights keep the slot they were added to") {
	RaytracedShadowSlots slots;
	CHECK(slots.count == 0);
	CHECK(slots.find(RID::from_uint64(1)) == RaytracedShadowSlots::NO_SLOT);

	CHECK(slots.add(RID::from_uint64(7)));
	CHECK(slots.add(RID::from_uint64(3)));
	CHECK(slots.count == 2);
	CHECK(slots.find(RID::from_uint64(7)) == 0);
	CHECK(slots.find(RID::from_uint64(3)) == 1);
	CHECK(slots.find(RID::from_uint64(1)) == RaytracedShadowSlots::NO_SLOT);

	CHECK_FALSE_MESSAGE(slots.add(RID::from_uint64(7)), "A light uses one slot.");
	CHECK(slots.count == 2);

	slots.clear();
	CHECK(slots.count == 0);
	CHECK_MESSAGE(slots.find(RID::from_uint64(7)) == RaytracedShadowSlots::NO_SLOT, "Cleared slots aren't found.");
}

TEST_CASE("[RaytracedShadowSlots] Lights past the limit get no slot") {
	RaytracedShadowSlots slots;
	for (uint32_t i = 0; i < RaytracedShadowSlots::MAX_LIGHTS; i++) {
		CHECK(slots.add(RID::from_uint64(i + 1)));
	}
	const RID extra = RID::from_uint64(100);
	CHECK_FALSE(slots.add(extra));
	CHECK(slots.count == RaytracedShadowSlots::MAX_LIGHTS);
	CHECK(slots.find(extra) == RaytracedShadowSlots::NO_SLOT);
}

TEST_CASE("[RaytracedShadowSlots] Every slot and view has a layer of its own") {
	for (uint32_t view_count = 1; view_count <= 2; view_count++) {
		uint32_t expected = 0;
		for (uint32_t slot = 0; slot < RaytracedShadowSlots::MAX_LIGHTS; slot++) {
			for (uint32_t view = 0; view < view_count; view++) {
				CHECK(RaytracedShadowSlots::get_layer(slot, view, view_count) == expected);
				expected++;
			}
		}
	}
}

TEST_CASE("[RaytracedShadowSlots] Only directional lights that shadow the scene are traced") {
	const auto is_traced = &RendererLightStorage::is_shadowed_directional_light;
	CHECK(is_traced(RSE::LIGHT_DIRECTIONAL, true, RSE::LIGHT_DIRECTIONAL_SKY_MODE_LIGHT_AND_SKY));
	CHECK(is_traced(RSE::LIGHT_DIRECTIONAL, true, RSE::LIGHT_DIRECTIONAL_SKY_MODE_LIGHT_ONLY));
	CHECK_FALSE(is_traced(RSE::LIGHT_DIRECTIONAL, false, RSE::LIGHT_DIRECTIONAL_SKY_MODE_LIGHT_AND_SKY));
	CHECK_FALSE(is_traced(RSE::LIGHT_DIRECTIONAL, true, RSE::LIGHT_DIRECTIONAL_SKY_MODE_SKY_ONLY));
	CHECK_FALSE(is_traced(RSE::LIGHT_OMNI, true, RSE::LIGHT_DIRECTIONAL_SKY_MODE_LIGHT_AND_SKY));
	CHECK_FALSE(is_traced(RSE::LIGHT_SPOT, true, RSE::LIGHT_DIRECTIONAL_SKY_MODE_LIGHT_AND_SKY));
	CHECK_FALSE(is_traced(RSE::LIGHT_AREA, true, RSE::LIGHT_DIRECTIONAL_SKY_MODE_LIGHT_AND_SKY));
}

} // namespace TestRaytracedShadowSlots

#endif // RD_ENABLED
