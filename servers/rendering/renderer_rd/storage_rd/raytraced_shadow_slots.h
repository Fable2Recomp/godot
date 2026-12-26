/**************************************************************************/
/*  raytraced_shadow_slots.h                                              */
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

#include "core/templates/rid.h"

// Which lights of a view get their shadow from rays, and the layers of the shadow mask they use. Made once per view, before
// anything reads it, so the trace, the light buffer and the contact shadows can't disagree.
struct RaytracedShadowSlots {
	static constexpr uint32_t MAX_LIGHTS = 4; // Further lights keep their shadow maps.
	static constexpr uint32_t NO_SLOT = 0xFFFFFFFF; // Also DirectionalLightData::rt_shadow_layer of lights without one.

	RID light_instances[MAX_LIGHTS];
	uint32_t count = 0;

	bool add(RID p_light_instance) {
		if (count == MAX_LIGHTS || find(p_light_instance) != NO_SLOT) {
			return false;
		}
		light_instances[count++] = p_light_instance;
		return true;
	}

	uint32_t find(RID p_light_instance) const {
		for (uint32_t i = 0; i < count; i++) {
			if (light_instances[i] == p_light_instance) {
				return i;
			}
		}
		return NO_SLOT;
	}

	void clear() { count = 0; }

	// Layer of the mask that holds p_slot as seen by p_view. scene_forward_clustered.glsl uses the same order.
	static uint32_t get_layer(uint32_t p_slot, uint32_t p_view, uint32_t p_view_count) { return p_slot * p_view_count + p_view; }
};
