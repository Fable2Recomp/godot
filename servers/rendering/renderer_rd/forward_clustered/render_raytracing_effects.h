/**************************************************************************/
/*  render_raytracing_effects.h                                           */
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

#include "servers/rendering/renderer_rd/pipeline_deferred_rd.h"
#include "servers/rendering/renderer_rd/shaders/raytracing/raytraced_shadow.glsl.gen.h"

class RenderDataRD;

namespace RendererSceneRenderImplementation {

class RenderRaytracing;
struct RTViewportState;

// Ray traced effects of rasterized views. They trace the ray tracing scene with ray queries from compute shaders, starting at
// the surfaces in the depth prepass.
class RTEffects {
public:
	void initialize();
	bool is_supported() const { return shadow_version.is_valid(); }

	// Chooses the directional lights of the view that get ray traced shadows. False when there are none.
	static bool assign_directional_shadows(RenderDataRD *p_render_data);
	// Creates everything the trace needs, once the scene is built. When it returns false, the view must use its shadow maps.
	bool prepare_directional_shadows(RenderRaytracing *p_raytracing, RTViewportState *p_state, const RenderDataRD *p_render_data);
	void trace_directional_shadows(const RTViewportState *p_state, const RenderDataRD *p_render_data);

	~RTEffects();

private:
	// Must match raytraced_shadow.glsl.
	struct ParamsUBO {
		float inv_projection[2][16]; // Clip space of each view to the view space of the main camera.
		float view_to_world[16];
		int32_t screen_size[2];
		float lod_threshold; // In pixels.
		int32_t sample_count; // Of the depth buffer, 1 without MSAA.
	};
	static_assert(sizeof(ParamsUBO) == 208, "ParamsUBO must match the std140 layout of Params in raytraced_shadow.glsl.");
	struct ShadowPushConstant {
		float direction[3]; // Towards the light, in world space.
		uint32_t mask;
		uint32_t view;
		uint32_t layer;
		uint32_t pad[2];
	};
	static_assert(sizeof(ShadowPushConstant) == 32, "ShadowPushConstant must match ShadowParams in raytraced_shadow.glsl.");

	enum ShadowVariant {
		SHADOW_VARIANT_DEFAULT,
		SHADOW_VARIANT_MSAA,
		SHADOW_VARIANT_MAX,
	};

	RaytracedShadowShaderRD shadow_shader;
	RID shadow_version;
	PipelineDeferredRD shadow_pipelines[SHADOW_VARIANT_MAX];

	RID bindless_uniform_set;
	uint64_t bindless_version = UINT64_MAX;

	static ShadowVariant _get_shadow_variant(const RenderDataRD *p_render_data);
	RID _get_shadow_shader_rd(ShadowVariant p_variant = SHADOW_VARIANT_DEFAULT);
	RID _update_bindless_uniform_set(RenderRaytracing *p_raytracing);
};

} // namespace RendererSceneRenderImplementation
