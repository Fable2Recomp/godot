/**************************************************************************/
/*  test_renderer_scene_cull.cpp                                          */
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

TEST_FORCE_LINK(test_renderer_scene_cull)

#include "servers/rendering/renderer_scene_cull.h"
#include "servers/rendering/renderer_viewport.h"
#include "servers/rendering/rendering_server.h"
#include "servers/rendering/storage/render_scene_buffers.h"

namespace TestRendererSceneCull {

using Instance = RendererSceneCull::Instance;
using InstancePair = RendererSceneCull::InstancePair;
using InstanceGeometryData = RendererSceneCull::InstanceGeometryData;
using InstanceLightData = RendererSceneCull::InstanceLightData;

// A mesh within the range of a light. The rendering server used for testing has no lights with a size, so they are set up by hand.
struct LitMesh {
	Instance mesh;
	Instance light;
	InstanceGeometryData *geometry_data = memnew(InstanceGeometryData);
	InstanceLightData *light_data = memnew(InstanceLightData);
	InstancePair pair;

	LitMesh(uint32_t p_layer_mask, uint32_t p_cull_mask, uint32_t p_caster_mask) {
		mesh.base_type = RSE::INSTANCE_MESH;
		mesh.base_data = geometry_data;
		mesh.layer_mask = p_layer_mask;
		light.base_type = RSE::INSTANCE_LIGHT;
		light.base_data = light_data;
		light_data->cull_mask = p_cull_mask;
		light_data->shadow_caster_mask = p_caster_mask;

		pair.a = &mesh;
		pair.b = &light;
		mesh.pairs.add(&pair.list_a);
		light.pairs.add(&pair.list_b);
		clear_dirty();
	}

	void clear_dirty() {
		while (light_data->is_shadow_dirty()) {
			light_data->decrement_shadow_dirty();
		}
	}

	bool enter_makes_dirty() {
		clear_dirty();
		RendererSceneCull::_instance_pair(&mesh, &light);
		return light_data->is_shadow_dirty();
	}

	bool update_makes_dirty() {
		clear_dirty();
		RendererSceneCull::_geometry_make_shadows_dirty(&mesh);
		return light_data->is_shadow_dirty();
	}

	bool leave_makes_dirty() {
		clear_dirty();
		RendererSceneCull::_instance_unpair(&light, &mesh);
		return light_data->is_shadow_dirty();
	}
};

constexpr uint32_t WORLD = 1 << 0;
constexpr uint32_t CHARACTERS = 1 << 16;

TEST_CASE("[SceneTree][RendererSceneCull] Meshes in the shadow caster mask make the shadow dirty") {
	LitMesh lit(WORLD | CHARACTERS, 0xFFFFFFFF, CHARACTERS);
	CHECK(lit.enter_makes_dirty());
	CHECK(lit.geometry_data->lights.has(&lit.light));
	CHECK(lit.update_makes_dirty());
	CHECK(lit.leave_makes_dirty());
	CHECK(lit.geometry_data->lights.is_empty());
}

TEST_CASE("[SceneTree][RendererSceneCull] Meshes outside of the shadow caster mask don't make the shadow dirty") {
	LitMesh lit(WORLD, 0xFFFFFFFF, CHARACTERS);
	CHECK_FALSE(lit.enter_makes_dirty());
	// It must still receive light.
	CHECK(lit.geometry_data->lights.has(&lit.light));
	CHECK_FALSE(lit.update_makes_dirty());
	CHECK_FALSE(lit.leave_makes_dirty());
	CHECK(lit.geometry_data->lights.is_empty());
}

TEST_CASE("[SceneTree][RendererSceneCull] Meshes that are not illuminated still make the shadow they cast dirty") {
	LitMesh lit(CHARACTERS, WORLD, CHARACTERS);
	CHECK(lit.enter_makes_dirty());
	CHECK(lit.geometry_data->lights.is_empty());
	CHECK(lit.update_makes_dirty());
	CHECK(lit.leave_makes_dirty());
}

TEST_CASE("[SceneTree][RendererSceneCull] Meshes that don't cast shadows don't make them dirty when entering or leaving") {
	LitMesh lit(CHARACTERS, 0xFFFFFFFF, CHARACTERS);
	lit.geometry_data->can_cast_shadows = false;
	CHECK_FALSE(lit.enter_makes_dirty());
	CHECK_FALSE(lit.leave_makes_dirty());
}

TEST_CASE("[SceneTree][RendererSceneCull] Changing the layers of a mesh makes the shadow dirty for the old and the new layers") {
	LitMesh lit(CHARACTERS, 0xFFFFFFFF, CHARACTERS);
	lit.enter_makes_dirty();

	// Same order as instance_set_layer_mask().
	CHECK(lit.leave_makes_dirty());
	lit.mesh.layer_mask = WORLD;
	CHECK_FALSE(lit.enter_makes_dirty());

	CHECK_FALSE(lit.leave_makes_dirty());
	lit.mesh.layer_mask = CHARACTERS;
	CHECK(lit.enter_makes_dirty());

	lit.leave_makes_dirty();
}

// Draws the shadow like RendererSceneCull does. Returns true if every caster was included, false if only the ones seen by the camera.
bool draw_shadow(InstanceLightData &p_light) {
	p_light.decrement_shadow_dirty();
	return p_light.is_shadow_update_full();
}

TEST_CASE("[RendererSceneCull] A single shadow change is drawn once, with all casters") {
	InstanceLightData light;
	CHECK(draw_shadow(light));

	light.make_shadow_dirty(20);
	light.make_shadow_dirty(20);
	CHECK(draw_shadow(light));
	CHECK_FALSE(light.is_shadow_dirty());

	// Every other frame.
	for (uint64_t frame = 22; frame < 30; frame += 2) {
		light.make_shadow_dirty(frame);
		CHECK(draw_shadow(light));
		CHECK_FALSE(light.is_shadow_dirty());
	}
}

TEST_CASE("[RendererSceneCull] A caster replaced across two frames is drawn twice, ending with all casters") {
	// Hiding a mesh or swapping its base unpairs it right away, but it or its replacement is only paired in the next frame.
	InstanceLightData light;
	CHECK(draw_shadow(light));

	light.make_shadow_dirty(20);
	light.make_shadow_dirty(21);
	CHECK_FALSE(draw_shadow(light));
	CHECK(light.is_shadow_dirty());
	CHECK(draw_shadow(light));
	CHECK_FALSE(light.is_shadow_dirty());

	// The next single change is drawn once again.
	light.make_shadow_dirty(30);
	CHECK(draw_shadow(light));
	CHECK_FALSE(light.is_shadow_dirty());
}

TEST_CASE("[RendererSceneCull] Shadows changing every frame use tighter culling, and end with all casters") {
	InstanceLightData light;
	CHECK(draw_shadow(light));

	light.make_shadow_dirty(10);
	CHECK(draw_shadow(light));

	for (uint64_t frame = 11; frame < 15; frame++) {
		light.make_shadow_dirty(frame);
		light.make_shadow_dirty(frame);
		CHECK_FALSE(draw_shadow(light));
		CHECK(light.is_shadow_dirty());
	}

	CHECK(draw_shadow(light));
	CHECK_FALSE(light.is_shadow_dirty());
}

TEST_CASE("[RendererSceneCull] Shadows seen by several cameras are drawn with all casters") {
	InstanceLightData light;
	CHECK(draw_shadow(light));

	light.detect_light_intersects_multiple_cameras(11);
	light.detect_light_intersects_multiple_cameras(11);
	light.make_shadow_dirty(10);
	light.make_shadow_dirty(11);
	CHECK(draw_shadow(light));
	CHECK_FALSE(light.is_shadow_dirty());
}

TEST_CASE("[RendererSceneCull] A shadow that was recorded but not drawn is drawn again, ending with all casters") {
	// _render_scene() does this for the frame in which path tracing takes over from rasterization.
	InstanceLightData light;
	CHECK(draw_shadow(light));

	light.make_shadow_dirty(20);
	CHECK(draw_shadow(light));
	light.make_shadow_dirty(20);
	CHECK(draw_shadow(light));
	CHECK_FALSE(light.is_shadow_dirty());

	// Casters that change every frame.
	light.make_shadow_dirty(21);
	CHECK_FALSE(draw_shadow(light));
	light.make_shadow_dirty(21);
	CHECK_FALSE(draw_shadow(light));
	CHECK(draw_shadow(light));
	CHECK_FALSE(light.is_shadow_dirty());
}

TEST_CASE("[RendererSceneCull] Camera hidden geometry is left out of camera views only") {
	using InstanceData = RendererSceneCull::InstanceData;
	const uint32_t mesh = uint32_t(RSE::INSTANCE_MESH) | uint32_t(InstanceData::FLAG_CAST_SHADOWS);

	// Without the flag nothing changes, in any kind of view.
	CHECK(InstanceData::is_drawn_in_camera_view(mesh, true));
	CHECK(InstanceData::is_drawn_in_camera_view(mesh, false));

	CHECK_FALSE(InstanceData::is_drawn_in_camera_view(mesh | InstanceData::FLAG_CAMERA_HIDDEN, true));
	// Reflection probes show what is only hidden from the camera.
	CHECK(InstanceData::is_drawn_in_camera_view(mesh | InstanceData::FLAG_CAMERA_HIDDEN, false));

	// Shadows-only geometry is drawn in no view, as before.
	CHECK_FALSE(InstanceData::is_drawn_in_camera_view(mesh | InstanceData::FLAG_CAST_SHADOWS_ONLY, true));
	CHECK_FALSE(InstanceData::is_drawn_in_camera_view(mesh | InstanceData::FLAG_CAST_SHADOWS_ONLY, false));
	CHECK_FALSE(InstanceData::is_drawn_in_camera_view(mesh | InstanceData::FLAG_CAST_SHADOWS_ONLY | InstanceData::FLAG_CAMERA_HIDDEN, false));

	// The shadow map culling reads FLAG_CAST_SHADOWS alone, which the flag leaves as it is.
	CHECK((InstanceData::FLAG_CAMERA_HIDDEN & (InstanceData::FLAG_CAST_SHADOWS | InstanceData::FLAG_CAST_SHADOWS_ONLY | InstanceData::FLAG_BASE_TYPE_MASK)) == 0);
}

TEST_CASE("[SceneTree][RendererSceneCull] The camera hidden flag reaches the instance and is off by default") {
	RenderingServer *rs = RenderingServer::get_singleton();
	const RID instance = rs->instance_create();
	RendererSceneCull::Instance *data = RendererSceneCull::singleton->instance_owner.get_or_null(instance);
	REQUIRE(data != nullptr);
	CHECK_FALSE(data->camera_hidden);
	rs->instance_geometry_set_flag(instance, RSE::INSTANCE_FLAG_CAMERA_HIDDEN, true);
	CHECK(data->camera_hidden);
	rs->instance_geometry_set_flag(instance, RSE::INSTANCE_FLAG_CAMERA_HIDDEN, false);
	CHECK_FALSE(data->camera_hidden);
	rs->free_rid(instance);
}

// Stands in for the buffers of a renderer, which the rendering server used for testing doesn't create.
class TestHistoryBuffers : public RenderSceneBuffers {
public:
	virtual void configure(const RenderSceneBuffersConfiguration *p_config) override {}
	virtual void set_fsr_sharpness(float p_fsr_sharpness) override {}
	virtual void set_texture_mipmap_bias(float p_texture_mipmap_bias) override {}
	virtual void set_anisotropic_filtering_level(RSE::ViewportAnisotropicFiltering p_anisotropic_filtering_level) override {}
	virtual void set_use_debanding(bool p_use_debanding) override {}
};

TEST_CASE("[RendererViewport] A temporal history reset applies to one 3D draw") {
	RendererViewport::Viewport viewport;
	Ref<TestHistoryBuffers> buffers;
	buffers.instantiate();
	CHECK_FALSE(buffers->get_temporal_history_reset());

	// Nothing was asked for: draws don't reset.
	CHECK_FALSE(RendererViewport::_begin_temporal_history_reset(&viewport, buffers));
	CHECK_FALSE(buffers->get_temporal_history_reset());
	RendererViewport::_end_temporal_history_reset(buffers);

	viewport.temporal_history_reset = true;
	CHECK(RendererViewport::_begin_temporal_history_reset(&viewport, buffers));
	CHECK(buffers->get_temporal_history_reset());
	RendererViewport::_end_temporal_history_reset(buffers);
	CHECK_FALSE(buffers->get_temporal_history_reset());

	// The next draw is an ordinary one again.
	CHECK_FALSE(RendererViewport::_begin_temporal_history_reset(&viewport, buffers));
	CHECK_FALSE(buffers->get_temporal_history_reset());
}

TEST_CASE("[RendererViewport] A temporal history reset waits for a viewport that has no buffers yet") {
	RendererViewport::Viewport viewport;
	viewport.temporal_history_reset = true;
	CHECK_FALSE(RendererViewport::_begin_temporal_history_reset(&viewport, Ref<RenderSceneBuffers>()));
	CHECK(viewport.temporal_history_reset);
	RendererViewport::_end_temporal_history_reset(Ref<RenderSceneBuffers>());

	Ref<TestHistoryBuffers> buffers;
	buffers.instantiate();
	CHECK(RendererViewport::_begin_temporal_history_reset(&viewport, buffers));
	CHECK_FALSE(viewport.temporal_history_reset);
}

} // namespace TestRendererSceneCull
