/**************************************************************************/
/*  test_raytraced_shadow_rays.cpp                                        */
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

TEST_FORCE_LINK(test_raytraced_shadow_rays)

#include "core/math/plane.h"
#include "core/math/projection.h"
#include "core/math/random_pcg.h"

namespace TestRaytracedShadowRays {

// C++ version of the maths in raytraced_shadow.glsl: where the shadow ray of a pixel starts. Keep both the same.

static constexpr float SHADOW_BIAS_PIXELS = 0.5f;
static constexpr float SHADOW_POSITION_ERROR = 2e-6f;
static constexpr float SHADOW_RETRY_VIEW_BIAS_PIXELS = 0.25f;
static constexpr float SHADOW_RETRY_LIGHT_BIAS_PIXELS = 0.05f;

// The depth buffer of a view that looks at flat surfaces: the nearest one in front of the camera, or 0 for the sky.
struct TestView {
	Projection view_projection; // View space to clip space, with reversed depth, as given to the shader's inverse.
	Projection inv_projection;
	Transform3D camera;
	Vector2i size = Vector2i(1920, 1080);
	struct Surface {
		Plane plane; // In view space.
		int first_column = 0;
		int last_column = INT32_MAX;
	};
	LocalVector<Surface> surfaces;

	void setup(const Projection &p_projection, const Vector2 &p_jitter) {
		// Same as RenderSceneDataRD::get_view_projection().
		Projection correction;
		correction.set_depth_correction(true);
		correction.add_jitter_offset(p_jitter);
		view_projection = correction * p_projection;
		inv_projection = view_projection.inverse();
	}

	Vector3 get_view_position(const Vector2 &p_pixel, float p_depth) const {
		const Vector2 ndc = (p_pixel + Vector2(0.5, 0.5)) / Vector2(size) * 2.0 - Vector2(1.0, 1.0);
		const Vector4 position = inv_projection.xform(Vector4(ndc.x, ndc.y, p_depth, 1.0));
		return Vector3(position.x, position.y, position.z) / position.w;
	}

	// Stands in for the texture and the rasterizer, not part of the shader.
	float fetch_depth(const Vector2i &p_pixel) const {
		const Vector3 from = get_view_position(p_pixel, 1.0);
		const Vector3 to = get_view_position(p_pixel, 0.5);
		const Vector3 direction = (to - from).normalized();
		real_t nearest = INFINITY;
		for (const Surface &surface : surfaces) {
			if (p_pixel.x < surface.first_column || p_pixel.x > surface.last_column) {
				continue;
			}
			const real_t slope = surface.plane.normal.dot(direction);
			const real_t distance = -surface.plane.distance_to(from) / slope;
			if (slope != 0.0 && distance > 0.0) {
				nearest = MIN(nearest, distance);
			}
		}
		if (!Math::is_finite(nearest)) {
			return 0.0;
		}
		const Vector3 hit = from + direction * nearest;
		const Vector4 clip = view_projection.xform(Vector4(hit.x, hit.y, hit.z, 1.0));
		return MAX(clip.z / clip.w, real_t(0.0));
	}

	Vector3 get_surface_step(const Vector2i &p_pixel, const Vector2i &p_axis, float p_depth, const Vector3 &p_position) const {
		const Vector2i before = p_pixel - p_axis;
		const Vector2i after = p_pixel + p_axis;
		const float depth_before = before.x >= 0 && before.y >= 0 ? fetch_depth(before) : 0.0f;
		const float depth_after = after.x < size.x && after.y < size.y ? fetch_depth(after) : 0.0f;
		if (depth_before == 0.0f && depth_after == 0.0f) {
			return get_view_position(after, p_depth) - p_position;
		}
		if (depth_before == 0.0f || (depth_after != 0.0f && Math::abs(depth_after - p_depth) <= Math::abs(depth_before - p_depth))) {
			return get_view_position(after, depth_after) - p_position;
		}
		return p_position - get_view_position(before, depth_before);
	}

	struct Ray {
		Vector3 position; // World space.
		Vector3 normal;
		Vector3 origin;
		Vector3 retry_origin; // Used when the first ray hits something close.
		float pixel_size = 0.0f;
	};

	Ray get_ray(const Vector2i &p_pixel, const Vector3 &p_direction, float p_lod_threshold) const {
		Ray ray;
		const float depth = fetch_depth(p_pixel);
		const Vector3 view_position = get_view_position(p_pixel, depth);
		ray.pixel_size = get_view_position(Vector2(p_pixel) + Vector2(1.0, 0.0), depth).distance_to(view_position);

		const Vector3 step_x = get_surface_step(p_pixel, Vector2i(1, 0), depth, view_position);
		const Vector3 step_y = get_surface_step(p_pixel, Vector2i(0, 1), depth, view_position);
		ray.normal = camera.basis.xform(step_x.normalized().cross(step_y.normalized()));
		const float normal_length = ray.normal.length();
		ray.normal = normal_length > 1e-6f ? ray.normal / normal_length : p_direction;
		ray.normal = ray.normal.dot(p_direction) < 0.0 ? -ray.normal : ray.normal;

		ray.position = camera.xform(view_position);
		const Vector3 position_abs = ray.position.abs();
		const float position_error = MAX(position_abs.x, MAX(position_abs.y, position_abs.z)) * SHADOW_POSITION_ERROR;
		const float bias = ray.pixel_size * (SHADOW_BIAS_PIXELS + p_lod_threshold) + position_error;
		ray.origin = ray.position + ray.normal * bias;
		const Vector3 to_camera = camera.basis.xform((get_view_position(p_pixel, 1.0) - view_position).normalized());
		const Vector3 retry_offset = to_camera * SHADOW_RETRY_VIEW_BIAS_PIXELS + p_direction * SHADOW_RETRY_LIGHT_BIAS_PIXELS;
		ray.retry_origin = ray.position + retry_offset * ray.pixel_size + to_camera * position_error;
		return ray;
	}
};

static Vector3 random_direction(RandomPCG &r_random) {
	Vector3 direction;
	do {
		direction = Vector3(r_random.random(-1.0f, 1.0f), r_random.random(-1.0f, 1.0f), r_random.random(-1.0f, 1.0f));
	} while (direction.length_squared() < 0.01 || direction.length_squared() > 1.0);
	return direction.normalized();
}

static Projection make_perspective(float p_fov) {
	return Projection::create_perspective(p_fov, 1920.0 / 1080.0, 0.05, 4000.0);
}

TEST_CASE("[RaytracedShadowRays] Rays start on the lit side of a surface, close to it") {
	RandomPCG random(1234);
	uint32_t tested = 0;
	uint32_t wrong_position = 0;
	uint32_t wrong_normal = 0;
	uint32_t wrong_side = 0;
	uint32_t too_far = 0;
	uint32_t retry_wrong_side = 0;
	for (uint32_t i = 0; i < 5000; i++) {
		TestView view;
		const Vector2 jitter = Vector2(random.random(-1.0f, 1.0f), random.random(-1.0f, 1.0f)) / Vector2(view.size);
		Projection projection = make_perspective(random.random(30.0f, 110.0f));
		if (i % 2) {
			// The second eye of a stereo view: its projection starts at the view space of the main camera.
			projection = projection * Projection(Transform3D(Basis(), Vector3(-0.03, 0.0, 0.0)));
		}
		view.setup(projection, jitter);
		view.camera = Transform3D(Basis(random_direction(random), random.random(0.0f, 6.0f)), random_direction(random) * random.random(0.0f, 2000.0f));

		const Vector2i pixel(random.random(1, view.size.x - 2), random.random(1, view.size.y - 2));
		const Vector3 eye = view.get_view_position(pixel, 1.0);
		const Vector3 look = (view.get_view_position(pixel, 0.5) - eye).normalized();
		const float distance = Math::exp(random.random(Math::log(0.3f), Math::log(300.0f)));
		Vector3 normal = random_direction(random);
		if (Math::abs(normal.dot(look)) < 0.1) {
			continue; // Grazing views are inexact by nature.
		}
		const Vector3 hit = eye + look * distance;
		view.surfaces.push_back({ Plane(normal, hit) });

		const Vector3 light = random_direction(random);
		const Vector3 world_normal = view.camera.basis.xform(normal);
		if (Math::abs(world_normal.dot(light)) < 0.02) {
			continue; // The side of the light is as good as undefined.
		}
		const Vector3 lit_normal = world_normal.dot(light) < 0.0 ? -world_normal : world_normal;
		const TestView::Ray ray = view.get_ray(pixel, light, 1.0f);
		const Vector3 world_hit = view.camera.xform(hit);
		tested++;
		wrong_position += ray.position.distance_to(world_hit) > 1e-3 * (distance + 1.0) + 1e-3 ? 1 : 0;
		wrong_normal += ray.normal.dot(lit_normal) < 0.98 ? 1 : 0;
		const real_t height = lit_normal.dot(ray.origin - world_hit);
		wrong_side += height <= 0.0 ? 1 : 0;
		if (lit_normal.dot(view.camera.basis.xform(look)) < 0.0) {
			// The camera is on the side of the light. This origin doesn't need the normal to stay there.
			retry_wrong_side += lit_normal.dot(ray.retry_origin - world_hit) <= 0.0 ? 1 : 0;
		}
		// 1.5 pixels, and the rounding error of positions up to 2300 m from the origin.
		too_far += height > ray.pixel_size * 1.6 + 0.01 ? 1 : 0;
	}
	CHECK(tested > 3000);
	CHECK(wrong_position == 0);
	CHECK(wrong_normal == 0);
	CHECK_MESSAGE(wrong_side == 0, "A ray that starts behind its surface hits it: shadow acne.");
	CHECK_MESSAGE(retry_wrong_side == 0, "The second ray must not start behind a lit surface either.");
	CHECK_MESSAGE(too_far == 0, "A ray that starts too far away misses contacts: detached shadows.");
}

TEST_CASE("[RaytracedShadowRays] Normals don't mix surfaces at an edge") {
	const Vector2i pixel(700, 400);
	const Vector3 light = Vector3(0.3, 0.5, 1.0).normalized();
	const Vector3 near_normal = Vector3(0.5, 0.2, 1.0).normalized();
	for (uint32_t i = 0; i < 4; i++) {
		TestView view;
		view.setup(make_perspective(75.0f), Vector2());
		TestView::Surface near_surface = { Plane(near_normal, Vector3(0, 0, -5)) };
		if (i & 1) {
			near_surface.first_column = pixel.x;
		} else {
			near_surface.last_column = pixel.x;
		}
		view.surfaces.push_back(near_surface);
		if (i & 2) {
			view.surfaces.push_back({ Plane(Vector3(0, 0, 1), Vector3(0, 0, -50)) }); // Otherwise it ends at the sky.
		}
		CAPTURE(i);
		CHECK(view.get_ray(pixel, light, 0.0f).normal.dot(near_normal) > 0.99);
	}
}

TEST_CASE("[RaytracedShadowRays] The offset covers the mesh LOD error on screen") {
	TestView view;
	view.setup(make_perspective(75.0f), Vector2());
	view.surfaces.push_back({ Plane(Vector3(0, 0, 1), Vector3(0, 0, -20)) });
	const Vector3 light = Vector3(0.3, 0.5, 1.0).normalized();
	for (const float lod_threshold : { 0.0f, 1.0f, 4.0f }) {
		const TestView::Ray ray = view.get_ray(Vector2i(700, 400), light, lod_threshold);
		CHECK(ray.position.distance_to(ray.origin) >= ray.pixel_size * lod_threshold);
		CHECK(ray.position.distance_to(ray.origin) <= ray.pixel_size * (lod_threshold + 0.6));
	}
}

} // namespace TestRaytracedShadowRays
