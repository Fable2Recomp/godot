/**************************************************************************/
/*  test_dynamic_bvh.cpp                                                  */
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

TEST_FORCE_LINK(test_dynamic_bvh)

#include "core/math/dynamic_bvh.h"
#include "core/math/geometry_3d.h"
#include "core/math/random_pcg.h"

namespace TestDynamicBVH {

struct CountHits {
	LocalVector<int> *hits = nullptr;
	bool operator()(void *p_data) {
		(*hits)[int(uintptr_t(p_data))]++;
		return false;
	}
};

// Keeps the coordinates exactly representable, so that rounding can't change the result.
static Vector3 random_vector(RandomPCG &r_random, int p_from, int p_to) {
	return Vector3(r_random.random(p_from * 4, p_to * 4), r_random.random(p_from * 4, p_to * 4), r_random.random(p_from * 4, p_to * 4)) * 0.25;
}

TEST_CASE("[DynamicBVH] Convex query finds the same boxes as testing them one by one") {
	RandomPCG random(1234);

	constexpr int BOX_COUNT = 500;
	DynamicBVH bvh;
	LocalVector<AABB> boxes;
	for (int i = 0; i < BOX_COUNT; i++) {
		const AABB box(random_vector(random, -40, 40), random_vector(random, 1, 6));
		boxes.push_back(box);
		bvh.insert(box, (void *)uintptr_t(i));
	}

	int found = 0;
	int mismatches = 0;
	for (int query = 0; query < 50; query++) {
		const Vector3 origin = random_vector(random, -30, 30);
		const real_t radius = random.random(5, 20);
		const real_t z = (query % 2) ? 1 : -1;

		// Same volume as half of a dual paraboloid shadow.
		const Transform3D transform(Basis(), origin);
		const Plane planes[6] = {
			transform.xform(Plane(Vector3(0, 0, z), radius)),
			transform.xform(Plane(Vector3(1, 0, z).normalized(), radius)),
			transform.xform(Plane(Vector3(-1, 0, z).normalized(), radius)),
			transform.xform(Plane(Vector3(0, 1, z).normalized(), radius)),
			transform.xform(Plane(Vector3(0, -1, z).normalized(), radius)),
			transform.xform(Plane(Vector3(0, 0, -z), 0)),
		};
		const Vector<Vector3> points = Geometry3D::compute_convex_mesh_points(planes, 6);

		LocalVector<int> hits;
		hits.resize_initialized(BOX_COUNT);
		CountHits count_hits;
		count_hits.hits = &hits;
		bvh.convex_query(planes, 6, points.ptr(), points.size(), count_hits);

		for (int i = 0; i < BOX_COUNT; i++) {
			const int expected = boxes[i].intersects_convex_shape(planes, 6, points.ptr(), points.size()) ? 1 : 0;
			found += expected;
			mismatches += hits[i] != expected;
		}
	}

	CHECK(found > 0);
	CHECK(mismatches == 0);
}

TEST_CASE("[DynamicBVH] Convex query rejects boxes that are only separated by one of their own faces") {
	// A thin tetrahedron along the diagonal. Its planes alone don't separate it from the box.
	const Vector3 points[4] = { Vector3(0, 0, 0), Vector3(10, 10, 0), Vector3(10, 10, 1), Vector3(10, 9, 0) };
	const Plane planes[1] = { Plane(Vector3(0, 0, 1), 1) };

	DynamicBVH bvh;
	bvh.insert(AABB(Vector3(11, 0, 0), Vector3(1, 1, 1)), (void *)uintptr_t(0));
	bvh.insert(AABB(Vector3(9, 9, 0), Vector3(1, 1, 1)), (void *)uintptr_t(1));

	LocalVector<int> hits;
	hits.resize_initialized(2);
	CountHits count_hits;
	count_hits.hits = &hits;

	bvh.convex_query(planes, 1, points, 4, count_hits);
	CHECK(hits[0] == 0);
	CHECK(hits[1] == 1);

	// Without points there is no shape.
	bvh.convex_query(planes, 1, nullptr, 0, count_hits);
	CHECK(hits[0] == 0);
	CHECK(hits[1] == 1);
}

} // namespace TestDynamicBVH
