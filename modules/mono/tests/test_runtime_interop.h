/**************************************************************************/
/*  test_runtime_interop.h                                                */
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

#include "core/object/ref_counted.h"
#include "core/string/node_path.h"
#include "core/string/string_name.h"
#include "core/variant/array.h"
#include "core/variant/dictionary.h"
#include "core/variant/variant.h"
#include "tests/test_macros.h"

#include <cstring>
#include <new>

// The interop functions GodotSharp calls to dispose its native values (runtime_interop.cpp).
// They need no .NET runtime, so they can be called directly.
extern "C" {
void godotsharp_variant_destroy(Variant *p_self);
void godotsharp_string_name_destroy(StringName *p_self);
void godotsharp_node_path_destroy(NodePath *p_self);
void godotsharp_array_destroy(Array *p_self);
void godotsharp_dictionary_destroy(Dictionary *p_self);
}

namespace TestRuntimeInterop {

// The managed side passes a pointer into an unpinned managed object, which the GC may move while
// the destructor runs. The destroy functions must therefore read the value once, release it, and
// never go back to the caller's storage: neither to read it again nor to clear it (the managed
// Dispose() clears its own field). These tests stand in for the managed field with a byte buffer
// and check that the value is released exactly once and the buffer is left as it was.
template <typename T>
struct ManagedField {
	alignas(T) uint8_t bytes[sizeof(T)];
	uint8_t before[sizeof(T)];

	T *ptr() { return reinterpret_cast<T *>(bytes); }
	void snapshot() { memcpy(before, bytes, sizeof(T)); }
	bool untouched() const { return memcmp(before, bytes, sizeof(T)) == 0; }
};

TEST_CASE("[Mono][RuntimeInterop] Destroying a Variant releases it and leaves the caller's storage alone") {
	Ref<RefCounted> held;
	held.instantiate();
	REQUIRE(held->get_reference_count() == 1);

	ManagedField<Variant> field;
	new (field.bytes) Variant(held);
	CHECK(held->get_reference_count() == 2);
	field.snapshot();

	godotsharp_variant_destroy(field.ptr());

	CHECK(held->get_reference_count() == 1);
	CHECK(field.untouched());
}

TEST_CASE("[Mono][RuntimeInterop] Destroying an Array releases it and leaves the caller's storage alone") {
	Ref<RefCounted> held;
	held.instantiate();

	ManagedField<Array> field;
	new (field.bytes) Array;
	field.ptr()->push_back(held);
	CHECK(held->get_reference_count() == 2);
	field.snapshot();

	godotsharp_array_destroy(field.ptr());

	CHECK(held->get_reference_count() == 1);
	CHECK(field.untouched());
}

TEST_CASE("[Mono][RuntimeInterop] Destroying one of two Array references keeps the data alive") {
	Ref<RefCounted> held;
	held.instantiate();

	Array other;
	other.push_back(held);

	ManagedField<Array> field;
	new (field.bytes) Array(other);
	field.snapshot();

	godotsharp_array_destroy(field.ptr());

	CHECK(field.untouched());
	CHECK(other.size() == 1);
	CHECK(held->get_reference_count() == 2);
}

TEST_CASE("[Mono][RuntimeInterop] Destroying a Dictionary releases it and leaves the caller's storage alone") {
	Ref<RefCounted> held;
	held.instantiate();

	ManagedField<Dictionary> field;
	new (field.bytes) Dictionary;
	(*field.ptr())["key"] = held;
	CHECK(held->get_reference_count() == 2);
	field.snapshot();

	godotsharp_dictionary_destroy(field.ptr());

	CHECK(held->get_reference_count() == 1);
	CHECK(field.untouched());
}

TEST_CASE("[Mono][RuntimeInterop] Destroying a StringName leaves the caller's storage and other references alone") {
	StringName other("runtime_interop_destroy_test_name");

	ManagedField<StringName> shared;
	new (shared.bytes) StringName(other);
	shared.snapshot();
	godotsharp_string_name_destroy(shared.ptr());
	CHECK(shared.untouched());
	CHECK(other == StringName("runtime_interop_destroy_test_name"));
	CHECK(String(other) == "runtime_interop_destroy_test_name");

	// The last reference: the name leaves the table.
	ManagedField<StringName> last;
	new (last.bytes) StringName("runtime_interop_destroy_test_last_reference");
	last.snapshot();
	godotsharp_string_name_destroy(last.ptr());
	CHECK(last.untouched());
}

TEST_CASE("[Mono][RuntimeInterop] Destroying a NodePath leaves the caller's storage and other references alone") {
	NodePath other("Parent/Child:property");

	ManagedField<NodePath> shared;
	new (shared.bytes) NodePath(other);
	shared.snapshot();
	godotsharp_node_path_destroy(shared.ptr());
	CHECK(shared.untouched());
	CHECK(other.get_name_count() == 2);
	CHECK(String(other) == "Parent/Child:property");

	ManagedField<NodePath> last;
	new (last.bytes) NodePath("Only/Reference");
	last.snapshot();
	godotsharp_node_path_destroy(last.ptr());
	CHECK(last.untouched());
}

} // namespace TestRuntimeInterop
