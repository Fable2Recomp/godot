/**************************************************************************/
/*  test_canvas_item.cpp                                                  */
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

TEST_FORCE_LINK(test_canvas_item)

#include "scene/2d/node_2d.h"
#include "scene/resources/canvas_item_material.h"

namespace TestCanvasItem {

static int _count_instance_shader_parameters(const Node2D *p_node) {
	List<PropertyInfo> properties;
	p_node->get_property_list(&properties);
	int count = 0;
	for (const PropertyInfo &property : properties) {
		if (property.name.begins_with("instance_shader_parameters/")) {
			count++;
		}
	}
	return count;
}

TEST_CASE("[SceneTree][CanvasItem] Property list with and without a material") {
	// The item asks the rendering server for its instance shader parameters only when it
	// has a material of its own or uses its parent's. The list must come out the same
	// either way, and the item's other properties must not depend on the material.
	Node2D *parent = memnew(Node2D);
	Node2D *child = memnew(Node2D);
	parent->add_child(child);

	List<PropertyInfo> without_material;
	child->get_property_list(&without_material);
	CHECK(_count_instance_shader_parameters(child) == 0);

	// A material without instance uniforms lists none, and adds or removes no other property.
	Ref<CanvasItemMaterial> material;
	material.instantiate();
	child->set_material(material);
	CHECK(_count_instance_shader_parameters(child) == 0);
	List<PropertyInfo> with_material;
	child->get_property_list(&with_material);
	CHECK(with_material.size() == without_material.size());

	child->set_material(Ref<Material>());
	child->set_use_parent_material(true);
	parent->set_material(material);
	CHECK(_count_instance_shader_parameters(child) == 0);
	List<PropertyInfo> with_parent_material;
	child->get_property_list(&with_parent_material);
	CHECK(with_parent_material.size() == without_material.size());

	memdelete(parent);
}

} // namespace TestCanvasItem
