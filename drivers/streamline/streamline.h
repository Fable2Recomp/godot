/**************************************************************************/
/*  streamline.h                                                          */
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

#include "core/object/class_db.h" // IWYU pragma: keep
#include "core/object/object.h"
#include "core/os/thread_safe.h"
#include "core/templates/safe_refcount.h" // IWYU pragma: keep // Used with NGX_ENABLED.
#include "core/variant/binder_common.h" // IWYU pragma: keep
#include "core/variant/variant.h"
#include "drivers/streamline/streamline_data.h"

class Streamline : public Object {
	GDCLASS(Streamline, Object);
	_THREAD_SAFE_CLASS_
protected:
	static void _bind_methods();
	static Streamline *singleton;

#ifdef NGX_ENABLED
	// Set from any thread, read by the rendering thread. 0 stands for a value that is not a preset letter.
	SafeNumeric<uint32_t> ngx_dlss_preset{ '?' };
	SafeNumeric<uint32_t> ngx_dlss_rr_preset{ '?' };
#endif

public:
	static Streamline *get_singleton();
	static void register_singleton();
	// The project setting that everything from NVIDIA depends on. While it is off, none of it may be loaded or called.
	static bool is_dlss_enabled();

	void emit_marker(StreamlineMarkerType p_marker);
	void set_parameter(StreamlineParameterType p_parameter_type, const Variant &p_value);
	bool get_capability(StreamlineCapabilityType p_capability_type);

	void set_internal_parameter(const char *p_key, void *p_value);
	void *get_internal_parameter(StreamlineInternalParameterType p_internal_parameter_type);

	void update_project_settings();

#ifdef NGX_ENABLED
	// The presets last set through the project settings or set_parameter().
	char get_ngx_dlss_preset(bool p_ray_reconstruction) const { return (char)(p_ray_reconstruction ? ngx_dlss_rr_preset : ngx_dlss_preset).get(); }
#endif

	Streamline();
	virtual ~Streamline();
};

VARIANT_ENUM_CAST(StreamlineParameterType);
VARIANT_ENUM_CAST(StreamlineCapabilityType);
