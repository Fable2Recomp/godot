/**************************************************************************/
/*  ngx_frame_generation.h                                                */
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

#include <cstdint>

// DLSS Frame Generation through NGX, where Streamline is unavailable (Linux).
//
// NGX generates the in-between image; presenting it is the application's job (DLSS-FG
// Programming Guide, 7). The renderer publishes the frame's depth, motion vectors and camera
// each frame it upscales with DLSS and frame generation is asked for; the Vulkan driver reads
// them when that frame is presented, evaluates frame generation on the finished backbuffer, and
// presents the generated image ahead of the rendered one.
//
// Plain types only, so the renderer can include this without the Vulkan headers.
struct NGXFrameGenerationInputs {
	struct Image {
		void *image = nullptr; // VkImage
		void *view = nullptr; // VkImageView
		uint32_t format = 0; // VkFormat
		uint32_t width = 0;
		uint32_t height = 0;
		bool depth_aspect = false;
	};

	Image depth; // In VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL when the frame is presented.
	Image motion_vectors; // Likewise; pixel units after mvec_scale.

	// Row-major, multiplying a row vector from the left (the NGX convention).
	float camera_view_to_clip[16] = {};
	float clip_to_camera_view[16] = {};
	float clip_to_prev_clip[16] = {};
	float prev_clip_to_clip[16] = {};

	float jitter[2] = {};
	float mvec_scale[2] = {};
	float camera_pos[3] = {};
	float camera_up[3] = {};
	float camera_right[3] = {};
	float camera_forward[3] = {};
	float camera_near = 0.0f;
	float camera_far = 0.0f;
	float camera_fov = 0.0f;
	float camera_aspect = 0.0f;
	bool depth_inverted = true;
	bool reset = false;
};

// Renderer side: the inputs for the frame being recorded. Consumed by that frame's present, or
// dropped when the next frame begins without one.
void ngx_frame_generation_publish(const NGXFrameGenerationInputs &p_inputs);

// Whether it could not be started although NGX reports it as available.
bool ngx_frame_generation_has_failed();

// Releases the frame generation feature and its resources. Called before NGX shuts down.
void ngx_frame_generation_shutdown();
