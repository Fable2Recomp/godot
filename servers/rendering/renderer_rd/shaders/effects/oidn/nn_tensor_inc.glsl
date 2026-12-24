/**************************************************************************/
/*  nn_tensor_inc.glsl                                                    */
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

// Tensors and weights are half floats in groups of four channels, stored as height, width, channel.
// A tensor row holds one zero pixel after the last column, and one zero pixel precedes the tensor. A 3x3 kernel can then
// read the columns -1 and width without branches. Offsets point at pixel (0, 0).
//
// Include this before any declaration, because it enables extensions.
// NN_PACKED_HALF selects a version that needs no optional device feature.

#ifdef NN_PACKED_HALF

#define NN_VEC4 uvec2

vec4 nn_unpack(uvec2 p_value) {
	return vec4(unpackHalf2x16(p_value.x), unpackHalf2x16(p_value.y));
}

uvec2 nn_pack(vec4 p_value) {
	// The rounding of packHalf2x16 is up to the driver and some truncate, which adds a bias in every layer.
	// Rounding to the 10 bit mantissa first makes the conversion exact, except for denormals, whose error is too small to matter.
	vec4 value = uintBitsToFloat((floatBitsToUint(p_value) + 0x1000u) & 0xFFFFE000u);
	return uvec2(packHalf2x16(value.xy), packHalf2x16(value.zw));
}

#else

#extension GL_EXT_shader_16bit_storage : require

#define NN_VEC4 f16vec4

#define nn_unpack(m_value) vec4(m_value)
#define nn_pack(m_value) f16vec4(m_value)

#endif // NN_PACKED_HALF
