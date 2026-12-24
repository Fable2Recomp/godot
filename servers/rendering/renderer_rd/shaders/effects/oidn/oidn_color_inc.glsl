// Copyright 2018 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Changed for Godot Engine: ported from Open Image Denoise 2.5.1 (core/color.h) to GLSL,
// reduced to the PU transfer function, with bad values removed by integer tests.

#define OIDN_COLOR_MAX 65504.0
#define OIDN_PU_MAX 3.13511896 // oidn_pu_forward(OIDN_COLOR_MAX)

// Maps NaN and negative values to 0 and limits the rest to OIDN_COLOR_MAX. It works on the bits because drivers may assume
// that floats are never NaN or Inf. Everything above the bits of +Inf is either NaN or has the sign bit set.
vec3 oidn_sanitize_color(vec3 p_color) {
	uvec3 bits = floatBitsToUint(p_color);
	return uintBitsToFloat(mix(min(bits, floatBitsToUint(vec3(OIDN_COLOR_MAX))), uvec3(0u), greaterThan(bits, uvec3(0x7F800000u))));
}

float oidn_pu_forward(float p_value) {
	if (p_value <= 1.57945760e-06) {
		return 1.41283765e+03 * p_value;
	} else if (p_value <= 3.22087631e-02) {
		return 1.64593172 * pow(p_value, 4.31384981e-01) - 2.94139609e-03;
	} else {
		return 1.92653254e-01 * log(p_value + 6.26026094e-03) + 9.98620152e-01;
	}
}

float oidn_pu_inverse(float p_value) {
	if (p_value <= 2.23151711e-03) {
		return p_value / 1.41283765e+03;
	} else if (p_value <= 3.70974749e-01) {
		return pow((p_value + 2.94139609e-03) / 1.64593172, 1.0 / 4.31384981e-01);
	} else {
		return exp((p_value - 9.98620152e-01) / 1.92653254e-01) - 6.26026094e-03;
	}
}
