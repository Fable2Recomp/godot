// Copyright 2018 Intel Corporation
// Copyright 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Changed for Godot Engine: ported from Open Image Denoise 3.0.0-alpha (core/kpunet_model.h, core/math.h) to GLSL.

// Features per pixel. A feature is one of the outputs of the network after the pixel shuffle.
#define OIDN3_FEATURES_COARSEST 9
#define OIDN3_FEATURES_MIDDLE 14
#define OIDN3_FEATURES_FINEST 30

// First channel of each feature. The coarser levels have only the first ones.
#define OIDN3_FEATURE_FILTER 0
#define OIDN3_FEATURE_UPSAMPLE 9
#define OIDN3_FEATURE_BLEND 13
#define OIDN3_FEATURE_HIDDEN 14
#define OIDN3_FEATURE_HIDDEN_BLEND 18
#define OIDN3_FEATURE_HISTORY_GATE 19
#define OIDN3_FEATURE_RESAMPLE 20
#define OIDN3_FEATURE_HISTORY_BLEND 29

// Works on the bits because drivers may assume that floats are never NaN.
vec2 oidn3_nan_to_zero(vec2 p_value) {
	uvec2 bits = floatBitsToUint(p_value);
	return uintBitsToFloat(mix(bits, uvec2(0u), greaterThan(bits & 0x7FFFFFFFu, uvec2(0x7F800000u))));
}

// Rounds to the nearest half float, or to the even one of two. Some drivers truncate in imageStore(), and the history would
// lose energy every frame.
vec4 oidn3_round_to_half(vec4 p_value) {
	uvec4 bits = floatBitsToUint(p_value);
	vec4 normal = uintBitsToFloat((bits + 0xFFFu + ((bits >> 13) & 1u)) & 0xFFFFE000u);
	vec4 denormal = roundEven(p_value * 16777216.0) / 16777216.0; // The denormals are the multiples of 2^-24.
	return mix(normal, denormal, lessThan(abs(p_value), vec4(6.103515625e-05)));
}

float oidn3_sigmoid(float p_value) {
	return 1.0 / (1.0 + exp(-p_value));
}

#define oidn3_softmax(m_values, m_count) \
	{ \
		float highest = m_values[0]; \
		for (int s = 1; s < m_count; s++) { \
			highest = max(highest, m_values[s]); \
		} \
		float sum = 0.0; \
		for (int s = 0; s < m_count; s++) { \
			m_values[s] = exp(m_values[s] - highest); \
			sum += m_values[s]; \
		} \
		for (int s = 0; s < m_count; s++) { \
			m_values[s] /= sum; \
		} \
	}
