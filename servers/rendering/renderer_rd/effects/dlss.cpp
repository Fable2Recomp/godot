/**************************************************************************/
/*  dlss.cpp                                                              */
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

#include "dlss.h"

#ifdef STREAMLINE_ENABLED
#define ENABLE_DLSS 1
#endif

#ifdef ENABLE_DLSS
#include "drivers/streamline/streamline_context.h"
#include "servers/rendering/renderer_rd/storage_rd/material_storage.h"
#include "servers/rendering/renderer_rd/uniform_set_cache_rd.h"
#endif

using namespace RendererRD;

#ifdef ENABLE_DLSS

// Texture layout/state constants (avoid including Vulkan/D3D12 headers here).
static constexpr uint64_t DLSS_VK_IMAGE_LAYOUT_SHADER_READ_ONLY = 5;
static constexpr uint64_t DLSS_D3D12_RESOURCE_STATE_NON_PIXEL_SR = 0x40;
static constexpr float DLSS_OPTIMAL_MODE_MAX_DISTANCE = 1000000.0f;
namespace RendererRD {
class DLSSContextInner : public DLSSContext {
public:
	sl::ViewportHandle viewport;
	sl::Constants constants;
	sl::DLSSOptions currentDlssOptions;
	sl::DLSSOptimalSettings currentOptimalSettings;
	sl::DLSSDOptions currentDlssDOptions; // DLSS Ray Reconstruction options
	bool history_valid = false; // False until this context has evaluated a frame.
	bool history_rr = false; // Whether that history belongs to Ray Reconstruction.

	DLSSContextInner();
	virtual ~DLSSContextInner();

	sl::DLSSMode find_optimal_mode(uint32_t outputWidth, uint32_t outputHeight, uint32_t desiredWidth, uint32_t desiredHeight, sl::DLSSOptimalSettings &out_optimalSettings, bool use_dlss_rr = false) {
		// For DLSS-RR, use the DLSS-D API; for regular DLSS, use the standard DLSS API
		if (use_dlss_rr) {
			if (StreamlineContext::get().slDLSSDGetOptimalSettings == nullptr) {
				return sl::DLSSMode::eOff;
			}
		} else {
			if (StreamlineContext::get().slDLSSGetOptimalSettings == nullptr) {
				return sl::DLSSMode::eOff;
			}
		}

		sl::DLSSMode modes[] = { sl::DLSSMode::eDLAA, sl::DLSSMode::eMaxQuality, sl::DLSSMode::eBalanced, sl::DLSSMode::eMaxPerformance, sl::DLSSMode::eUltraPerformance };
		sl::DLSSOptimalSettings settings[sizeof(modes) / sizeof(modes[0])];
		bool validSettings[sizeof(modes) / sizeof(modes[0])];
		Vector2 distance[sizeof(modes) / sizeof(modes[0])];
		memset(validSettings, 0, sizeof(validSettings));

		for (size_t i = 0; i < sizeof(modes) / sizeof(modes[0]); i++) {
			sl::Result result;

			if (use_dlss_rr) {
				sl::DLSSDOptions dlssDOptions = {};
				dlssDOptions.outputWidth = outputWidth;
				dlssDOptions.outputHeight = outputHeight;
				dlssDOptions.mode = modes[i];
				sl::DLSSDOptimalSettings dlssDSettings;
				result = StreamlineContext::get().slDLSSDGetOptimalSettings(dlssDOptions, dlssDSettings);
				if (result == sl::Result::eOk) {
					// Copy to common settings struct
					settings[i].optimalRenderWidth = dlssDSettings.optimalRenderWidth;
					settings[i].optimalRenderHeight = dlssDSettings.optimalRenderHeight;
					settings[i].optimalSharpness = dlssDSettings.optimalSharpness;
					settings[i].renderWidthMin = dlssDSettings.renderWidthMin;
					settings[i].renderHeightMin = dlssDSettings.renderHeightMin;
					settings[i].renderWidthMax = dlssDSettings.renderWidthMax;
					settings[i].renderHeightMax = dlssDSettings.renderHeightMax;
				}
			} else {
				sl::DLSSOptions dlssOptions = {};
				dlssOptions.outputWidth = outputWidth;
				dlssOptions.outputHeight = outputHeight;
				dlssOptions.mode = modes[i];
				result = StreamlineContext::get().slDLSSGetOptimalSettings(dlssOptions, settings[i]);
			}

			if (result != sl::Result::eOk) {
				continue;
			}

			sl::DLSSOptimalSettings &optimalSettings = settings[i];
			if (desiredWidth >= optimalSettings.renderWidthMin &&
					desiredWidth <= optimalSettings.renderWidthMax &&
					desiredHeight >= optimalSettings.renderHeightMin &&
					desiredHeight <= optimalSettings.renderHeightMax) {
				validSettings[i] = true;
				distance[i] = Vector2(fabsf((float)optimalSettings.optimalRenderWidth - (float)desiredWidth), fabsf((float)optimalSettings.optimalRenderHeight - (float)desiredHeight));
			}
		}

		// now select the closest match
		Vector2 closestDistance(DLSS_OPTIMAL_MODE_MAX_DISTANCE, DLSS_OPTIMAL_MODE_MAX_DISTANCE);
		int closestDistanceMatch = -1;
		for (size_t i = 0; i < sizeof(modes) / sizeof(modes[0]); i++) {
			if (validSettings[i]) {
				if (distance[i].length_squared() < closestDistance.length_squared()) {
					closestDistanceMatch = i;
					closestDistance = distance[i];
				}
			}
		}

		if (closestDistanceMatch != -1) {
			out_optimalSettings = settings[closestDistanceMatch];
			return modes[closestDistanceMatch];
		}

		ERR_FAIL_V_MSG(sl::DLSSMode::eOff, "Couldn't find an appropriate DLSS mode.");
	}
}; // end class
}; // end namespace RendererRD

static Vector<unsigned int> g_dlss_freeViewportIndices;
static unsigned int g_dlss_viewportIndex = 1;

DLSSContextInner::~DLSSContextInner() {
	g_dlss_freeViewportIndices.push_back((unsigned int)viewport);
}

DLSSContextInner::DLSSContextInner() {
	if (g_dlss_freeViewportIndices.size() == 0) {
		g_dlss_freeViewportIndices.push_back(g_dlss_viewportIndex++);
	}
	viewport = g_dlss_freeViewportIndices[g_dlss_freeViewportIndices.size() - 1];
	g_dlss_freeViewportIndices.remove_at(g_dlss_freeViewportIndices.size() - 1);
}

DLSSEffect::DLSSEffect() {
	// Initialize motion vector decode shader
	Vector<String> modes;
	modes.push_back("\n");
	shaders.mvec_decode_shader.initialize(modes, "");
	shaders.mvec_decode_version = shaders.mvec_decode_shader.version_create();
	shaders.mvec_decode_pipeline = RD::get_singleton()->compute_pipeline_create(shaders.mvec_decode_shader.version_get_shader(shaders.mvec_decode_version, 0));
	RD::get_singleton()->set_resource_name(shaders.mvec_decode_pipeline, "DLSS Motion Vector Decode Pipeline");
}

DLSSEffect::~DLSSEffect() {
	// Deinitialize motion vector decode
	shaders.mvec_decode_shader.version_free(shaders.mvec_decode_version);
}

DLSSContext *DLSSEffect::create_context(Size2i p_internal_size, Size2i p_target_size) {
	DLSSContextInner *context = memnew(RendererRD::DLSSContextInner);

	context->currentDlssOptions.mode = context->find_optimal_mode(p_target_size.width, p_target_size.height, p_internal_size.width, p_internal_size.height, context->currentOptimalSettings);
	context->currentDlssOptions.outputWidth = p_target_size.width;
	context->currentDlssOptions.outputHeight = p_target_size.height;

	context->is_d3d12 = (RD::get_singleton()->get_device_api_name().to_lower() == "d3d12");

	return context;
}

static sl::float4x4 sl_make_identity_matrix() {
	sl::float4x4 ret;
	ret.setRow(0, sl::float4(1.0f, 0.0f, 0.0f, 0.0f));
	ret.setRow(1, sl::float4(0.0f, 1.0f, 0.0f, 0.0f));
	ret.setRow(2, sl::float4(0.0f, 0.0f, 1.0f, 0.0f));
	ret.setRow(3, sl::float4(0.0f, 0.0f, 0.0f, 1.0f));
	return ret;
}

static sl::float4x4 sl_convert_matrix(const Projection &mtx) {
	sl::float4x4 ret;
	ret.setRow(0, sl::float4(mtx.columns[0].x, mtx.columns[1].x, mtx.columns[2].x, mtx.columns[3].x));
	ret.setRow(1, sl::float4(mtx.columns[0].y, mtx.columns[1].y, mtx.columns[2].y, mtx.columns[3].y));
	ret.setRow(2, sl::float4(mtx.columns[0].z, mtx.columns[1].z, mtx.columns[2].z, mtx.columns[3].z));
	ret.setRow(3, sl::float4(mtx.columns[0].w, mtx.columns[1].w, mtx.columns[2].w, mtx.columns[3].w));
	return ret;
}

static sl::float3 sl_convert_vector(const Vector3 &vec) {
	return sl::float3(vec.x, vec.y, vec.z);
}

void DLSSEffect::upscale(const DLSSContext::Parameters &p_params) {
	DLSSContextInner *context = (DLSSContextInner *)p_params.context;

	// Delay enablement
	if (context->delay > 0) {
		--context->delay;
		return;
	}

	// If DLSS is not loaded, escape early
	if (StreamlineContext::get().slDLSSSetOptions == nullptr) {
		return;
	}

	// No frame token yet (first draw before the main loop started).
	if (StreamlineContext::get().render_token == nullptr) {
		return;
	}

	context->last_parameters = p_params;
	context->last_effect = this;

	// Decode mvecs
	{
		RD::get_singleton()->draw_command_begin_label("Decode Invalid Motion Vectors");
		UniformSetCacheRD *uniform_set_cache = UniformSetCacheRD::get_singleton();
		ERR_FAIL_NULL(uniform_set_cache);
		MaterialStorage *material_storage = MaterialStorage::get_singleton();
		ERR_FAIL_NULL(material_storage);

		// setup our uniforms
		RD::Uniform u_velocity_image(RD::UNIFORM_TYPE_IMAGE, 0, p_params.velocity);
		RD::Uniform u_depth_texture(RD::UNIFORM_TYPE_TEXTURE, 0, p_params.depth);

		RD::ComputeListID compute_list = RD::get_singleton()->compute_list_begin();

		RID shader = shaders.mvec_decode_shader.version_get_shader(shaders.mvec_decode_version, 0);
		ERR_FAIL_COND(shader.is_null());

		RD::get_singleton()->compute_list_bind_compute_pipeline(compute_list, shaders.mvec_decode_pipeline);
		RD::get_singleton()->compute_list_bind_uniform_set(compute_list, uniform_set_cache->get_cache(shader, 0, u_velocity_image), 0);
		RD::get_singleton()->compute_list_bind_uniform_set(compute_list, uniform_set_cache->get_cache(shader, 1, u_depth_texture), 1);

		auto texture_format = RD::get_singleton()->texture_get_format(p_params.velocity);

		float push_constants[20];
		push_constants[0] = texture_format.width;
		push_constants[1] = texture_format.height;
		push_constants[2] = 0.0f;
		push_constants[3] = 0.0f;
		memcpy(push_constants + 4, &p_params.reprojection.columns[0].x, sizeof(float) * 16);
		RD::get_singleton()->compute_list_set_push_constant(compute_list, push_constants, sizeof(push_constants));

		RD::get_singleton()->compute_list_dispatch_threads(compute_list, texture_format.width, texture_format.height, 1);
		RD::get_singleton()->compute_list_add_barrier(compute_list);

		RD::get_singleton()->compute_list_end();
		RD::get_singleton()->draw_command_end_label();
	}

	// Inject DLSS into the render graph
	RD::CallbackResource res[9]; // Increased for DLSS-RR buffers
	int num_resources = 0;
	res[num_resources++].rid = p_params.color;
	res[num_resources++].rid = p_params.output;
	res[num_resources++].rid = p_params.depth;
	res[num_resources++].rid = p_params.velocity;

	// Add DLSS-RR buffers if provided
	if (p_params.dlss_rr) {
		if (p_params.dlss_rr_diffuse_albedo.is_valid()) {
			res[num_resources++].rid = p_params.dlss_rr_diffuse_albedo;
		}
		if (p_params.dlss_rr_specular_albedo.is_valid()) {
			res[num_resources++].rid = p_params.dlss_rr_specular_albedo;
		}
		if (p_params.dlss_rr_normal_roughness.is_valid()) {
			res[num_resources++].rid = p_params.dlss_rr_normal_roughness;
		}
		if (p_params.dlss_rr_specular_motion_vectors.is_valid()) {
			res[num_resources++].rid = p_params.dlss_rr_specular_motion_vectors;
		}
		if (p_params.dlss_rr_transparency_layer.is_valid()) {
			res[num_resources++].rid = p_params.dlss_rr_transparency_layer;
		}
	}

	for (int i = 0; i < num_resources; i++) {
		res[i].usage = RD::CALLBACK_RESOURCE_USAGE_TEXTURE_SAMPLE;
	}
	RD::get_singleton()->driver_callback_add((RDD::DriverCallback)DLSSEffect::_upscale_internal_graph_callback, p_params.context, VectorView<RD::CallbackResource>(res, num_resources));
}

void DLSSEffect::_upscale_internal(RDD::CommandBufferID cmdid, const DLSSContext::Parameters &p_params) {
	DLSSContextInner *context = (DLSSContextInner *)p_params.context;

	void *nativeCmdlist = RD::get_singleton()->get_device_driver()->command_buffer_get_native_handle(cmdid);

	// Helper function for tagging resources.
	auto assignResource = [context](sl::Resource *resources, sl::ResourceTag *resourceTags, int &numResources, RID textureRID, sl::BufferType bufferType, sl::ResourceLifecycle lifecycle) {
		if (!textureRID.is_valid() || textureRID.is_null()) {
			return;
		}

		RD::TextureFormat texture_format = RD::get_singleton()->texture_get_format(textureRID);
		uint64_t texture_image = RD::get_singleton()->get_driver_resource(RD::DriverResource::DRIVER_RESOURCE_TEXTURE, textureRID);
		uint64_t texture_view = RD::get_singleton()->get_driver_resource(RD::DriverResource::DRIVER_RESOURCE_TEXTURE_VIEW, textureRID);
		uint64_t texture_device_memory = RD::get_singleton()->get_driver_resource(RD::DriverResource::DRIVER_RESOURCE_TEXTURE_DEVICE_MEMORY, textureRID);
		uint64_t texture_state = DLSS_VK_IMAGE_LAYOUT_SHADER_READ_ONLY;
		if (context->is_d3d12) {
			texture_state = DLSS_D3D12_RESOURCE_STATE_NON_PIXEL_SR;
		}
		uint64_t texture_vkformat = RD::get_singleton()->get_driver_resource(RD::DriverResource::DRIVER_RESOURCE_TEXTURE_DATA_FORMAT, textureRID);
		uint64_t texture_usage_flags = RD::get_singleton()->get_driver_resource(RD::DriverResource::DRIVER_RESOURCE_TEXTURE_USAGE_FLAGS, textureRID);
		auto &destinationResource = resources[numResources];
		if (context->is_d3d12) {
			destinationResource = sl::Resource(sl::ResourceType::eTex2d,
					(void *)texture_view, texture_state);
		} else {
			destinationResource = sl::Resource(sl::ResourceType::eTex2d,
					(void *)texture_image, (void *)texture_device_memory, (void *)texture_view, texture_state);
		}
		destinationResource.width = texture_format.width;
		destinationResource.height = texture_format.height;
		destinationResource.nativeFormat = texture_vkformat;
		destinationResource.arrayLayers = texture_format.array_layers;
		destinationResource.flags = 0;
		destinationResource.mipLevels = texture_format.mipmaps;
		destinationResource.usage = texture_usage_flags;

		resourceTags[numResources] = sl::ResourceTag(resources + numResources, bufferType, lifecycle, nullptr);
		++numResources;
	};

	// Set DLSS or DLSS-RR options depending on mode
	bool use_dlss_rr = p_params.dlss_rr && StreamlineContext::get().slDLSSDSetOptions != nullptr && StreamlineContext::get().streamline_capabilities.dlss_rr_available;
	if (p_params.dlss_rr && !use_dlss_rr) {
		WARN_PRINT_ONCE("DLSS Ray Reconstruction is not supported by Streamline on this device; falling back to DLSS without denoising.");
	}

	if (use_dlss_rr) {
		// Set DLSS-RR (Ray Reconstruction) options
		context->currentDlssDOptions.mode = context->currentDlssOptions.mode;
		context->currentDlssDOptions.outputWidth = context->currentDlssOptions.outputWidth;
		context->currentDlssDOptions.outputHeight = context->currentDlssOptions.outputHeight;
		context->currentDlssDOptions.colorBuffersHDR = sl::Boolean::eTrue;
		context->currentDlssDOptions.alphaUpscalingEnabled = p_params.dlss_rr_alpha_upscaling ? sl::Boolean::eTrue : sl::Boolean::eFalse;
		context->currentDlssDOptions.normalRoughnessMode = sl::DLSSDNormalRoughnessMode::ePacked; // Normal XYZ + Roughness W

		// Set world-to-camera and camera-to-world matrices for DLSS-RR
		// worldToCameraView = view matrix (world-to-camera transformation)
		// cameraViewToWorld = inverse view matrix (camera-to-world transformation)
		Transform3D view_matrix = p_params.cam_transform.affine_inverse();
		context->currentDlssDOptions.worldToCameraView = sl_convert_matrix(Projection(view_matrix)); //
		context->currentDlssDOptions.cameraViewToWorld = sl_convert_matrix(Projection(view_matrix).inverse());
		char dlssPreset = p_params.preset;
		if (dlssPreset == '?') {
			dlssPreset = StreamlineContext::get().dlss_rr_default_preset;
		}

		if (dlssPreset == '?') {
			context->currentDlssDOptions.dlaaPreset = sl::DLSSDPreset::eDefault;
			context->currentDlssDOptions.qualityPreset = sl::DLSSDPreset::eDefault;
			context->currentDlssDOptions.balancedPreset = sl::DLSSDPreset::eDefault;
			context->currentDlssDOptions.performancePreset = sl::DLSSDPreset::eDefault;
			context->currentDlssDOptions.ultraPerformancePreset = sl::DLSSDPreset::eDefault;
		} else {
			int presetNo = ((int)dlssPreset - (int)'D');
			sl::DLSSDPreset preset = (sl::DLSSDPreset)((int)sl::DLSSDPreset::ePresetD + presetNo);
			context->currentDlssDOptions.dlaaPreset = preset;
			context->currentDlssDOptions.qualityPreset = preset;
			context->currentDlssDOptions.balancedPreset = preset;
			context->currentDlssDOptions.performancePreset = preset;
			context->currentDlssDOptions.ultraPerformancePreset = preset;
		}

		sl::Result result = StreamlineContext::get().slDLSSDSetOptions(context->viewport, context->currentDlssDOptions);
		if (result != sl::Result::eOk) {
			ERR_FAIL_MSG("Failed to call streamline slDLSSDSetOptions. Result: " + String(StreamlineContext::result_to_string(result)));
		}
	} else if (StreamlineContext::get().slDLSSSetOptions != nullptr && StreamlineContext::get().streamline_capabilities.dlss_available) {
		// Set regular DLSS options
		if (p_params.exposure.is_null() || !p_params.exposure.is_valid()) {
			context->currentDlssOptions.useAutoExposure = sl::Boolean::eTrue;
		} else {
			context->currentDlssOptions.useAutoExposure = sl::Boolean::eFalse;
		}

		context->currentDlssOptions.colorBuffersHDR = sl::Boolean::eTrue;
		char dlssPreset = p_params.preset;
		if (dlssPreset == '?') {
			dlssPreset = StreamlineContext::get().dlss_default_preset;
		}

		if (dlssPreset == '?') {
			context->currentDlssOptions.dlaaPreset = sl::DLSSPreset::eDefault;
			context->currentDlssOptions.qualityPreset = sl::DLSSPreset::eDefault;
			context->currentDlssOptions.balancedPreset = sl::DLSSPreset::eDefault;
			context->currentDlssOptions.performancePreset = sl::DLSSPreset::eDefault;
			context->currentDlssOptions.ultraPerformancePreset = sl::DLSSPreset::eDefault;
		} else {
			int presetNo = ((int)dlssPreset - (int)'F');
			sl::DLSSPreset preset = (sl::DLSSPreset)((int)sl::DLSSPreset::ePresetF + presetNo);
			context->currentDlssOptions.dlaaPreset = preset;
			context->currentDlssOptions.qualityPreset = preset;
			context->currentDlssOptions.balancedPreset = preset;
			context->currentDlssOptions.performancePreset = preset;
			context->currentDlssOptions.ultraPerformancePreset = preset;
		}

		sl::Result result = StreamlineContext::get().slDLSSSetOptions(context->viewport, context->currentDlssOptions);
		if (result != sl::Result::eOk) {
			ERR_FAIL_MSG("Failed to call streamline slDLSSSetOptions. Result: " + String(StreamlineContext::result_to_string(result)));
		}
	}

	// Set SL Options
	if (StreamlineContext::get().slSetConstants != nullptr) {
		sl::float4x4 mtxIdentity = sl_make_identity_matrix();
		context->constants.cameraViewToClip = sl_convert_matrix(p_params.cam_projection); // projection mtx (unjittered)
		context->constants.clipToCameraView = sl_convert_matrix(p_params.cam_projection.inverse()); // projection mtx (unjittered, inverted)
		context->constants.clipToLensClip = mtxIdentity; // keep identity unless some lens distortion is applied
		context->constants.clipToPrevClip = sl_convert_matrix(p_params.reprojection); // reprojection matrix
		context->constants.prevClipToClip = sl_convert_matrix(p_params.reprojection.inverse()); // inverted reprojection matrix

		context->constants.cameraPos = sl_convert_vector(p_params.cam_transform.get_origin());
		context->constants.cameraFwd = sl_convert_vector(-p_params.cam_transform.get_basis().rows[2]);
		context->constants.cameraUp = sl_convert_vector(p_params.cam_transform.get_basis().rows[1]);
		context->constants.cameraRight = sl_convert_vector(p_params.cam_transform.get_basis().rows[0]);

		context->constants.cameraNear = p_params.z_near;
		context->constants.cameraFar = p_params.z_far;
		context->constants.cameraFOV = Math::deg_to_rad(p_params.fovy);
		context->constants.cameraMotionIncluded = sl::Boolean::eTrue;
		context->constants.cameraAspectRatio = static_cast<float>(context->currentDlssOptions.outputWidth) / static_cast<float>(context->currentDlssOptions.outputHeight);
		context->constants.cameraPinholeOffset = sl::float2(0.0f, 0.0f);
		context->constants.depthInverted = p_params.reverse_depth ? sl::Boolean::eTrue : sl::Boolean::eFalse;
		context->constants.motionVectors3D = sl::Boolean::eFalse;
		context->constants.motionVectorsDilated = sl::Boolean::eFalse;
		context->constants.motionVectorsJittered = sl::Boolean::eFalse;
		context->constants.jitterOffset = sl::float2(p_params.jitter.x, p_params.jitter.y);
		context->constants.mvecScale = sl::float2(1.0f, 1.0f);
		context->constants.orthographicProjection = sl::Boolean::eFalse;
		// Viewport handles are reused, so a new context can find the history of a freed one.
		const bool reset = p_params.reset_accumulation || !context->history_valid || context->history_rr != use_dlss_rr;
		context->constants.reset = reset ? sl::Boolean::eTrue : sl::Boolean::eFalse;
		sl::Result result = StreamlineContext::get().slSetConstants(context->constants, *StreamlineContext::get().render_token, context->viewport);
		if (result == sl::Result::eErrorDuplicatedConstants) {
			// Viewport drawn twice in one frame (e.g. editor preview redraws); SL keeps the first constants.
			WARN_PRINT_ONCE("DLSS viewport drawn more than once per frame token; reusing first constants.");
		} else if (result != sl::Result::eOk) {
			ERR_FAIL_MSG("Failed to call streamline slSetConstants. Result: " + String(StreamlineContext::result_to_string(result)));
		}
	}

	// Tag resources
	if (StreamlineContext::get().slSetTag != nullptr) {
		sl::Resource resources[10];
		sl::ResourceTag resourceTags[10];
		int numResources = 0;

		assignResource(resources, resourceTags, numResources, p_params.color, sl::kBufferTypeScalingInputColor, sl::ResourceLifecycle::eValidUntilPresent);
		assignResource(resources, resourceTags, numResources, p_params.output, sl::kBufferTypeScalingOutputColor, sl::ResourceLifecycle::eValidUntilPresent);
		assignResource(resources, resourceTags, numResources, p_params.depth, sl::kBufferTypeDepth, sl::ResourceLifecycle::eValidUntilPresent);
		assignResource(resources, resourceTags, numResources, p_params.velocity, sl::kBufferTypeMotionVectors, sl::ResourceLifecycle::eValidUntilPresent);

		// Tag DLSS-RR specific buffers if enabled
		if (use_dlss_rr) {
			// kBufferTypeAlbedo is used for diffuse albedo
			assignResource(resources, resourceTags, numResources, p_params.dlss_rr_diffuse_albedo, sl::kBufferTypeAlbedo, sl::ResourceLifecycle::eValidUntilPresent);
			assignResource(resources, resourceTags, numResources, p_params.dlss_rr_specular_albedo, sl::kBufferTypeSpecularAlbedo, sl::ResourceLifecycle::eValidUntilPresent);
			// kBufferTypeNormalRoughness for packed normal+roughness (XYZ=normal, W=roughness)
			assignResource(resources, resourceTags, numResources, p_params.dlss_rr_normal_roughness, sl::kBufferTypeNormalRoughness, sl::ResourceLifecycle::eValidUntilPresent);
			assignResource(resources, resourceTags, numResources, p_params.dlss_rr_specular_motion_vectors, sl::kBufferTypeSpecularMotionVectors, sl::ResourceLifecycle::eValidUntilPresent);
			assignResource(resources, resourceTags, numResources, p_params.dlss_rr_transparency_layer, sl::kBufferTypeTransparencyLayer, sl::ResourceLifecycle::eValidUntilPresent);
		}

		sl::Result result = StreamlineContext::get().slSetTag(context->viewport, resourceTags, numResources, nativeCmdlist);
		if (result != sl::Result::eOk) {
			ERR_FAIL_MSG("Failed to call streamline slSetTag. Result: " + String(StreamlineContext::result_to_string(result)));
		}
	}

	// Toggle DLSS Frame Generation (only enabled in game mode)
	if (StreamlineContext::get().slDLSSGSetOptions != nullptr && StreamlineContext::get().is_game && StreamlineContext::get().streamline_capabilities.dlss_g_available) {
		sl::DLSSGOptions dlssGOptions{};
		bool wantActivateDLSSG = p_params.dlss_g;
		bool canActivateDLSSG = StreamlineContext::get().dlssg_delay == 0;

		// DLSS-G presents magenta frames unless Reflex is running alongside it, so it needs both
		// Reflex and PCL (which provides the latency markers Reflex consumes) to be available.
		if (wantActivateDLSSG && !(StreamlineContext::get().streamline_capabilities.reflex_available && StreamlineContext::get().streamline_capabilities.pcl_available)) {
			WARN_PRINT_ONCE("DLSS Frame Generation was requested but Reflex is not available on this system. Frame generation requires Reflex and has been disabled.");
			wantActivateDLSSG = false;
		}

		// Reflex has to be turned on before frame generation starts, and stays on for as long as it runs.
		StreamlineContext::get().reflex_set_required_by_dlssg(wantActivateDLSSG);

		// Disable previous DLSS-G context if needed
		if (StreamlineContext::get().dlssg_viewport != sl::ViewportHandle(-1) && ((!wantActivateDLSSG && StreamlineContext::get().dlssg_viewport == context->viewport) || (wantActivateDLSSG && StreamlineContext::get().dlssg_viewport != context->viewport))) {
			WARN_PRINT("Disabling DLSS-G on viewport: " + itos((unsigned int)StreamlineContext::get().dlssg_viewport));
			dlssGOptions.mode = sl::DLSSGMode::eOff;
			sl::Result result = StreamlineContext::get().slDLSSGSetOptions(StreamlineContext::get().dlssg_viewport, dlssGOptions);
			if (result != sl::Result::eOk) {
				ERR_FAIL_MSG("Failed to call streamline slDLSSGSetOptions. Result: " + String(StreamlineContext::result_to_string(result)));
			}

			StreamlineContext::get().dlssg_viewport = sl::ViewportHandle(-1);
			StreamlineContext::get().dlssg_last_status = 0;
		}

		// Wait for Reflex to be running before starting frame generation, otherwise the first
		// frames are presented as magenta. This costs at most one frame.
		canActivateDLSSG = canActivateDLSSG && StreamlineContext::get().reflex_is_running();

		// Enable new DLSS-G context if needed
		if (canActivateDLSSG && wantActivateDLSSG && StreamlineContext::get().dlssg_viewport != context->viewport) {
			WARN_PRINT("Enabling DLSS-G on viewport: " + itos((unsigned int)context->viewport));

			dlssGOptions.mode = sl::DLSSGMode::eOn;
			dlssGOptions.numFramesToGenerate = 1;
			sl::Result result = StreamlineContext::get().slDLSSGSetOptions(context->viewport, dlssGOptions);
			if (result != sl::Result::eOk) {
				ERR_FAIL_MSG("Failed to call streamline slDLSSGSetOptions. Result: " + String(StreamlineContext::result_to_string(result)));
			}

			StreamlineContext::get().dlssg_viewport = context->viewport;
		}

		// Report why frame generation is failing instead of silently presenting magenta frames.
		if (StreamlineContext::get().dlssg_viewport == context->viewport) {
			StreamlineContext::get().dlssg_report_status(context->viewport);
		}
	}

	// Evaluate DLSS Super Resolution or DLSS Ray Reconstruction
	if (context->currentDlssOptions.mode != sl::DLSSMode::eOff) {
		const sl::BaseStructure *inputs[] = { &context->viewport };
		sl::Result result;

		if (use_dlss_rr && StreamlineContext::get().streamline_capabilities.dlss_rr_available) {
			// Use DLSS Ray Reconstruction
			result = StreamlineContext::get().slEvaluateFeature(sl::kFeatureDLSS_RR, *StreamlineContext::get().render_token, inputs, 1, nativeCmdlist);
			if (result != sl::Result::eOk) {
				ERR_FAIL_MSG("Failed to call streamline slEvaluateFeature for DLSS Ray Reconstruction. Result: " + String(StreamlineContext::result_to_string(result)));
			}
		} else if (StreamlineContext::get().streamline_capabilities.dlss_available) {
			// Use regular DLSS
			result = StreamlineContext::get().slEvaluateFeature(sl::kFeatureDLSS, *StreamlineContext::get().render_token, inputs, 1, nativeCmdlist);
			if (result != sl::Result::eOk) {
				ERR_FAIL_MSG("Failed to call streamline slEvaluateFeature for DLSS Super Resolution. Result: " + String(StreamlineContext::result_to_string(result)));
			}
		}
	}
	context->history_valid = true;
	context->history_rr = use_dlss_rr;

	// NIS support
	// **********
	if (p_params.sharpness > 0.0f && StreamlineContext::get().slNISSetOptions != nullptr && StreamlineContext::get().streamline_capabilities.nis_available) {
		{ // Set NIS settings
			sl::NISOptions options;
			options.hdrMode = sl::NISHDR::eNone;
			options.mode = sl::NISMode::eSharpen;
			options.sharpness = p_params.sharpness;
			StreamlineContext::get().slNISSetOptions(context->viewport, options);
		}

		{ // Tag NIS buffers
			sl::Resource resources[3];
			sl::ResourceTag resourceTags[3];
			int numResources = 0;

			assignResource(resources, resourceTags, numResources, p_params.output, sl::kBufferTypeScalingInputColor, sl::ResourceLifecycle::eOnlyValidNow);
			assignResource(resources, resourceTags, numResources, p_params.output, sl::kBufferTypeScalingOutputColor, sl::ResourceLifecycle::eValidUntilPresent);

			sl::Result result = StreamlineContext::get().slSetTag(context->viewport, resourceTags, numResources, nativeCmdlist);
			if (result != sl::Result::eOk) {
				ERR_FAIL_MSG("Failed to call streamline slSetTag for NIS. Result: " + String(StreamlineContext::result_to_string(result)));
			}
		}

		{ // Evaluate NIS
			const sl::BaseStructure *inputs[] = { &context->viewport };
			sl::Result result = StreamlineContext::get().slEvaluateFeature(sl::kFeatureNIS, *StreamlineContext::get().render_token, inputs, 1, nativeCmdlist);
			if (result != sl::Result::eOk) {
				ERR_FAIL_MSG("Failed to call streamline slEvaluateFeature for NIS. Result: " + String(StreamlineContext::result_to_string(result)));
			}
		}
	}
}

void RendererRD::DLSSEffect::_upscale_internal_graph_callback(RenderingDeviceDriver *p_driver, RDD::CommandBufferID p_command_buffer, void *p_userdata) {
	DLSSContextInner *self = (DLSSContextInner *)p_userdata;
	self->last_effect->_upscale_internal(p_command_buffer, self->last_parameters);
}

bool DLSSEffect::is_ready(DLSSContext *p_context) {
	DLSSContextInner *context = (DLSSContextInner *)p_context;
	if (context->currentDlssOptions.mode == sl::DLSSMode::eOff) {
		return false; // unsupported mode.
	}
	if (context->delay > 0) {
		return false; // still in delay mode
	}
	return true;
}

bool DLSSEffect::is_super_resolution_available() {
	return StreamlineContext::get().slDLSSSetOptions != nullptr && StreamlineContext::get().streamline_capabilities.dlss_available;
}

bool DLSSEffect::is_ray_reconstruction_available() {
	return StreamlineContext::get().slDLSSDSetOptions != nullptr && StreamlineContext::get().streamline_capabilities.dlss_rr_available;
}

bool DLSSEffect::is_render_size_supported(bool p_ray_reconstruction, const Size2i &p_internal_size, const Size2i &p_target_size) {
	return true; // See `StreamlineContext::dlss_clamp_render_size()`.
}

bool DLSSEffect::is_frame_generation_available() {
	const StreamlineContext &context = StreamlineContext::get();
	return context.slDLSSGSetOptions != nullptr && context.is_game && context.streamline_capabilities.dlss_g_available &&
			context.streamline_capabilities.reflex_available && context.streamline_capabilities.pcl_available;
}

void DLSSEffect::disable_frame_generation() {
	if (StreamlineContext::get().dlssg_active()) {
		StreamlineContext::get().dlssg_disable();
	}
}

#elif defined(NGX_ENABLED)

// DLSS through NVIDIA NGX directly. Streamline exists only on Windows; NGX ships for Linux in the
// DLSS SDK (libnvsdk_ngx.a here, libnvidia-ngx-dlss*.so beside the executable at run time). The
// inputs are the ones the Streamline path tags: the same color, depth, velocity and Ray
// Reconstruction guide buffers, in the same conventions.

#include "core/config/engine.h"
#include "core/config/project_settings.h"
#include "core/io/dir_access.h"
#include "core/os/os.h"
#include "core/version.h"
#include "drivers/streamline/streamline.h"
#include "servers/rendering/renderer_rd/storage_rd/material_storage.h"
#include "servers/rendering/renderer_rd/uniform_set_cache_rd.h"

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include "drivers/vulkan/ngx_frame_generation.h"

#include <vulkan/vulkan_core.h>

// Order matters: the DLSS-D helpers use types and macros the base Vulkan helpers define.
// clang-format off
#include <nvsdk_ngx_vk.h>
#include <nvsdk_ngx_helpers_vk.h>
#include <nvsdk_ngx_defs_dlssd.h>
#include <nvsdk_ngx_params_dlssd.h>
#include <nvsdk_ngx_helpers_dlssd_vk.h>
#include <nvsdk_ngx_defs_dlssg.h>
// clang-format on

using namespace RendererRD;

static_assert(sizeof(wchar_t) == sizeof(char32_t), "NGX takes wchar_t paths; Godot strings are UTF-32.");

static constexpr uint64_t NGX_RELEASE_DELAY_FRAMES = 4;

namespace {

struct NGXRuntime {
	bool attempted = false;
	bool initialized = false;
	bool sr_available = false;
	bool rr_available = false;
	bool fg_available = false;
	VkDevice device = VK_NULL_HANDLE;
	NVSDK_NGX_Parameter *capabilities = nullptr;
	NVSDK_NGX_Parameter *parameters = nullptr;
	bool preset_hints_set[2] = {}; // Super Resolution, Ray Reconstruction.

	struct PendingRelease {
		NVSDK_NGX_Handle *handle = nullptr;
		uint64_t frame = 0;
	};
	LocalVector<PendingRelease> pending_release;
};

NGXRuntime ngx;

template <typename T>
T ngx_handle(uint64_t p_value) {
	return reinterpret_cast<T>(static_cast<uintptr_t>(p_value));
}

bool ngx_ensure_initialized() {
	if (ngx.attempted) {
		return ngx.initialized;
	}
	ngx.attempted = true;

	if (!Streamline::is_dlss_enabled()) {
		return false;
	}

	RenderingDevice *rd = RD::get_singleton();
	if (rd->get_device_api_name().to_lower() != "vulkan") {
		WARN_PRINT("DLSS through NGX needs the Vulkan driver.");
		return false;
	}

	VkInstance instance = ngx_handle<VkInstance>(rd->get_driver_resource(RD::DRIVER_RESOURCE_TOPMOST_OBJECT));
	VkPhysicalDevice physical_device = ngx_handle<VkPhysicalDevice>(rd->get_driver_resource(RD::DRIVER_RESOURCE_PHYSICAL_DEVICE));
	VkDevice device = ngx_handle<VkDevice>(rd->get_driver_resource(RD::DRIVER_RESOURCE_LOGICAL_DEVICE));

	const String data_path = OS::get_singleton()->get_user_data_dir().path_join("ngx");
	DirAccess::make_dir_recursive_absolute(data_path);
	const String library_path = OS::get_singleton()->get_executable_path().get_base_dir();
	const wchar_t *library_paths[] = { reinterpret_cast<const wchar_t *>(library_path.get_data()) };

	NVSDK_NGX_FeatureCommonInfo common_info = {};
	common_info.PathListInfo.Path = library_paths;
	common_info.PathListInfo.Length = 1;
	common_info.LoggingInfo.MinimumLoggingLevel = NVSDK_NGX_LOGGING_LEVEL_OFF;

	const CharString project_id = String(GLOBAL_GET("rendering/streamline/nvidia_project_id")).utf8();
	const NVSDK_NGX_Result result = NVSDK_NGX_VULKAN_Init_with_ProjectID(project_id.get_data(), NVSDK_NGX_ENGINE_TYPE_CUSTOM, GODOT_VERSION_NUMBER,
			reinterpret_cast<const wchar_t *>(data_path.get_data()), instance, physical_device, device, nullptr, nullptr, &common_info);
	if (NVSDK_NGX_FAILED(result)) {
		WARN_PRINT("DLSS unavailable: NGX initialization failed (0x" + String::num_uint64((uint64_t)(uint32_t)result, 16) + ").");
		return false;
	}
	ngx.device = device;
	ngx.initialized = true;

	if (NVSDK_NGX_FAILED(NVSDK_NGX_VULKAN_GetCapabilityParameters(&ngx.capabilities)) || ngx.capabilities == nullptr) {
		WARN_PRINT("DLSS unavailable: NGX reported no capability parameters.");
		return true;
	}
	int sr_available = 0;
	int rr_available = 0;
	int fg_available = 0;
	NVSDK_NGX_Parameter_GetI(ngx.capabilities, NVSDK_NGX_Parameter_SuperSampling_Available, &sr_available);
	NVSDK_NGX_Parameter_GetI(ngx.capabilities, NVSDK_NGX_Parameter_SuperSamplingDenoising_Available, &rr_available);
	NVSDK_NGX_Parameter_GetI(ngx.capabilities, NVSDK_NGX_Parameter_FrameGeneration_Available, &fg_available);
	ngx.sr_available = sr_available != 0;
	ngx.rr_available = rr_available != 0;
	ngx.fg_available = fg_available != 0 && (ngx.sr_available || ngx.rr_available); // Its inputs come from the upscaler.
	NVSDK_NGX_VULKAN_AllocateParameters(&ngx.parameters);

	print_line(vformat("DLSS through NGX: Super Resolution %s, Ray Reconstruction %s (feature libraries from %s).",
			ngx.sr_available ? "available" : "unavailable", ngx.rr_available ? "available" : "unavailable", library_path));
	return true;
}

void ngx_release_later(NVSDK_NGX_Handle *p_handle) {
	if (p_handle != nullptr) {
		ngx.pending_release.push_back({ p_handle, Engine::get_singleton()->get_frames_drawn() });
	}
}

void ngx_release_due() {
	const uint64_t frame = Engine::get_singleton()->get_frames_drawn();
	for (uint32_t i = 0; i < ngx.pending_release.size();) {
		if (frame >= ngx.pending_release[i].frame + NGX_RELEASE_DELAY_FRAMES) {
			NVSDK_NGX_VULKAN_ReleaseFeature(ngx.pending_release[i].handle);
			ngx.pending_release.remove_at_unordered(i);
		} else {
			i++;
		}
	}
}

// The render-size range NGX accepts for one quality mode at this output size.
bool ngx_render_range(bool p_rr, NVSDK_NGX_PerfQuality_Value p_quality, const Size2i &p_target, Size2i &r_optimal, Size2i &r_min, Size2i &r_max) {
	if (ngx.capabilities == nullptr) {
		return false;
	}
	void *callback = nullptr;
	NVSDK_NGX_Parameter_GetVoidPointer(ngx.capabilities, p_rr ? NVSDK_NGX_Parameter_DLSSDOptimalSettingsCallback : NVSDK_NGX_Parameter_DLSSOptimalSettingsCallback, &callback);
	if (callback == nullptr) {
		return false;
	}
	NVSDK_NGX_Parameter_SetUI(ngx.capabilities, NVSDK_NGX_Parameter_Width, p_target.width);
	NVSDK_NGX_Parameter_SetUI(ngx.capabilities, NVSDK_NGX_Parameter_Height, p_target.height);
	NVSDK_NGX_Parameter_SetI(ngx.capabilities, NVSDK_NGX_Parameter_PerfQualityValue, p_quality);
	NVSDK_NGX_Parameter_SetI(ngx.capabilities, NVSDK_NGX_Parameter_RTXValue, 0);
	if (NVSDK_NGX_FAILED(reinterpret_cast<PFN_NVSDK_NGX_DLSS_GetOptimalSettingsCallback>(callback)(ngx.capabilities))) {
		return false;
	}
	unsigned int optimal_width = 0;
	unsigned int optimal_height = 0;
	NVSDK_NGX_Parameter_GetUI(ngx.capabilities, NVSDK_NGX_Parameter_OutWidth, &optimal_width);
	NVSDK_NGX_Parameter_GetUI(ngx.capabilities, NVSDK_NGX_Parameter_OutHeight, &optimal_height);
	if (optimal_width == 0 || optimal_height == 0) {
		return false;
	}
	unsigned int max_width = optimal_width;
	unsigned int max_height = optimal_height;
	unsigned int min_width = optimal_width;
	unsigned int min_height = optimal_height;
	NVSDK_NGX_Parameter_GetUI(ngx.capabilities, NVSDK_NGX_Parameter_DLSS_Get_Dynamic_Max_Render_Width, &max_width);
	NVSDK_NGX_Parameter_GetUI(ngx.capabilities, NVSDK_NGX_Parameter_DLSS_Get_Dynamic_Max_Render_Height, &max_height);
	NVSDK_NGX_Parameter_GetUI(ngx.capabilities, NVSDK_NGX_Parameter_DLSS_Get_Dynamic_Min_Render_Width, &min_width);
	NVSDK_NGX_Parameter_GetUI(ngx.capabilities, NVSDK_NGX_Parameter_DLSS_Get_Dynamic_Min_Render_Height, &min_height);
	r_optimal = Size2i(optimal_width, optimal_height);
	r_min = Size2i(min_width, min_height);
	r_max = Size2i(max_width, max_height);
	return true;
}

// The quality mode whose range holds the render size, nearest its optimal size (as the Streamline path chooses).
bool ngx_pick_quality(bool p_rr, const Size2i &p_internal, const Size2i &p_target, NVSDK_NGX_PerfQuality_Value &r_quality) {
	static const NVSDK_NGX_PerfQuality_Value qualities[] = {
		NVSDK_NGX_PerfQuality_Value_DLAA,
		NVSDK_NGX_PerfQuality_Value_MaxQuality,
		NVSDK_NGX_PerfQuality_Value_Balanced,
		NVSDK_NGX_PerfQuality_Value_MaxPerf,
		NVSDK_NGX_PerfQuality_Value_UltraPerformance,
	};
	real_t best = -1.0;
	for (NVSDK_NGX_PerfQuality_Value quality : qualities) {
		Size2i optimal;
		Size2i min_size;
		Size2i max_size;
		if (!ngx_render_range(p_rr, quality, p_target, optimal, min_size, max_size)) {
			continue;
		}
		if (p_internal.width < min_size.width || p_internal.width > max_size.width || p_internal.height < min_size.height || p_internal.height > max_size.height) {
			continue;
		}
		const real_t distance = Vector2(optimal - p_internal).length_squared();
		if (best < 0.0 || distance < best) {
			best = distance;
			r_quality = quality;
		}
	}
	return best >= 0.0;
}

// The NGX render preset for a preset letter; both preset enumerations number the letters from A = 1.
// Letters NGX removed or reserves select the default, which is what the SDK documents for the latter.
int ngx_resolve_preset(bool p_rr, char p_preset) {
	if (p_preset == '?') {
		return 0;
	}
	if (p_rr) {
		switch (p_preset) {
			case 'D':
				return NVSDK_NGX_RayReconstruction_Hint_Render_Preset_D;
			case 'E':
				return NVSDK_NGX_RayReconstruction_Hint_Render_Preset_E;
			case 'F':
				return NVSDK_NGX_RayReconstruction_Hint_Render_Preset_F;
		}
	} else {
		switch (p_preset) {
			case 'E':
				return NVSDK_NGX_DLSS_Hint_Render_Preset_E;
			case 'F':
				return NVSDK_NGX_DLSS_Hint_Render_Preset_F;
			case 'J':
				return NVSDK_NGX_DLSS_Hint_Render_Preset_J;
			case 'K':
				return NVSDK_NGX_DLSS_Hint_Render_Preset_K;
			case 'L':
				return NVSDK_NGX_DLSS_Hint_Render_Preset_L;
			case 'M':
				return NVSDK_NGX_DLSS_Hint_Render_Preset_M;
		}
	}

	// This runs every frame: warn once for each unusable value.
	static char warned[2] = { '?', '?' };
	if (warned[p_rr] != p_preset) {
		warned[p_rr] = p_preset;
		const char *feature_name = p_rr ? "Ray Reconstruction" : "Super Resolution";
		if (p_preset > 0) {
			WARN_PRINT(vformat("DLSS %s preset \"%s\" is unknown or no longer available in NGX. Using the default preset.", feature_name, String::chr(p_preset)));
		} else {
			WARN_PRINT(vformat("The DLSS %s preset must be a single letter, or \"?\" for the default. Using the default preset.", feature_name));
		}
	}
	return 0;
}

// Presets are read when a feature is created. Without one the hints are left out of the parameters,
// unless an earlier feature has set them.
void ngx_set_preset_hints(bool p_rr, int p_preset) {
	if (p_preset == 0 && !ngx.preset_hints_set[p_rr]) {
		return;
	}
	static const char *const hints[2][5] = {
		{
				NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_DLAA,
				NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Quality,
				NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Balanced,
				NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Performance,
				NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_UltraPerformance,
		},
		{
				NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_DLAA,
				NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Quality,
				NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Balanced,
				NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Performance,
				NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_UltraPerformance,
		},
	};
	for (const char *hint : hints[p_rr]) {
		NVSDK_NGX_Parameter_SetUI(ngx.parameters, hint, (unsigned int)p_preset);
	}
	ngx.preset_hints_set[p_rr] = true;
}

bool ngx_make_resource(RID p_rid, bool p_read_write, NVSDK_NGX_Resource_VK &r_resource) {
	if (!p_rid.is_valid()) {
		return false;
	}
	RenderingDevice *rd = RD::get_singleton();
	const RD::TextureFormat format = rd->texture_get_format(p_rid);
	VkImageSubresourceRange range = {};
	range.aspectMask = (format.usage_bits & RD::TEXTURE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
	range.baseMipLevel = 0;
	range.levelCount = 1;
	range.baseArrayLayer = 0;
	range.layerCount = 1;
	r_resource = NVSDK_NGX_Create_ImageView_Resource_VK(
			ngx_handle<VkImageView>(rd->get_driver_resource(RD::DRIVER_RESOURCE_TEXTURE_VIEW, p_rid)),
			ngx_handle<VkImage>(rd->get_driver_resource(RD::DRIVER_RESOURCE_TEXTURE, p_rid)),
			range,
			(VkFormat)rd->get_driver_resource(RD::DRIVER_RESOURCE_TEXTURE_DATA_FORMAT, p_rid),
			format.width, format.height, p_read_write);
	return true;
}

// NGX matrices are row-major and multiply a row vector from the left (DLSS-RR Integration Guide
// 3.4.9), so each stored row is one of Godot's column-vector columns.
void ngx_row_major(const Projection &p_matrix, float *r_out) {
	for (int row = 0; row < 4; row++) {
		for (int column = 0; column < 4; column++) {
			r_out[row * 4 + column] = p_matrix.columns[row][column];
		}
	}
}

} // namespace

namespace RendererRD {
class DLSSContextInner : public DLSSContext {
public:
	Size2i internal_size;
	Size2i target_size;
	bool supported = false;
	bool wants_rr = false;
	NVSDK_NGX_Handle *feature = nullptr;
	bool feature_rr = false;
	bool feature_failed = false;
	int preset = 0;
	int feature_preset = 0;
	bool history_valid = false; // False until the feature has evaluated a frame.
	RID unsharpened; // Takes the place of the output while sharpening is on.

	virtual ~DLSSContextInner() {
		ngx_release_later(feature);
		if (unsharpened.is_valid()) {
			RD::get_singleton()->free_rid(unsharpened);
		}
	}
};
} // namespace RendererRD

DLSSEffect::DLSSEffect() {
	Vector<String> modes;
	modes.push_back("\n");
	shaders.mvec_decode_shader.initialize(modes, "");
	shaders.mvec_decode_version = shaders.mvec_decode_shader.version_create();
	shaders.mvec_decode_pipeline = RD::get_singleton()->compute_pipeline_create(shaders.mvec_decode_shader.version_get_shader(shaders.mvec_decode_version, 0));
	RD::get_singleton()->set_resource_name(shaders.mvec_decode_pipeline, "DLSS Motion Vector Decode Pipeline");

	// FSR 1.0 only sharpens tonemapped colors; this variant takes scene-linear ones.
	Vector<String> rcas_modes;
	rcas_modes.push_back("\n#define MODE_FSR_UPSCALE_FALLBACK\n#define MODE_RCAS_HDR\n");
	shaders.rcas_shader.initialize(rcas_modes);
	shaders.rcas_version = shaders.rcas_shader.version_create();

	if (Streamline::get_singleton()) {
		Streamline::get_singleton()->update_project_settings();
	}
}

DLSSEffect::~DLSSEffect() {
	shaders.mvec_decode_shader.version_free(shaders.mvec_decode_version);
	shaders.rcas_shader.version_free(shaders.rcas_version); // Frees its pipeline as well.
	if (ngx.initialized) {
		ngx_frame_generation_shutdown();
		for (const NGXRuntime::PendingRelease &pending : ngx.pending_release) {
			NVSDK_NGX_VULKAN_ReleaseFeature(pending.handle);
		}
		if (ngx.parameters != nullptr) {
			NVSDK_NGX_VULKAN_DestroyParameters(ngx.parameters);
		}
		NVSDK_NGX_VULKAN_Shutdown1(ngx.device);
	}
	ngx = NGXRuntime();
}

DLSSContext *DLSSEffect::create_context(Size2i p_internal_size, Size2i p_target_size) {
	DLSSContextInner *context = memnew(DLSSContextInner);
	context->internal_size = p_internal_size;
	context->target_size = p_target_size;
	if (ngx_ensure_initialized() && (ngx.sr_available || ngx.rr_available)) {
		NVSDK_NGX_PerfQuality_Value quality;
		context->supported = (ngx.rr_available && ngx_pick_quality(true, p_internal_size, p_target_size, quality)) ||
				(ngx.sr_available && ngx_pick_quality(false, p_internal_size, p_target_size, quality));
		if (!context->supported) {
			WARN_PRINT_ONCE(vformat("DLSS does not support rendering %dx%d for a %dx%d output.", p_internal_size.width, p_internal_size.height, p_target_size.width, p_target_size.height));
		}
	}
	return context;
}

void DLSSEffect::upscale(const DLSSContext::Parameters &p_params) {
	DLSSContextInner *context = (DLSSContextInner *)p_params.context;
	if (context == nullptr || !context->supported) {
		return;
	}
	context->wants_rr = p_params.dlss_rr && ngx.rr_available;
	if (!context->wants_rr && !ngx.sr_available) {
		WARN_PRINT_ONCE("DLSS Super Resolution is not installed beside the executable; only Ray Reconstruction is, which runs with path tracing.");
		return;
	}
	if (context->delay > 0) {
		--context->delay;
		return;
	}

	char preset = p_params.preset;
	if (preset == '?' && Streamline::get_singleton()) {
		preset = Streamline::get_singleton()->get_ngx_dlss_preset(context->wants_rr);
	}
	context->preset = ngx_resolve_preset(context->wants_rr, preset);

	context->last_parameters = p_params;
	context->last_effect = this;
	ngx_release_due();

	// NGX no longer sharpens. DLSS writes to an intermediate texture instead, sharpened into the output below.
	const bool sharpen = p_params.sharpness > 1e-6f && GLOBAL_GET_CACHED(bool, "rendering/streamline/ngx_dlss_sharpening");
	if (sharpen) {
		if (context->unsharpened.is_null()) {
			RD::TextureFormat tf;
			tf.texture_type = RD::TEXTURE_TYPE_2D;
			tf.format = RD::get_singleton()->texture_get_format(p_params.output).format;
			tf.width = context->target_size.width;
			tf.height = context->target_size.height;
			tf.usage_bits = RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_STORAGE_BIT;
			context->unsharpened = RD::get_singleton()->texture_create(tf, RD::TextureView());
			ERR_FAIL_COND(context->unsharpened.is_null());
			RD::get_singleton()->set_resource_name(context->unsharpened, "DLSS Unsharpened Output");
		}
		context->last_parameters.output = context->unsharpened;
	} else if (context->unsharpened.is_valid()) {
		RD::get_singleton()->free_rid(context->unsharpened);
		context->unsharpened = RID();
	}

	{
		RD::get_singleton()->draw_command_begin_label("Decode Invalid Motion Vectors");
		UniformSetCacheRD *uniform_set_cache = UniformSetCacheRD::get_singleton();
		ERR_FAIL_NULL(uniform_set_cache);

		RD::Uniform u_velocity_image(RD::UNIFORM_TYPE_IMAGE, 0, p_params.velocity);
		RD::Uniform u_depth_texture(RD::UNIFORM_TYPE_TEXTURE, 0, p_params.depth);

		RD::ComputeListID compute_list = RD::get_singleton()->compute_list_begin();

		RID shader = shaders.mvec_decode_shader.version_get_shader(shaders.mvec_decode_version, 0);
		ERR_FAIL_COND(shader.is_null());

		RD::get_singleton()->compute_list_bind_compute_pipeline(compute_list, shaders.mvec_decode_pipeline);
		RD::get_singleton()->compute_list_bind_uniform_set(compute_list, uniform_set_cache->get_cache(shader, 0, u_velocity_image), 0);
		RD::get_singleton()->compute_list_bind_uniform_set(compute_list, uniform_set_cache->get_cache(shader, 1, u_depth_texture), 1);

		auto texture_format = RD::get_singleton()->texture_get_format(p_params.velocity);

		float push_constants[20];
		push_constants[0] = texture_format.width;
		push_constants[1] = texture_format.height;
		push_constants[2] = 0.0f;
		push_constants[3] = 0.0f;
		memcpy(push_constants + 4, &p_params.reprojection.columns[0].x, sizeof(float) * 16);
		RD::get_singleton()->compute_list_set_push_constant(compute_list, push_constants, sizeof(push_constants));

		RD::get_singleton()->compute_list_dispatch_threads(compute_list, texture_format.width, texture_format.height, 1);
		RD::get_singleton()->compute_list_add_barrier(compute_list);

		RD::get_singleton()->compute_list_end();
		RD::get_singleton()->draw_command_end_label();
	}

	// NGX samples its inputs (shader-read-only layout) and writes the output as a storage image (general layout).
	RD::CallbackResource res[9];
	int num_resources = 0;
	auto add_resource = [&](RID p_rid, RD::CallbackResourceUsage p_usage) {
		if (p_rid.is_valid()) {
			res[num_resources].rid = p_rid;
			res[num_resources].usage = p_usage;
			num_resources++;
		}
	};
	add_resource(p_params.color, RD::CALLBACK_RESOURCE_USAGE_TEXTURE_SAMPLE);
	add_resource(context->last_parameters.output, RD::CALLBACK_RESOURCE_USAGE_STORAGE_IMAGE_READ_WRITE);
	add_resource(p_params.depth, RD::CALLBACK_RESOURCE_USAGE_TEXTURE_SAMPLE);
	add_resource(p_params.velocity, RD::CALLBACK_RESOURCE_USAGE_TEXTURE_SAMPLE);
	if (context->wants_rr) {
		add_resource(p_params.dlss_rr_diffuse_albedo, RD::CALLBACK_RESOURCE_USAGE_TEXTURE_SAMPLE);
		add_resource(p_params.dlss_rr_specular_albedo, RD::CALLBACK_RESOURCE_USAGE_TEXTURE_SAMPLE);
		add_resource(p_params.dlss_rr_normal_roughness, RD::CALLBACK_RESOURCE_USAGE_TEXTURE_SAMPLE);
		add_resource(p_params.dlss_rr_specular_motion_vectors, RD::CALLBACK_RESOURCE_USAGE_TEXTURE_SAMPLE);
		add_resource(p_params.dlss_rr_transparency_layer, RD::CALLBACK_RESOURCE_USAGE_TEXTURE_SAMPLE);
	}
	RD::get_singleton()->driver_callback_add((RDD::DriverCallback)DLSSEffect::_upscale_internal_graph_callback, p_params.context, VectorView<RD::CallbackResource>(res, num_resources));

	if (sharpen) {
		_sharpen(context->unsharpened, p_params.output, context->target_size, p_params.sharpness);
	}

	if (p_params.dlss_g) {
		_publish_frame_generation_inputs(p_params);
	}
}

void DLSSEffect::_sharpen(RID p_source, RID p_output, const Size2i &p_size, float p_sharpness) {
	RID shader = shaders.rcas_shader.version_get_shader(shaders.rcas_version, 0);
	ERR_FAIL_COND(shader.is_null());
	if (shaders.rcas_pipeline.is_null()) {
		shaders.rcas_pipeline = RD::get_singleton()->compute_pipeline_create(shader);
		ERR_FAIL_COND(shaders.rcas_pipeline.is_null());
	}

	// Matches Params in fsr_upscale.glsl.
	struct {
		float resolution_width;
		float resolution_height;
		float upscaled_width;
		float upscaled_height;
		float sharpness;
		int32_t pass;
		int32_t pad[2];
	} push_constant = {};
	push_constant.resolution_width = p_size.width;
	push_constant.resolution_height = p_size.height;
	push_constant.upscaled_width = p_size.width;
	push_constant.upscaled_height = p_size.height;
	// RCAS takes stops below its maximum. DLSS sharpness is a strength from 0 (none) to 1, so it fades out towards 0.
	push_constant.sharpness = -Math::log2(MIN(p_sharpness, 1.0f));
	push_constant.pass = 1; // RCAS.

	RID default_sampler = MaterialStorage::get_singleton()->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_LINEAR, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED);
	RD::Uniform u_source(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 0, { default_sampler, p_source });
	RD::Uniform u_output(RD::UNIFORM_TYPE_IMAGE, 0, p_output);
	UniformSetCacheRD *uniform_set_cache = UniformSetCacheRD::get_singleton();

	RD::get_singleton()->draw_command_begin_label("DLSS Sharpen");
	RD::ComputeListID compute_list = RD::get_singleton()->compute_list_begin();
	RD::get_singleton()->compute_list_bind_compute_pipeline(compute_list, shaders.rcas_pipeline);
	RD::get_singleton()->compute_list_bind_uniform_set(compute_list, uniform_set_cache->get_cache(shader, 0, u_source), 0);
	RD::get_singleton()->compute_list_bind_uniform_set(compute_list, uniform_set_cache->get_cache(shader, 1, u_output), 1);
	RD::get_singleton()->compute_list_set_push_constant(compute_list, &push_constant, sizeof(push_constant));
	RD::get_singleton()->compute_list_dispatch(compute_list, (p_size.width + 15) / 16, (p_size.height + 15) / 16, 1);
	RD::get_singleton()->compute_list_end();
	RD::get_singleton()->draw_command_end_label();
}

void DLSSEffect::_publish_frame_generation_inputs(const DLSSContext::Parameters &p_params) {
	// Frame generation runs at present, after this frame's graph: the DLSS step above leaves depth
	// and motion vectors in the shader-read layout, and nothing overwrites them before the next frame.
	RenderingDevice *rd = RD::get_singleton();
	auto describe = [rd](RID p_rid, NGXFrameGenerationInputs::Image &r_image) {
		const RD::TextureFormat format = rd->texture_get_format(p_rid);
		r_image.image = reinterpret_cast<void *>(static_cast<uintptr_t>(rd->get_driver_resource(RD::DRIVER_RESOURCE_TEXTURE, p_rid)));
		r_image.view = reinterpret_cast<void *>(static_cast<uintptr_t>(rd->get_driver_resource(RD::DRIVER_RESOURCE_TEXTURE_VIEW, p_rid)));
		r_image.format = (uint32_t)rd->get_driver_resource(RD::DRIVER_RESOURCE_TEXTURE_DATA_FORMAT, p_rid);
		r_image.width = format.width;
		r_image.height = format.height;
		r_image.depth_aspect = (format.usage_bits & RD::TEXTURE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0;
	};

	NGXFrameGenerationInputs inputs;
	describe(p_params.depth, inputs.depth);
	describe(p_params.velocity, inputs.motion_vectors);

	// Clip space as the depth buffer holds it (Vulkan depth range, reversed), matching the reprojection.
	Projection correction;
	correction.set_depth_correction(true, true, false);
	const Projection view_to_clip = correction * p_params.cam_projection;
	ngx_row_major(view_to_clip, inputs.camera_view_to_clip);
	ngx_row_major(view_to_clip.inverse(), inputs.clip_to_camera_view);
	ngx_row_major(p_params.reprojection, inputs.clip_to_prev_clip);
	ngx_row_major(p_params.reprojection.inverse(), inputs.prev_clip_to_clip);

	inputs.jitter[0] = p_params.jitter.x;
	inputs.jitter[1] = p_params.jitter.y;
	inputs.mvec_scale[0] = (float)p_params.internal_size.width;
	inputs.mvec_scale[1] = (float)p_params.internal_size.height;
	const Basis &basis = p_params.cam_transform.basis;
	const Vector3 origin = p_params.cam_transform.origin;
	const Vector3 right = basis.get_column(0).normalized();
	const Vector3 up = basis.get_column(1).normalized();
	const Vector3 forward = -basis.get_column(2).normalized();
	for (int i = 0; i < 3; i++) {
		inputs.camera_pos[i] = origin[i];
		inputs.camera_right[i] = right[i];
		inputs.camera_up[i] = up[i];
		inputs.camera_forward[i] = forward[i];
	}
	inputs.camera_near = p_params.z_near;
	inputs.camera_far = p_params.z_far;
	inputs.camera_fov = Math::deg_to_rad(p_params.fovy);
	inputs.camera_aspect = p_params.cam_projection.get_aspect();
	inputs.depth_inverted = p_params.reverse_depth;
	inputs.reset = p_params.reset_accumulation || !static_cast<DLSSContextInner *>(p_params.context)->history_valid;
	ngx_frame_generation_publish(inputs);
}

void DLSSEffect::_upscale_internal(RDD::CommandBufferID cmdid, const DLSSContext::Parameters &p_params) {
	DLSSContextInner *context = (DLSSContextInner *)p_params.context;
	VkCommandBuffer command_buffer = static_cast<VkCommandBuffer>(RD::get_singleton()->get_device_driver()->command_buffer_get_native_handle(cmdid));
	const bool rr = context->wants_rr;

	if ((context->feature != nullptr || context->feature_failed) && (context->feature_rr != rr || context->feature_preset != context->preset)) {
		ngx_release_later(context->feature);
		context->feature = nullptr;
		context->feature_failed = false;
	}

	if (context->feature == nullptr) {
		if (context->feature_failed) {
			return;
		}
		context->feature_rr = rr;
		context->feature_preset = context->preset;
		context->history_valid = false;
		NVSDK_NGX_PerfQuality_Value quality;
		if (!ngx_pick_quality(rr, context->internal_size, context->target_size, quality)) {
			context->feature_failed = true;
			ERR_PRINT(vformat("DLSS %s has no quality mode for rendering %dx%d to %dx%d.", rr ? "Ray Reconstruction" : "Super Resolution",
					context->internal_size.width, context->internal_size.height, context->target_size.width, context->target_size.height));
			return;
		}
		const int flags = NVSDK_NGX_DLSS_Feature_Flags_IsHDR | NVSDK_NGX_DLSS_Feature_Flags_MVLowRes | NVSDK_NGX_DLSS_Feature_Flags_AutoExposure |
				(p_params.reverse_depth ? NVSDK_NGX_DLSS_Feature_Flags_DepthInverted : 0);
		ngx_set_preset_hints(rr, context->preset);
		NVSDK_NGX_Result result;
		if (rr) {
			NVSDK_NGX_DLSSD_Create_Params create = {};
			create.InDenoiseMode = NVSDK_NGX_DLSS_Denoise_Mode_DLUnified;
			create.InRoughnessMode = NVSDK_NGX_DLSS_Roughness_Mode_Packed;
			create.InUseHWDepth = NVSDK_NGX_DLSS_Depth_Type_HW;
			create.InWidth = context->internal_size.width;
			create.InHeight = context->internal_size.height;
			create.InTargetWidth = context->target_size.width;
			create.InTargetHeight = context->target_size.height;
			create.InPerfQualityValue = quality;
			create.InFeatureCreateFlags = flags;
			result = NGX_VULKAN_CREATE_DLSSD_EXT1(ngx.device, command_buffer, 1, 1, &context->feature, ngx.parameters, &create);
		} else {
			NVSDK_NGX_DLSS_Create_Params create = {};
			create.Feature.InWidth = context->internal_size.width;
			create.Feature.InHeight = context->internal_size.height;
			create.Feature.InTargetWidth = context->target_size.width;
			create.Feature.InTargetHeight = context->target_size.height;
			create.Feature.InPerfQualityValue = quality;
			create.InFeatureCreateFlags = flags;
			result = NGX_VULKAN_CREATE_DLSS_EXT1(ngx.device, command_buffer, 1, 1, &context->feature, ngx.parameters, &create);
		}
		if (NVSDK_NGX_FAILED(result) || context->feature == nullptr) {
			context->feature = nullptr;
			context->feature_failed = true;
			ERR_PRINT("DLSS " + String(rr ? "Ray Reconstruction" : "Super Resolution") + " feature creation failed (0x" + String::num_uint64((uint64_t)(uint32_t)result, 16) + ").");
			return;
		}
		print_line(vformat("DLSS %s running through NGX: %dx%d -> %dx%d, quality mode %d, preset %s.", rr ? "Ray Reconstruction" : "Super Resolution",
				context->internal_size.width, context->internal_size.height, context->target_size.width, context->target_size.height, (int)quality,
				context->preset == 0 ? String("default") : String::chr('A' + context->preset - 1)));
	}

	NVSDK_NGX_Resource_VK color = {};
	NVSDK_NGX_Resource_VK output = {};
	NVSDK_NGX_Resource_VK depth = {};
	NVSDK_NGX_Resource_VK motion = {};
	ERR_FAIL_COND(!ngx_make_resource(p_params.color, false, color));
	ERR_FAIL_COND(!ngx_make_resource(p_params.output, true, output));
	ERR_FAIL_COND(!ngx_make_resource(p_params.depth, false, depth));
	ERR_FAIL_COND(!ngx_make_resource(p_params.velocity, false, motion));

	const NVSDK_NGX_Dimensions render_size = { (unsigned int)context->internal_size.width, (unsigned int)context->internal_size.height };
	const int reset = p_params.reset_accumulation || !context->history_valid ? 1 : 0;
	NVSDK_NGX_Result result;
	if (rr) {
		NVSDK_NGX_Resource_VK diffuse_albedo = {};
		NVSDK_NGX_Resource_VK specular_albedo = {};
		NVSDK_NGX_Resource_VK normal_roughness = {};
		NVSDK_NGX_Resource_VK specular_motion = {};
		NVSDK_NGX_Resource_VK transparency_layer = {};
		const bool has_diffuse = ngx_make_resource(p_params.dlss_rr_diffuse_albedo, false, diffuse_albedo);
		const bool has_specular = ngx_make_resource(p_params.dlss_rr_specular_albedo, false, specular_albedo);
		const bool has_normals = ngx_make_resource(p_params.dlss_rr_normal_roughness, false, normal_roughness);
		const bool has_specular_motion = ngx_make_resource(p_params.dlss_rr_specular_motion_vectors, false, specular_motion);
		const bool has_transparency_layer = ngx_make_resource(p_params.dlss_rr_transparency_layer, false, transparency_layer);

		float world_to_view[16];
		float view_to_clip[16];
		ngx_row_major(Projection(p_params.cam_transform.affine_inverse()), world_to_view);
		ngx_row_major(p_params.cam_projection, view_to_clip);

		NVSDK_NGX_VK_DLSSD_Eval_Params eval = {};
		eval.pInColor = &color;
		eval.pInOutput = &output;
		eval.pInDepth = &depth;
		eval.pInMotionVectors = &motion;
		eval.pInDiffuseAlbedo = has_diffuse ? &diffuse_albedo : nullptr;
		eval.pInSpecularAlbedo = has_specular ? &specular_albedo : nullptr;
		eval.pInNormals = has_normals ? &normal_roughness : nullptr;
		eval.pInMotionVectorsReflections = has_specular_motion ? &specular_motion : nullptr;
		eval.pInTransparencyLayer = has_transparency_layer ? &transparency_layer : nullptr;
		eval.InJitterOffsetX = p_params.jitter.x;
		eval.InJitterOffsetY = p_params.jitter.y;
		eval.InRenderSubrectDimensions = render_size;
		eval.InReset = reset;
		eval.InMVScaleX = (float)context->internal_size.width;
		eval.InMVScaleY = (float)context->internal_size.height;
		eval.InFrameTimeDeltaInMsec = p_params.delta_time * 1000.0f;
		eval.pInWorldToViewMatrix = world_to_view;
		eval.pInViewToClipMatrix = view_to_clip;
		result = NGX_VULKAN_EVALUATE_DLSSD_EXT(command_buffer, context->feature, ngx.parameters, &eval);
	} else {
		NVSDK_NGX_VK_DLSS_Eval_Params eval = {};
		eval.Feature.pInColor = &color;
		eval.Feature.pInOutput = &output;
		eval.pInDepth = &depth;
		eval.pInMotionVectors = &motion;
		eval.InJitterOffsetX = p_params.jitter.x;
		eval.InJitterOffsetY = p_params.jitter.y;
		eval.InRenderSubrectDimensions = render_size;
		eval.InReset = reset;
		eval.InMVScaleX = (float)context->internal_size.width;
		eval.InMVScaleY = (float)context->internal_size.height;
		eval.InFrameTimeDeltaInMsec = p_params.delta_time * 1000.0f;
		result = NGX_VULKAN_EVALUATE_DLSS_EXT(command_buffer, context->feature, ngx.parameters, &eval);
	}
	if (NVSDK_NGX_FAILED(result)) {
		ERR_PRINT_ONCE("DLSS evaluation through NGX failed (0x" + String::num_uint64((uint64_t)(uint32_t)result, 16) + ").");
	}
	context->history_valid = !NVSDK_NGX_FAILED(result);
}

void RendererRD::DLSSEffect::_upscale_internal_graph_callback(RenderingDeviceDriver *p_driver, RDD::CommandBufferID p_command_buffer, void *p_userdata) {
	DLSSContextInner *self = (DLSSContextInner *)p_userdata;
	self->last_effect->_upscale_internal(p_command_buffer, self->last_parameters);
}

bool DLSSEffect::is_ready(DLSSContext *p_context) {
	DLSSContextInner *context = (DLSSContextInner *)p_context;
	if (context == nullptr || !context->supported || context->feature_failed) {
		return false;
	}
	if (context->delay > 0) {
		return false;
	}
	return context->wants_rr ? ngx.rr_available : ngx.sr_available;
}

bool DLSSEffect::is_super_resolution_available() {
	return ngx_ensure_initialized() && ngx.sr_available;
}

bool DLSSEffect::is_ray_reconstruction_available() {
	return ngx_ensure_initialized() && ngx.rr_available;
}

bool DLSSEffect::is_render_size_supported(bool p_ray_reconstruction, const Size2i &p_internal_size, const Size2i &p_target_size) {
	NVSDK_NGX_PerfQuality_Value quality;
	return ngx_ensure_initialized() && ngx_pick_quality(p_ray_reconstruction && ngx.rr_available, p_internal_size, p_target_size, quality);
}

bool DLSSEffect::is_frame_generation_available() {
	return ngx_ensure_initialized() && ngx.fg_available && !ngx_frame_generation_has_failed();
}

void DLSSEffect::disable_frame_generation() {} // It only runs in frames that publish inputs for it.
#else
DLSSEffect::DLSSEffect() {}
DLSSEffect::~DLSSEffect() {}
DLSSContext *DLSSEffect::create_context(Size2i p_internal_size, Size2i p_target_size) {
	return nullptr;
}
void DLSSEffect::upscale(const DLSSContext::Parameters &p_params) {}
bool DLSSEffect::is_ready(DLSSContext *p_context) {
	return false;
}
bool DLSSEffect::is_super_resolution_available() {
	return false;
}
bool DLSSEffect::is_ray_reconstruction_available() {
	return false;
}
bool DLSSEffect::is_render_size_supported(bool p_ray_reconstruction, const Size2i &p_internal_size, const Size2i &p_target_size) {
	return false;
}
bool DLSSEffect::is_frame_generation_available() {
	return false;
}
void DLSSEffect::disable_frame_generation() {}
void DLSSEffect::_upscale_internal(RDD::CommandBufferID cmdid, const DLSSContext::Parameters &p_params) {}
void DLSSEffect::_upscale_internal_graph_callback(RenderingDeviceDriver *p_driver, RDD::CommandBufferID p_command_buffer, void *p_userdata) {}
#endif
