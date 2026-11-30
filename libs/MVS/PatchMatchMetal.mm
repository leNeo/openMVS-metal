/*
* PatchMatchMetal.mm
*
* Metal compute backend for PatchMatch dense densification (Apple Silicon).
* Objective-C++ implementation behind the pure-C++ PIMPL in PatchMatchMetal.h.
* Mirrors MVS::CUDA::PatchMatch::EstimateDepthMap: multi-resolution PatchMatch
* with both photometric and geometric-consistency passes (the latter selected
* via the GEOM function constant and neighbor depth-map textures).
*/

#include "Common.h"
#include "PatchMatchMetal.h"
#include "DepthMap.h"

#ifdef _USE_METAL

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <simd/simd.h>
#include <chrono>
#include <mutex>
#include "PatchMatchMetal_msl.h"

#define METAL_MAX_VIEWS 32   // must match MAX_VIEWS in the shader

namespace MVS {

namespace METAL {

// POD mirrors of the MSL structs (simd guarantees matching layout)
struct MtlCamera { simd_float2 f; simd_float2 pp; simd_float3x3 R; simd_float3 C; simd_int2 size; };
struct MtlParams {
	float fDepthMin, fDepthMax, fThresholdKeepCost;
	int nNumViews, nEstimationIters, nInitTopK, bLowResProcessed, width, height;
};

struct PatchMatch::Impl {
	id<MTLDevice> device = nil;
	id<MTLCommandQueue> queue = nil;
	id<MTLComputePipelineState> psInit = nil, psBlack = nil, psRed = nil, psFilter = nil;       // GEOM=false
	id<MTLComputePipelineState> psInitG = nil, psBlackG = nil, psRedG = nil;                    // GEOM=true
	id<MTLTexture> dummyDepth = nil;   // 1x1 zero, stands in for neighbors without a depth-map
	bool valid = false;
	mutable std::mutex statsMutex;
	PatchMatch::Stats stats;
};

static id<MTLComputePipelineState> MakePipe(id<MTLDevice> dev, id<MTLLibrary> lib,
		NSString* name, MTLFunctionConstantValues* fc) {
	NSError* e = nil;
	id<MTLFunction> fn = fc ? [lib newFunctionWithName:name constantValues:fc error:&e]
	                        : [lib newFunctionWithName:name];
	if (!fn) {
		VERBOSE("error: Metal kernel '%s' lookup failed: %s",
			name.UTF8String,
			e ? e.localizedDescription.UTF8String : "function not found");
		return nil;
	}
	id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&e];
	if (!ps) {
		VERBOSE("error: Metal pipeline '%s' creation failed: %s",
			name.UTF8String,
			e ? e.localizedDescription.UTF8String : "unknown error");
	}
	return ps;
}

static MTLSize MakeThreadgroup(id<MTLComputePipelineState> ps) {
	const NSUInteger maxThreads = ps.maxTotalThreadsPerThreadgroup;
	const NSUInteger simdWidth = ps.threadExecutionWidth ? ps.threadExecutionWidth : (NSUInteger)32;
	const NSUInteger w = MIN((NSUInteger)32, MIN(simdWidth, maxThreads));
	const NSUInteger h = MAX((NSUInteger)1, MIN((NSUInteger)8, maxThreads / MAX((NSUInteger)1, w)));
	return MTLSizeMake(w, h, 1);
}

PatchMatch::PatchMatch()
{
	impl = new Impl();
	@autoreleasepool {
		impl->device = MTLCreateSystemDefaultDevice();
		if (!impl->device) {
			VERBOSE("warning: no Metal device available; falling back to CPU");
			return;
		}
		impl->queue = [impl->device newCommandQueue];
		if (!impl->queue) {
			VERBOSE("error: failed to create Metal command queue for %s; falling back to CPU",
				impl->device.name.UTF8String);
			return;
		}
		NSError* err = nil;
		NSString* src = [NSString stringWithUTF8String:kPatchMatchMSL];
		id<MTLLibrary> lib = [impl->device newLibraryWithSource:src options:[MTLCompileOptions new] error:&err];
		if (!lib) {
			VERBOSE("error: Metal PatchMatch shader compilation failed on %s: %s",
				impl->device.name.UTF8String,
				err ? err.localizedDescription.UTF8String : "unknown error");
			return;
		}
		MTLFunctionConstantValues* fcN = [MTLFunctionConstantValues new];
		bool gf = false; [fcN setConstantValue:&gf type:MTLDataTypeBool atIndex:0];
		MTLFunctionConstantValues* fcG = [MTLFunctionConstantValues new];
		bool gt = true;  [fcG setConstantValue:&gt type:MTLDataTypeBool atIndex:0];
		impl->psInit   = MakePipe(impl->device, lib, @"InitializeScore", fcN);
		impl->psBlack  = MakePipe(impl->device, lib, @"BlackPixelProcess", fcN);
		impl->psRed    = MakePipe(impl->device, lib, @"RedPixelProcess", fcN);
		impl->psFilter = MakePipe(impl->device, lib, @"FilterPlanes", nil);
		impl->psInitG  = MakePipe(impl->device, lib, @"InitializeScore", fcG);
		impl->psBlackG = MakePipe(impl->device, lib, @"BlackPixelProcess", fcG);
		impl->psRedG   = MakePipe(impl->device, lib, @"RedPixelProcess", fcG);
		// 1x1 zero depth texture for neighbors that have no depth-map yet
		MTLTextureDescriptor* ddesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float width:1 height:1 mipmapped:NO];
		ddesc.usage = MTLTextureUsageShaderRead;
		impl->dummyDepth = [impl->device newTextureWithDescriptor:ddesc];
		if (!impl->dummyDepth) {
			VERBOSE("error: Metal dummy depth texture allocation failed; falling back to CPU");
			return;
		}
		const float zero = 0.f;
		[impl->dummyDepth replaceRegion:MTLRegionMake2D(0,0,1,1) mipmapLevel:0 withBytes:&zero bytesPerRow:sizeof(float)];
		impl->valid = impl->psInit && impl->psBlack && impl->psRed && impl->psFilter
			&& impl->psInitG && impl->psBlackG && impl->psRedG;
		if (!impl->valid) {
			VERBOSE("error: Metal PatchMatch compute pipeline creation failed on %s; falling back to CPU",
				impl->device.name.UTF8String);
			return;
		}
		VERBOSE("Metal device initialized: %s (max threads/group: %lu)",
			impl->device.name.UTF8String,
			(unsigned long)impl->psBlack.maxTotalThreadsPerThreadgroup);
	}
}

PatchMatch::~PatchMatch()
{
	Release();
	delete impl;
	impl = nullptr;
}

bool PatchMatch::IsValid() const { return impl && impl->valid; }

void PatchMatch::Init(bool bGeomConsistency)
{
	if (bGeomConsistency) {
		params.bGeomConsistency = true;
		params.nEstimationIters = 1;
	} else {
		params.bGeomConsistency = false;
		params.nEstimationIters = OPTDENSE::nEstimationIters;
	}
}

// No-op: mirrors the CUDA interface, but the Metal backend keeps no persistent
// per-estimate GPU state to free between phases -- every buffer/texture is
// allocated and freed inside EstimateDepthMap's per-scale @autoreleasepool (ARC),
// while device/queue/pipelines live for the whole PatchMatch object lifetime.
void PatchMatch::Release() {}

void PatchMatch::ResetStats()
{
	if (!impl)
		return;
	std::lock_guard<std::mutex> lock(impl->statsMutex);
	impl->stats = Stats{};
}

PatchMatch::Stats PatchMatch::GetStats() const
{
	if (!impl)
		return Stats{};
	std::lock_guard<std::mutex> lock(impl->statsMutex);
	return impl->stats;
}

static MtlCamera ConvertCamera(const Camera& cam, int cols, int rows)
{
	MtlCamera mc;
	mc.f  = simd_make_float2((float)cam.K(0,0), (float)cam.K(1,1));
	mc.pp = simd_make_float2((float)cam.K(0,2), (float)cam.K(1,2));
	for (int j = 0; j < 3; ++j)
		mc.R.columns[j] = simd_make_float3((float)cam.R(0,j), (float)cam.R(1,j), (float)cam.R(2,j));
	mc.C = simd_make_float3((float)cam.C.x, (float)cam.C.y, (float)cam.C.z);
	mc.size = simd_make_int2(cols, rows);
	return mc;
}

bool PatchMatch::EstimateDepthMap(DepthData& depthData)
{
	auto recordFailure = [&](const char* msg) {
		if (!impl)
			return;
		std::lock_guard<std::mutex> lock(impl->statsMutex);
		++impl->stats.nFallbacks;
		if (impl->stats.strFirstError.empty())
			impl->stats.strFirstError = msg ? msg : "unknown Metal error";
	};

	if (!IsValid()) {
		recordFailure("Metal backend not initialized");
		return false;
	}
	const auto tEstimateStart = std::chrono::steady_clock::now();
	TD_TIMER_STARTD();
	ASSERT(depthData.images.size() > 1);

	DepthData& fullResDepthData(depthData);
	// reentrant: per-call config is local (EstimateDepthMap may run on several
	// worker threads sharing one instance); only Init() writes the params member.
	const bool geom = params.bGeomConsistency;
	const int nEstimationIters = params.nEstimationIters;
	const unsigned totalScaleNumber(geom ? 0u : OPTDENSE::nSubResolutionLevels);
	DepthMap lowResDepthMap;
	NormalMap lowResNormalMap;
	double gpuTimeMs = 0.0;
	// the shader's texture arrays hold METAL_MAX_VIEWS entries (reference + neighbors);
	// clamp so a user-configured OPTDENSE::nMaxViews beyond the cap cannot overflow the
	// texture bindings or index past the shader arrays (CUDA guards the same cap with an
	// ASSERT in UploadCameras). images are score-ordered, so we keep the best neighbors.
	ASSERT(depthData.images.size() <= METAL_MAX_VIEWS);
	const IIndex numImages = MINF((IIndex)depthData.images.size(), (IIndex)METAL_MAX_VIEWS);
	const int nNumViews = (int)numImages - 1;
	const int nInitTopK = MINF(params.nInitTopK, nNumViews);
	const float fDepthMin = depthData.dMin;
	const float fDepthMax = depthData.dMax;
	const int maxPixelViews(MINF(nNumViews, 4));

	for (unsigned scaleNumber = totalScaleNumber + 1; scaleNumber-- > 0; ) {
		// per-scale pool: drains this scale's textures/buffers/command buffer before
		// the next scale allocates, instead of holding every scale's Metal objects
		// resident until the whole multi-resolution loop returns
		@autoreleasepool {
		const float scale = 1.f / POWI(2, scaleNumber);
		DepthData currentDepthData(DepthMapsData::ScaleDepthData(fullResDepthData, scale));
		DepthData& dd(scaleNumber == 0 ? fullResDepthData : currentDepthData);
		const Image8U::Size size(dd.images.front().image.size());
		// Keep fullResDepthData completely untouched until scale 0 succeeds on the GPU,
		// so a CPU fallback always sees the original input depth/normal maps intact.
		bool bLowResProcessed = false;
		DepthMap resizedLowResDepth;
		NormalMap resizedLowResNormal;
		if (scaleNumber != totalScaleNumber) {
			bLowResProcessed = true;
			cv::resize(lowResDepthMap, resizedLowResDepth, size, 0, 0, cv::INTER_NEAREST);
			cv::resize(lowResNormalMap, resizedLowResNormal, size, 0, 0, cv::INTER_NEAREST);
		}
		const DepthMap& seedDepthMap = bLowResProcessed ? resizedLowResDepth : dd.depthMap;
		const NormalMap& seedNormalMap = bLowResProcessed ? resizedLowResNormal : dd.normalMap;

		float fThresholdKeepCost = OPTDENSE::fNCCThresholdKeep;
		if (totalScaleNumber) {
			if (scaleNumber > 0 && scaleNumber != totalScaleNumber)
				fThresholdKeepCost = 0.f;
			else if (scaleNumber == totalScaleNumber || (!geom && OPTDENSE::nEstimationGeometricIters))
				fThresholdKeepCost = OPTDENSE::fNCCThresholdKeep * 1.2f;
		} else if (!geom && OPTDENSE::nEstimationGeometricIters) {
			fThresholdKeepCost = OPTDENSE::fNCCThresholdKeep * 1.2f;
		}

		const int W = size.width, Hh = size.height;
		const int area = W * Hh;
		id<MTLDevice> dev = impl->device;

		// upload cameras + image textures; each view is sized to its own image
		// (neighbor views can differ in resolution from the reference, so a shared
		// reference-sized descriptor would overflow replaceRegion for larger neighbors)
		std::vector<MtlCamera> cams(numImages);
		NSMutableArray<id<MTLTexture>>* texs = [NSMutableArray arrayWithCapacity:numImages];
		for (IIndex i = 0; i < numImages; ++i) {
			const DepthData::ViewData& view = dd.images[i];
			const Image32F& image = view.image;
			cams[i] = ConvertCamera(view.camera, image.cols, image.rows);
			MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
				width:image.cols height:image.rows mipmapped:NO];
			td.usage = MTLTextureUsageShaderRead;
			id<MTLTexture> t = [dev newTextureWithDescriptor:td];
			if (!t) {
				char errBuf[192];
				snprintf(errBuf, sizeof(errBuf), "image texture allocation failed for image %u (view %u, %dx%d)",
					depthData.images.front().GetID(), (unsigned)i, image.cols, image.rows);
				recordFailure(errBuf);
				VERBOSE("error: Metal %s", errBuf);
				return false;
			}
			[t replaceRegion:MTLRegionMake2D(0, 0, image.cols, image.rows) mipmapLevel:0
				withBytes:image.ptr<float>() bytesPerRow:image.step[0]];
			[texs addObject:t];
		}

		// device buffers
		id<MTLBuffer> bCams = [dev newBufferWithBytes:cams.data() length:sizeof(MtlCamera)*numImages options:MTLResourceStorageModeShared];
		id<MTLBuffer> bPlanes = [dev newBufferWithLength:sizeof(simd_float4)*area options:MTLResourceStorageModeShared];
		id<MTLBuffer> bLow    = [dev newBufferWithLength:sizeof(float)*area options:MTLResourceStorageModeShared];
		id<MTLBuffer> bCosts  = [dev newBufferWithLength:sizeof(float)*area options:MTLResourceStorageModeShared];
		id<MTLBuffer> bRng    = [dev newBufferWithLength:sizeof(uint32_t)*area options:MTLResourceStorageModeShared];
		id<MTLBuffer> bSel    = [dev newBufferWithLength:sizeof(uint32_t)*area options:MTLResourceStorageModeShared];
		if (!bCams || !bPlanes || !bLow || !bCosts || !bRng || !bSel) {
			char errBuf[160];
			snprintf(errBuf, sizeof(errBuf), "buffer allocation failed for image %u (%dx%d)",
				depthData.images.front().GetID(), W, Hh);
			recordFailure(errBuf);
			VERBOSE("error: Metal %s", errBuf);
			return false;
		}
		memset(bRng.contents, 0, sizeof(uint32_t)*area);
		memset(bSel.contents, 0, sizeof(uint32_t)*area);

		// seed planes (normal.xyz, depth) from the (possibly empty) maps
		simd_float4* planes = (simd_float4*)bPlanes.contents;
		const bool haveDepth = !seedDepthMap.empty();
		const bool haveNormal = !seedNormalMap.empty();
		for (int r = 0; r < Hh; ++r)
			for (int c = 0; c < W; ++c) {
				const int idx = r*W + c;
				simd_float4 pl = simd_make_float4(0,0,0,0);
				if (haveNormal) { const Normal& n = seedNormalMap(r,c); pl.x=n.x; pl.y=n.y; pl.z=n.z; }
				if (haveDepth) pl.w = seedDepthMap(r,c);
				planes[idx] = pl;
			}
		if (bLowResProcessed && haveDepth) {
			float* low = (float*)bLow.contents;
			for (int r = 0; r < Hh; ++r)
				for (int c = 0; c < W; ++c)
					low[r*W+c] = seedDepthMap(r,c);
		}

		MtlParams mp{ fDepthMin, fDepthMax, fThresholdKeepCost,
			nNumViews, nEstimationIters, nInitTopK,
			bLowResProcessed ? 1 : 0, W, Hh };
		id<MTLBuffer> bPrm = [dev newBufferWithBytes:&mp length:sizeof(MtlParams) options:MTLResourceStorageModeShared];
		if (!bPrm) {
			char errBuf[128];
			snprintf(errBuf, sizeof(errBuf), "params buffer allocation failed for image %u",
				depthData.images.front().GetID());
			recordFailure(errBuf);
			VERBOSE("error: Metal %s", errBuf);
			return false;
		}

		// geometric-consistency: upload each neighbor's depth-map as a texture; a dummy
		// 1x1 zero stands in when a neighbor has none (GeometricConsistencyWeight checks
		// width <= 1 and returns 0, mirroring CUDA's NULL depth-image check).
		// depthTexs[imgId] is the depth-map of view (imgId+1), matching the shader's pairing.
		NSMutableArray<id<MTLTexture>>* depthTexs = [NSMutableArray arrayWithCapacity:nNumViews];
		for (IIndex i = 1; i < numImages; ++i) {
			id<MTLTexture> dt = impl->dummyDepth;
			if (geom) {
				const DepthMap& dmSrc = dd.images[i].depthMap;
				if (!dmSrc.empty()) {
					DepthMap dmap = dmSrc;
					const Image8U::Size nsz = dd.images[i].image.size();
					if (dmap.size() != nsz)
						cv::resize(dmap, dmap, nsz, 0, 0, cv::INTER_LINEAR);
					MTLTextureDescriptor* dtd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
						width:dmap.cols height:dmap.rows mipmapped:NO];
					dtd.usage = MTLTextureUsageShaderRead;
					dt = [dev newTextureWithDescriptor:dtd];
					if (!dt) {
						char errBuf[192];
						snprintf(errBuf, sizeof(errBuf), "depth texture allocation failed for image %u (view %u, %dx%d)",
							depthData.images.front().GetID(), (unsigned)i, dmap.cols, dmap.rows);
						recordFailure(errBuf);
						VERBOSE("error: Metal %s", errBuf);
						return false;
					}
					[dt replaceRegion:MTLRegionMake2D(0,0,dmap.cols,dmap.rows) mipmapLevel:0
						withBytes:dmap.ptr<float>() bytesPerRow:dmap.step[0]];
				}
			}
			[depthTexs addObject:dt];
		}

		auto bindCommon = [&](id<MTLComputeCommandEncoder> enc) {
			for (IIndex i = 0; i < numImages; ++i) [enc setTexture:texs[i] atIndex:i];
			for (int v = 0; v < nNumViews; ++v) [enc setTexture:depthTexs[v] atIndex:METAL_MAX_VIEWS+v];
			[enc setBuffer:bCams offset:0 atIndex:0];
			[enc setBuffer:bPlanes offset:0 atIndex:1];
			[enc setBuffer:bLow offset:0 atIndex:2];
			[enc setBuffer:bCosts offset:0 atIndex:3];
			[enc setBuffer:bRng offset:0 atIndex:4];
			[enc setBuffer:bSel offset:0 atIndex:5];
			[enc setBuffer:bPrm offset:0 atIndex:6];
		};
		id<MTLComputePipelineState> psI = geom ? impl->psInitG : impl->psInit;
		id<MTLComputePipelineState> psB = geom ? impl->psBlackG : impl->psBlack;
		id<MTLComputePipelineState> psR = geom ? impl->psRedG : impl->psRed;
		const MTLSize tgI = MakeThreadgroup(psI);
		const MTLSize tgB = MakeThreadgroup(psB);
		const MTLSize tgR = MakeThreadgroup(psR);
		const MTLSize tgF = MakeThreadgroup(impl->psFilter);

		// one command buffer per scale: each pass gets its own encoder so Metal's
		// automatic hazard tracking serializes the read-after-write dependencies on
		// the shared device buffers, while a single host sync at the end replaces the
		// per-kernel waitUntilCompleted round-trips (the kernels were never able to
		// overlap anyway, so results are identical — only the CPU stalls are removed).
		id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
		if (!cb) {
			char errBuf[128];
			snprintf(errBuf, sizeof(errBuf), "command buffer creation failed for image %u",
				depthData.images.front().GetID());
			recordFailure(errBuf);
			VERBOSE("error: Metal %s", errBuf);
			return false;
		}
		// InitializeScore (full grid)
		{
			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			[enc setComputePipelineState:psI];
			bindCommon(enc);
			[enc dispatchThreads:MTLSizeMake(W, Hh, 1) threadsPerThreadgroup:tgI];
			[enc endEncoding];
		}
		// checkerboard iterations
		for (int iter = 0; iter < nEstimationIters; ++iter) {
			for (int pass = 0; pass < 2; ++pass) {
				id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
				[enc setComputePipelineState:(pass==0 ? psB : psR)];
				bindCommon(enc);
				// setBytes copies the value into the command buffer at encode time,
				// so each pass captures its own iter without a per-iter MTLBuffer
				[enc setBytes:&iter length:sizeof(int) atIndex:7];
				[enc dispatchThreads:MTLSizeMake(W, (Hh+1)/2, 1) threadsPerThreadgroup:(pass==0 ? tgB : tgR)];
				[enc endEncoding];
			}
		}
		// FilterPlanes (full grid) if requested
		if (fThresholdKeepCost > 0) {
			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			[enc setComputePipelineState:impl->psFilter];
			[enc setBuffer:bPlanes offset:0 atIndex:1];
			[enc setBuffer:bCosts offset:0 atIndex:3];
			[enc setBuffer:bSel offset:0 atIndex:5];
			[enc setBuffer:bPrm offset:0 atIndex:6];
			[enc dispatchThreads:MTLSizeMake(W, Hh, 1) threadsPerThreadgroup:tgF];
			[enc endEncoding];
		}
		[cb commit];
		[cb waitUntilCompleted];
		if (cb.status != MTLCommandBufferStatusCompleted) {
			const char* errDesc = cb.error ? cb.error.localizedDescription.UTF8String : "unknown Metal error";
			char errBuf[320];
			snprintf(errBuf, sizeof(errBuf), "command buffer failed for image %u (status %ld): %s",
				depthData.images.front().GetID(), (long)cb.status, errDesc);
			recordFailure(errBuf);
			VERBOSE("error: Metal PatchMatch %s", errBuf);
			return false;
		}
		if (cb.GPUEndTime > cb.GPUStartTime)
			gpuTimeMs += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;

		// readback: planes -> depth/normal, costs -> conf, sel -> views
		DepthMap& outDepth = (scaleNumber > 0) ? lowResDepthMap : fullResDepthData.depthMap;
		NormalMap& outNormal = (scaleNumber > 0) ? lowResNormalMap : fullResDepthData.normalMap;
		outDepth.create(size);
		outNormal.create(size);
		if (scaleNumber == 0) {
			fullResDepthData.confMap.create(size);
			fullResDepthData.viewsMap.create(size);
		}
		const float* costs = (const float*)bCosts.contents;
		const uint32_t* sel = (const uint32_t*)bSel.contents;
		for (int r = 0; r < Hh; ++r)
			for (int c = 0; c < W; ++c) {
				const int idx = r*W + c;
				const simd_float4 pl = planes[idx];
				const Depth depth = pl.w;
				outDepth(r,c) = depth;
				outNormal(r,c) = Normal(pl.x, pl.y, pl.z);
				if (scaleNumber == 0) {
					float& conf = fullResDepthData.confMap(r,c);
					conf = costs[idx];
					conf = conf >= 1.f ? 0.f : 1.f - conf;
					ViewsID& views = fullResDepthData.viewsMap(r,c);
					if (depth > 0) {
						const uint32_t bitviews = sel[idx];
						int j = 0;
						for (int i = 0; i < 32; ++i)
							if (bitviews & (1u << i)) {
								views[j] = (uint8_t)i;
								if (++j == maxPixelViews) break;
							}
						while (j < 4) views[j++] = 255;
					} else {
						views = ViewsID(255,255,255,255);
					}
				}
			}
		} // @autoreleasepool (per scale)
	}

	// apply ignore mask (mirrors PatchMatchCUDA and CPU SceneDensify)
	if (OPTDENSE::nIgnoreMaskLabel >= 0) {
		const DepthData::ViewData& view = fullResDepthData.images.front();
		BitMatrix mask;
		if (DepthEstimator::ImportIgnoreMask(*view.pImageData, fullResDepthData.depthMap.size(), (uint16_t)OPTDENSE::nIgnoreMaskLabel, mask))
			fullResDepthData.ApplyIgnoreMask(mask);
	}

	const double totalTimeSec = std::chrono::duration<double>(
		std::chrono::steady_clock::now() - tEstimateStart).count();
	{
		std::lock_guard<std::mutex> lock(impl->statsMutex);
		++impl->stats.nSucceeded;
		impl->stats.fGpuTimeSec += gpuTimeMs * 1e-3;
		impl->stats.fTotalTimeSec += totalTimeSec;
	}

	DEBUG_EXTRA("Depth-map for image %3u estimated via Metal: %dx%d (%s, GPU %.1fms)",
		depthData.images.front().GetID(),
		depthData.images.front().image.cols, depthData.images.front().image.rows,
		TD_TIMER_GET_FMT().c_str(), gpuTimeMs);
	return true;
}

} // namespace METAL

} // namespace MVS

#endif // _USE_METAL
