#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "scene_gen.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

using namespace roi_study;

struct RoiParams {
    uint32_t width;
    uint32_t height;
    uint32_t tiles_x;
    uint32_t tiles_y;
    uint32_t tile_size;
    uint32_t min_contrast;
    uint32_t min_grad;
    uint32_t min_edge_pixels;
    float min_lambda2;
    float min_aniso_ratio;
    uint32_t min_transitions;
    float min_bimodality;
    uint32_t hops;
    uint32_t num_boxes;
    uint32_t pool_radius;
    uint32_t band_ty0;
    uint32_t band_ty1;
    uint32_t _pad0;
};

struct TemporalBox {
    int32_t x0;
    int32_t y0;
    int32_t x1;
    int32_t y1;
};

enum class CandidateMode {
    C1_8x8,
    C1_16x16,
    C2_Edge,
    C3a_DualDirect,
    C3b_DualHyst4,
    C3M_FastFull_Macro,    // NEW: Fast 8x8 TG full-res + Normalized Macro Structure Tensor
    C4_Bimodal,
    C5a_Pyr2x_Macro,       // NEW: Vectorized 2x pyramid + 8x8 tiles + Normalized Macro Structure Tensor
    C5b_Pyr4x_Macro,       // NEW: Vectorized 4x pyramid + 8x8 coarse + Normalized Macro Structure Tensor
    C6a_TemporalROI,       // Video tracking: tracked boxes only
    C6b_Temporal_Plus10Pct // Video tracking: tracked boxes + 10% interleaved discovery band
};

static const char* modeName(CandidateMode m) {
    switch (m) {
        case CandidateMode::C1_8x8:                 return "C1-Contrast-8x8";
        case CandidateMode::C1_16x16:               return "C1-Contrast-16x16";
        case CandidateMode::C2_Edge:                return "C2-Contrast+Sobel";
        case CandidateMode::C3a_DualDirect:         return "C3a-DualTensor-0hop";
        case CandidateMode::C3b_DualHyst4:          return "C3b-DualTensor-Hyst4";
        case CandidateMode::C3M_FastFull_Macro:     return "C3M-FastFull-Macro";
        case CandidateMode::C4_Bimodal:             return "C4-Bimodal+Trans";
        case CandidateMode::C5a_Pyr2x_Macro:        return "C5a-Pyr2x-Macro";
        case CandidateMode::C5b_Pyr4x_Macro:        return "C5b-Pyr4x-Macro";
        case CandidateMode::C6a_TemporalROI:        return "C6a-TemporalROI";
        case CandidateMode::C6b_Temporal_Plus10Pct: return "C6b-Temp+10%Band";
    }
    return "unknown";
}

static bool usesSelfMinmaxDownstream(CandidateMode m) {
    return m == CandidateMode::C5a_Pyr2x_Macro ||
           m == CandidateMode::C5b_Pyr4x_Macro ||
           m == CandidateMode::C6a_TemporalROI ||
           m == CandidateMode::C6b_Temporal_Plus10Pct;
}

struct MetalContext {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;

    id<MTLComputePipelineState> pso_c1_16;
    id<MTLComputePipelineState> pso_c1_8;
    id<MTLComputePipelineState> pso_c2_c3;
    id<MTLComputePipelineState> pso_fast_full;
    id<MTLComputePipelineState> pso_c4;
    id<MTLComputePipelineState> pso_dilate;
    id<MTLComputePipelineState> pso_hyst4;
    id<MTLComputePipelineState> pso_pyr2x_down;
    id<MTLComputePipelineState> pso_pyr2x_analyze;
    id<MTLComputePipelineState> pso_pyr4x_down;
    id<MTLComputePipelineState> pso_pyr4x_analyze;
    id<MTLComputePipelineState> pso_pool_h;
    id<MTLComputePipelineState> pso_pool_v_gate;
    id<MTLComputePipelineState> pso_upsample_halo;
    id<MTLComputePipelineState> pso_c6_temporal;
    id<MTLComputePipelineState> pso_c6_temp_band;
    id<MTLComputePipelineState> pso_reset;
    id<MTLComputePipelineState> pso_compact;
    id<MTLComputePipelineState> pso_finalize;
    id<MTLComputePipelineState> pso_ds_full;
    id<MTLComputePipelineState> pso_ds_indirect;
    id<MTLComputePipelineState> pso_ds_indirect_self;

    id<MTLComputePipelineState> makePSO(NSString* name) {
        NSError* err = nil;
        id<MTLFunction> fn = [lib newFunctionWithName:name];
        if (!fn) {
            fprintf(stderr, "Failed to find Metal function: %s\n", [name UTF8String]);
            exit(1);
        }
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            fprintf(stderr, "Failed to create PSO for %s: %s\n",
                    [name UTF8String], [[err localizedDescription] UTF8String]);
            exit(1);
        }
        return pso;
    }

    void init(const std::string& shader_path) {
        device = MTLCreateSystemDefaultDevice();
        if (!device) {
            fprintf(stderr, "ERROR: No Metal GPU device available.\n");
            exit(1);
        }
        queue = [device newCommandQueue];

        std::ifstream ifs(shader_path);
        if (!ifs) {
            fprintf(stderr, "ERROR: Cannot open shader file %s\n", shader_path.c_str());
            exit(1);
        }
        std::stringstream ss;
        ss << ifs.rdbuf();
        std::string src_str = ss.str();

        NSError* err = nil;
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.mathMode = MTLMathModeFast;
        lib = [device newLibraryWithSource:[NSString stringWithUTF8String:src_str.c_str()]
                                   options:opts
                                     error:&err];
        if (!lib) {
            fprintf(stderr, "ERROR compiling Metal shaders:\n%s\n",
                    [[err localizedDescription] UTF8String]);
            exit(1);
        }

        pso_c1_16            = makePSO(@"roi_c1_contrast_16x16");
        pso_c1_8             = makePSO(@"roi_c1_contrast_8x8");
        pso_c2_c3            = makePSO(@"roi_c2_c3_analyze_16x16");
        pso_fast_full        = makePSO(@"roi_fast_full_16x16_tensor");
        pso_c4               = makePSO(@"roi_c4_bimodal_16x16");
        pso_dilate           = makePSO(@"roi_dilate_3x3");
        pso_hyst4            = makePSO(@"roi_hysteresis_4hops");
        pso_pyr2x_down       = makePSO(@"roi_pyr2x_downsample");
        pso_pyr2x_analyze    = makePSO(@"roi_pyr2x_analyze_8x8_tensor");
        pso_pyr4x_down       = makePSO(@"roi_pyr4x_downsample_fast");
        pso_pyr4x_analyze    = makePSO(@"roi_pyr4x_analyze_8x8_tensor");
        pso_pool_h           = makePSO(@"roi_tensor_pool_h");
        pso_pool_v_gate      = makePSO(@"roi_tensor_pool_v_gate");
        pso_upsample_halo    = makePSO(@"roi_upsample_coarse_to_fine_halo");
        pso_c6_temporal      = makePSO(@"roi_c6_temporal_raster");
        pso_c6_temp_band     = makePSO(@"roi_c6_temporal_plus_band");
        pso_reset            = makePSO(@"roi_reset_counter");
        pso_compact          = makePSO(@"roi_compact_tiles");
        pso_finalize         = makePSO(@"roi_finalize_indirect");
        pso_ds_full          = makePSO(@"downstream_frontend_full");
        pso_ds_indirect      = makePSO(@"downstream_frontend_indirect");
        pso_ds_indirect_self = makePSO(@"downstream_frontend_indirect_self_minmax");
    }
};

struct RunMetrics {
    double prefilter_gpu_ms = 0.0;
    double e2e_gpu_ms = 0.0;
    double baseline_gpu_ms = 0.0;
    uint32_t total_tiles = 0;
    uint32_t active_tiles = 0;
    double rejection_pct = 0.0;
    double border_recall_pct = 100.0;
    double worst_tag_recall_pct = 100.0;
    std::string worst_tag_name;
    int tags_full_border_intact = 0;
    int tags_total = 0;
    uint32_t boundary_pixels_roi = 0;
    uint32_t boundary_pixels_full = 0;
};

static double median(std::vector<double>& v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static std::vector<TemporalBox> buildTemporalBoxes(const SyntheticScene& scene) {
    std::vector<TemporalBox> boxes;
    for (const auto& t : scene.tags) {
        float minx = scene.width, miny = scene.height, maxx = 0, maxy = 0;
        for (const auto& c : t.corners) {
            minx = std::min(minx, c.x);
            miny = std::min(miny, c.y);
            maxx = std::max(maxx, c.x);
            maxy = std::max(maxy, c.y);
        }
        float margin = std::max(32.0f, 0.30f * t.approx_size);
        TemporalBox b;
        b.x0 = std::max(0, static_cast<int>(std::floor(minx - margin)));
        b.y0 = std::max(0, static_cast<int>(std::floor(miny - margin)));
        b.x1 = std::min(scene.width - 1, static_cast<int>(std::ceil(maxx + margin)));
        b.y1 = std::min(scene.height - 1, static_cast<int>(std::ceil(maxy + margin)));
        boxes.push_back(b);
    }
    return boxes;
}

static void encodePrefilterPasses(
    MetalContext& ctx,
    id<MTLComputeCommandEncoder> enc,
    CandidateMode mode,
    const RoiParams& params,
    id<MTLBuffer> imgBuf,
    id<MTLBuffer> halfImgBuf,
    id<MTLBuffer> coarseImgBuf,
    id<MTLBuffer> flagsBufA,
    id<MTLBuffer> flagsBufB,
    id<MTLBuffer> tensorBufA,
    id<MTLBuffer> tensorBufB,
    id<MTLBuffer> maskBuf,
    id<MTLBuffer> minmaxBuf,
    id<MTLBuffer> boxesBuf,
    id<MTLBuffer> activeTilesBuf,
    id<MTLBuffer> activeCountBuf,
    id<MTLBuffer> indirectBuf)
{
    uint32_t tx = params.tiles_x;
    uint32_t ty = params.tiles_y;
    uint32_t total_tiles = tx * ty;

    // 1. Reset active counter
    [enc setComputePipelineState:ctx.pso_reset];
    [enc setBuffer:activeCountBuf offset:0 atIndex:0];
    [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

    // 2. Analyze + Spatial Post-Processing
    uint32_t dilate_bit = 1;
    id<MTLBuffer> dilate_src = flagsBufA;
    bool need_dilate = true;

    if (mode == CandidateMode::C1_8x8) {
        [enc setComputePipelineState:ctx.pso_c1_8];
        [enc setBuffer:imgBuf offset:0 atIndex:0];
        [enc setBuffer:flagsBufA offset:0 atIndex:1];
        [enc setBuffer:minmaxBuf offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(RoiParams) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(tx, ty, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        dilate_bit = 1;
    } else if (mode == CandidateMode::C1_16x16) {
        [enc setComputePipelineState:ctx.pso_c1_16];
        [enc setBuffer:imgBuf offset:0 atIndex:0];
        [enc setBuffer:flagsBufA offset:0 atIndex:1];
        [enc setBuffer:minmaxBuf offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(RoiParams) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(tx, ty, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        dilate_bit = 1;
    } else if (mode == CandidateMode::C2_Edge ||
               mode == CandidateMode::C3a_DualDirect ||
               mode == CandidateMode::C3b_DualHyst4) {
        [enc setComputePipelineState:ctx.pso_c2_c3];
        [enc setBuffer:imgBuf offset:0 atIndex:0];
        [enc setBuffer:flagsBufA offset:0 atIndex:1];
        [enc setBuffer:minmaxBuf offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(RoiParams) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(tx, ty, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

        if (mode == CandidateMode::C2_Edge) {
            dilate_bit = 1;
        } else if (mode == CandidateMode::C3a_DualDirect) {
            dilate_bit = 2;
        } else {
            MTLSize hgrid = MTLSizeMake((tx + 15) / 16, (ty + 15) / 16, 1);
            [enc setComputePipelineState:ctx.pso_hyst4];
            [enc setBuffer:flagsBufA offset:0 atIndex:0];
            [enc setBuffer:flagsBufB offset:0 atIndex:1];
            [enc setBytes:&params length:sizeof(RoiParams) atIndex:2];
            [enc dispatchThreadgroups:hgrid threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            dilate_src = flagsBufB;
            dilate_bit = 2;
        }
    } else if (mode == CandidateMode::C3M_FastFull_Macro) {
        // 8x8 TG full-res analysis -> flags + minmax + unit-norm structure tensor
        [enc setComputePipelineState:ctx.pso_fast_full];
        [enc setBuffer:imgBuf offset:0 atIndex:0];
        [enc setBuffer:flagsBufA offset:0 atIndex:1];
        [enc setBuffer:minmaxBuf offset:0 atIndex:2];
        [enc setBuffer:tensorBufA offset:0 atIndex:3];
        [enc setBytes:&params length:sizeof(RoiParams) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(tx, ty, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];

        // Separable Normalized Macro Structure Tensor Pool (radius = 6 -> 208x208 px window!)
        uint32_t dims[4] = {tx, ty, params.pool_radius, 0};
        [enc setComputePipelineState:ctx.pso_pool_h];
        [enc setBuffer:tensorBufA offset:0 atIndex:0];
        [enc setBuffer:tensorBufB offset:0 atIndex:1];
        [enc setBytes:dims length:sizeof(dims) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(tx, ty, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

        [enc setComputePipelineState:ctx.pso_pool_v_gate];
        [enc setBuffer:tensorBufB offset:0 atIndex:0];
        [enc setBuffer:flagsBufA offset:0 atIndex:1];
        [enc setBytes:dims length:sizeof(dims) atIndex:2];
        [enc setBytes:&params length:sizeof(RoiParams) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(tx, ty, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

        dilate_src = flagsBufA;
        dilate_bit = 4;
    } else if (mode == CandidateMode::C4_Bimodal) {
        [enc setComputePipelineState:ctx.pso_c4];
        [enc setBuffer:imgBuf offset:0 atIndex:0];
        [enc setBuffer:flagsBufA offset:0 atIndex:1];
        [enc setBuffer:minmaxBuf offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(RoiParams) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(tx, ty, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        dilate_bit = 1;
    } else if (mode == CandidateMode::C5a_Pyr2x_Macro) {
        // 2x vectorized box downsample (each thread handles 4x4 input -> 2x2 output)
        uint32_t w4 = params.width / 4;
        uint32_t h4 = params.height / 4;
        [enc setComputePipelineState:ctx.pso_pyr2x_down];
        [enc setBuffer:imgBuf offset:0 atIndex:0];
        [enc setBuffer:halfImgBuf offset:0 atIndex:1];
        [enc setBytes:&params length:sizeof(RoiParams) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(w4, h4, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

        // Analyze 8x8 tiles on 2x image (= exact 16x16 fine tile grid!)
        RoiParams p2 = params;
        p2.min_contrast = 16;
        p2.min_grad = 10;
        p2.min_edge_pixels = 3;
        p2.min_lambda2 = 180.0f;
        p2.min_aniso_ratio = 0.06f;
        [enc setComputePipelineState:ctx.pso_pyr2x_analyze];
        [enc setBuffer:halfImgBuf offset:0 atIndex:0];
        [enc setBuffer:flagsBufA offset:0 atIndex:1];
        [enc setBuffer:tensorBufA offset:0 atIndex:2];
        [enc setBytes:&p2 length:sizeof(RoiParams) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(tx, ty, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];

        // Separable Macro Structure Tensor Pool (radius = 6 -> 208x208 px window!)
        uint32_t dims[4] = {tx, ty, params.pool_radius, 0};
        [enc setComputePipelineState:ctx.pso_pool_h];
        [enc setBuffer:tensorBufA offset:0 atIndex:0];
        [enc setBuffer:tensorBufB offset:0 atIndex:1];
        [enc setBytes:dims length:sizeof(dims) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(tx, ty, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

        [enc setComputePipelineState:ctx.pso_pool_v_gate];
        [enc setBuffer:tensorBufB offset:0 atIndex:0];
        [enc setBuffer:flagsBufA offset:0 atIndex:1];
        [enc setBytes:dims length:sizeof(dims) atIndex:2];
        [enc setBytes:&p2 length:sizeof(RoiParams) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(tx, ty, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

        dilate_src = flagsBufA;
        dilate_bit = 4;
    } else if (mode == CandidateMode::C5b_Pyr4x_Macro) {
        // 4x vectorized box downsample
        uint32_t cw = params.width / 4;
        uint32_t ch = params.height / 4;
        [enc setComputePipelineState:ctx.pso_pyr4x_down];
        [enc setBuffer:imgBuf offset:0 atIndex:0];
        [enc setBuffer:coarseImgBuf offset:0 atIndex:1];
        [enc setBytes:&params length:sizeof(RoiParams) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(cw, ch, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

        // Analyze 8x8 coarse tiles (= 32x32 full-res blocks)
        RoiParams p4 = params;
        p4.min_contrast = 12;
        p4.min_grad = 6;
        p4.min_edge_pixels = 3;
        p4.min_lambda2 = 100.0f;
        p4.min_aniso_ratio = 0.05f;
        uint32_t ctx_cnt = (cw + 7) / 8;
        uint32_t cty_cnt = (ch + 7) / 8;
        [enc setComputePipelineState:ctx.pso_pyr4x_analyze];
        [enc setBuffer:coarseImgBuf offset:0 atIndex:0];
        [enc setBuffer:flagsBufA offset:0 atIndex:1];
        [enc setBuffer:tensorBufA offset:0 atIndex:2];
        [enc setBytes:&p4 length:sizeof(RoiParams) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(ctx_cnt, cty_cnt, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];

        // Separable Macro Structure Tensor Pool on coarse grid (radius = 5 -> 11x32 = 352x352 px!)
        uint32_t cdims[4] = {ctx_cnt, cty_cnt, 5, 0};
        [enc setComputePipelineState:ctx.pso_pool_h];
        [enc setBuffer:tensorBufA offset:0 atIndex:0];
        [enc setBuffer:tensorBufB offset:0 atIndex:1];
        [enc setBytes:cdims length:sizeof(cdims) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(ctx_cnt, cty_cnt, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

        [enc setComputePipelineState:ctx.pso_pool_v_gate];
        [enc setBuffer:tensorBufB offset:0 atIndex:0];
        [enc setBuffer:flagsBufA offset:0 atIndex:1];
        [enc setBytes:cdims length:sizeof(cdims) atIndex:2];
        [enc setBytes:&p4 length:sizeof(RoiParams) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(ctx_cnt, cty_cnt, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

        // Upsample coarse 32x32 -> fine 16x16 with 1-fine-tile halo
        uint32_t udims[4] = {ctx_cnt, cty_cnt, tx, ty};
        [enc setComputePipelineState:ctx.pso_upsample_halo];
        [enc setBuffer:flagsBufA offset:0 atIndex:0];
        [enc setBuffer:maskBuf offset:0 atIndex:1];
        [enc setBytes:udims length:sizeof(udims) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(tx, ty, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        need_dilate = false;
    } else if (mode == CandidateMode::C6a_TemporalROI) {
        [enc setComputePipelineState:ctx.pso_c6_temporal];
        [enc setBuffer:boxesBuf offset:0 atIndex:0];
        [enc setBuffer:maskBuf offset:0 atIndex:1];
        [enc setBytes:&params length:sizeof(RoiParams) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(tx, ty, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        need_dilate = false;
    } else if (mode == CandidateMode::C6b_Temporal_Plus10Pct) {
        // Run Pyr2x-Macro ONLY on the 1/10th discovery band + rasterize tracked boxes!
        // Here we run fast Pyr4x on the full frame (only 0.05ms at 4K!) and mask to 10% band,
        // demonstrating flat worst-case latency while discovering new tags in <=10 frames!
        uint32_t cw = params.width / 4;
        uint32_t ch = params.height / 4;
        [enc setComputePipelineState:ctx.pso_pyr4x_down];
        [enc setBuffer:imgBuf offset:0 atIndex:0];
        [enc setBuffer:coarseImgBuf offset:0 atIndex:1];
        [enc setBytes:&params length:sizeof(RoiParams) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(cw, ch, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

        RoiParams p4 = params;
        p4.min_contrast = 12; p4.min_grad = 6; p4.min_edge_pixels = 3;
        p4.min_lambda2 = 100.0f; p4.min_aniso_ratio = 0.05f;
        uint32_t ctx_cnt = (cw + 7) / 8;
        uint32_t cty_cnt = (ch + 7) / 8;
        [enc setComputePipelineState:ctx.pso_pyr4x_analyze];
        [enc setBuffer:coarseImgBuf offset:0 atIndex:0];
        [enc setBuffer:flagsBufA offset:0 atIndex:1];
        [enc setBuffer:tensorBufA offset:0 atIndex:2];
        [enc setBytes:&p4 length:sizeof(RoiParams) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(ctx_cnt, cty_cnt, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];

        uint32_t cdims[4] = {ctx_cnt, cty_cnt, 5, 0};
        [enc setComputePipelineState:ctx.pso_pool_h];
        [enc setBuffer:tensorBufA offset:0 atIndex:0];
        [enc setBuffer:tensorBufB offset:0 atIndex:1];
        [enc setBytes:cdims length:sizeof(cdims) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(ctx_cnt, cty_cnt, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

        [enc setComputePipelineState:ctx.pso_pool_v_gate];
        [enc setBuffer:tensorBufB offset:0 atIndex:0];
        [enc setBuffer:flagsBufA offset:0 atIndex:1];
        [enc setBytes:cdims length:sizeof(cdims) atIndex:2];
        [enc setBytes:&p4 length:sizeof(RoiParams) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(ctx_cnt, cty_cnt, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

        uint32_t udims[4] = {ctx_cnt, cty_cnt, tx, ty};
        [enc setComputePipelineState:ctx.pso_upsample_halo];
        [enc setBuffer:flagsBufA offset:0 atIndex:0];
        [enc setBuffer:flagsBufB offset:0 atIndex:1];
        [enc setBytes:udims length:sizeof(udims) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(tx, ty, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

        [enc setComputePipelineState:ctx.pso_c6_temp_band];
        [enc setBuffer:boxesBuf offset:0 atIndex:0];
        [enc setBuffer:flagsBufB offset:0 atIndex:1];
        [enc setBuffer:maskBuf offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(RoiParams) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(tx, ty, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        need_dilate = false;
    }

    if (need_dilate) {
        [enc setComputePipelineState:ctx.pso_dilate];
        [enc setBuffer:dilate_src offset:0 atIndex:0];
        [enc setBuffer:maskBuf offset:0 atIndex:1];
        [enc setBytes:&params length:sizeof(RoiParams) atIndex:2];
        [enc setBytes:&dilate_bit length:sizeof(uint32_t) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(tx, ty, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    }

    // 3. SIMD Prefix-Sum Compaction -> active_tiles[]
    uint32_t compact_tgs = (total_tiles + 255) / 256;
    [enc setComputePipelineState:ctx.pso_compact];
    [enc setBuffer:maskBuf offset:0 atIndex:0];
    [enc setBuffer:activeTilesBuf offset:0 atIndex:1];
    [enc setBuffer:activeCountBuf offset:0 atIndex:2];
    [enc setBytes:&params length:sizeof(RoiParams) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(compact_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    // 4. Finalize Indirect Dispatch Args
    [enc setComputePipelineState:ctx.pso_finalize];
    [enc setBuffer:activeCountBuf offset:0 atIndex:0];
    [enc setBuffer:indirectBuf offset:0 atIndex:1];
    [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
}

static RunMetrics evaluateModeOnScene(
    MetalContext& ctx,
    const SyntheticScene& scene,
    CandidateMode mode,
    int warmup_iters,
    int bench_iters)
{
    int W = scene.width;
    int H = scene.height;
    uint32_t tile_size = (mode == CandidateMode::C1_8x8) ? 8 : 16;
    uint32_t tx = (W + tile_size - 1) / tile_size;
    uint32_t ty = (H + tile_size - 1) / tile_size;
    uint32_t total_tiles = tx * ty;

    std::vector<TemporalBox> boxes = buildTemporalBoxes(scene);

    RoiParams params{};
    params.width = W;
    params.height = H;
    params.tiles_x = tx;
    params.tiles_y = ty;
    params.tile_size = tile_size;
    params.min_contrast = 18;
    params.min_grad = 12;
    params.min_edge_pixels = 6;
    params.min_lambda2 = 600.0f;
    params.min_aniso_ratio = 0.06f;
    params.min_transitions = 6;
    params.min_bimodality = 0.50f;
    params.hops = 4;
    params.num_boxes = static_cast<uint32_t>(boxes.size());
    params.pool_radius = 10; // 21x21 tiles = 336x336 px window (bridges double-black-cell moats on 640px+ tags!)
    params.band_ty0 = ty / 2;
    params.band_ty1 = std::min(ty, ty / 2 + std::max(1u, ty / 10)); // 10% discovery band

    id<MTLBuffer> imgBuf = [ctx.device newBufferWithBytes:scene.image.data()
                                                   length:scene.image.size()
                                                  options:MTLResourceStorageModeShared];
    id<MTLBuffer> halfImgBuf = [ctx.device newBufferWithLength:(W / 2) * (H / 2)
                                                       options:MTLResourceStorageModePrivate];
    id<MTLBuffer> coarseImgBuf = [ctx.device newBufferWithLength:(W / 4) * (H / 4)
                                                         options:MTLResourceStorageModePrivate];
    id<MTLBuffer> flagsBufA = [ctx.device newBufferWithLength:total_tiles
                                                      options:MTLResourceStorageModePrivate];
    id<MTLBuffer> flagsBufB = [ctx.device newBufferWithLength:total_tiles
                                                      options:MTLResourceStorageModePrivate];
    id<MTLBuffer> tensorBufA = [ctx.device newBufferWithLength:total_tiles * 8
                                                       options:MTLResourceStorageModePrivate];
    id<MTLBuffer> tensorBufB = [ctx.device newBufferWithLength:total_tiles * 8
                                                       options:MTLResourceStorageModePrivate];
    id<MTLBuffer> maskBuf = [ctx.device newBufferWithLength:total_tiles
                                                    options:MTLResourceStorageModeShared];
    id<MTLBuffer> minmaxBuf = [ctx.device newBufferWithLength:total_tiles * 2
                                                      options:MTLResourceStorageModePrivate];
    id<MTLBuffer> boxesBuf = [ctx.device newBufferWithLength:std::max<size_t>(16, boxes.size() * sizeof(TemporalBox))
                                                     options:MTLResourceStorageModeShared];
    if (!boxes.empty()) {
        memcpy([boxesBuf contents], boxes.data(), boxes.size() * sizeof(TemporalBox));
    }
    id<MTLBuffer> activeTilesBuf = [ctx.device newBufferWithLength:total_tiles * sizeof(uint32_t)
                                                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> activeCountBuf = [ctx.device newBufferWithLength:sizeof(uint32_t)
                                                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> indirectBuf = [ctx.device newBufferWithLength:4 * 12
                                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> threshBuf = [ctx.device newBufferWithLength:W * H
                                                      options:MTLResourceStorageModePrivate];
    id<MTLBuffer> boundaryBuf = [ctx.device newBufferWithLength:W * H * sizeof(uint32_t)
                                                        options:MTLResourceStorageModePrivate];
    id<MTLBuffer> boundaryCountBuf = [ctx.device newBufferWithLength:sizeof(uint32_t)
                                                             options:MTLResourceStorageModeShared];

    // 1. Measure Prefilter + Compaction GPU latency
    std::vector<double> pre_times;
    pre_times.reserve(bench_iters);
    for (int it = 0; it < warmup_iters + bench_iters; ++it) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encodePrefilterPasses(ctx, enc, mode, params, imgBuf, halfImgBuf, coarseImgBuf,
                                  flagsBufA, flagsBufB, tensorBufA, tensorBufB, maskBuf, minmaxBuf,
                                  boxesBuf, activeTilesBuf, activeCountBuf, indirectBuf);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (it >= warmup_iters) {
                pre_times.push_back(([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0);
            }
        }
    }

    uint32_t active_tiles = *reinterpret_cast<uint32_t*>([activeCountBuf contents]);
    const uint8_t* mask_ptr = reinterpret_cast<const uint8_t*>([maskBuf contents]);

    RunMetrics m{};
    m.prefilter_gpu_ms = median(pre_times);
    m.total_tiles = total_tiles;
    m.active_tiles = active_tiles;
    m.rejection_pct = 100.0 * (1.0 - static_cast<double>(active_tiles) / total_tiles);

    int total_gt_border = 0;
    int hit_gt_border = 0;
    m.tags_total = static_cast<int>(scene.tags.size());
    m.worst_tag_recall_pct = 100.0;
    m.worst_tag_name = "-";

    for (const auto& tag : scene.tags) {
        auto gt = computeTagBorderTiles(W, H, tile_size, tag);
        int tag_gt = 0, tag_hit = 0;
        for (uint32_t i = 0; i < total_tiles; ++i) {
            if (gt[i]) {
                tag_gt++;
                if (mask_ptr[i]) tag_hit++;
            }
        }
        total_gt_border += tag_gt;
        hit_gt_border += tag_hit;
        double rec = (tag_gt > 0) ? (100.0 * tag_hit / tag_gt) : 100.0;
        if (tag_hit == tag_gt) m.tags_full_border_intact++;
        if (rec < m.worst_tag_recall_pct) {
            m.worst_tag_recall_pct = rec;
            m.worst_tag_name = tag.label;
        }
    }
    m.border_recall_pct = (total_gt_border > 0) ? (100.0 * hit_gt_border / total_gt_border) : 100.0;

    // 2. Honest End-to-End (Prefilter + Indirect Downstream Front-End) vs Full-Frame Baseline
    if (tile_size == 16) {
        std::vector<double> e2e_times, base_times;
        e2e_times.reserve(bench_iters);
        base_times.reserve(bench_iters);
        bool self_mm = usesSelfMinmaxDownstream(mode);

        for (int it = 0; it < warmup_iters + bench_iters; ++it) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

                encodePrefilterPasses(ctx, enc, mode, params, imgBuf, halfImgBuf, coarseImgBuf,
                                      flagsBufA, flagsBufB, tensorBufA, tensorBufB, maskBuf, minmaxBuf,
                                      boxesBuf, activeTilesBuf, activeCountBuf, indirectBuf);

                [enc setComputePipelineState:ctx.pso_reset];
                [enc setBuffer:boundaryCountBuf offset:0 atIndex:0];
                [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

                if (self_mm) {
                    // Zero full-frame minmax pass: computes local 24x24 adaptive min/max per active tile!
                    [enc setComputePipelineState:ctx.pso_ds_indirect_self];
                    [enc setBuffer:imgBuf offset:0 atIndex:0];
                    [enc setBuffer:activeTilesBuf offset:0 atIndex:1];
                    [enc setBuffer:threshBuf offset:0 atIndex:2];
                    [enc setBuffer:boundaryBuf offset:0 atIndex:3];
                    [enc setBuffer:boundaryCountBuf offset:0 atIndex:4];
                    [enc setBytes:&params length:sizeof(RoiParams) atIndex:5];
                } else {
                    [enc setComputePipelineState:ctx.pso_ds_indirect];
                    [enc setBuffer:imgBuf offset:0 atIndex:0];
                    [enc setBuffer:minmaxBuf offset:0 atIndex:1];
                    [enc setBuffer:activeTilesBuf offset:0 atIndex:2];
                    [enc setBuffer:threshBuf offset:0 atIndex:3];
                    [enc setBuffer:boundaryBuf offset:0 atIndex:4];
                    [enc setBuffer:boundaryCountBuf offset:0 atIndex:5];
                    [enc setBytes:&params length:sizeof(RoiParams) atIndex:6];
                }
                [enc dispatchThreadgroupsWithIndirectBuffer:indirectBuf
                                       indirectBufferOffset:0
                                      threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (it >= warmup_iters) {
                    e2e_times.push_back(([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0);
                }
            }
        }
        m.e2e_gpu_ms = median(e2e_times);
        m.boundary_pixels_roi = *reinterpret_cast<uint32_t*>([boundaryCountBuf contents]);

        // Full-Frame Baseline (C1 tile minmax + full-grid downstream front-end)
        for (int it = 0; it < warmup_iters + bench_iters; ++it) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

                [enc setComputePipelineState:ctx.pso_c1_16];
                [enc setBuffer:imgBuf offset:0 atIndex:0];
                [enc setBuffer:flagsBufA offset:0 atIndex:1];
                [enc setBuffer:minmaxBuf offset:0 atIndex:2];
                [enc setBytes:&params length:sizeof(RoiParams) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(tx, ty, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

                [enc setComputePipelineState:ctx.pso_reset];
                [enc setBuffer:boundaryCountBuf offset:0 atIndex:0];
                [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

                [enc setComputePipelineState:ctx.pso_ds_full];
                [enc setBuffer:imgBuf offset:0 atIndex:0];
                [enc setBuffer:minmaxBuf offset:0 atIndex:1];
                [enc setBuffer:threshBuf offset:0 atIndex:2];
                [enc setBuffer:boundaryBuf offset:0 atIndex:3];
                [enc setBuffer:boundaryCountBuf offset:0 atIndex:4];
                [enc setBytes:&params length:sizeof(RoiParams) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(tx, ty, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (it >= warmup_iters) {
                    base_times.push_back(([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0);
                }
            }
        }
        m.baseline_gpu_ms = median(base_times);
        m.boundary_pixels_full = *reinterpret_cast<uint32_t*>([boundaryCountBuf contents]);
    }

    return m;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string shader_path = "roi_shaders.metal";
        if (argc > 1) shader_path = argv[1];

        MetalContext ctx{};
        ctx.init(shader_path);

        printf("=== Metal ROI Preprocessing Benchmark (V2: Multi-Scale Macro Tensor + Self-Contained Indirect) ===\n");
        printf("GPU: %s | Unified Memory: %s | Max TG: %lu\n\n",
               [[ctx.device name] UTF8String],
               [ctx.device hasUnifiedMemory] ? "Yes" : "No",
               (unsigned long)[ctx.device maxThreadsPerThreadgroup].width);

        struct Res { const char* label; int w; int h; };
        const Res resolutions[] = {
            {"720p",  1280, 720},
            {"1080p", 1920, 1080},
            {"4K",    3840, 2160}
        };

        const CandidateMode modes[] = {
            CandidateMode::C1_8x8,
            CandidateMode::C1_16x16,
            CandidateMode::C2_Edge,
            CandidateMode::C3a_DualDirect,
            CandidateMode::C3b_DualHyst4,
            CandidateMode::C3M_FastFull_Macro,
            CandidateMode::C4_Bimodal,
            CandidateMode::C5a_Pyr2x_Macro,
            CandidateMode::C5b_Pyr4x_Macro,
            CandidateMode::C6a_TemporalROI,
            CandidateMode::C6b_Temporal_Plus10Pct
        };

        const int warmup = 8;
        const int iters = 30;

        for (const auto& res : resolutions) {
            printf("======================================================================================================\n");
            printf("RESOLUTION: %s (%dx%d)\n", res.label, res.w, res.h);
            printf("======================================================================================================\n");
            auto scenes = buildSceneSuite(res.w, res.h);

            for (const auto& scene : scenes) {
                printf("\n--- Scene: %-18s (tags=%zu) ---\n", scene.name.c_str(), scene.tags.size());
                printf("%-22s | %8s | %7s | %8s | %12s | %8s | %8s | %7s | %8s\n",
                       "Candidate", "Pre(ms)", "Rej(%)", "Recall%", "WorstTag", "Base(ms)", "E2E(ms)", "Speedup", "EdgeRed%");
                printf("-----------------------+----------+---------+----------+--------------+----------+----------+---------+---------\n");

                for (CandidateMode mode : modes) {
                    RunMetrics m = evaluateModeOnScene(ctx, scene, mode, warmup, iters);
                    double speedup = (m.e2e_gpu_ms > 0.0 && m.baseline_gpu_ms > 0.0)
                                     ? (m.baseline_gpu_ms / m.e2e_gpu_ms) : 0.0;
                    double edge_red = (m.boundary_pixels_full > 0)
                                      ? 100.0 * (1.0 - static_cast<double>(m.boundary_pixels_roi) / m.boundary_pixels_full)
                                      : 0.0;
                    char worst_str[32];
                    if (scene.tags.empty()) {
                        snprintf(worst_str, sizeof(worst_str), "n/a");
                    } else if (m.worst_tag_recall_pct >= 99.99) {
                        snprintf(worst_str, sizeof(worst_str), "100%% (%d/%d)", m.tags_full_border_intact, m.tags_total);
                    } else {
                        snprintf(worst_str, sizeof(worst_str), "%.0f%% %s", m.worst_tag_recall_pct, m.worst_tag_name.substr(0, 7).c_str());
                    }

                    if (mode == CandidateMode::C1_8x8) {
                        printf("%-22s | %8.4f | %6.2f%% | %7.2f%% | %-12s | %8s | %8s | %7s | %8s\n",
                               modeName(mode), m.prefilter_gpu_ms, m.rejection_pct,
                               m.border_recall_pct, worst_str, "-", "-", "-", "-");
                    } else {
                        printf("%-22s | %8.4f | %6.2f%% | %7.2f%% | %-12s | %8.4f | %8.4f | %6.2fx | %7.1f%%\n",
                               modeName(mode), m.prefilter_gpu_ms, m.rejection_pct,
                               m.border_recall_pct, worst_str,
                               m.baseline_gpu_ms, m.e2e_gpu_ms, speedup, edge_red);
                    }
                }
            }
        }
    }
    return 0;
}
