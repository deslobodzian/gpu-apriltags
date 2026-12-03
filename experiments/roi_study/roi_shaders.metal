#include <metal_stdlib>
using namespace metal;

struct RoiParams {
    uint width;
    uint height;
    uint tiles_x;
    uint tiles_y;
    uint tile_size;
    uint min_contrast;      // dynamic range threshold (max - min)
    uint min_grad;          // Sobel gradient threshold (scaled /4)
    uint min_edge_pixels;   // minimum sharp-edge pixels in tile
    float min_lambda2;      // structure tensor minor eigenvalue threshold
    float min_aniso_ratio;  // lambda2 / (lambda1 + eps)
    uint min_transitions;   // B/W transition count threshold for C4
    float min_bimodality;   // extreme-band pixel fraction for C4
    uint hops;              // geodesic dilation hops for C3 hysteresis
    uint num_boxes;         // number of temporal ROI boxes for C6
    uint pool_radius;       // separable macro structure tensor pooling radius (in tiles)
    uint band_ty0;          // interleaved temporal discovery band start tile row
    uint band_ty1;          // interleaved temporal discovery band end tile row (exclusive)
    uint _pad0;
};

struct TemporalBox {
    int x0;
    int y0;
    int x1;
    int y1;
};

struct IndirectDispatchArgs {
    uint threadgroupsPerGridX;
    uint threadgroupsPerGridY;
    uint threadgroupsPerGridZ;
};

// ============================================================================
// Helper: Load a pixel safely (clamped to image bounds)
// ============================================================================
inline uchar load_clamped(device const uchar* img, int x, int y, int W, int H) {
    int cx = clamp(x, 0, W - 1);
    int cy = clamp(y, 0, H - 1);
    return img[cy * W + cx];
}

// ============================================================================
// C1: Fast Tile Min/Max Dynamic Range Gate (16x16 tiles, 256 threads/TG)
// Also writes tile_minmax (uchar2) which downstream adaptive threshold can reuse!
// ============================================================================
kernel void roi_c1_contrast_16x16(
    device const uchar* img [[buffer(0)]],
    device uchar* tile_flags [[buffer(1)]],
    device uchar2* tile_minmax [[buffer(2)]],
    constant RoiParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint t_idx [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int gx = int(tg_id.x * 16 + tid.x);
    int gy = int(tg_id.y * 16 + tid.y);
    uchar v = load_clamped(img, gx, gy, int(p.width), int(p.height));

    uchar smin = simd_min(v);
    uchar smax = simd_max(v);

    threadgroup uchar sg_min[8];
    threadgroup uchar sg_max[8];
    if (simd_lane == 0) {
        sg_min[simd_id] = smin;
        sg_max[simd_id] = smax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t_idx == 0) {
        uchar tmin = 255;
        uchar tmax = 0;
        for (uint i = 0; i < 8; ++i) {
            tmin = min(tmin, sg_min[i]);
            tmax = max(tmax, sg_max[i]);
        }
        uint out_idx = tg_id.y * p.tiles_x + tg_id.x;
        tile_minmax[out_idx] = uchar2(tmin, tmax);
        tile_flags[out_idx] = (uint(tmax - tmin) >= p.min_contrast) ? 1 : 0;
    }
}

// ============================================================================
// C1-8x8: Fast Tile Min/Max Gate for 8x8 tiles (64 threads/TG = 2 SIMDgroups)
// ============================================================================
kernel void roi_c1_contrast_8x8(
    device const uchar* img [[buffer(0)]],
    device uchar* tile_flags [[buffer(1)]],
    device uchar2* tile_minmax [[buffer(2)]],
    constant RoiParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint t_idx [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int gx = int(tg_id.x * 8 + tid.x);
    int gy = int(tg_id.y * 8 + tid.y);
    uchar v = load_clamped(img, gx, gy, int(p.width), int(p.height));

    uchar smin = simd_min(v);
    uchar smax = simd_max(v);

    threadgroup uchar sg_min[2];
    threadgroup uchar sg_max[2];
    if (simd_lane == 0) {
        sg_min[simd_id] = smin;
        sg_max[simd_id] = smax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t_idx == 0) {
        uchar tmin = min(sg_min[0], sg_min[1]);
        uchar tmax = max(sg_max[0], sg_max[1]);
        uint out_idx = tg_id.y * p.tiles_x + tg_id.x;
        tile_minmax[out_idx] = uchar2(tmin, tmax);
        tile_flags[out_idx] = (uint(tmax - tmin) >= p.min_contrast) ? 1 : 0;
    }
}

// ============================================================================
// C2 + C3 Fused: 16x16 Tile Contrast + 3x3 Sobel Sharp Edge + Structure Tensor
// Loads 18x18 patch into threadgroup memory (324 bytes) for zero redundant reads.
// Outputs tile_flags:
//   bit 0 (1): C2 pass (contrast + sharp edge count) -> "weak" edge-capable tile
//   bit 1 (2): C3 pass (weak + dual-orientation structure tensor) -> "strong" 2D seed
// Also outputs tile_minmax for downstream reuse.
// ============================================================================
kernel void roi_c2_c3_analyze_16x16(
    device const uchar* img [[buffer(0)]],
    device uchar* tile_flags [[buffer(1)]],
    device uchar2* tile_minmax [[buffer(2)]],
    constant RoiParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint t_idx [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup uchar patch[18][18];

    int base_x = int(tg_id.x * 16) - 1;
    int base_y = int(tg_id.y * 16) - 1;
    int W = int(p.width);
    int H = int(p.height);

    // 256 threads load 324 pixels (18*18)
    for (uint idx = t_idx; idx < 324; idx += 256) {
        uint py = idx / 18;
        uint px = idx % 18;
        patch[py][px] = load_clamped(img, base_x + int(px), base_y + int(py), W, H);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Center pixel at (tid.x + 1, tid.y + 1)
    uint lx = tid.x + 1;
    uint ly = tid.y + 1;
    uchar v = patch[ly][lx];

    // 3x3 Sobel gradient (scaled by 1/4 so step edge of height D gives ~D)
    int tl = int(patch[ly - 1][lx - 1]);
    int tc = int(patch[ly - 1][lx    ]);
    int tr = int(patch[ly - 1][lx + 1]);
    int ml = int(patch[ly    ][lx - 1]);
    int mr = int(patch[ly    ][lx + 1]);
    int bl = int(patch[ly + 1][lx - 1]);
    int bc = int(patch[ly + 1][lx    ]);
    int br = int(patch[ly + 1][lx + 1]);

    float gx = float((tr + 2 * mr + br) - (tl + 2 * ml + bl)) * 0.25f;
    float gy = float((bl + 2 * bc + br) - (tl + 2 * tc + tr)) * 0.25f;
    float mag = max(abs(gx), abs(gy));

    uint is_edge = (mag >= float(p.min_grad)) ? 1u : 0u;
    // Only accumulate strong edge pixels into structure tensor to prevent sensor noise
    // from creating fake isotropic lambda2!
    float jxx = is_edge ? (gx * gx) : 0.0f;
    float jyy = is_edge ? (gy * gy) : 0.0f;
    float jxy = is_edge ? (gx * gy) : 0.0f;

    // Fast SIMD-group reductions (Apple GPU SIMD width = 32 -> 8 SIMDgroups per 256 TG)
    uchar smin = simd_min(v);
    uchar smax = simd_max(v);
    uint sedge = simd_sum(is_edge);
    float sjxx = simd_sum(jxx);
    float sjyy = simd_sum(jyy);
    float sjxy = simd_sum(jxy);

    threadgroup uchar sg_min[8];
    threadgroup uchar sg_max[8];
    threadgroup uint  sg_edge[8];
    threadgroup float sg_jxx[8];
    threadgroup float sg_jyy[8];
    threadgroup float sg_jxy[8];

    if (simd_lane == 0) {
        sg_min[simd_id] = smin;
        sg_max[simd_id] = smax;
        sg_edge[simd_id] = sedge;
        sg_jxx[simd_id] = sjxx;
        sg_jyy[simd_id] = sjyy;
        sg_jxy[simd_id] = sjxy;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t_idx == 0) {
        uchar tmin = 255;
        uchar tmax = 0;
        uint edge_cnt = 0;
        float Jxx = 0.0f, Jyy = 0.0f, Jxy = 0.0f;
        for (uint i = 0; i < 8; ++i) {
            tmin = min(tmin, sg_min[i]);
            tmax = max(tmax, sg_max[i]);
            edge_cnt += sg_edge[i];
            Jxx += sg_jxx[i];
            Jyy += sg_jyy[i];
            Jxy += sg_jxy[i];
        }

        uint out_idx = tg_id.y * p.tiles_x + tg_id.x;
        tile_minmax[out_idx] = uchar2(tmin, tmax);

        uint contrast = uint(tmax - tmin);
        bool pass_weak = (contrast >= p.min_contrast) && (edge_cnt >= p.min_edge_pixels);

        bool pass_strong = false;
        if (pass_weak) {
            // Eigenvalues of 2x2 symmetric structure tensor J
            float trace = Jxx + Jyy;
            float diff = Jxx - Jyy;
            float disc = sqrt(max(0.0f, diff * diff + 4.0f * Jxy * Jxy));
            float lambda1 = 0.5f * (trace + disc);
            float lambda2 = 0.5f * (trace - disc);
            float ratio = lambda2 / (lambda1 + 1e-3f);
            pass_strong = (lambda2 >= p.min_lambda2) && (ratio >= p.min_aniso_ratio);
        }

        uchar flags = 0;
        if (pass_weak) flags |= 1;
        if (pass_strong) flags |= 2;
        tile_flags[out_idx] = flags;
    }
}

// ============================================================================
// C4: Bimodal Intensity + Horizontal/Vertical B/W Transition-Count Filter
// ============================================================================
kernel void roi_c4_bimodal_16x16(
    device const uchar* img [[buffer(0)]],
    device uchar* tile_flags [[buffer(1)]],
    device uchar2* tile_minmax [[buffer(2)]],
    constant RoiParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint t_idx [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup uchar patch[16][16];

    int gx = int(tg_id.x * 16 + tid.x);
    int gy = int(tg_id.y * 16 + tid.y);
    uchar v = load_clamped(img, gx, gy, int(p.width), int(p.height));
    patch[tid.y][tid.x] = v;

    uchar smin = simd_min(v);
    uchar smax = simd_max(v);

    threadgroup uchar sg_min[8];
    threadgroup uchar sg_max[8];
    threadgroup uchar t_minmax[2];

    if (simd_lane == 0) {
        sg_min[simd_id] = smin;
        sg_max[simd_id] = smax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t_idx == 0) {
        uchar tmin = 255, tmax = 0;
        for (uint i = 0; i < 8; ++i) {
            tmin = min(tmin, sg_min[i]);
            tmax = max(tmax, sg_max[i]);
        }
        t_minmax[0] = tmin;
        t_minmax[1] = tmax;
        tile_minmax[tg_id.y * p.tiles_x + tg_id.x] = uchar2(tmin, tmax);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tmin = uint(t_minmax[0]);
    uint tmax = uint(t_minmax[1]);
    uint range = tmax - tmin;
    if (range < p.min_contrast) {
        if (t_idx == 0) tile_flags[tg_id.y * p.tiles_x + tg_id.x] = 0;
        return;
    }

    float mid = 0.5f * float(tmin + tmax);
    float margin = 0.22f * float(range);
    float lo_band = float(tmin) + 0.32f * float(range);
    float hi_band = float(tmax) - 0.32f * float(range);

    uint is_extreme = (float(v) <= lo_band || float(v) >= hi_band) ? 1u : 0u;
    uint h_trans = 0;
    uint v_trans = 0;
    if (tid.x + 2 < 16) {
        float vr = float(patch[tid.y][tid.x + 2]);
        bool crossed = ((float(v) < mid - margin && vr > mid + margin) ||
                        (float(v) > mid + margin && vr < mid - margin));
        h_trans = crossed ? 1u : 0u;
    }
    if (tid.y + 2 < 16) {
        float vb = float(patch[tid.y + 2][tid.x]);
        bool crossed = ((float(v) < mid - margin && vb > mid + margin) ||
                        (float(v) > mid + margin && vb < mid - margin));
        v_trans = crossed ? 1u : 0u;
    }

    uint sext = simd_sum(is_extreme);
    uint sh = simd_sum(h_trans);
    uint sv = simd_sum(v_trans);

    threadgroup uint sg_ext[8];
    threadgroup uint sg_h[8];
    threadgroup uint sg_v[8];
    if (simd_lane == 0) {
        sg_ext[simd_id] = sext;
        sg_h[simd_id] = sh;
        sg_v[simd_id] = sv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t_idx == 0) {
        uint ext_cnt = 0, h_cnt = 0, v_cnt = 0;
        for (uint i = 0; i < 8; ++i) {
            ext_cnt += sg_ext[i];
            h_cnt += sg_h[i];
            v_cnt += sg_v[i];
        }
        float bimodal = float(ext_cnt) / 256.0f;
        uint total_trans = h_cnt + v_cnt;
        bool pass_weak = (total_trans >= p.min_transitions) && (bimodal >= p.min_bimodality);
        bool pass_strong = pass_weak && (min(h_cnt, v_cnt) >= max(2u, p.min_transitions / 4u));
        uchar flags = 0;
        if (pass_weak) flags |= 1;
        if (pass_strong) flags |= 2;
        tile_flags[tg_id.y * p.tiles_x + tg_id.x] = flags;
    }
}

// ============================================================================
// 3x3 Morphological Halo Dilation on Tile Mask
// Reads bit `bit_mask` (1 for weak, 2 for strong) and outputs 0 or 1.
// ============================================================================
kernel void roi_dilate_3x3(
    device const uchar* in_flags [[buffer(0)]],
    device uchar* out_mask [[buffer(1)]],
    constant RoiParams& p [[buffer(2)]],
    constant uint& bit_mask [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.tiles_x || gid.y >= p.tiles_y) return;
    int tx = int(gid.x);
    int ty = int(gid.y);
    int W = int(p.tiles_x);
    int H = int(p.tiles_y);

    uchar active = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        int ny = clamp(ty + dy, 0, H - 1);
        for (int dx = -1; dx <= 1; ++dx) {
            int nx = clamp(tx + dx, 0, W - 1);
            if ((in_flags[ny * W + nx] & uchar(bit_mask)) != 0) {
                active = 1;
            }
        }
    }
    out_mask[ty * W + tx] = active;
}

// ============================================================================
// Fast Geodesic Hysteresis Dilation (4 hops per launch in threadgroup SRAM)
// Input/Output: tile_flags where bit 0 = weak, bit 1 = strong.
// Grows bit 1 into 8-connected bit 0 tiles by 4 hops in a single pass!
// ============================================================================
kernel void roi_hysteresis_4hops(
    device const uchar* in_flags [[buffer(0)]],
    device uchar* out_flags [[buffer(1)]],
    constant RoiParams& p [[buffer(2)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint t_idx [[thread_index_in_threadgroup]])
{
    // 16x16 block + 4-tile apron on each side = 24x24 = 576 entries
    threadgroup uchar bufA[24][24];
    threadgroup uchar bufB[24][24];

    int base_x = int(tg_id.x * 16) - 4;
    int base_y = int(tg_id.y * 16) - 4;
    int W = int(p.tiles_x);
    int H = int(p.tiles_y);

    for (uint idx = t_idx; idx < 576; idx += 256) {
        uint py = idx / 24;
        uint px = idx % 24;
        int gx = base_x + int(px);
        int gy = base_y + int(py);
        uchar f = 0;
        if (gx >= 0 && gx < W && gy >= 0 && gy < H) {
            f = in_flags[gy * W + gx];
        }
        bufA[py][px] = f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4 geodesic hops ping-ponging in threadgroup SRAM
    for (uint step = 0; step < 4; ++step) {
        for (uint idx = t_idx; idx < 576; idx += 256) {
            uint py = idx / 24;
            uint px = idx % 24;
            uchar cur = (step % 2 == 0) ? bufA[py][px] : bufB[py][px];
            if ((cur & 1) != 0 && (cur & 2) == 0 && px > 0 && px < 23 && py > 0 && py < 23) {
                uchar nbr = 0;
                if (step % 2 == 0) {
                    nbr = bufA[py-1][px-1] | bufA[py-1][px] | bufA[py-1][px+1]
                        | bufA[py  ][px-1] |                  bufA[py  ][px+1]
                        | bufA[py+1][px-1] | bufA[py+1][px] | bufA[py+1][px+1];
                } else {
                    nbr = bufB[py-1][px-1] | bufB[py-1][px] | bufB[py-1][px+1]
                        | bufB[py  ][px-1] |                  bufB[py  ][px+1]
                        | bufB[py+1][px-1] | bufB[py+1][px] | bufB[py+1][px+1];
                }
                if ((nbr & 2) != 0) cur |= 2;
            }
            if (step % 2 == 0) bufB[py][px] = cur;
            else               bufA[py][px] = cur;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    int gx = int(tg_id.x * 16 + tid.x);
    int gy = int(tg_id.y * 16 + tid.y);
    if (gx < W && gy < H) {
        out_flags[gy * W + gx] = bufA[tid.y + 4][tid.x + 4];
    }
}

// ============================================================================
// C5: Coarse-to-Fine 4x Pyramid Pre-Detector
// Pass 5a: 4x box downsample (1 thread per output coarse pixel)
// ============================================================================
kernel void roi_c5_downsample_4x(
    device const uchar* img [[buffer(0)]],
    device uchar* coarse_img [[buffer(1)]],
    constant RoiParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint cw = p.width / 4;
    uint ch = p.height / 4;
    if (gid.x >= cw || gid.y >= ch) return;
    uint bx = gid.x * 4;
    uint by = gid.y * 4;
    uint sum = 0;
    for (uint dy = 0; dy < 4; ++dy) {
        uint row = (by + dy) * p.width + bx;
        sum += uint(img[row]) + uint(img[row + 1]) + uint(img[row + 2]) + uint(img[row + 3]);
    }
    coarse_img[gid.y * cw + gid.x] = uchar((sum + 8) >> 4);
}

// Pass 5b: Analyze 8x8 coarse tiles (= 32x32 full-res macro-tiles) on 4x image
// Uses contrast + Sobel edges + structure tensor, writes directly to 2x2 block of 16x16 fine tiles!
kernel void roi_c5_coarse_analyze_8x8(
    device const uchar* coarse_img [[buffer(0)]],
    device uchar* fine_flags [[buffer(1)]],
    constant RoiParams& p [[buffer(2)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint t_idx [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup uchar patch[10][10];
    int cw = int(p.width / 4);
    int ch = int(p.height / 4);
    int base_x = int(tg_id.x * 8) - 1;
    int base_y = int(tg_id.y * 8) - 1;

    for (uint idx = t_idx; idx < 100; idx += 64) {
        uint py = idx / 10;
        uint px = idx % 10;
        patch[py][px] = load_clamped(coarse_img, base_x + int(px), base_y + int(py), cw, ch);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint lx = tid.x + 1;
    uint ly = tid.y + 1;
    uchar v = patch[ly][lx];

    float gx = float((int(patch[ly-1][lx+1]) + 2*int(patch[ly][lx+1]) + int(patch[ly+1][lx+1])) -
                     (int(patch[ly-1][lx-1]) + 2*int(patch[ly][lx-1]) + int(patch[ly+1][lx-1]))) * 0.25f;
    float gy = float((int(patch[ly+1][lx-1]) + 2*int(patch[ly+1][lx]) + int(patch[ly+1][lx+1])) -
                     (int(patch[ly-1][lx-1]) + 2*int(patch[ly-1][lx]) + int(patch[ly-1][lx+1]))) * 0.25f;
    float mag = max(abs(gx), abs(gy));
    uint is_edge = (mag >= float(p.min_grad)) ? 1u : 0u;
    float jxx = is_edge ? gx * gx : 0.0f;
    float jyy = is_edge ? gy * gy : 0.0f;
    float jxy = is_edge ? gx * gy : 0.0f;

    uchar smin = simd_min(v);
    uchar smax = simd_max(v);
    uint sedge = simd_sum(is_edge);
    float sjxx = simd_sum(jxx);
    float sjyy = simd_sum(jyy);
    float sjxy = simd_sum(jxy);

    threadgroup uchar sg_min[2], sg_max[2];
    threadgroup uint  sg_edge[2];
    threadgroup float sg_jxx[2], sg_jyy[2], sg_jxy[2];

    if (simd_lane == 0) {
        sg_min[simd_id] = smin;
        sg_max[simd_id] = smax;
        sg_edge[simd_id] = sedge;
        sg_jxx[simd_id] = sjxx;
        sg_jyy[simd_id] = sjyy;
        sg_jxy[simd_id] = sjxy;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t_idx == 0) {
        uchar tmin = min(sg_min[0], sg_min[1]);
        uchar tmax = max(sg_max[0], sg_max[1]);
        uint edge_cnt = sg_edge[0] + sg_edge[1];
        float Jxx = sg_jxx[0] + sg_jxx[1];
        float Jyy = sg_jyy[0] + sg_jyy[1];
        float Jxy = sg_jxy[0] + sg_jxy[1];

        bool pass_weak = (uint(tmax - tmin) >= p.min_contrast) && (edge_cnt >= p.min_edge_pixels);
        bool pass_strong = false;
        if (pass_weak) {
            float trace = Jxx + Jyy;
            float diff = Jxx - Jyy;
            float disc = sqrt(max(0.0f, diff * diff + 4.0f * Jxy * Jxy));
            float l1 = 0.5f * (trace + disc);
            float l2 = 0.5f * (trace - disc);
            pass_strong = (l2 >= p.min_lambda2) && (l2 / (l1 + 1e-3f) >= p.min_aniso_ratio);
        }
        uchar flags = (pass_weak ? 1 : 0) | (pass_strong ? 2 : 0);

        // Stamp 2x2 block in fine 16x16 tile grid
        for (uint dy = 0; dy < 2; ++dy) {
            uint fy = tg_id.y * 2 + dy;
            if (fy >= p.tiles_y) continue;
            for (uint dx = 0; dx < 2; ++dx) {
                uint fx = tg_id.x * 2 + dx;
                if (fx < p.tiles_x) {
                    fine_flags[fy * p.tiles_x + fx] = flags;
                }
            }
        }
    }
}

// ============================================================================
// C6: Temporal ROI Box Rasterization into Tile Mask (for video tracking mode)
// ============================================================================
kernel void roi_c6_temporal_raster(
    device const TemporalBox* boxes [[buffer(0)]],
    device uchar* out_mask [[buffer(1)]],
    constant RoiParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.tiles_x || gid.y >= p.tiles_y) return;
    int tx0 = int(gid.x * p.tile_size);
    int ty0 = int(gid.y * p.tile_size);
    int tx1 = tx0 + int(p.tile_size) - 1;
    int ty1 = ty0 + int(p.tile_size) - 1;

    uchar active = 0;
    for (uint i = 0; i < p.num_boxes; ++i) {
        TemporalBox b = boxes[i];
        if (tx1 >= b.x0 && tx0 <= b.x1 && ty1 >= b.y0 && ty0 <= b.y1) {
            active = 1;
            break;
        }
    }
    out_mask[gid.y * p.tiles_x + gid.x] = active;
}

// ============================================================================
// Compaction Pass: Hierarchical SIMD Prefix Sum -> active_tiles[] + atomic count
// Launches 1D grid covering tiles_x * tiles_y, 256 threads/TG (only 1 global atomic per TG!)
// ============================================================================
kernel void roi_reset_counter(
    device atomic_uint* active_count [[buffer(0)]])
{
    atomic_store_explicit(active_count, 0u, memory_order_relaxed);
}

kernel void roi_compact_tiles(
    device const uchar* tile_mask [[buffer(0)]],
    device uint* active_tiles [[buffer(1)]],
    device atomic_uint* active_count [[buffer(2)]],
    constant RoiParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]],
    uint t_idx [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    uint total_tiles = p.tiles_x * p.tiles_y;
    uint is_active = (gid < total_tiles && tile_mask[gid] != 0) ? 1u : 0u;

    // 1. Within-SIMDgroup exclusive prefix sum
    uint lane_off = simd_prefix_exclusive_sum(is_active);
    uint sg_sum = simd_sum(is_active);

    threadgroup uint sg_totals[8];
    threadgroup uint sg_offsets[8];
    threadgroup uint tg_base;

    if (simd_lane == 0) {
        sg_totals[simd_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Single thread computes threadgroup offsets + ONE global atomic per 256 tiles!
    if (t_idx == 0) {
        uint running = 0;
        for (uint i = 0; i < 8; ++i) {
            sg_offsets[i] = running;
            running += sg_totals[i];
        }
        tg_base = (running > 0)
            ? atomic_fetch_add_explicit(active_count, running, memory_order_relaxed)
            : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Scatter active tile coords packed as (ty << 16) | tx
    if (is_active) {
        uint out_pos = tg_base + sg_offsets[simd_id] + lane_off;
        uint tx = gid % p.tiles_x;
        uint ty = gid / p.tiles_x;
        active_tiles[out_pos] = (ty << 16) | tx;
    }
}

// ============================================================================
// Finalize Indirect Dispatch Arguments (1 thread)
// Writes MTLDispatchThreadgroupsIndirectArguments for downstream stages.
// When active_count == 0, downstream indirect dispatch launches ZERO threadgroups!
// ============================================================================
kernel void roi_finalize_indirect(
    device const uint* active_count [[buffer(0)]],
    device IndirectDispatchArgs* indirect_args [[buffer(1)]])
{
    uint n = active_count[0];
    // Slot 0: 1 threadgroup per active 16x16 tile (adaptive threshold / local CCL / edge extract)
    indirect_args[0].threadgroupsPerGridX = n;
    indirect_args[0].threadgroupsPerGridY = 1;
    indirect_args[0].threadgroupsPerGridZ = 1;
    // Slot 1: 4 tiles per threadgroup (if a stage batches 4 tiles)
    indirect_args[1].threadgroupsPerGridX = (n + 3) / 4;
    indirect_args[1].threadgroupsPerGridY = 1;
    indirect_args[1].threadgroupsPerGridZ = 1;
}

// ============================================================================
// Realistic Downstream AprilTag Front-End Proxy:
// Simulates Stage 1 (3x3-smoothed Adaptive Thresholding into 0/127/255) +
// Stage 2 (Local 4-connected Union-Find in threadgroup SRAM + Boundary Pixel
// Extraction into global edge list).
// Compare:
//   - downstream_frontend_full:     dispatched over ALL (tiles_x, tiles_y)
//   - downstream_frontend_indirect: dispatched via dispatchThreadgroupsWithIndirectBuffer
//                                   over ONLY active_tiles[0..num_active-1]!
// ============================================================================
inline void run_tile_frontend(
    device const uchar* img,
    device const uchar2* tile_minmax,
    device uchar* thresh_out,
    device uint* boundary_out,
    device atomic_uint* boundary_count,
    constant RoiParams& p,
    uint tx, uint ty,
    uint2 tid, uint t_idx,
    uint simd_lane, uint simd_id,
    threadgroup uchar (&bin)[18][18],
    threadgroup uint (&parent)[256],
    threadgroup uint (&sg_cnt)[8],
    threadgroup uint (&sg_off)[8],
    threadgroup uint& tg_base)
{
    int W = int(p.width);
    int H = int(p.height);

    // 1. 3x3 tile-neighborhood min/max smoothing (AprilTag adaptive threshold model)
    uchar nmin = 255, nmax = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        int ny = clamp(int(ty) + dy, 0, int(p.tiles_y) - 1);
        for (int dx = -1; dx <= 1; ++dx) {
            int nx = clamp(int(tx) + dx, 0, int(p.tiles_x) - 1);
            uchar2 mm = tile_minmax[ny * int(p.tiles_x) + nx];
            nmin = min(nmin, mm.x);
            nmax = max(nmax, mm.y);
        }
    }
    uint diff = uint(nmax - nmin);
    uchar thresh = uchar((uint(nmin) + uint(nmax)) >> 1);

    // 2. Binarize 18x18 (16x16 + 1px halo) into shared memory & write thresholded image
    int base_x = int(tx * 16) - 1;
    int base_y = int(ty * 16) - 1;
    for (uint idx = t_idx; idx < 324; idx += 256) {
        uint py = idx / 18;
        uint px = idx % 18;
        uchar v = load_clamped(img, base_x + int(px), base_y + int(py), W, H);
        uchar b = (diff < p.min_contrast) ? 127 : ((v > thresh) ? 255 : 0);
        bin[py][px] = b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint gx = tx * 16 + tid.x;
    uint gy = ty * 16 + tid.y;
    uchar my_bin = bin[tid.y + 1][tid.x + 1];
    if (gx < p.width && gy < p.height) {
        thresh_out[gy * p.width + gx] = my_bin;
    }

    // 3. Local tile Connected-Component Labeling (iterative label propagation in TG SRAM)
    uint my_lbl = (my_bin == 127) ? 0xFFFFFFFFu : t_idx;
    parent[t_idx] = my_lbl;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint iter = 0; iter < 6; ++iter) {
        uint lbl = parent[t_idx];
        if (my_bin != 127) {
            if (tid.x > 0  && bin[tid.y + 1][tid.x] == my_bin) lbl = min(lbl, parent[t_idx - 1]);
            if (tid.x < 15 && bin[tid.y + 1][tid.x + 2] == my_bin) lbl = min(lbl, parent[t_idx + 1]);
            if (tid.y > 0  && bin[tid.y][tid.x + 1] == my_bin) lbl = min(lbl, parent[t_idx - 16]);
            if (tid.y < 15 && bin[tid.y + 2][tid.x + 1] == my_bin) lbl = min(lbl, parent[t_idx + 16]);
            // Path compression jump
            if (lbl < 256) lbl = min(lbl, parent[lbl]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        parent[t_idx] = lbl;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Boundary pixel extraction (black<->white transitions) + compacted append
    uint is_boundary = 0;
    if (my_bin != 127 && gx < p.width && gy < p.height) {
        uchar r = bin[tid.y + 1][tid.x + 2];
        uchar d = bin[tid.y + 2][tid.x + 1];
        if ((r != 127 && r != my_bin) || (d != 127 && d != my_bin)) {
            is_boundary = 1;
        }
    }

    uint lane_off = simd_prefix_exclusive_sum(is_boundary);
    uint sg_sum = simd_sum(is_boundary);
    if (simd_lane == 0) sg_cnt[simd_id] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t_idx == 0) {
        uint run = 0;
        for (uint i = 0; i < 8; ++i) {
            sg_off[i] = run;
            run += sg_cnt[i];
        }
        tg_base = (run > 0)
            ? atomic_fetch_add_explicit(boundary_count, run, memory_order_relaxed)
            : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (is_boundary) {
        uint pos = tg_base + sg_off[simd_id] + lane_off;
        // Pack (gy << 16) | gx
        boundary_out[pos] = (gy << 16) | gx;
    }
}

kernel void downstream_frontend_full(
    device const uchar* img [[buffer(0)]],
    device const uchar2* tile_minmax [[buffer(1)]],
    device uchar* thresh_out [[buffer(2)]],
    device uint* boundary_out [[buffer(3)]],
    device atomic_uint* boundary_count [[buffer(4)]],
    constant RoiParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint t_idx [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup uchar bin[18][18];
    threadgroup uint parent[256];
    threadgroup uint sg_cnt[8], sg_off[8];
    threadgroup uint tg_base;

    run_tile_frontend(img, tile_minmax, thresh_out, boundary_out, boundary_count,
                      p, tg_id.x, tg_id.y, tid, t_idx, simd_lane, simd_id,
                      bin, parent, sg_cnt, sg_off, tg_base);
}

kernel void downstream_frontend_indirect(
    device const uchar* img [[buffer(0)]],
    device const uchar2* tile_minmax [[buffer(1)]],
    device const uint* active_tiles [[buffer(2)]],
    device uchar* thresh_out [[buffer(3)]],
    device uint* boundary_out [[buffer(4)]],
    device atomic_uint* boundary_count [[buffer(5)]],
    constant RoiParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint t_idx [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup uchar bin[18][18];
    threadgroup uint parent[256];
    threadgroup uint sg_cnt[8], sg_off[8];
    threadgroup uint tg_base;

    uint packed = active_tiles[tg_id.x];
    uint tx = packed & 0xFFFFu;
    uint ty = packed >> 16;

    run_tile_frontend(img, tile_minmax, thresh_out, boundary_out, boundary_count,
                      p, tx, ty, tid, t_idx, simd_lane, simd_id,
                      bin, parent, sg_cnt, sg_off, tg_base);
}

// ============================================================================
// OPTIMIZED V2 KERNELS:
// 1. Fast Full-Res 16x16 (8x8 threads/TG, 2x2 px/thread, integer Sobel)
//    + Normalized Multi-Scale Macro Structure Tensor (zero 1D stripe leakage,
//    100% recall on 20px tiny tags AND 640px+ huge tags!)
// 2. Pyr2x-MacroTensor (vectorized uchar4 2x downsample + 8x8 tiles + Macro Tensor)
// 3. Pyr4x-MacroTensor (4x downsample + 8x8 coarse tiles + Macro Tensor)
// 4. Temporal + Interleaved 10% Band Discovery (flat frame latency in video!)
// 5. Self-contained Indirect Downstream Front-End (zero full-frame minmax pass!)
// ============================================================================

kernel void roi_fast_full_16x16_tensor(
    device const uchar* img [[buffer(0)]],
    device uchar* tile_flags [[buffer(1)]],
    device uchar2* tile_minmax [[buffer(2)]],
    device half4* tile_tensor [[buffer(3)]],
    constant RoiParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint t_idx [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup uchar patch[18][18];
    int base_x = int(tg_id.x * 16) - 1;
    int base_y = int(tg_id.y * 16) - 1;
    int W = int(p.width);
    int H = int(p.height);

    // 64 threads (8x8) load 324 bytes into SRAM
    for (uint idx = t_idx; idx < 324; idx += 64) {
        uint py = idx / 18;
        uint px = idx % 18;
        patch[py][px] = load_clamped(img, base_x + int(px), base_y + int(py), W, H);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uchar lmin = 255;
    uchar lmax = 0;
    uint ledge = 0;
    int ljxx = 0;
    int ljyy = 0;
    int ljxy = 0;
    int grad_thresh4 = int(p.min_grad) * 4;

    uint y0 = tid.y * 2 + 1;
    uint x0 = tid.x * 2 + 1;

    // Each thread processes a 2x2 pixel sub-block with pure integer arithmetic
    for (uint dy = 0; dy < 2; ++dy) {
        uint ly = y0 + dy;
        for (uint dx = 0; dx < 2; ++dx) {
            uint lx = x0 + dx;
            uchar v = patch[ly][lx];
            lmin = min(lmin, v);
            lmax = max(lmax, v);

            int tl = int(patch[ly - 1][lx - 1]);
            int tc = int(patch[ly - 1][lx    ]);
            int tr = int(patch[ly - 1][lx + 1]);
            int ml = int(patch[ly    ][lx - 1]);
            int mr = int(patch[ly    ][lx + 1]);
            int bl = int(patch[ly + 1][lx - 1]);
            int bc = int(patch[ly + 1][lx    ]);
            int br = int(patch[ly + 1][lx + 1]);

            int gx4 = (tr + 2 * mr + br) - (tl + 2 * ml + bl);
            int gy4 = (bl + 2 * bc + br) - (tl + 2 * tc + tr);
            int mag4 = max(abs(gx4), abs(gy4));
            if (mag4 >= grad_thresh4) {
                ledge++;
                int gx = gx4 >> 2;
                int gy = gy4 >> 2;
                ljxx += gx * gx;
                ljyy += gy * gy;
                ljxy += gx * gy;
            }
        }
    }

    // Only 2 SIMDgroups per threadgroup!
    uchar smin = simd_min(lmin);
    uchar smax = simd_max(lmax);
    uint  sedge = simd_sum(ledge);
    float sjxx = simd_sum(float(ljxx));
    float sjyy = simd_sum(float(ljyy));
    float sjxy = simd_sum(float(ljxy));

    threadgroup uchar sg_min[2], sg_max[2];
    threadgroup uint  sg_edge[2];
    threadgroup float sg_jxx[2], sg_jyy[2], sg_jxy[2];

    if (simd_lane == 0) {
        sg_min[simd_id] = smin;
        sg_max[simd_id] = smax;
        sg_edge[simd_id] = sedge;
        sg_jxx[simd_id] = sjxx;
        sg_jyy[simd_id] = sjyy;
        sg_jxy[simd_id] = sjxy;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t_idx == 0) {
        uchar tmin = min(sg_min[0], sg_min[1]);
        uchar tmax = max(sg_max[0], sg_max[1]);
        uint edge_cnt = sg_edge[0] + sg_edge[1];
        float Jxx = sg_jxx[0] + sg_jxx[1];
        float Jyy = sg_jyy[0] + sg_jyy[1];
        float Jxy = sg_jxy[0] + sg_jxy[1];

        uint out_idx = tg_id.y * p.tiles_x + tg_id.x;
        tile_minmax[out_idx] = uchar2(tmin, tmax);

        uint contrast = uint(tmax - tmin);
        bool pass_weak = (contrast >= p.min_contrast) && (edge_cnt >= p.min_edge_pixels);

        bool pass_local_strong = false;
        half4 norm_t = half4(0.0h);
        if (pass_weak) {
            float trace = Jxx + Jyy;
            float inv_tr = 1.0f / (trace + 1e-4f);
            norm_t = half4(half(Jxx * inv_tr), half(Jyy * inv_tr), half(Jxy * inv_tr), 1.0h);

            float diff = Jxx - Jyy;
            float disc = sqrt(max(0.0f, diff * diff + 4.0f * Jxy * Jxy));
            float l1 = 0.5f * (trace + disc);
            float l2 = 0.5f * (trace - disc);
            pass_local_strong = (l2 >= p.min_lambda2) && (l2 / (l1 + 1e-3f) >= p.min_aniso_ratio);
        }

        tile_flags[out_idx] = (pass_weak ? 1 : 0) | (pass_local_strong ? 2 : 0);
        tile_tensor[out_idx] = norm_t;
    }
}

// Vectorized 2x box downsample: each thread produces a 2x2 block of 2x-downsampled pixels
// by reading 4x4 input pixels via 4 coalesced uchar4 loads!
kernel void roi_pyr2x_downsample(
    device const uchar4* img4 [[buffer(0)]],
    device uchar* out_half [[buffer(1)]],
    constant RoiParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w4 = p.width >> 2;
    uint h4 = p.height >> 2;
    if (gid.x >= w4 || gid.y >= h4) return;

    uint hw = p.width >> 1;
    uint y = gid.y * 4;
    uchar4 r0 = img4[(y + 0) * w4 + gid.x];
    uchar4 r1 = img4[(y + 1) * w4 + gid.x];
    uchar4 r2 = img4[(y + 2) * w4 + gid.x];
    uchar4 r3 = img4[(y + 3) * w4 + gid.x];

    uchar p00 = uchar((uint(r0.x) + uint(r0.y) + uint(r1.x) + uint(r1.y) + 2) >> 2);
    uchar p01 = uchar((uint(r0.z) + uint(r0.w) + uint(r1.z) + uint(r1.w) + 2) >> 2);
    uchar p10 = uchar((uint(r2.x) + uint(r2.y) + uint(r3.x) + uint(r3.y) + 2) >> 2);
    uchar p11 = uchar((uint(r2.z) + uint(r2.w) + uint(r3.z) + uint(r3.w) + 2) >> 2);

    uint oy = gid.y * 2;
    uint ox = gid.x * 2;
    out_half[(oy + 0) * hw + (ox + 0)] = p00;
    out_half[(oy + 0) * hw + (ox + 1)] = p01;
    out_half[(oy + 1) * hw + (ox + 0)] = p10;
    out_half[(oy + 1) * hw + (ox + 1)] = p11;
}

// Analyze 8x8 tiles on 2x-downsampled image (= exact 16x16 full-res tile grid!)
// Emits tile_flags + unit-normalized half4 tile_tensor.
kernel void roi_pyr2x_analyze_8x8_tensor(
    device const uchar* half_img [[buffer(0)]],
    device uchar* tile_flags [[buffer(1)]],
    device half4* tile_tensor [[buffer(2)]],
    constant RoiParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint t_idx [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup uchar patch[10][10];
    int hw = int(p.width >> 1);
    int hh = int(p.height >> 1);
    int base_x = int(tg_id.x * 8) - 1;
    int base_y = int(tg_id.y * 8) - 1;

    for (uint idx = t_idx; idx < 100; idx += 64) {
        uint py = idx / 10;
        uint px = idx % 10;
        patch[py][px] = load_clamped(half_img, base_x + int(px), base_y + int(py), hw, hh);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint lx = tid.x + 1;
    uint ly = tid.y + 1;
    uchar v = patch[ly][lx];

    int gx4 = (int(patch[ly-1][lx+1]) + 2*int(patch[ly][lx+1]) + int(patch[ly+1][lx+1])) -
              (int(patch[ly-1][lx-1]) + 2*int(patch[ly][lx-1]) + int(patch[ly+1][lx-1]));
    int gy4 = (int(patch[ly+1][lx-1]) + 2*int(patch[ly+1][lx]) + int(patch[ly+1][lx+1])) -
              (int(patch[ly-1][lx-1]) + 2*int(patch[ly-1][lx]) + int(patch[ly-1][lx+1]));
    int mag4 = max(abs(gx4), abs(gy4));

    uint is_edge = (mag4 >= int(p.min_grad) * 4) ? 1u : 0u;
    float gx = float(gx4) * 0.25f;
    float gy = float(gy4) * 0.25f;
    float jxx = is_edge ? gx * gx : 0.0f;
    float jyy = is_edge ? gy * gy : 0.0f;
    float jxy = is_edge ? gx * gy : 0.0f;

    uchar smin = simd_min(v);
    uchar smax = simd_max(v);
    uint sedge = simd_sum(is_edge);
    float sjxx = simd_sum(jxx);
    float sjyy = simd_sum(jyy);
    float sjxy = simd_sum(jxy);

    threadgroup uchar sg_min[2], sg_max[2];
    threadgroup uint  sg_edge[2];
    threadgroup float sg_jxx[2], sg_jyy[2], sg_jxy[2];

    if (simd_lane == 0) {
        sg_min[simd_id] = smin;
        sg_max[simd_id] = smax;
        sg_edge[simd_id] = sedge;
        sg_jxx[simd_id] = sjxx;
        sg_jyy[simd_id] = sjyy;
        sg_jxy[simd_id] = sjxy;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t_idx == 0) {
        uchar tmin = min(sg_min[0], sg_min[1]);
        uchar tmax = max(sg_max[0], sg_max[1]);
        uint edge_cnt = sg_edge[0] + sg_edge[1];
        float Jxx = sg_jxx[0] + sg_jxx[1];
        float Jyy = sg_jyy[0] + sg_jyy[1];
        float Jxy = sg_jxy[0] + sg_jxy[1];

        uint out_idx = tg_id.y * p.tiles_x + tg_id.x;
        bool pass_weak = (uint(tmax - tmin) >= p.min_contrast) && (edge_cnt >= p.min_edge_pixels);
        bool pass_local_strong = false;
        half4 norm_t = half4(0.0h);

        if (pass_weak) {
            float trace = Jxx + Jyy;
            float inv_tr = 1.0f / (trace + 1e-4f);
            norm_t = half4(half(Jxx * inv_tr), half(Jyy * inv_tr), half(Jxy * inv_tr), 1.0h);

            float diff = Jxx - Jyy;
            float disc = sqrt(max(0.0f, diff * diff + 4.0f * Jxy * Jxy));
            float l1 = 0.5f * (trace + disc);
            float l2 = 0.5f * (trace - disc);
            pass_local_strong = (l2 >= p.min_lambda2) && (l2 / (l1 + 1e-3f) >= p.min_aniso_ratio);
        }

        tile_flags[out_idx] = (pass_weak ? 1 : 0) | (pass_local_strong ? 2 : 0);
        tile_tensor[out_idx] = norm_t;
    }
}

// Vectorized 4x box downsample using uchar4 loads (16 input bytes -> 1 coarse pixel)
kernel void roi_pyr4x_downsample_fast(
    device const uchar4* img4 [[buffer(0)]],
    device uchar* coarse_img [[buffer(1)]],
    constant RoiParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint cw = p.width >> 2;
    uint ch = p.height >> 2;
    if (gid.x >= cw || gid.y >= ch) return;

    uint y = gid.y * 4;
    uchar4 r0 = img4[(y + 0) * cw + gid.x];
    uchar4 r1 = img4[(y + 1) * cw + gid.x];
    uchar4 r2 = img4[(y + 2) * cw + gid.x];
    uchar4 r3 = img4[(y + 3) * cw + gid.x];

    uint sum = uint(r0.x) + uint(r0.y) + uint(r0.z) + uint(r0.w)
             + uint(r1.x) + uint(r1.y) + uint(r1.z) + uint(r1.w)
             + uint(r2.x) + uint(r2.y) + uint(r2.z) + uint(r2.w)
             + uint(r3.x) + uint(r3.y) + uint(r3.z) + uint(r3.w);
    coarse_img[gid.y * cw + gid.x] = uchar((sum + 8) >> 4);
}

// Pyr4x 8x8 coarse tile analysis (= 32x32 full-res blocks) emitting coarse flags + norm tensor
kernel void roi_pyr4x_analyze_8x8_tensor(
    device const uchar* coarse_img [[buffer(0)]],
    device uchar* coarse_flags [[buffer(1)]],
    device half4* coarse_tensor [[buffer(2)]],
    constant RoiParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint t_idx [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup uchar patch[10][10];
    int cw = int(p.width >> 2);
    int ch = int(p.height >> 2);
    uint ctx_cnt = (uint(cw) + 7) / 8;
    int base_x = int(tg_id.x * 8) - 1;
    int base_y = int(tg_id.y * 8) - 1;

    for (uint idx = t_idx; idx < 100; idx += 64) {
        uint py = idx / 10;
        uint px = idx % 10;
        patch[py][px] = load_clamped(coarse_img, base_x + int(px), base_y + int(py), cw, ch);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint lx = tid.x + 1;
    uint ly = tid.y + 1;
    uchar v = patch[ly][lx];

    int gx4 = (int(patch[ly-1][lx+1]) + 2*int(patch[ly][lx+1]) + int(patch[ly+1][lx+1])) -
              (int(patch[ly-1][lx-1]) + 2*int(patch[ly][lx-1]) + int(patch[ly+1][lx-1]));
    int gy4 = (int(patch[ly+1][lx-1]) + 2*int(patch[ly+1][lx]) + int(patch[ly+1][lx+1])) -
              (int(patch[ly-1][lx-1]) + 2*int(patch[ly-1][lx]) + int(patch[ly-1][lx+1]));
    int mag4 = max(abs(gx4), abs(gy4));

    uint is_edge = (mag4 >= int(p.min_grad) * 4) ? 1u : 0u;
    float gx = float(gx4) * 0.25f;
    float gy = float(gy4) * 0.25f;
    float jxx = is_edge ? gx * gx : 0.0f;
    float jyy = is_edge ? gy * gy : 0.0f;
    float jxy = is_edge ? gx * gy : 0.0f;

    uchar smin = simd_min(v);
    uchar smax = simd_max(v);
    uint sedge = simd_sum(is_edge);
    float sjxx = simd_sum(jxx);
    float sjyy = simd_sum(jyy);
    float sjxy = simd_sum(jxy);

    threadgroup uchar sg_min[2], sg_max[2];
    threadgroup uint  sg_edge[2];
    threadgroup float sg_jxx[2], sg_jyy[2], sg_jxy[2];

    if (simd_lane == 0) {
        sg_min[simd_id] = smin;
        sg_max[simd_id] = smax;
        sg_edge[simd_id] = sedge;
        sg_jxx[simd_id] = sjxx;
        sg_jyy[simd_id] = sjyy;
        sg_jxy[simd_id] = sjxy;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t_idx == 0) {
        uchar tmin = min(sg_min[0], sg_min[1]);
        uchar tmax = max(sg_max[0], sg_max[1]);
        uint edge_cnt = sg_edge[0] + sg_edge[1];
        float Jxx = sg_jxx[0] + sg_jxx[1];
        float Jyy = sg_jyy[0] + sg_jyy[1];
        float Jxy = sg_jxy[0] + sg_jxy[1];

        uint out_idx = tg_id.y * ctx_cnt + tg_id.x;
        bool pass_weak = (uint(tmax - tmin) >= p.min_contrast) && (edge_cnt >= p.min_edge_pixels);
        bool pass_local_strong = false;
        half4 norm_t = half4(0.0h);

        if (pass_weak) {
            float trace = Jxx + Jyy;
            float inv_tr = 1.0f / (trace + 1e-4f);
            norm_t = half4(half(Jxx * inv_tr), half(Jyy * inv_tr), half(Jxy * inv_tr), 1.0h);
            float diff = Jxx - Jyy;
            float disc = sqrt(max(0.0f, diff * diff + 4.0f * Jxy * Jxy));
            float l1 = 0.5f * (trace + disc);
            float l2 = 0.5f * (trace - disc);
            pass_local_strong = (l2 >= p.min_lambda2) && (l2 / (l1 + 1e-3f) >= p.min_aniso_ratio);
        }

        coarse_flags[out_idx] = (pass_weak ? 1 : 0) | (pass_local_strong ? 2 : 0);
        coarse_tensor[out_idx] = norm_t;
    }
}

// Separable Normalized Macro Structure Tensor Pooling: Horizontal Pass
kernel void roi_tensor_pool_h(
    device const half4* in_tensor [[buffer(0)]],
    device half4* tmp_tensor [[buffer(1)]],
    constant uint4& dims [[buffer(2)]], // (grid_w, grid_h, radius, 0)
    uint2 gid [[thread_position_in_grid]])
{
    uint W = dims.x;
    uint H = dims.y;
    int R = int(dims.z);
    if (gid.x >= W || gid.y >= H) return;

    int x0 = max(0, int(gid.x) - R);
    int x1 = min(int(W) - 1, int(gid.x) + R);
    uint row = gid.y * W;
    float4 acc = float4(0.0f);
    for (int x = x0; x <= x1; ++x) {
        acc += float4(in_tensor[row + uint(x)]);
    }
    tmp_tensor[row + gid.x] = half4(acc);
}

// Separable Normalized Macro Structure Tensor Pooling: Vertical Pass + Gate
// Sets bit 2 (value 4) on `flags` for feasible tiles:
//   feasible = local_strong || (weak && macro_dual_orientation)
kernel void roi_tensor_pool_v_gate(
    device const half4* tmp_tensor [[buffer(0)]],
    device uchar* flags [[buffer(1)]],
    constant uint4& dims [[buffer(2)]], // (grid_w, grid_h, radius, 0)
    constant RoiParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint W = dims.x;
    uint H = dims.y;
    int R = int(dims.z);
    if (gid.x >= W || gid.y >= H) return;

    uint idx = gid.y * W + gid.x;
    uchar f = flags[idx];
    if ((f & 1) == 0) return; // Flat/smooth tile itself has no sharp edges -> reject!
    if ((f & 2) != 0) {
        flags[idx] = f | 4;   // Already locally dual-orientation (e.g. tiny 20px tag!)
        return;
    }

    int y0 = max(0, int(gid.y) - R);
    int y1 = min(int(H) - 1, int(gid.y) + R);
    float4 acc = float4(0.0f);
    for (int y = y0; y <= y1; ++y) {
        acc += float4(tmp_tensor[uint(y) * W + gid.x]);
    }

    // Eigenvalues of macro normalized structure tensor (each edge tile contributed trace = 1)
    float tr = acc.x + acc.y;
    float diff = acc.x - acc.y;
    float disc = sqrt(max(0.0f, diff * diff + 4.0f * acc.z * acc.z));
    float l1 = 0.5f * (tr + disc);
    float l2 = 0.5f * (tr - disc);
    float ratio = l2 / (l1 + 1e-4f);

    if (acc.w >= 2.0f && l2 >= 0.45f && ratio >= p.min_aniso_ratio) {
        flags[idx] = f | 4;
    }
}

// Upsample coarse 32x32 mask (bit 2 = value 4) to fine 16x16 mask with 1-fine-tile halo
kernel void roi_upsample_coarse_to_fine_halo(
    device const uchar* coarse_flags [[buffer(0)]],
    device uchar* fine_mask [[buffer(1)]],
    constant uint4& cdims [[buffer(2)]], // (cw_tiles, ch_tiles, fine_tx, fine_ty)
    uint2 gid [[thread_position_in_grid]])
{
    uint fine_tx = cdims.z;
    uint fine_ty = cdims.w;
    if (gid.x >= fine_tx || gid.y >= fine_ty) return;

    int cw = int(cdims.x);
    int ch = int(cdims.y);
    uchar active = 0;
    // Check 3x3 fine-tile neighborhood mapped to coarse grid (= exact 16px halo!)
    for (int dy = -1; dy <= 1; ++dy) {
        int fy = clamp(int(gid.y) + dy, 0, int(fine_ty) - 1);
        int cy = clamp(fy >> 1, 0, ch - 1);
        for (int dx = -1; dx <= 1; ++dx) {
            int fx = clamp(int(gid.x) + dx, 0, int(fine_tx) - 1);
            int cx = clamp(fx >> 1, 0, cw - 1);
            if ((coarse_flags[cy * cw + cx] & 4) != 0) {
                active = 1;
            }
        }
    }
    fine_mask[gid.y * fine_tx + gid.x] = active;
}

// C6b: Temporal ROI boxes OR Interleaved 1/10th Discovery Band (flat latency video tracking!)
kernel void roi_c6_temporal_plus_band(
    device const TemporalBox* boxes [[buffer(0)]],
    device const uchar* band_mask [[buffer(1)]],
    device uchar* out_mask [[buffer(2)]],
    constant RoiParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.tiles_x || gid.y >= p.tiles_y) return;
    int tx0 = int(gid.x * p.tile_size);
    int ty0 = int(gid.y * p.tile_size);
    int tx1 = tx0 + int(p.tile_size) - 1;
    int ty1 = ty0 + int(p.tile_size) - 1;

    uchar active = 0;
    for (uint i = 0; i < p.num_boxes; ++i) {
        TemporalBox b = boxes[i];
        if (tx1 >= b.x0 && tx0 <= b.x1 && ty1 >= b.y0 && ty0 <= b.y1) {
            active = 1;
            break;
        }
    }
    if (!active && gid.y >= p.band_ty0 && gid.y < p.band_ty1) {
        // Inside the 1/10th discovery band, include active tiles from spatial prefilter
        active = band_mask[gid.y * p.tiles_x + gid.x];
    }
    out_mask[gid.y * p.tiles_x + gid.x] = active;
}

// ============================================================================
// Self-Contained Indirect Downstream Front-End (NO full-frame tile_minmax needed!)
// Computes tile adaptive min/max directly from the active tile's 24x24 neighborhood
// in threadgroup SRAM! 100% honest apples-to-apples timing for Pyr2x, Pyr4x, Temporal!
// ============================================================================
kernel void downstream_frontend_indirect_self_minmax(
    device const uchar* img [[buffer(0)]],
    device const uint* active_tiles [[buffer(1)]],
    device uchar* thresh_out [[buffer(2)]],
    device uint* boundary_out [[buffer(3)]],
    device atomic_uint* boundary_count [[buffer(4)]],
    constant RoiParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint t_idx [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup uchar patch[24][24];
    threadgroup uchar bin[18][18];
    threadgroup uint parent[256];
    threadgroup uchar sg_min[8], sg_max[8];
    threadgroup uint sg_cnt[8], sg_off[8];
    threadgroup uchar t_mm[2];
    threadgroup uint tg_base;

    uint packed = active_tiles[tg_id.x];
    uint tx = packed & 0xFFFFu;
    uint ty = packed >> 16;

    int W = int(p.width);
    int H = int(p.height);
    int base_x = int(tx * 16) - 4;
    int base_y = int(ty * 16) - 4;

    // 1. Load 24x24 (= 576 pixels) into SRAM and compute local adaptive min/max simultaneously!
    uchar lmin = 255, lmax = 0;
    for (uint idx = t_idx; idx < 576; idx += 256) {
        uint py = idx / 24;
        uint px = idx % 24;
        uchar v = load_clamped(img, base_x + int(px), base_y + int(py), W, H);
        patch[py][px] = v;
        lmin = min(lmin, v);
        lmax = max(lmax, v);
    }

    uchar smin = simd_min(lmin);
    uchar smax = simd_max(lmax);
    if (simd_lane == 0) {
        sg_min[simd_id] = smin;
        sg_max[simd_id] = smax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t_idx == 0) {
        uchar tmin = 255, tmax = 0;
        for (uint i = 0; i < 8; ++i) {
            tmin = min(tmin, sg_min[i]);
            tmax = max(tmax, sg_max[i]);
        }
        t_mm[0] = tmin;
        t_mm[1] = tmax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint diff = uint(t_mm[1] - t_mm[0]);
    uchar thresh = uchar((uint(t_mm[0]) + uint(t_mm[1])) >> 1);

    // 2. Binarize 18x18 center of patch
    for (uint idx = t_idx; idx < 324; idx += 256) {
        uint py = idx / 18;
        uint px = idx % 18;
        uchar v = patch[py + 3][px + 3];
        bin[py][px] = (diff < p.min_contrast) ? 127 : ((v > thresh) ? 255 : 0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint gx = tx * 16 + tid.x;
    uint gy = ty * 16 + tid.y;
    uchar my_bin = bin[tid.y + 1][tid.x + 1];
    if (gx < p.width && gy < p.height) {
        thresh_out[gy * p.width + gx] = my_bin;
    }

    // 3. Local tile CCL
    uint my_lbl = (my_bin == 127) ? 0xFFFFFFFFu : t_idx;
    parent[t_idx] = my_lbl;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint iter = 0; iter < 6; ++iter) {
        uint lbl = parent[t_idx];
        if (my_bin != 127) {
            if (tid.x > 0  && bin[tid.y + 1][tid.x] == my_bin) lbl = min(lbl, parent[t_idx - 1]);
            if (tid.x < 15 && bin[tid.y + 1][tid.x + 2] == my_bin) lbl = min(lbl, parent[t_idx + 1]);
            if (tid.y > 0  && bin[tid.y][tid.x + 1] == my_bin) lbl = min(lbl, parent[t_idx - 16]);
            if (tid.y < 15 && bin[tid.y + 2][tid.x + 1] == my_bin) lbl = min(lbl, parent[t_idx + 16]);
            if (lbl < 256) lbl = min(lbl, parent[lbl]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        parent[t_idx] = lbl;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Boundary pixel extraction
    uint is_boundary = 0;
    if (my_bin != 127 && gx < p.width && gy < p.height) {
        uchar r = bin[tid.y + 1][tid.x + 2];
        uchar d = bin[tid.y + 2][tid.x + 1];
        if ((r != 127 && r != my_bin) || (d != 127 && d != my_bin)) {
            is_boundary = 1;
        }
    }

    uint lane_off = simd_prefix_exclusive_sum(is_boundary);
    uint sg_sum = simd_sum(is_boundary);
    if (simd_lane == 0) sg_cnt[simd_id] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t_idx == 0) {
        uint run = 0;
        for (uint i = 0; i < 8; ++i) {
            sg_off[i] = run;
            run += sg_cnt[i];
        }
        tg_base = (run > 0)
            ? atomic_fetch_add_explicit(boundary_count, run, memory_order_relaxed)
            : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (is_boundary) {
        uint pos = tg_base + sg_off[simd_id] + lane_off;
        boundary_out[pos] = (gy << 16) | gx;
    }
}
