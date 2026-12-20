// =============================================================================
// Stage 1: Fused 16x16 Active-Tile Adaptive Thresholding
// =============================================================================
// Concatenated after `include/gpu_apriltags/gpu_types.h` into a single MSL 3.2 library.
// All file-local helpers are `static inline` with `s1_` prefix.
// Kernel signatures and buffer bindings strictly follow `docs/kernel_abi.md`.

// =============================================================================
// 1. adaptive_threshold_active_tiles
// Dispatch: Indirect (indirect_args, offset 0 = active_tiles_tg), TG = (16, 16, 1)
//
// Threadgroup SRAM:
//   s_gray[24][24] = 576 B
//   s_bmin[6][6]   =  36 B
//   s_bmax[6][6]   =  36 B
//   Total          = 648 B
// =============================================================================
kernel void adaptive_threshold_active_tiles(
    constant GpuFrameParams&  params           [[buffer(0)]],
    device const uint8_t*     work_gray        [[buffer(1)]],
    device const GpuRoiTile*  active_tile_list [[buffer(2)]],
    device uint8_t*           thresh_img       [[buffer(3)]],
    uint2                     lid              [[thread_position_in_threadgroup]],
    uint2                     tgid             [[threadgroup_position_in_grid]]) {

    if (params.work_width == 0u || params.work_height == 0u) {
        return;
    }

    threadgroup uint8_t s_gray[24][24];
    threadgroup uint8_t s_bmin[6][6];
    threadgroup uint8_t s_bmax[6][6];

    const GpuRoiTile tile = active_tile_list[tgid.x];
    const int ox = int(tile.tile_x) * int(GPU_APRILTAG_ROI_TILE_SIZE);
    const int oy = int(tile.tile_y) * int(GPU_APRILTAG_ROI_TILE_SIZE);
    const int W  = int(params.work_width);
    const int H  = int(params.work_height);
    const uint32_t tid = lid.y * 16u + lid.x;

    // 1. Cooperatively load 24x24 pixel halo [ox-4..ox+19] x [oy-4..oy+19],
    //    using vectorized uchar4 loads on aligned interior tiles.
    if (ox >= 4 && oy >= 4 && ox + 20 <= W && oy + 20 <= H && (params.work_stride & 3u) == 0u) {
        if (tid < 144u) {
            uint32_t sy = tid / 6u;
            uint32_t sx4 = tid - sy * 6u;
            uint32_t row_off = uint32_t(oy - 4 + int(sy)) * params.work_stride + uint32_t(ox - 4) + (sx4 << 2u);
            uchar4 v4 = *reinterpret_cast<device const uchar4*>(work_gray + row_off);
            uint32_t sx = sx4 << 2u;
            s_gray[sy][sx + 0u] = v4.x;
            s_gray[sy][sx + 1u] = v4.y;
            s_gray[sy][sx + 2u] = v4.z;
            s_gray[sy][sx + 3u] = v4.w;
        }
    } else {
        for (uint32_t idx = tid; idx < 576u; idx += 256u) {
            uint32_t sy = idx / 24u;
            uint32_t sx = idx - sy * 24u;
            int gx = clamp(ox + int(sx) - 4, 0, W - 1);
            int gy = clamp(oy + int(sy) - 4, 0, H - 1);
            s_gray[sy][sx] = work_gray[uint32_t(gy) * params.work_stride + uint32_t(gx)];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. First 144 threads (4 threads/block, 1 row/thread) compute 6x6 4x4 min/max via SIMD shuffles.
    if (tid < 144u) {
        uint32_t blk = tid >> 2u;
        uint32_t row = tid & 3u;
        uint32_t by = blk / 6u;
        uint32_t bx = blk - by * 6u;
        uint32_t y0 = (by << 2u) + row;
        uint32_t x0 = bx << 2u;

        uint32_t v0 = uint32_t(s_gray[y0][x0 + 0u]);
        uint32_t v1 = uint32_t(s_gray[y0][x0 + 1u]);
        uint32_t v2 = uint32_t(s_gray[y0][x0 + 2u]);
        uint32_t v3 = uint32_t(s_gray[y0][x0 + 3u]);
        uint32_t rmin = min(min(v0, v1), min(v2, v3));
        uint32_t rmax = max(max(v0, v1), max(v2, v3));
        rmin = min(rmin, simd_shuffle_xor(rmin, 1u));
        rmin = min(rmin, simd_shuffle_xor(rmin, 2u));
        rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
        rmax = max(rmax, simd_shuffle_xor(rmax, 2u));
        if (row == 0u) {
            s_bmin[by][bx] = uint8_t(rmin);
            s_bmax[by][bx] = uint8_t(rmax);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Classify each in-bounds pixel of the inner 16x16 tile using the 3x3
    //    neighborhood of 4x4 blocks in SRAM.
    const int gx = ox + int(lid.x);
    const int gy = oy + int(lid.y);
    if (gx < W && gy < H) {
        const uint32_t bx = (lid.x >> 2u) + 1u; // 1..4
        const uint32_t by = (lid.y >> 2u) + 1u; // 1..4

        uint32_t lo = 255u;
        uint32_t hi = 0u;
        #pragma unroll
        for (int dy = -1; dy <= 1; ++dy) {
            #pragma unroll
            for (int dx = -1; dx <= 1; ++dx) {
                lo = min(lo, uint32_t(s_bmin[uint32_t(int(by) + dy)][uint32_t(int(bx) + dx)]));
                hi = max(hi, uint32_t(s_bmax[uint32_t(int(by) + dy)][uint32_t(int(bx) + dx)]));
            }
        }

        uint8_t out_val = 127u;
        const uint32_t diff = hi - lo;
        if (diff >= params.min_white_black_diff) {
            const uint32_t thresh = lo + (diff >> 1u);
            const uint32_t v = uint32_t(s_gray[lid.y + 4u][lid.x + 4u]);
            out_val = (v > thresh) ? 255u : 0u;
        }
        thresh_img[uint32_t(gy) * params.work_width + uint32_t(gx)] = out_val;
    }
}
