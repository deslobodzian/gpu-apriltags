// =============================================================================
// Stage 3: Boundary Edge Extraction, 4-Pass 8-bit GPU Radix Sort & Cluster Spans
// =============================================================================
// Concatenated after `include/gpu_apriltags/gpu_types.h` into a single MSL 3.2 library.
// All file-local helpers are `static inline` with `s3_` prefix.
// Kernel signatures and buffer bindings strictly follow `docs/kernel_abi.md`.

static constant uint32_t S3_TG_SIZE       = 256u;
static constant uint32_t S3_ITEMS_PER_THR = 4u;
static constant uint32_t S3_BLOCK_ITEMS   = 1024u; // 256 * 4

// 32-lane SIMD ballot bitmask extraction (Apple Silicon SIMD width = 32).
static inline uint32_t s3_simd_ballot_u32(bool pred) {
    return uint32_t(simd_vote::vote_t(simd_ballot(pred)));
}

// 8-bit radix digit match within a 32-thread SIMD group (zero atomics).
// Returns bitmask of all valid lanes in this SIMD group sharing `digit`.
static inline uint32_t s3_simd_match_digit8(bool valid, uint32_t digit) {
    uint32_t valid_mask = s3_simd_ballot_u32(valid);
    uint32_t eq_mask = valid ? valid_mask : 0u;
    for (uint32_t bit = 0u; bit < 8u; ++bit) {
        bool b = ((digit >> bit) & 1u) != 0u;
        uint32_t bm = s3_simd_ballot_u32(valid && b);
        eq_mask &= b ? bm : ~bm;
    }
    return eq_mask;
}

// 256-thread (8 SIMD groups) exclusive prefix sum in threadgroup memory.
// Returns this thread's exclusive prefix sum and writes the total to `tg_total_out`.
static inline uint32_t s3_tg_exclusive_scan_256(
    uint32_t val,
    uint32_t sg_id,
    uint32_t lane_id,
    threadgroup uint32_t* s_sg_sums,
    threadgroup uint32_t& s_tg_total,
    thread uint32_t& tg_total_out) {

    uint32_t lane_excl = simd_prefix_exclusive_sum(val);
    uint32_t sg_sum = simd_sum(val);
    if (lane_id == 0u) {
        s_sg_sums[sg_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        uint32_t x = (lane_id < 8u) ? s_sg_sums[lane_id] : 0u;
        uint32_t x_excl = simd_prefix_exclusive_sum(x);
        uint32_t x_tot = simd_sum(x);
        if (lane_id < 8u) {
            s_sg_sums[lane_id] = x_excl;
        }
        if (lane_id == 0u) {
            s_tg_total = x_tot;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tg_total_out = s_tg_total;
    uint32_t out = lane_excl + s_sg_sums[sg_id];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out;
}

// =============================================================================
// 3a. extract_boundary_edges
// Dispatch: Indirect (active_tiles_tg, offset 0), TG = (16, 16, 1)
// =============================================================================
kernel void extract_boundary_edges(
    constant GpuFrameParams&       params           [[buffer(0)]],
    device const uint8_t*          thresh_img       [[buffer(1)]],
    device const GpuRoiTile*       active_tile_list [[buffer(2)]],
    device const uint32_t*         uf_parent        [[buffer(3)]],
    device const uint16_t*         root_to_blob     [[buffer(4)]],
    device GpuEdgePoint*           edge_points      [[buffer(5)]],
    device uint32_t*               sort_keys_a      [[buffer(6)]],
    device uint32_t*               sort_vals_a      [[buffer(7)]],
    device GpuPipelineCounters*    counters         [[buffer(8)]],
    device const uint8_t*          tile_mask        [[buffer(9)]],
    uint2                          lid              [[thread_position_in_threadgroup]],
    uint2                          tgid2            [[threadgroup_position_in_grid]],
    uint                           sg_id            [[simdgroup_index_in_threadgroup]],
    uint                           lane_id          [[thread_index_in_simdgroup]]) {

    const uint32_t tgid = tgid2.x;
    if (tgid >= counters->active_tile_count) {
        return;
    }

    // 18x18 SRAM halo: x in [ox-1 .. ox+16], y in [oy .. oy+17]
    // Covers 16x16 tile plus 4 forward neighbors (+1,0), (0,+1), (+1,+1), (-1,+1).
    threadgroup uint8_t  s_th[18][18];
    threadgroup uint16_t s_blob[18][18];
    threadgroup uint32_t s_sg_sums[8];
    threadgroup uint32_t s_tg_total;
    threadgroup uint32_t s_tg_base;

    const GpuRoiTile tile = active_tile_list[tgid];
    const int ox = int(tile.tile_x) * int(GPU_APRILTAG_ROI_TILE_SIZE);
    const int oy = int(tile.tile_y) * int(GPU_APRILTAG_ROI_TILE_SIZE);
    const int W = int(params.work_width);
    const int H = int(params.work_height);
    const uint32_t total_pix = params.work_width * params.work_height;
    const uint32_t tid = lid.y * 16u + lid.x;

    // Preload the 6 neighbor tile activity flags for the 18x18 halo [ox-1..ox+16] x [oy..oy+17].
    // Center tile (tile.tile_x, tile.tile_y) is guaranteed active.
    const uint32_t tx_cnt = params.tiles_x;
    const uint32_t ty_cnt = params.tiles_y;
    const int base_tx = int(tile.tile_x);
    const int base_ty = int(tile.tile_y);
    threadgroup uint8_t s_nb_active[2][3];
    if (tid < 6u) {
        int dy = int(tid / 3u);
        int dx = int(tid % 3u) - 1;
        int ntx = base_tx + dx;
        int nty = base_ty + dy;
        s_nb_active[dy][dx + 1] =
            (ntx >= 0 && ntx < int(tx_cnt) && nty >= 0 && nty < int(ty_cnt))
                ? tile_mask[uint32_t(nty) * tx_cnt + uint32_t(ntx)]
                : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Cooperatively load 17x18 = 306 halo pixels (row 17 is never accessed since dy <= 1),
    // gating neighbor tiles via s_nb_active and skipping uf_parent/root_to_blob when th == 127.
    for (uint32_t i = tid; i < 306u; i += 256u) {
        uint32_t hy = i / 18u;
        uint32_t hx = i - hy * 18u;
        int gx = ox + int(hx) - 1;
        int gy = oy + int(hy);
        uint32_t nb_dx = (hx == 0u) ? 0u : ((hx <= 16u) ? 1u : 2u);
        uint32_t nb_dy = (hy < 16u) ? 0u : 1u;
        uint8_t  th  = 127u;
        uint16_t bid = 0u;
        if (gx >= 0 && gx < W && gy >= 0 && gy < H && s_nb_active[nb_dy][nb_dx] != 0u) {
            uint32_t gidx = uint32_t(gy) * params.work_width + uint32_t(gx);
            th = thresh_img[gidx];
            if (th != 127u) {
                uint32_t root = uf_parent[gidx];
                if (root < total_pix) {
                    bid = root_to_blob[root];
                }
            }
        }
        s_th[hy][hx]   = th;
        s_blob[hy][hx] = bid;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    GpuEdgePoint local_pts[4];
    uint32_t     local_keys[4];
    uint32_t     local_cnt = 0u;

    const int gx = ox + int(lid.x);
    const int gy = oy + int(lid.y);
    const uint32_t sx = lid.x + 1u;
    const uint32_t sy = lid.y;

    if (gx < W && gy < H) {
        const uint8_t  v0 = s_th[sy][sx];
        const uint16_t b0 = s_blob[sy][sx];

        if (v0 != 127u && b0 != 0u) {
            // Check 4 forward neighbors matching apriltag_quad_thresh.c:
            // (1, 0), (0, 1), (1, 1), and (-1, 1) (guarded against duplicate diagonal).
            const int8_t dx_lut[4] = { 1, 0, 1, -1 };
            const int8_t dy_lut[4] = { 0, 1, 1,  1 };

            // Official AprilTag 3 duplicate diagonal suppression:
            // (x-1, y) connecting (+1,+1) to (x, y+1) yields the same (x2, y2) as
            // (x, y) connecting (-1,+1) to (x-1, y+1).
            bool prev_diag_connected = false;
            if (gx > 0) {
                uint8_t  vp0 = s_th[sy][sx - 1u];
                uint8_t  vp1 = s_th[sy + 1u][sx];
                uint16_t bp0 = s_blob[sy][sx - 1u];
                uint16_t bp1 = s_blob[sy + 1u][sx];
                prev_diag_connected = (bp0 != 0u && bp1 != 0u && (uint32_t(vp0) + uint32_t(vp1) == 255u));
            }

            for (uint32_t k = 0u; k < 4u; ++k) {
                if (k == 3u && prev_diag_connected) {
                    continue;
                }
                int dx = int(dx_lut[k]);
                int dy = int(dy_lut[k]);
                uint8_t  v1 = s_th[sy + uint32_t(dy)][uint32_t(int(sx) + dx)];
                uint16_t b1 = s_blob[sy + uint32_t(dy)][uint32_t(int(sx) + dx)];

                if (b1 != 0u && (uint32_t(v0) + uint32_t(v1) == 255u)) {
                    uint32_t bmin = min(uint32_t(b0), uint32_t(b1));
                    uint32_t bmax = max(uint32_t(b0), uint32_t(b1));
                    int sign = (v1 > v0) ? 1 : -1;

                    GpuEdgePoint ep;
                    ep.x2    = uint16_t(2 * gx + dx);
                    ep.y2    = uint16_t(2 * gy + dy);
                    ep.gx    = int8_t(dx * sign);
                    ep.gy    = int8_t(dy * sign);
                    ep.flags = (((v0 == 0u) ? (b0 < b1) : (b1 < b0)) ? 1u : 0u);
                    ep._pad  = 0u;

                    local_pts[local_cnt]  = ep;
                    local_keys[local_cnt] = (bmin << 16u) | bmax;
                    local_cnt++;
                }
            }
        }
    }

    // 3-tier SIMD compaction -> single atomic_fetch_add per threadgroup.
    uint32_t tg_total = 0u;
    uint32_t tg_off = s3_tg_exclusive_scan_256(
        local_cnt, sg_id, lane_id, s_sg_sums, s_tg_total, tg_total);

    if (tg_total == 0u) {
        return;
    }

    if (tid == 0u) {
        device atomic_uint* a_cnt = reinterpret_cast<device atomic_uint*>(&counters->edge_point_count);
        uint32_t base = atomic_fetch_add_explicit(a_cnt, tg_total, memory_order_relaxed);
        s_tg_base = base;
        if (base + tg_total > params.max_edge_points) {
            device atomic_uint* a_ovf = reinterpret_cast<device atomic_uint*>(&counters->overflow_flags);
            atomic_fetch_or_explicit(a_ovf, GPU_APRILTAG_OVERFLOW_EDGES, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t base = s_tg_base;
    for (uint32_t k = 0u; k < local_cnt; ++k) {
        uint32_t out_idx = base + tg_off + k;
        if (out_idx < params.max_edge_points) {
            edge_points[out_idx] = local_pts[k];
            sort_keys_a[out_idx] = local_keys[k];
            sort_vals_a[out_idx] = out_idx;
        }
    }
}

// =============================================================================
// 3b-0. write_edge_sort_indirect_args
// Dispatch: Direct (1, 1, 1), TG = (1, 1, 1)
// =============================================================================
kernel void write_edge_sort_indirect_args(
    constant GpuFrameParams&       params        [[buffer(0)]],
    device GpuPipelineCounters*    counters      [[buffer(1)]],
    device GpuIndirectArgTable*    indirect_args [[buffer(2)]],
    uint                           tid           [[thread_position_in_grid]]) {

    if (tid != 0u) {
        return;
    }

    uint32_t edge_count = counters->edge_point_count;
    if (edge_count > params.max_edge_points) {
        edge_count = params.max_edge_points;
        counters->edge_point_count = edge_count;
        counters->overflow_flags |= GPU_APRILTAG_OVERFLOW_EDGES;
    }

    uint32_t num_blocks = (edge_count + S3_BLOCK_ITEMS - 1u) / S3_BLOCK_ITEMS;
    bool has_edges = (num_blocks > 0u);
    bool need_hi   = has_edges && (counters->valid_blob_count > 255u);

    indirect_args->edge_sort_tg.threadgroups_x = num_blocks;
    indirect_args->edge_sort_tg.threadgroups_y = 1u;
    indirect_args->edge_sort_tg.threadgroups_z = 1u;

    indirect_args->edge_scan_b_tg.threadgroups_x = has_edges ? 256u : 0u;
    indirect_args->edge_scan_b_tg.threadgroups_y = 1u;
    indirect_args->edge_scan_b_tg.threadgroups_z = 1u;

    indirect_args->edge_scan_t_tg.threadgroups_x = has_edges ? 1u : 0u;
    indirect_args->edge_scan_t_tg.threadgroups_y = 1u;
    indirect_args->edge_scan_t_tg.threadgroups_z = 1u;

    indirect_args->edge_sort_hi_tg.threadgroups_x = need_hi ? num_blocks : 0u;
    indirect_args->edge_sort_hi_tg.threadgroups_y = 1u;
    indirect_args->edge_sort_hi_tg.threadgroups_z = 1u;

    indirect_args->edge_scan_hi_b_tg.threadgroups_x = need_hi ? 256u : 0u;
    indirect_args->edge_scan_hi_b_tg.threadgroups_y = 1u;
    indirect_args->edge_scan_hi_b_tg.threadgroups_z = 1u;

    indirect_args->edge_scan_hi_t_tg.threadgroups_x = need_hi ? 1u : 0u;
    indirect_args->edge_scan_hi_t_tg.threadgroups_y = 1u;
    indirect_args->edge_scan_hi_t_tg.threadgroups_z = 1u;
}

// =============================================================================
// 3b-1. radix_sort_histogram (4 passes: pass_shift = 0, 8, 16, 24)
// Dispatch: Indirect (edge_sort_tg, offset 16), TG = (256, 1, 1)
// Output layout: radix_hist[digit * num_blocks + block_id] (column-major)
// =============================================================================
kernel void radix_sort_histogram(
    constant GpuFrameParams&           params     [[buffer(0)]],
    constant uint32_t&                 pass_shift [[buffer(1)]],
    device const GpuPipelineCounters*  counters   [[buffer(2)]],
    device const uint32_t*             keys_in    [[buffer(3)]],
    device uint32_t*                   radix_hist [[buffer(4)]],
    uint                               tid        [[thread_position_in_threadgroup]],
    uint                               block_id   [[threadgroup_position_in_grid]],
    uint                               sg_id      [[simdgroup_index_in_threadgroup]],
    uint                               lane_id    [[thread_index_in_simdgroup]]) {

    const uint32_t edge_count = counters->edge_point_count;
    const uint32_t num_blocks = (edge_count + S3_BLOCK_ITEMS - 1u) / S3_BLOCK_ITEMS;
    if (block_id >= num_blocks) {
        return;
    }

    // Per-SIMD-group histogram (8 * 256 * 2 B = 4 KB) — zero atomics!
    threadgroup uint16_t s_sg_hist[8][256];

    threadgroup ushort4* sg_hist4 = reinterpret_cast<threadgroup ushort4*>(s_sg_hist[sg_id]);
    sg_hist4[lane_id]        = ushort4(0u);
    sg_hist4[lane_id + 32u]  = ushort4(0u);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t lower_mask = (1u << lane_id) - 1u;
    const uint32_t block_start = block_id * S3_BLOCK_ITEMS;

    for (uint32_t item = 0u; item < S3_ITEMS_PER_THR; ++item) {
        uint32_t idx = block_start + item * S3_TG_SIZE + tid;
        bool valid = (idx < edge_count);
        uint32_t d = valid ? ((keys_in[idx] >> pass_shift) & 0xFFu) : 0u;

        uint32_t eq_mask = s3_simd_match_digit8(valid, d);
        if (valid && ((eq_mask & lower_mask) == 0u)) {
            s_sg_hist[sg_id][d] += uint16_t(popcount(eq_mask));
        }
        if (item + 1u < S3_ITEMS_PER_THR) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Thread `tid` reduces digit `tid` across all 8 SIMD groups (column-major for 256-TG coalesced scan).
    uint32_t sum = 0u;
    for (uint32_t s = 0u; s < 8u; ++s) {
        sum += uint32_t(s_sg_hist[s][tid]);
    }
    radix_hist[tid * num_blocks + block_id] = sum;
}

// =============================================================================
// 3b-2 (Fused). radix_sort_scan_buckets_and_totals
// Dispatch: Indirect (edge_scan_t_tg / edge_scan_hi_t_tg), TG = (256, 1, 1)
// Coalesced per-digit exclusive prefix sum over radix_hist[b * 256 + digit]
// followed immediately by exclusive scan over radix_bucket_totals[0..255].
// Eliminates both the 256-TG scan_buckets over-dispatch and 4 scan_totals barriers.
// =============================================================================
kernel void radix_sort_scan_buckets_and_totals(
    constant GpuFrameParams&           params              [[buffer(0)]],
    device const GpuPipelineCounters*  counters            [[buffer(1)]],
    device uint32_t*                   radix_hist          [[buffer(2)]],
    device uint32_t*                   radix_bucket_totals [[buffer(3)]],
    uint                               tid                 [[thread_position_in_threadgroup]],
    uint                               sg_id               [[simdgroup_index_in_threadgroup]],
    uint                               lane_id             [[thread_index_in_simdgroup]]) {

    const uint32_t edge_count = counters->edge_point_count;
    if (edge_count == 0u) {
        radix_bucket_totals[tid] = 0u;
        return;
    }

    const uint32_t num_blocks = (edge_count + S3_BLOCK_ITEMS - 1u) / S3_BLOCK_ITEMS;
    uint32_t running = 0u;
    for (uint32_t b = 0u; b < num_blocks; ++b) {
        uint32_t idx = b * 256u + tid;
        uint32_t c = radix_hist[idx];
        radix_hist[idx] = running;
        running += c;
    }

    threadgroup uint32_t s_sg_sums[8];
    threadgroup uint32_t s_tg_total;
    uint32_t total = 0u;
    uint32_t excl = s3_tg_exclusive_scan_256(
        running, sg_id, lane_id, s_sg_sums, s_tg_total, total);
    radix_bucket_totals[tid] = excl;
}

// =============================================================================
// 3b-2. radix_sort_scan_buckets (4 passes)
// Dispatch: Direct (256, 1, 1) — 1 TG per 8-bit digit, TG = (256, 1, 1)
// In-place exclusive prefix sum over radix_hist[digit * num_blocks + 0..num_blocks-1]
// =============================================================================
kernel void radix_sort_scan_buckets(
    constant GpuFrameParams&           params              [[buffer(0)]],
    device const GpuPipelineCounters*  counters            [[buffer(1)]],
    device uint32_t*                   radix_hist          [[buffer(2)]],
    device uint32_t*                   radix_bucket_totals [[buffer(3)]],
    uint                               tid                 [[thread_position_in_threadgroup]],
    uint                               digit               [[threadgroup_position_in_grid]],
    uint                               sg_id               [[simdgroup_index_in_threadgroup]],
    uint                               lane_id             [[thread_index_in_simdgroup]]) {

    const uint32_t edge_count = counters->edge_point_count;
    if (edge_count == 0u) {
        if (tid == 0u) {
            radix_bucket_totals[digit] = 0u;
        }
        return;
    }

    threadgroup uint32_t s_sg_sums[8];
    threadgroup uint32_t s_tg_total;

    const uint32_t num_blocks = (edge_count + S3_BLOCK_ITEMS - 1u) / S3_BLOCK_ITEMS;
    const uint32_t row_base = digit * num_blocks;
    uint32_t carry = 0u;

    for (uint32_t base = 0u; base < num_blocks; base += S3_TG_SIZE) {
        uint32_t b = base + tid;
        uint32_t val = (b < num_blocks) ? radix_hist[row_base + b] : 0u;
        uint32_t chunk_total = 0u;
        uint32_t excl = s3_tg_exclusive_scan_256(
            val, sg_id, lane_id, s_sg_sums, s_tg_total, chunk_total);

        if (b < num_blocks) {
            radix_hist[row_base + b] = carry + excl;
        }
        carry += chunk_total;
    }

    if (tid == 0u) {
        radix_bucket_totals[digit] = carry;
    }
}

// =============================================================================
// 3b-3. radix_sort_scan_totals (4 passes)
// Dispatch: Direct (1, 1, 1), TG = (256, 1, 1)
// In-place exclusive prefix sum over radix_bucket_totals[0..255]
// =============================================================================
kernel void radix_sort_scan_totals(
    constant GpuFrameParams&           params              [[buffer(0)]],
    device const GpuPipelineCounters*  counters            [[buffer(1)]],
    device uint32_t*                   radix_bucket_totals [[buffer(2)]],
    uint                               tid                 [[thread_position_in_threadgroup]],
    uint                               sg_id               [[simdgroup_index_in_threadgroup]],
    uint                               lane_id             [[thread_index_in_simdgroup]]) {

    if (counters->edge_point_count == 0u) {
        return;
    }

    threadgroup uint32_t s_sg_sums[8];
    threadgroup uint32_t s_tg_total;

    uint32_t val = radix_bucket_totals[tid];
    uint32_t total = 0u;
    uint32_t excl = s3_tg_exclusive_scan_256(
        val, sg_id, lane_id, s_sg_sums, s_tg_total, total);
    radix_bucket_totals[tid] = excl;
}

// =============================================================================
// 3b-4. radix_sort_scatter (4 passes: pass_shift = 0, 8, 16, 24)
// Dispatch: Indirect (edge_sort_tg, offset 16), TG = (256, 1, 1)
// 100% stable, race-free, zero-atomic scatter.
// =============================================================================
kernel void radix_sort_scatter(
    constant GpuFrameParams&           params              [[buffer(0)]],
    constant uint32_t&                 pass_shift          [[buffer(1)]],
    device const GpuPipelineCounters*  counters            [[buffer(2)]],
    device const uint32_t*             keys_in             [[buffer(3)]],
    device const uint32_t*             vals_in             [[buffer(4)]],
    device const uint32_t*             radix_hist          [[buffer(5)]],
    device const uint32_t*             radix_bucket_totals [[buffer(6)]],
    device uint32_t*                   keys_out            [[buffer(7)]],
    device uint32_t*                   vals_out            [[buffer(8)]],
    uint                               tid                 [[thread_position_in_threadgroup]],
    uint                               block_id            [[threadgroup_position_in_grid]],
    uint                               sg_id               [[simdgroup_index_in_threadgroup]],
    uint                               lane_id             [[thread_index_in_simdgroup]]) {

    const uint32_t edge_count = counters->edge_point_count;
    const uint32_t num_blocks = (edge_count + S3_BLOCK_ITEMS - 1u) / S3_BLOCK_ITEMS;
    if (block_id >= num_blocks) {
        return;
    }

    // Total SRAM: 1 KB + 4 KB = 5 KB (direct L2 scatter with vectorized ushort4 zeroing).
    threadgroup uint32_t s_digit_base[256];
    threadgroup uint16_t s_sg_hist[8][256];

    s_digit_base[tid] = radix_bucket_totals[tid] + radix_hist[tid * num_blocks + block_id];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t lower_mask = (1u << lane_id) - 1u;
    const uint32_t block_start = block_id * S3_BLOCK_ITEMS;
    threadgroup ushort4* sg_hist4 = reinterpret_cast<threadgroup ushort4*>(s_sg_hist[sg_id]);

    for (uint32_t item = 0u; item < S3_ITEMS_PER_THR; ++item) {
        const uint32_t chunk_start = block_start + item * S3_TG_SIZE;
        if (chunk_start >= edge_count) {
            break;
        }

        // Zero this SIMD group's histogram row using 2 vectorized ushort4 stores.
        sg_hist4[lane_id]       = ushort4(0u);
        sg_hist4[lane_id + 32u] = ushort4(0u);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint32_t idx = chunk_start + tid;
        const bool valid = (idx < edge_count);
        const uint32_t key = valid ? keys_in[idx] : 0u;
        const uint32_t val = valid ? vals_in[idx] : 0u;
        const uint32_t d   = (key >> pass_shift) & 0xFFu;

        // Stable rank within 32-lane SIMD group via 8-bit ballot match.
        const uint32_t eq_mask = s3_simd_match_digit8(valid, d);
        const uint32_t lane_rank = popcount(eq_mask & lower_mask);
        if (valid && (lane_rank == 0u)) {
            s_sg_hist[sg_id][d] = uint16_t(popcount(eq_mask));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Exclusive prefix sum across the 8 SIMD groups for digit `tid`.
        uint32_t sg_prefix = 0u;
        #pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) {
            uint32_t c = uint32_t(s_sg_hist[s][tid]);
            s_sg_hist[s][tid] = uint16_t(sg_prefix);
            sg_prefix += c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid) {
            uint32_t dst = s_digit_base[d] + uint32_t(s_sg_hist[sg_id][d]) + lane_rank;
            keys_out[dst] = key;
            vals_out[dst] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Advance per-digit base offset for the next 256-element chunk in this block.
        if (item + 1u < S3_ITEMS_PER_THR) {
            s_digit_base[tid] += sg_prefix;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// =============================================================================
// 3c-1. cluster_count_block_runs
// Dispatch: Indirect (edge_sort_tg, offset 16), TG = (256, 1, 1)
// =============================================================================
kernel void cluster_count_block_runs(
    constant GpuFrameParams&           params           [[buffer(0)]],
    device const GpuPipelineCounters*  counters         [[buffer(1)]],
    device const uint32_t*             sort_keys_a      [[buffer(2)]],
    device uint32_t*                   block_run_counts [[buffer(3)]],
    uint                               tid              [[thread_position_in_threadgroup]],
    uint                               block_id         [[threadgroup_position_in_grid]],
    uint                               sg_id            [[simdgroup_index_in_threadgroup]],
    uint                               lane_id          [[thread_index_in_simdgroup]]) {

    const uint32_t edge_count = counters->edge_point_count;
    const uint32_t num_blocks = (edge_count + S3_BLOCK_ITEMS - 1u) / S3_BLOCK_ITEMS;
    if (block_id >= num_blocks) {
        return;
    }

    threadgroup uint32_t s_sg_sums[8];
    const uint32_t block_start = block_id * S3_BLOCK_ITEMS;

    uint32_t local_runs = 0u;
    for (uint32_t item = 0u; item < S3_ITEMS_PER_THR; ++item) {
        uint32_t idx = block_start + item * S3_TG_SIZE + tid;
        if (idx < edge_count) {
            if (idx == 0u || sort_keys_a[idx] != sort_keys_a[idx - 1u]) {
                local_runs++;
            }
        }
    }

    uint32_t sg_sum = simd_sum(local_runs);
    if (lane_id == 0u) {
        s_sg_sums[sg_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        uint32_t x = (lane_id < 8u) ? s_sg_sums[lane_id] : 0u;
        uint32_t total = simd_sum(x);
        if (lane_id == 0u) {
            block_run_counts[block_id] = total;
        }
    }
}

// =============================================================================
// 3c-2. cluster_scan_block_runs
// Dispatch: Direct (1, 1, 1), TG = (256, 1, 1)
// In-place exclusive prefix sum over block_run_counts[0..num_blocks-1],
// writes total_runs to block_run_counts[num_blocks].
// =============================================================================
kernel void cluster_scan_block_runs(
    constant GpuFrameParams&           params           [[buffer(0)]],
    device const GpuPipelineCounters*  counters         [[buffer(1)]],
    device uint32_t*                   block_run_counts [[buffer(2)]],
    uint                               tid              [[thread_position_in_threadgroup]],
    uint                               sg_id            [[simdgroup_index_in_threadgroup]],
    uint                               lane_id          [[thread_index_in_simdgroup]]) {

    const uint32_t edge_count = counters->edge_point_count;
    if (edge_count == 0u) {
        if (tid == 0u) {
            block_run_counts[0] = 0u;
        }
        return;
    }

    threadgroup uint32_t s_sg_sums[8];
    threadgroup uint32_t s_tg_total;

    const uint32_t num_blocks = (edge_count + S3_BLOCK_ITEMS - 1u) / S3_BLOCK_ITEMS;
    uint32_t carry = 0u;

    for (uint32_t base = 0u; base < num_blocks; base += S3_TG_SIZE) {
        uint32_t b = base + tid;
        uint32_t val = (b < num_blocks) ? block_run_counts[b] : 0u;
        uint32_t chunk_total = 0u;
        uint32_t excl = s3_tg_exclusive_scan_256(
            val, sg_id, lane_id, s_sg_sums, s_tg_total, chunk_total);

        if (b < num_blocks) {
            block_run_counts[b] = carry + excl;
        }
        carry += chunk_total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        block_run_counts[num_blocks] = carry;
    }
}

// =============================================================================
// 3c-3. cluster_write_run_bounds
// Dispatch: Indirect (edge_sort_tg, offset 16), TG = (256, 1, 1)
// Writes strictly ordered run_starts[0..total_runs-1] and run_starts[total_runs] = edge_count.
// =============================================================================
kernel void cluster_write_run_bounds(
    constant GpuFrameParams&           params           [[buffer(0)]],
    device const GpuPipelineCounters*  counters         [[buffer(1)]],
    device const uint32_t*             sort_keys_a      [[buffer(2)]],
    device const uint32_t*             block_run_counts [[buffer(3)]],
    device uint32_t*                   run_starts       [[buffer(4)]],
    uint                               tid              [[thread_position_in_threadgroup]],
    uint                               block_id         [[threadgroup_position_in_grid]],
    uint                               sg_id            [[simdgroup_index_in_threadgroup]],
    uint                               lane_id          [[thread_index_in_simdgroup]]) {

    const uint32_t edge_count = counters->edge_point_count;
    const uint32_t num_blocks = (edge_count + S3_BLOCK_ITEMS - 1u) / S3_BLOCK_ITEMS;
    if (block_id >= num_blocks) {
        return;
    }

    threadgroup uint32_t s_sg_sums[8];
    threadgroup uint32_t s_tg_total;

    uint32_t block_base = block_run_counts[block_id];
    const uint32_t block_start = block_id * S3_BLOCK_ITEMS;

    for (uint32_t item = 0u; item < S3_ITEMS_PER_THR; ++item) {
        uint32_t idx = block_start + item * S3_TG_SIZE + tid;
        uint32_t is_start = 0u;
        if (idx < edge_count) {
            if (idx == 0u || sort_keys_a[idx] != sort_keys_a[idx - 1u]) {
                is_start = 1u;
            }
        }

        uint32_t chunk_runs = 0u;
        uint32_t excl = s3_tg_exclusive_scan_256(
            is_start, sg_id, lane_id, s_sg_sums, s_tg_total, chunk_runs);

        if (is_start != 0u) {
            run_starts[block_base + excl] = idx;
        }
        block_base += chunk_runs;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (block_id == 0u && tid == 0u) {
        uint32_t total_runs = block_run_counts[num_blocks];
        run_starts[total_runs] = edge_count;
    }
}

// =============================================================================
// 3c-4. cluster_filter_and_compact
// Dispatch: Indirect (edge_sort_tg, offset 16), TG = (256, 1, 1)
// Filters min_cluster_pixels <= count <= max_cluster_pixels and compacts GpuClusterSpan.
// =============================================================================
kernel void cluster_filter_and_compact(
    constant GpuFrameParams&       params           [[buffer(0)]],
    device const uint32_t*         sort_keys_a      [[buffer(1)]],
    device const uint32_t*         block_run_counts [[buffer(2)]],
    device const uint32_t*         run_starts       [[buffer(3)]],
    device GpuClusterSpan*         cluster_spans    [[buffer(4)]],
    device GpuPipelineCounters*    counters         [[buffer(5)]],
    uint                           tid              [[thread_position_in_threadgroup]],
    uint                           block_id         [[threadgroup_position_in_grid]],
    uint                           sg_id            [[simdgroup_index_in_threadgroup]],
    uint                           lane_id          [[thread_index_in_simdgroup]]) {

    const uint32_t edge_count = counters->edge_point_count;
    const uint32_t num_blocks = (edge_count + S3_BLOCK_ITEMS - 1u) / S3_BLOCK_ITEMS;
    if (block_id >= num_blocks) {
        return;
    }

    const uint32_t total_runs = block_run_counts[num_blocks];
    const uint32_t block_start = block_id * S3_BLOCK_ITEMS;
    if (block_start >= total_runs) {
        return;
    }

    threadgroup uint32_t s_sg_sums[8];
    threadgroup uint32_t s_tg_total;
    threadgroup uint32_t s_tg_base;

    GpuClusterSpan local_spans[4];
    uint32_t       local_cnt = 0u;

    const uint32_t min_cnt = max(params.min_cluster_pixels, 12u);
    for (uint32_t item = 0u; item < S3_ITEMS_PER_THR; ++item) {
        uint32_t rid = block_start + item * S3_TG_SIZE + tid;
        if (rid < total_runs) {
            uint32_t s = run_starts[rid];
            uint32_t e = run_starts[rid + 1u];
            uint32_t cnt = e - s;
            if (cnt >= min_cnt && cnt <= params.max_cluster_pixels) {
                GpuClusterSpan sp;
                sp.start       = s;
                sp.count       = cnt;
                sp.cluster_key = sort_keys_a[s];
                sp.flags       = 0u;
                local_spans[local_cnt++] = sp;
            }
        }
    }

    uint32_t tg_total = 0u;
    uint32_t tg_off = s3_tg_exclusive_scan_256(
        local_cnt, sg_id, lane_id, s_sg_sums, s_tg_total, tg_total);

    if (tg_total == 0u) {
        return;
    }

    if (tid == 0u) {
        device atomic_uint* a_cnt = reinterpret_cast<device atomic_uint*>(&counters->cluster_count);
        uint32_t base = atomic_fetch_add_explicit(a_cnt, tg_total, memory_order_relaxed);
        s_tg_base = base;
        if (base + tg_total > params.max_clusters) {
            device atomic_uint* a_ovf = reinterpret_cast<device atomic_uint*>(&counters->overflow_flags);
            atomic_fetch_or_explicit(a_ovf, GPU_APRILTAG_OVERFLOW_CLUSTERS, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t base = s_tg_base;
    for (uint32_t k = 0u; k < local_cnt; ++k) {
        uint32_t out_idx = base + tg_off + k;
        if (out_idx < params.max_clusters) {
            cluster_spans[out_idx] = local_spans[k];
        }
    }
}

// =============================================================================
// 3c-5. write_clusters_indirect_args
// Dispatch: Direct (1, 1, 1), TG = (1, 1, 1)
// =============================================================================
kernel void write_clusters_indirect_args(
    constant GpuFrameParams&       params        [[buffer(0)]],
    device GpuPipelineCounters*    counters      [[buffer(1)]],
    device GpuIndirectArgTable*    indirect_args [[buffer(2)]],
    uint                           tid           [[thread_position_in_grid]]) {

    if (tid != 0u) {
        return;
    }

    uint32_t cluster_count = counters->cluster_count;
    if (cluster_count > params.max_clusters) {
        cluster_count = params.max_clusters;
        counters->cluster_count = cluster_count;
        counters->overflow_flags |= GPU_APRILTAG_OVERFLOW_CLUSTERS;
    }

    indirect_args->clusters_tg.threadgroups_x = cluster_count;
    indirect_args->clusters_tg.threadgroups_y = 1u;
    indirect_args->clusters_tg.threadgroups_z = 1u;
}
