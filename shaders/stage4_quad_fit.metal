// =============================================================================
// Stage 4: 100% GPU Line Fitting & Quadrilateral Extraction
// =============================================================================
// Concatenated after `include/gpu_apriltags/gpu_types.h` into a single MSL 3.2 library.
// All file-local helpers are `static inline` with `s4_` prefix.
// Peak threadgroup SRAM usage: 13,568 bytes (~13.25 KB, strictly <= 16 KB).
// Kernel signatures and buffer bindings strictly follow `docs/kernel_abi.md`.

// Strictly monotonic quadrant pseudo-angle in y-down image coordinates:
// West (-65536) -> North (-536..0) -> East (65000..65536) -> South (131072) -> West.
// Produces ascending traversal with positive y-down cross product (TL -> TR -> BR -> BL).
static inline float s4_pseudo_angle(float dx, float dy) {
    float quadrant;
    if (dy <= 0.0f) {
        if (dx <= 0.0f) {
            quadrant = -65536.0f;
            dx = -dx;
            dy = -dy;
        } else {
            quadrant = 0.0f;
            float tmp = dx;
            dx = -dy;
            dy = tmp;
        }
    } else {
        if (dx > 0.0f) {
            quadrant = 65536.0f;
        } else {
            quadrant = 131072.0f;
            float tmp = -dx;
            dx = dy;
            dy = tmp;
        }
    }
    float denom = max(dx, 1e-6f);
    float ratio = min(dy / denom, 65000.0f);
    return quadrant + ratio;
}

// Fused 256-thread (8 SIMD groups) bounding-box reduction (2 barriers, dedicated output).
// Returns uint4(min_x, max_x, min_y, max_y).
static inline uint4 s4_tg_bbox_u256(
    uint32_t l_min_x,
    uint32_t l_max_x,
    uint32_t l_min_y,
    uint32_t l_max_y,
    uint32_t sg_id,
    uint32_t lane_id,
    threadgroup uint4* s_sg,
    threadgroup uint4& s_out) {

    uint4 sg_v = uint4(simd_min(l_min_x), simd_max(l_max_x),
                       simd_min(l_min_y), simd_max(l_max_y));
    if (lane_id == 0u) {
        s_sg[sg_id] = sg_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        uint4 v = (lane_id < 8u) ? s_sg[lane_id] : uint4(0xFFFFFFFFu, 0u, 0xFFFFFFFFu, 0u);
        uint4 res = uint4(simd_min(v.x), simd_max(v.y), simd_min(v.z), simd_max(v.w));
        if (lane_id == 0u) {
            s_out = res;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s_out;
}

// 256-thread float sum reduction (2 barriers, dedicated output).
static inline float s4_tg_sum_f256(
    float val,
    uint32_t sg_id,
    uint32_t lane_id,
    threadgroup float* s_sg,
    threadgroup float& s_out) {

    float sg_s = simd_sum(val);
    if (lane_id == 0u) {
        s_sg[sg_id] = sg_s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float x = (lane_id < 8u) ? s_sg[lane_id] : 0.0f;
        float tot = simd_sum(x);
        if (lane_id == 0u) {
            s_out = tot;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s_out;
}

// 256-thread (8 SIMD groups) exclusive prefix sum for uint32 in threadgroup SRAM.
static inline uint32_t s4_tg_exclusive_scan_u256(
    uint32_t val,
    uint32_t sg_id,
    uint32_t lane_id,
    threadgroup uint32_t* s_sg,
    threadgroup uint32_t& s_total,
    thread uint32_t& total_out) {

    uint32_t lane_excl = simd_prefix_exclusive_sum(val);
    uint32_t sg_sum = simd_sum(val);
    if (lane_id == 0u) {
        s_sg[sg_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        uint32_t x = (lane_id < 8u) ? s_sg[lane_id] : 0u;
        uint32_t x_excl = simd_prefix_exclusive_sum(x);
        uint32_t x_tot = simd_sum(x);
        if (lane_id < 8u) {
            s_sg[lane_id] = x_excl;
        }
        if (lane_id == 0u) {
            s_total = x_tot;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t out = lane_excl + s_sg[sg_id];
    total_out = s_total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out;
}

// Register-level 32-lane SIMD bitonic merge (j = 16, 8, 4, 2, 1) with deterministic
// (theta, xy) tie-breaking. Zero threadgroup barriers and zero SRAM traffic!
static inline void s4_simd_bitonic_merge32(
    thread float&    t,
    thread uint32_t& xy,
    uint32_t         lane_id,
    bool             asc) {

    #pragma unroll
    for (uint32_t j = 16u; j > 0u; j >>= 1u) {
        float    pt  = simd_shuffle_xor(t,  uint16_t(j));
        uint32_t pxy = simd_shuffle_xor(xy, uint16_t(j));
        bool upper    = ((lane_id & j) != 0u);
        bool want_max = (asc == upper);
        bool is_gt    = (t > pt) || (t == pt && xy > pxy);
        bool is_lt    = (t < pt) || (t == pt && xy < pxy);
        if (want_max ? is_lt : is_gt) {
            t  = pt;
            xy = pxy;
        }
    }
}

// Register-level 32-lane full SIMD bitonic sort (k = 2, 4, 8, 16, 32).
// Eliminates all 15 barriers of the first 5 bitonic stages.
static inline void s4_simd_bitonic_sort32(
    thread float&    t,
    thread uint32_t& xy,
    uint32_t         lane_id,
    bool             final_asc) {

    #pragma unroll
    for (uint32_t k = 2u; k <= 16u; k <<= 1u) {
        bool asc = ((lane_id & k) == 0u);
        for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
            float    pt  = simd_shuffle_xor(t,  uint16_t(j));
            uint32_t pxy = simd_shuffle_xor(xy, uint16_t(j));
            bool upper    = ((lane_id & j) != 0u);
            bool want_max = (asc == upper);
            bool is_gt    = (t > pt) || (t == pt && xy > pxy);
            bool is_lt    = (t < pt) || (t == pt && xy < pxy);
            if (want_max ? is_lt : is_gt) {
                t  = pt;
                xy = pxy;
            }
        }
    }
    s4_simd_bitonic_merge32(t, xy, lane_id, final_asc);
}

// Exact O(1) query of centroid-centered cumulative moments [0..idx] inclusive.
// When exact_prefix is true (N <= 256, ~75% of clusters), reads s_m*[idx] directly in 5 loads
// with zero loop and zero s_xy recomputation! Otherwise uses 4-point blocked prefix sums.
static inline void s4_query_prefix(
    uint32_t                    idx,
    bool                        exact_prefix,
    float                       cx_w,
    float                       cy_w,
    threadgroup const uint32_t* s_xy,
    threadgroup const float*    s_mx,
    threadgroup const float*    s_my,
    threadgroup const float*    s_mxx,
    threadgroup const float*    s_myy,
    threadgroup const float*    s_mxy,
    thread float&               out_mx,
    thread float&               out_my,
    thread float&               out_mxx,
    thread float&               out_myy,
    thread float&               out_mxy) {

    if (exact_prefix) {
        out_mx  = s_mx[idx];
        out_my  = s_my[idx];
        out_mxx = s_mxx[idx];
        out_myy = s_myy[idx];
        out_mxy = s_mxy[idx];
        return;
    }

    uint32_t b = idx >> 2u;
    uint32_t rem = idx & 3u;
    if (rem == 3u) {
        out_mx  = s_mx[b];
        out_my  = s_my[b];
        out_mxx = s_mxx[b];
        out_myy = s_myy[b];
        out_mxy = s_mxy[b];
        return;
    }

    if (b > 0u) {
        out_mx  = s_mx[b - 1u];
        out_my  = s_my[b - 1u];
        out_mxx = s_mxx[b - 1u];
        out_myy = s_myy[b - 1u];
        out_mxy = s_mxy[b - 1u];
    } else {
        out_mx  = 0.0f;
        out_my  = 0.0f;
        out_mxx = 0.0f;
        out_myy = 0.0f;
        out_mxy = 0.0f;
    }

    uint32_t base = b << 2u;
    for (uint32_t r = 0u; r <= rem; ++r) {
        uint32_t xy = s_xy[base + r];
        float dx = (0.5f * float(xy & 0xFFFFu) + 0.5f) - cx_w;
        float dy = (0.5f * float(xy >> 16u)    + 0.5f) - cy_w;
        out_mx  += dx;
        out_my  += dy;
        out_mxx += dx * dx;
        out_myy += dy * dy;
        out_mxy += dx * dy;
    }
}

// Fit a line to sorted perimeter slice [i0..i1] inclusive (supports wrap-around when i0 > i1).
// Returns float4(px, py, nx, ny) in working corner-origin coordinates, plus SSE (`err_out`) and MSE (`mse_out`).
static inline float4 s4_fit_line(
    uint32_t                    i0,
    uint32_t                    i1,
    uint32_t                    N,
    bool                        exact_prefix,
    float                       cx_w,
    float                       cy_w,
    threadgroup const uint32_t* s_xy,
    threadgroup const float*    s_mx,
    threadgroup const float*    s_my,
    threadgroup const float*    s_mxx,
    threadgroup const float*    s_myy,
    threadgroup const float*    s_mxy,
    bool                        need_params,
    thread float&               err_out,
    thread float&               mse_out) {

    float Mx, My, Mxx, Myy, Mxy;
    uint32_t count;

    if (i0 < i1) {
        count = i1 - i0 + 1u;
        s4_query_prefix(i1, exact_prefix, cx_w, cy_w, s_xy, s_mx, s_my, s_mxx, s_myy, s_mxy,
                        Mx, My, Mxx, Myy, Mxy);
        if (i0 > 0u) {
            float ax, ay, axx, ayy, axy;
            s4_query_prefix(i0 - 1u, exact_prefix, cx_w, cy_w, s_xy, s_mx, s_my, s_mxx, s_myy, s_mxy,
                            ax, ay, axx, ayy, axy);
            Mx  -= ax;
            My  -= ay;
            Mxx -= axx;
            Myy -= ayy;
            Mxy -= axy;
        }
    } else {
        // Wrap-around: [i0..N-1] U [0..i1]
        count = N - i0 + i1 + 1u;
        uint32_t last_b = exact_prefix ? (N - 1u) : ((N - 1u) >> 2u);
        float tx  = s_mx[last_b];
        float ty  = s_my[last_b];
        float txx = s_mxx[last_b];
        float tyy = s_myy[last_b];
        float txy = s_mxy[last_b];

        float ax, ay, axx, ayy, axy;
        s4_query_prefix(i0 - 1u, exact_prefix, cx_w, cy_w, s_xy, s_mx, s_my, s_mxx, s_myy, s_mxy,
                        ax, ay, axx, ayy, axy);

        float bx, by, bxx, byy, bxy;
        s4_query_prefix(i1, exact_prefix, cx_w, cy_w, s_xy, s_mx, s_my, s_mxx, s_myy, s_mxy,
                        bx, by, bxx, byy, bxy);

        Mx  = (tx  - ax)  + bx;
        My  = (ty  - ay)  + by;
        Mxx = (txx - axx) + bxx;
        Myy = (tyy - ayy) + byy;
        Mxy = (txy - axy) + bxy;
    }

    float inv_n = 1.0f / float(max(count, 1u));
    float Ex  = Mx * inv_n;
    float Ey  = My * inv_n;
    float Cxx = max(0.0f, Mxx * inv_n - Ex * Ex);
    float Cyy = max(0.0f, Myy * inv_n - Ey * Ey);
    float Cxy = Mxy * inv_n - Ex * Ey;

    float diff = Cxx - Cyy;
    float disc = sqrt(diff * diff + 4.0f * Cxy * Cxy);
    float eig_small = max(0.0f, 0.5f * (Cxx + Cyy - disc));

    err_out = float(count) * eig_small;
    mse_out = eig_small;

    if (!need_params) {
        return float4(0.0f);
    }

    float eig_big = 0.5f * (Cxx + Cyy + disc);
    float nx1 = Cxx - eig_big;
    float ny1 = Cxy;
    float m1  = nx1 * nx1 + ny1 * ny1;
    float nx2 = Cxy;
    float ny2 = Cyy - eig_big;
    float m2  = nx2 * nx2 + ny2 * ny2;

    float nx, ny, m;
    if (m1 > m2) {
        nx = nx1; ny = ny1; m = m1;
    } else {
        nx = nx2; ny = ny2; m = m2;
    }

    float len = sqrt(m);
    if (len < 1e-7f) {
        nx = 0.0f;
        ny = 0.0f;
    } else {
        float inv_len = 1.0f / len;
        nx *= inv_len;
        ny *= inv_len;
    }

    return float4(Ex + cx_w, Ey + cy_w, nx, ny);
}

// Decode combinatorial rank tid in [0 .. C(K, 4) - 1] into 0 <= m0 < m1 < m2 < m3 < K.
static inline void s4_decode_comb4(
    uint32_t tid,
    uint32_t K,
    thread uint32_t& m0,
    thread uint32_t& m1,
    thread uint32_t& m2,
    thread uint32_t& m3) {

    uint32_t rem = tid;
    m0 = 0u;
    for (uint32_t a = 0u; a + 3u < K; ++a) {
        uint32_t n = K - 1u - a;
        uint32_t c = (n * (n - 1u) * (n - 2u)) / 6u;
        if (rem < c) {
            m0 = a;
            break;
        }
        rem -= c;
    }
    m1 = m0 + 1u;
    for (uint32_t b = m0 + 1u; b + 2u < K; ++b) {
        uint32_t n = K - 1u - b;
        uint32_t c = (n * (n - 1u)) / 2u;
        if (rem < c) {
            m1 = b;
            break;
        }
        rem -= c;
    }
    m2 = m1 + 1u;
    for (uint32_t c_idx = m1 + 1u; c_idx + 1u < K; ++c_idx) {
        uint32_t cnt = K - 1u - c_idx;
        if (rem < cnt) {
            m2 = c_idx;
            break;
        }
        rem -= cnt;
    }
    m3 = m2 + 1u + rem;
}

// =============================================================================
// 4a. fit_quads_per_cluster
// Dispatch: Indirect (clusters_tg, offset 32), TG = (256, 1, 1) (1 TG per cluster)
// =============================================================================
kernel void fit_quads_per_cluster(
    constant GpuFrameParams&       params          [[buffer(0)]],
    device const GpuClusterSpan*   cluster_spans   [[buffer(1)]],
    device const uint32_t*         sort_vals_a     [[buffer(2)]],
    device const GpuEdgePoint*     edge_points     [[buffer(3)]],
    device GpuCandidateQuad*       candidate_quads [[buffer(4)]],
    device GpuPipelineCounters*    counters        [[buffer(5)]],
    uint                           tid             [[thread_position_in_threadgroup]],
    uint                           tgid            [[threadgroup_position_in_grid]],
    uint                           sg_id           [[simdgroup_index_in_threadgroup]],
    uint                           lane_id         [[thread_index_in_simdgroup]]) {

    if (tgid >= counters->cluster_count) {
        return;
    }

    const GpuClusterSpan span = cluster_spans[tgid];
    if (span.count < 12u) {
        return;
    }

    // =========================================================================
    // Threadgroup SRAM layout (Total = 13,568 bytes <= 16 KB!)
    //   s_xy[1024]  : 4,096 B  packed (y2 << 16) | x2 (atomic angular bins when count > 1024)
    //   s_buf[1024] : 4,096 B  reused: P2 angle -> P4 err -> P4 compacted maxima -> P5 edge LUT
    //   s_mx..mxy   : 5,120 B  5 * 256 * 4 B blocked cumulative FP32 moments
    //   scratch     :   256 B  fused reductions + top-K maxima indices
    // =========================================================================
    threadgroup uint32_t s_xy[1024];
    threadgroup float    s_buf[1024];
    threadgroup uint32_t s_raw_moments[5 * 256];
    threadgroup float*   s_mx  = reinterpret_cast<threadgroup float*>(s_raw_moments + 0);
    threadgroup float*   s_my  = reinterpret_cast<threadgroup float*>(s_raw_moments + 256);
    threadgroup float*   s_mxx = reinterpret_cast<threadgroup float*>(s_raw_moments + 512);
    threadgroup float*   s_myy = reinterpret_cast<threadgroup float*>(s_raw_moments + 768);
    threadgroup float*   s_mxy = reinterpret_cast<threadgroup float*>(s_raw_moments + 1024);

    // Compact shared scratch (<= 256 B): s_sg_5 aliased with s_sg_u4 / s_sg_f / s_sg_u across phases.
    threadgroup uint32_t s_scratch[56]; // 224 B
    threadgroup uint4*    s_sg_u4 = reinterpret_cast<threadgroup uint4*>(s_scratch);          // 32 u32 (8x uint4)
    threadgroup float*    s_sg_f  = reinterpret_cast<threadgroup float*>(s_scratch);          // 8 floats (or 40 for 5x8)
    threadgroup uint32_t* s_sg_u  = s_scratch + 8;                                            // 8 u32
    threadgroup uint16_t  s_maxima[12];
    threadgroup uint32_t  s_num_maxima;
    threadgroup uint4     s_bbox_out;
    threadgroup float     s_dot_out;

    // Wave A contract: params._pad_params[0] carries allowed_polarity_mask (bit 0 = normal,
    // bit 1 = reversed, 0 = unset/allow both).
    const uint32_t pol_mask = params._pad_params[0];

    // -------------------------------------------------------------------------
    // Phase 1 & 2: Order-Independent BBox, Polarity Early-Reject & SIMD Bitonic Sort
    // -------------------------------------------------------------------------
    uint32_t N = 0u;
    float cx_w = 0.0f;
    float cy_w = 0.0f;
    bool reversed_border = false;

    if (span.count <= uint32_t(GPU_APRILTAG_MAX_CLUSTER_POINTS)) {
        N = span.count;
        uint32_t M = 32u;
        while (M < N) {
            M <<= 1u;
        }

        const uint32_t k_iters_p1 = (N <= 256u) ? 1u : 4u;

        uint16_t r_x2[4];
        uint16_t r_y2[4];
        int8_t   r_gx[4];
        int8_t   r_gy[4];

        uint32_t l_min_x = 0xFFFFFFFFu;
        uint32_t l_max_x = 0u;
        uint32_t l_min_y = 0xFFFFFFFFu;
        uint32_t l_max_y = 0u;

        for (uint32_t k = 0u; k < k_iters_p1; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < N) {
                uint32_t ep_idx = sort_vals_a[span.start + i];
                GpuEdgePoint ep = edge_points[ep_idx];

                r_x2[k] = ep.x2;
                r_y2[k] = ep.y2;
                r_gx[k] = ep.gx;
                r_gy[k] = ep.gy;

                l_min_x = min(l_min_x, uint32_t(ep.x2));
                l_max_x = max(l_max_x, uint32_t(ep.x2));
                l_min_y = min(l_min_y, uint32_t(ep.y2));
                l_max_y = max(l_max_y, uint32_t(ep.y2));
            }
        }

        // Fused 4-way bbox reduction (2 barriers instead of 12).
        const uint4 bb = s4_tg_bbox_u256(l_min_x, l_max_x, l_min_y, l_max_y, sg_id, lane_id, s_sg_u4, s_bbox_out);
        const uint32_t min_x2 = bb.x;
        const uint32_t max_x2 = bb.y;
        const uint32_t min_y2 = bb.z;
        const uint32_t max_y2 = bb.w;

        // Exact 2x-coord AABB lower bound: 4*area_work >= 4*0.95*min_side^2 = 3.8*min_side^2.
        const float dx_bb = float(max_x2 - min_x2);
        const float dy_bb = float(max_y2 - min_y2);
        const float min_side_w = max(params.min_side_length, 2.0f);
        if (dx_bb < 4.0f || dy_bb < 4.0f || (dx_bb * dy_bb) < (3.8f * min_side_w * min_side_w)) {
            return;
        }

        const float cx2 = 0.5f * float(min_x2 + max_x2) + 0.05118f;
        const float cy2 = 0.5f * float(min_y2 + max_y2) - 0.028581f;
        cx_w = 0.25f * float(min_x2 + max_x2) + 0.5f;
        cy_w = 0.25f * float(min_y2 + max_y2) + 0.5f;

        float local_dot = 0.0f;
        for (uint32_t k = 0u; k < k_iters_p1; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < N) {
                float dx2 = float(r_x2[k]) - cx2;
                float dy2 = float(r_y2[k]) - cy2;
                local_dot += dx2 * float(r_gx[k]) + dy2 * float(r_gy[k]);
            }
        }

        const float total_dot = s4_tg_sum_f256(local_dot, sg_id, lane_id, s_sg_f, s_dot_out);
        reversed_border = (total_dot < 0.0f);

        // Early reject wrong-polarity clusters BEFORE pseudo-angle & bitonic sort!
        if (pol_mask != 0u && ((pol_mask & (reversed_border ? 2u : 1u)) == 0u)) {
            return;
        }

        // Hybrid SIMD-register + SRAM Parallel Bitonic Sort with deterministic (theta, xy) tie-break.
        // For N <= 256 (~75% of clusters), compute pseudo-angle and run k <= 32 sort directly in
        // registers with zero pre-sort SRAM round-trip!
        const uint32_t num_b32 = M >> 5u;
        if (N <= 256u) {
            if (sg_id < num_b32) {
                float    t  = 1e30f;
                uint32_t xy = 0xFFFFFFFFu;
                if (tid < N) {
                    float dx2 = float(r_x2[0]) - cx2;
                    float dy2 = float(r_y2[0]) - cy2;
                    t  = s4_pseudo_angle(dx2, dy2);
                    xy = (uint32_t(r_y2[0]) << 16u) | uint32_t(r_x2[0]);
                }
                bool final_asc = (M == 32u) ? true : ((sg_id & 1u) == 0u);
                s4_simd_bitonic_sort32(t, xy, lane_id, final_asc);
                s_xy[tid] = xy;
                if (M > 32u) {
                    s_buf[tid] = t;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            for (uint32_t k = 0u; k < 4u; ++k) {
                uint32_t i = tid + k * 256u;
                if (i < N) {
                    float dx2 = float(r_x2[k]) - cx2;
                    float dy2 = float(r_y2[k]) - cy2;
                    s_buf[i] = s4_pseudo_angle(dx2, dy2);
                    s_xy[i]  = (uint32_t(r_y2[k]) << 16u) | uint32_t(r_x2[k]);
                } else if (i < M) {
                    s_buf[i] = 1e30f;
                    s_xy[i]  = 0xFFFFFFFFu;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint32_t b = sg_id; b < num_b32; b += 8u) {
                uint32_t idx = (b << 5u) + lane_id;
                float    t   = s_buf[idx];
                uint32_t xy  = s_xy[idx];
                bool final_asc = ((b & 1u) == 0u);
                s4_simd_bitonic_sort32(t, xy, lane_id, final_asc);
                s_buf[idx] = t;
                s_xy[idx]  = xy;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint32_t half_M = M >> 1u;
        for (uint32_t k = 64u; k <= M; k <<= 1u) {
            for (uint32_t j = k >> 1u; j >= 32u; j >>= 1u) {
                uint32_t low_mask = j - 1u;
                for (uint32_t p = tid; p < half_M; p += 256u) {
                    uint32_t i0 = ((p & ~low_mask) << 1u) | (p & low_mask);
                    uint32_t i1 = i0 | j;
                    bool ascending = ((i0 & k) == 0u);
                    float t0 = s_buf[i0];
                    float t1 = s_buf[i1];
                    uint32_t xy0 = s_xy[i0];
                    uint32_t xy1 = s_xy[i1];
                    bool gt = (t0 > t1) || (t0 == t1 && xy0 > xy1);
                    bool lt = (t0 < t1) || (t0 == t1 && xy0 < xy1);
                    if (ascending ? gt : lt) {
                        s_buf[i0] = t1;
                        s_buf[i1] = t0;
                        s_xy[i0]  = xy1;
                        s_xy[i1]  = xy0;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Final j = 16, 8, 4, 2, 1 merge inside each 32-element SIMD block in registers!
            for (uint32_t b = sg_id; b < num_b32; b += 8u) {
                uint32_t base = b << 5u;
                bool asc = ((base & k) == 0u);
                float    t  = s_buf[base + lane_id];
                uint32_t xy = s_xy[base + lane_id];
                s4_simd_bitonic_merge32(t, xy, lane_id, asc);
                s_buf[base + lane_id] = t;
                s_xy[base + lane_id]  = xy;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        // Large cluster (span.count > 1024): exact bbox + 1024-bin order-independent centroids.
        uint32_t l_min_x = 0xFFFFFFFFu;
        uint32_t l_max_x = 0u;
        uint32_t l_min_y = 0xFFFFFFFFu;
        uint32_t l_max_y = 0u;

        for (uint32_t i = tid; i < span.count; i += 256u) {
            GpuEdgePoint ep = edge_points[sort_vals_a[span.start + i]];
            l_min_x = min(l_min_x, uint32_t(ep.x2));
            l_max_x = max(l_max_x, uint32_t(ep.x2));
            l_min_y = min(l_min_y, uint32_t(ep.y2));
            l_max_y = max(l_max_y, uint32_t(ep.y2));
        }

        const uint4 bb = s4_tg_bbox_u256(l_min_x, l_max_x, l_min_y, l_max_y, sg_id, lane_id, s_sg_u4, s_bbox_out);
        const uint32_t min_x2 = bb.x;
        const uint32_t max_x2 = bb.y;
        const uint32_t min_y2 = bb.z;
        const uint32_t max_y2 = bb.w;

        const float dx_bb = float(max_x2 - min_x2);
        const float dy_bb = float(max_y2 - min_y2);
        const float min_side_w = max(params.min_side_length, 2.0f);
        if (dx_bb < 4.0f || dy_bb < 4.0f || (dx_bb * dy_bb) < (3.8f * min_side_w * min_side_w)) {
            return;
        }

        const float cx2 = 0.5f * float(min_x2 + max_x2) + 0.05118f;
        const float cy2 = 0.5f * float(min_y2 + max_y2) - 0.028581f;
        cx_w = 0.25f * float(min_x2 + max_x2) + 0.5f;
        cy_w = 0.25f * float(min_y2 + max_y2) + 0.5f;

        threadgroup atomic_uint* s_bin_x = reinterpret_cast<threadgroup atomic_uint*>(s_xy);
        threadgroup atomic_uint* s_bin_y = reinterpret_cast<threadgroup atomic_uint*>(s_buf);
        threadgroup atomic_uint* s_bin_c = reinterpret_cast<threadgroup atomic_uint*>(s_raw_moments);

        for (uint32_t k = 0u; k < 4u; ++k) {
            uint32_t idx_b = tid + k * 256u;
            atomic_store_explicit(&s_bin_x[idx_b], 0u, memory_order_relaxed);
            atomic_store_explicit(&s_bin_y[idx_b], 0u, memory_order_relaxed);
            atomic_store_explicit(&s_bin_c[idx_b], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float local_dot = 0.0f;

        for (uint32_t i = tid; i < span.count; i += 256u) {
            GpuEdgePoint ep = edge_points[sort_vals_a[span.start + i]];
            float dx2 = float(ep.x2) - cx2;
            float dy2 = float(ep.y2) - cy2;
            local_dot += dx2 * float(ep.gx) + dy2 * float(ep.gy);

            float ang = atan2(dy2, dx2) + 3.14159265f;
            uint32_t bin = uint32_t(clamp(int(ang * (1024.0f / 6.28318531f)), 0, 1023));
            atomic_fetch_add_explicit(&s_bin_x[bin], uint32_t(ep.x2) - min_x2, memory_order_relaxed);
            atomic_fetch_add_explicit(&s_bin_y[bin], uint32_t(ep.y2) - min_y2, memory_order_relaxed);
            atomic_fetch_add_explicit(&s_bin_c[bin], 1u, memory_order_relaxed);
        }

        const float total_dot = s4_tg_sum_f256(local_dot, sg_id, lane_id, s_sg_f, s_dot_out);
        reversed_border = (total_dot < 0.0f);

        if (pol_mask != 0u && ((pol_mask & (reversed_border ? 2u : 1u)) == 0u)) {
            return;
        }

        uint32_t r_bin[4];
        uint32_t cnt = 0u;
        const uint32_t bin_base = tid * 4u;
        for (uint32_t r = 0u; r < 4u; ++r) {
            uint32_t bidx = bin_base + r;
            uint32_t bc = atomic_load_explicit(&s_bin_c[bidx], memory_order_relaxed);
            if (bc > 0u) {
                uint32_t sx = atomic_load_explicit(&s_bin_x[bidx], memory_order_relaxed);
                uint32_t sy = atomic_load_explicit(&s_bin_y[bidx], memory_order_relaxed);
                uint32_t mx2 = min_x2 + (sx + (bc >> 1u)) / bc;
                uint32_t my2 = min_y2 + (sy + (bc >> 1u)) / bc;
                r_bin[cnt++] = (my2 << 16u) | (mx2 & 0xFFFFu);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint32_t total_bins = 0u;
        uint32_t out_off = s4_tg_exclusive_scan_u256(
            cnt, sg_id, lane_id, s_sg_u, s_num_maxima, total_bins);
        for (uint32_t r = 0u; r < cnt; ++r) {
            s_xy[out_off + r] = r_bin[r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        N = total_bins;
    }

    const uint32_t ksz = min(20u, N / 12u);
    if (N < 12u || ksz < 2u || 2u * ksz >= N) {
        return;
    }

    // -------------------------------------------------------------------------
    // Phase 3: Fused 5-Way Centroid-Centered FP32 Cumulative Moments (2 barriers!)
    //          Uses exact 1-point prefix sums when N <= 256 (~75% of clusters ->
    //          O(1) 5-load query with zero loop), and 4-point blocked sums for N > 256.
    // -------------------------------------------------------------------------
    const bool exact_prefix = (N <= 256u);
    float b_mx = 0.0f, b_my = 0.0f, b_mxx = 0.0f, b_myy = 0.0f, b_mxy = 0.0f;
    if (exact_prefix) {
        if (tid < N) {
            uint32_t xy = s_xy[tid];
            float dx = (0.5f * float(xy & 0xFFFFu) + 0.5f) - cx_w;
            float dy = (0.5f * float(xy >> 16u)    + 0.5f) - cy_w;
            b_mx  = dx;
            b_my  = dy;
            b_mxx = dx * dx;
            b_myy = dy * dy;
            b_mxy = dx * dy;
        }
    } else {
        const uint32_t p_base = tid * 4u;
        if (p_base < N) {
            for (uint32_t r = 0u; r < 4u; ++r) {
                uint32_t pi = p_base + r;
                if (pi < N) {
                    uint32_t xy = s_xy[pi];
                    float dx = (0.5f * float(xy & 0xFFFFu) + 0.5f) - cx_w;
                    float dy = (0.5f * float(xy >> 16u)    + 0.5f) - cy_w;
                    b_mx  += dx;
                    b_my  += dy;
                    b_mxx += dx * dx;
                    b_myy += dy * dy;
                    b_mxy += dx * dy;
                }
            }
        }
    }

    const float i_mx  = simd_prefix_inclusive_sum(b_mx);
    const float i_my  = simd_prefix_inclusive_sum(b_my);
    const float i_mxx = simd_prefix_inclusive_sum(b_mxx);
    const float i_myy = simd_prefix_inclusive_sum(b_myy);
    const float i_mxy = simd_prefix_inclusive_sum(b_mxy);

    const float t_mx  = simd_sum(b_mx);
    const float t_my  = simd_sum(b_my);
    const float t_mxx = simd_sum(b_mxx);
    const float t_myy = simd_sum(b_myy);
    const float t_mxy = simd_sum(b_mxy);

    // 5 * 8 = 40 floats fit cleanly inside s_scratch[0..39] (224 B total)!
    if (lane_id == 0u) {
        s_sg_f[0u  + sg_id] = t_mx;
        s_sg_f[8u  + sg_id] = t_my;
        s_sg_f[16u + sg_id] = t_mxx;
        s_sg_f[24u + sg_id] = t_myy;
        s_sg_f[32u + sg_id] = t_mxy;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        const bool l8 = (lane_id < 8u);
        float ex0 = simd_prefix_exclusive_sum(l8 ? s_sg_f[0u  + lane_id] : 0.0f);
        float ex1 = simd_prefix_exclusive_sum(l8 ? s_sg_f[8u  + lane_id] : 0.0f);
        float ex2 = simd_prefix_exclusive_sum(l8 ? s_sg_f[16u + lane_id] : 0.0f);
        float ex3 = simd_prefix_exclusive_sum(l8 ? s_sg_f[24u + lane_id] : 0.0f);
        float ex4 = simd_prefix_exclusive_sum(l8 ? s_sg_f[32u + lane_id] : 0.0f);
        if (l8) {
            s_sg_f[0u  + lane_id] = ex0;
            s_sg_f[8u  + lane_id] = ex1;
            s_sg_f[16u + lane_id] = ex2;
            s_sg_f[24u + lane_id] = ex3;
            s_sg_f[32u + lane_id] = ex4;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    s_mx[tid]  = i_mx  + s_sg_f[0u  + sg_id];
    s_my[tid]  = i_my  + s_sg_f[8u  + sg_id];
    s_mxx[tid] = i_mxx + s_sg_f[16u + sg_id];
    s_myy[tid] = i_myy + s_sg_f[24u + sg_id];
    s_mxy[tid] = i_mxy + s_sg_f[32u + sg_id];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // -------------------------------------------------------------------------
    // Phase 4: Corner Error Curve, Fused Binomial Smoothing, Top-K Local Maxima
    // -------------------------------------------------------------------------
    const uint32_t k_iters = exact_prefix ? 1u : 4u;
    for (uint32_t k = 0u; k < k_iters; ++k) {
        uint32_t i = tid + k * 256u;
        if (i < N) {
            uint32_t i0 = (i + N - ksz) % N;
            uint32_t i1 = (i + ksz) % N;
            float err = 0.0f, mse = 0.0f;
            s4_fit_line(i0, i1, N, exact_prefix, cx_w, cy_w, s_xy, s_mx, s_my, s_mxx, s_myy, s_mxy,
                        false, err, mse);
            s_buf[i] = err;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Single-pass 5-tap binomial filter [1/16, 4/16, 6/16, 4/16, 1/16] — algebraically
    // identical to 2 passes of [0.25, 0.5, 0.25], cutting 2 barriers and 50% of SRAM traffic!
    float r_sm[4];
    for (uint32_t k = 0u; k < k_iters; ++k) {
        uint32_t i = tid + k * 256u;
        if (i < N) {
            uint32_t p1 = (i == 0u) ? (N - 1u) : (i - 1u);
            uint32_t p2 = (p1 == 0u) ? (N - 1u) : (p1 - 1u);
            uint32_t n1 = (i + 1u == N) ? 0u : (i + 1u);
            uint32_t n2 = (n1 + 1u == N) ? 0u : (n1 + 1u);
            r_sm[k] = 0.0625f * (s_buf[p2] + s_buf[n2]) +
                      0.25f   * (s_buf[p1] + s_buf[n1]) +
                      0.375f  *  s_buf[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint32_t k = 0u; k < k_iters; ++k) {
        uint32_t i = tid + k * 256u;
        if (i < N) {
            s_buf[i] = r_sm[k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Identify strict peaks AND 2-point symmetric plateau peaks (fixes 45-deg diamond
    // clusters where symmetric binning produces err[p] == err[p+1] > neighbors!).
    float    my_mv[4];
    uint32_t my_mi[4];
    uint32_t my_mc = 0u;
    for (uint32_t k = 0u; k < k_iters; ++k) {
        uint32_t i = tid + k * 256u;
        if (i < N) {
            uint32_t prev  = (i == 0u) ? (N - 1u) : (i - 1u);
            uint32_t next  = (i + 1u == N) ? 0u : (i + 1u);
            uint32_t next2 = (next + 1u == N) ? 0u : (next + 1u);
            float e = s_buf[i];
            bool is_max = (e > s_buf[prev] && e > s_buf[next]) ||
                          (e > s_buf[prev] && e == s_buf[next] && e > s_buf[next2]);
            if (is_max) {
                my_mv[my_mc] = e;
                my_mi[my_mc] = i;
                my_mc++;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Compact all local maxima (at most N/2 <= 512) into s_buf[0..511] (vals) and s_buf[512..1023] (idxs).
    // Replaces 10 serial TG argmax passes (30 barriers) with 1 scan + 1-SG top-K selection (2 barriers)!
    uint32_t total_max = 0u;
    const uint32_t max_off = s4_tg_exclusive_scan_u256(
        my_mc, sg_id, lane_id, s_sg_u, s_num_maxima, total_max);
    if (total_max < 4u) {
        return;
    }

    threadgroup float*    s_mval = s_buf;
    threadgroup uint32_t* s_midx = reinterpret_cast<threadgroup uint32_t*>(s_buf + 512);
    for (uint32_t c = 0u; c < my_mc; ++c) {
        uint32_t pos = max_off + c;
        if (pos < 512u) {
            s_mval[pos] = my_mv[c];
            s_midx[pos] = my_mi[c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t clamped_max = min(total_max, 512u);
    const uint32_t max_k = clamp(params.max_nmaxima, 4u, 10u);

    // Single SIMDgroup (sg_id == 0) selects top-K maxima with ZERO threadgroup barriers!
    if (sg_id == 0u) {
        uint32_t K_sel = min(clamped_max, max_k);
        if (clamped_max <= max_k) {
            if (lane_id < clamped_max) {
                s_maxima[lane_id] = uint16_t(s_midx[lane_id]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        } else if (clamped_max <= 32u) {
            // Register-only fast path: 1 peak per lane, zero SRAM traffic or barriers inside loop!
            float    bv = (lane_id < clamped_max) ? s_mval[lane_id] : -1.0f;
            uint32_t bi = (lane_id < clamped_max) ? s_midx[lane_id] : 0xFFFFFFFFu;
            for (uint32_t m = 0u; m < K_sel; ++m) {
                float gmax = simd_max(bv);
                uint32_t cand_i = (bv == gmax && bv >= 0.0f) ? bi : 0xFFFFFFFFu;
                uint32_t best_i = simd_min(cand_i);
                if (bi == best_i) {
                    bv = -1.0f;
                }
                if (lane_id == 0u) {
                    s_maxima[m] = uint16_t(best_i);
                }
            }
        } else {
            for (uint32_t m = 0u; m < K_sel; ++m) {
                float    bv = -1.0f;
                uint32_t bi = 0xFFFFFFFFu;
                uint32_t bj = 0xFFFFFFFFu;
                for (uint32_t j = lane_id; j < clamped_max; j += 32u) {
                    float v = s_mval[j];
                    if (v > bv) {
                        bv = v;
                        bi = s_midx[j];
                        bj = j;
                    }
                }
                float gmax = simd_max(bv);
                uint32_t cand_i = (bv == gmax && bv >= 0.0f) ? bi : 0xFFFFFFFFu;
                uint32_t best_i = simd_min(cand_i);
                if (bv == gmax && bi == best_i && bj < clamped_max) {
                    s_mval[bj] = -1.0f;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (lane_id == 0u) {
                    s_maxima[m] = uint16_t(best_i);
                }
            }
        }
        // Sort the K <= 10 corner maxima into ascending perimeter index order.
        if (lane_id == 0u) {
            for (uint32_t i = 1u; i < K_sel; ++i) {
                uint16_t key = s_maxima[i];
                int j = int(i) - 1;
                while (j >= 0 && s_maxima[j] > key) {
                    s_maxima[j + 1] = s_maxima[j];
                    j--;
                }
                s_maxima[j + 1] = key;
            }
            s_num_maxima = K_sel;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t K = s_num_maxima;
    if (K < 4u) {
        return;
    }

    // -------------------------------------------------------------------------
    // Phase 5a: Precompute ALL K*(K-1) <= 90 Directed Edge Fits ONCE in Parallel
    //           (Replaces 840 redundant line fits across 210 tuples -> 9.3x less ALU!)
    //           Reuses s_buf[0..299] (1,200 B).
    // -------------------------------------------------------------------------
    threadgroup float* s_pair_err = s_buf;
    threadgroup float* s_pair_nx  = s_buf + 100;
    threadgroup float* s_pair_ny  = s_buf + 200;

    const uint32_t KK = K * K;
    if (tid < KK) {
        uint32_t a = tid / K;
        uint32_t b = tid - a * K;
        if (a != b) {
            float e_err = 0.0f, e_mse = 0.0f;
            float4 line = s4_fit_line(
                uint32_t(s_maxima[a]), uint32_t(s_maxima[b]), N, exact_prefix, cx_w, cy_w,
                s_xy, s_mx, s_my, s_mxx, s_myy, s_mxy,
                true, e_err, e_mse);
            if (e_mse <= params.max_line_fit_mse && (line.z != 0.0f || line.w != 0.0f)) {
                s_pair_err[tid] = e_err;
                s_pair_nx[tid]  = line.z;
                s_pair_ny[tid]  = line.w;
            } else {
                s_pair_err[tid] = -1.0f;
            }
        } else {
            s_pair_err[tid] = -1.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // -------------------------------------------------------------------------
    // Phase 5b: Parallel C(K, 4) <= 210 Tuple Evaluation (4 table lookups + 4 dots!)
    // -------------------------------------------------------------------------
    const uint32_t total_tuples = (K * (K - 1u) * (K - 2u) * (K - 3u)) / 24u;
    float my_err = 1e30f;

    if (tid < total_tuples) {
        uint32_t m0, m1, m2, m3;
        s4_decode_comb4(tid, K, m0, m1, m2, m3);

        uint32_t e0 = m0 * K + m1;
        uint32_t e1 = m1 * K + m2;
        uint32_t e2 = m2 * K + m3;
        uint32_t e3 = m3 * K + m0;

        float r0 = s_pair_err[e0];
        float r1 = s_pair_err[e1];
        float r2 = s_pair_err[e2];
        float r3 = s_pair_err[e3];

        if (r0 >= 0.0f && r1 >= 0.0f && r2 >= 0.0f && r3 >= 0.0f) {
            float nx0 = s_pair_nx[e0], ny0 = s_pair_ny[e0];
            float nx1 = s_pair_nx[e1], ny1 = s_pair_ny[e1];
            float nx2 = s_pair_nx[e2], ny2 = s_pair_ny[e2];
            float nx3 = s_pair_nx[e3], ny3 = s_pair_ny[e3];

            float max_c = params.cos_critical_rad;
            if (fabs(nx0 * nx1 + ny0 * ny1) <= max_c &&
                fabs(nx1 * nx2 + ny1 * ny2) <= max_c &&
                fabs(nx2 * nx3 + ny2 * ny3) <= max_c &&
                fabs(nx3 * nx0 + ny3 * ny0) <= max_c) {
                float err_sum = r0 + r1 + r2 + r3;
                if ((err_sum / float(N)) < params.max_line_fit_mse) {
                    my_err = err_sum;
                }
            }
        }
    }

    // 256-thread argmin reduction to find the globally optimal 4-corner tuple.
    float sg_min_e = simd_min(my_err);
    uint32_t cand_t = (my_err == sg_min_e && my_err < 1e29f) ? tid : 0xFFFFFFFFu;
    uint32_t sg_best_t = simd_min(cand_t);
    if (lane_id == 0u) {
        s_sg_f[sg_id] = sg_min_e;
        s_sg_u[sg_id] = sg_best_t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id != 0u) {
        return;
    }

    float x = (lane_id < 8u) ? s_sg_f[lane_id] : 1e30f;
    uint32_t xt = (lane_id < 8u) ? s_sg_u[lane_id] : 0xFFFFFFFFu;
    float g_min_e = simd_min(x);
    uint32_t g_cand = (x == g_min_e && g_min_e < 1e29f) ? xt : 0xFFFFFFFFu;
    uint32_t best_tid = simd_min(g_cand);

    if (g_min_e >= 1e29f || best_tid >= total_tuples) {
        return;
    }

    // -------------------------------------------------------------------------
    // Phase 6: Parallel 4-Lane Winning Line Refit, Intersection & Validation
    //          (Zero extra TG barriers — all in SIMDgroup 0 registers!)
    // -------------------------------------------------------------------------
    uint32_t bm0, bm1, bm2, bm3;
    s4_decode_comb4(best_tid, K, bm0, bm1, bm2, bm3);
    uint32_t bidx[4] = {
        uint32_t(s_maxima[bm0]),
        uint32_t(s_maxima[bm1]),
        uint32_t(s_maxima[bm2]),
        uint32_t(s_maxima[bm3])
    };

    float4 le = float4(0.0f);
    if (lane_id < 4u) {
        float dummy_e = 0.0f, dummy_m = 0.0f;
        le = s4_fit_line(
            bidx[lane_id], bidx[(lane_id + 1u) & 3u], N, exact_prefix, cx_w, cy_w,
            s_xy, s_mx, s_my, s_mxx, s_myy, s_mxy,
            true, dummy_e, dummy_m);
    }

    const uint16_t next_lane = uint16_t((lane_id + 1u) & 3u);
    const float4 len = float4(
        simd_shuffle(le.x, next_lane),
        simd_shuffle(le.y, next_lane),
        simd_shuffle(le.z, next_lane),
        simd_shuffle(le.w, next_lane));

    float my_px = 0.0f;
    float my_py = 0.0f;
    bool lane_ok = true;

    if (lane_id < 4u) {
        float A00 =  le.w;
        float A01 = -len.w;
        float A10 = -le.z;
        float A11 =  len.z;
        float B0  =  len.x - le.x;
        float B1  =  len.y - le.y;
        float det = A00 * A11 - A10 * A01;
        if (fabs(det) < 1e-3f) {
            lane_ok = false;
        } else {
            float L0 = (A11 * B0 - A01 * B1) / det;
            my_px = le.x + L0 * A00;
            my_py = le.y + L0 * A10;
            if (!isfinite(my_px) || !isfinite(my_py)) {
                lane_ok = false;
            }
        }
    }

    const float px1 = simd_shuffle(my_px, next_lane);
    const float py1 = simd_shuffle(my_py, next_lane);
    const float px2 = simd_shuffle(my_px, uint16_t((lane_id + 2u) & 3u));
    const float py2 = simd_shuffle(my_py, uint16_t((lane_id + 2u) & 3u));

    const float min_side_sq = params.min_side_length * params.min_side_length;
    float shoelace = 0.0f;

    if (lane_id < 4u && lane_ok) {
        float dx1 = px1 - my_px;
        float dy1 = py1 - my_py;
        float dx2 = px2 - px1;
        float dy2 = py2 - py1;
        float len1_sq = dx1 * dx1 + dy1 * dy1;
        float len2_sq = dx2 * dx2 + dy2 * dy2;
        float cross = dx1 * dy2 - dy1 * dx2;
        if (len1_sq < min_side_sq || len2_sq < min_side_sq || cross <= 0.0f) {
            lane_ok = false;
        } else {
            float cos_dtheta = (dx1 * dx2 + dy1 * dy2) * rsqrt(len1_sq * len2_sq);
            if (fabs(cos_dtheta) > params.cos_critical_rad) {
                lane_ok = false;
            }
        }
        shoelace = 0.5f * (my_px * py1 - my_py * px1);
    }

    const bool all_ok = simd_all(lane_ok);
    const float area_work = simd_sum(shoelace);

    const float c0x = simd_shuffle(my_px, 0u);
    const float c0y = simd_shuffle(my_py, 0u);
    const float c1x = simd_shuffle(my_px, 1u);
    const float c1y = simd_shuffle(my_py, 1u);
    const float c2x = simd_shuffle(my_px, 2u);
    const float c2y = simd_shuffle(my_py, 2u);
    const float c3x = simd_shuffle(my_px, 3u);
    const float c3y = simd_shuffle(my_py, 3u);

    if (lane_id != 0u || !all_ok || area_work < 0.95f * min_side_sq) {
        return;
    }

    // Scale working corner-origin coordinates to full-resolution pixel coordinates:
    // x_work = 0.5 * x2 + 0.5 -> x_full = x_work * quad_decimate (matches apriltag.c L1143).
    const float scale = params.quad_decimate;
    device atomic_uint* a_cnt = reinterpret_cast<device atomic_uint*>(&counters->candidate_quad_count);
    uint32_t qidx = atomic_fetch_add_explicit(a_cnt, 1u, memory_order_relaxed);
    if (qidx < params.max_quads) {
        GpuCandidateQuad q;
        q.corners[0]  = c0x * scale;
        q.corners[1]  = c0y * scale;
        q.corners[2]  = c1x * scale;
        q.corners[3]  = c1y * scale;
        q.corners[4]  = c2x * scale;
        q.corners[5]  = c2y * scale;
        q.corners[6]  = c3x * scale;
        q.corners[7]  = c3y * scale;
        q.area        = area_work * scale * scale;
        q.line_mse    = g_min_e / float(N);
        q.cluster_idx = tgid;
        q.flags       = GPU_APRILTAG_FLAG_VALID | (reversed_border ? GPU_APRILTAG_FLAG_REVERSED_BORDER : 0u);
        for (uint32_t c = 0u; c < 12u; ++c) {
            q.corner_cov[c] = 0.0f;
        }
        candidate_quads[qidx] = q;
    } else {
        device atomic_uint* a_ovf = reinterpret_cast<device atomic_uint*>(&counters->overflow_flags);
        atomic_fetch_or_explicit(a_ovf, GPU_APRILTAG_OVERFLOW_QUADS, memory_order_relaxed);
    }
}

// =============================================================================
// 4b. write_quads_indirect_args
// Dispatch: Direct (1, 1, 1), TG = (1, 1, 1)
// =============================================================================
kernel void write_quads_indirect_args(
    constant GpuFrameParams&       params        [[buffer(0)]],
    device GpuPipelineCounters*    counters      [[buffer(1)]],
    device GpuIndirectArgTable*    indirect_args [[buffer(2)]],
    uint                           tid           [[thread_position_in_grid]]) {

    if (tid != 0u) {
        return;
    }

    uint32_t quad_count = counters->candidate_quad_count;
    if (quad_count > params.max_quads) {
        quad_count = params.max_quads;
        counters->candidate_quad_count = quad_count;
        counters->overflow_flags |= GPU_APRILTAG_OVERFLOW_QUADS;
    }

    indirect_args->quads_tg.threadgroups_x = quad_count;
    indirect_args->quads_tg.threadgroups_y = 1u;
    indirect_args->quads_tg.threadgroups_z = 1u;
}
