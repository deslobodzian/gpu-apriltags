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

// 256-thread (8 SIMD groups) inclusive prefix sum for float in threadgroup SRAM.
static inline float s4_tg_inclusive_scan_f256(
    float val,
    uint32_t sg_id,
    uint32_t lane_id,
    threadgroup float* s_sg) {

    float lane_incl = simd_prefix_inclusive_sum(val);
    float sg_tot = simd_sum(val);
    if (lane_id == 0u) {
        s_sg[sg_id] = sg_tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float x = (lane_id < 8u) ? s_sg[lane_id] : 0.0f;
        float x_excl = simd_prefix_exclusive_sum(x);
        if (lane_id < 8u) {
            s_sg[lane_id] = x_excl;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float out = lane_incl + s_sg[sg_id];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out;
}

// 256-thread float sum reduction.
static inline float s4_tg_sum_f256(
    float val,
    uint32_t sg_id,
    uint32_t lane_id,
    threadgroup float* s_sg) {

    float sg_s = simd_sum(val);
    if (lane_id == 0u) {
        s_sg[sg_id] = sg_s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float x = (lane_id < 8u) ? s_sg[lane_id] : 0.0f;
        float tot = simd_sum(x);
        if (lane_id == 0u) {
            s_sg[0] = tot;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float out = s_sg[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out;
}

// 256-thread uint32 min reduction.
static inline uint32_t s4_tg_min_u256(
    uint32_t val,
    uint32_t sg_id,
    uint32_t lane_id,
    threadgroup uint32_t* s_sg) {

    uint32_t sg_m = simd_min(val);
    if (lane_id == 0u) {
        s_sg[sg_id] = sg_m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        uint32_t x = (lane_id < 8u) ? s_sg[lane_id] : 0xFFFFFFFFu;
        uint32_t m = simd_min(x);
        if (lane_id == 0u) {
            s_sg[0] = m;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint32_t out = s_sg[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out;
}

// 256-thread uint32 max reduction.
static inline uint32_t s4_tg_max_u256(
    uint32_t val,
    uint32_t sg_id,
    uint32_t lane_id,
    threadgroup uint32_t* s_sg) {

    uint32_t sg_m = simd_max(val);
    if (lane_id == 0u) {
        s_sg[sg_id] = sg_m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        uint32_t x = (lane_id < 8u) ? s_sg[lane_id] : 0u;
        uint32_t m = simd_max(x);
        if (lane_id == 0u) {
            s_sg[0] = m;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint32_t out = s_sg[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out;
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

// Exact O(1) query of centroid-centered cumulative moments [0..idx] inclusive
// from 4-point blocked prefix sums + packed s_xy SRAM.
static inline void s4_query_prefix(
    uint32_t                    idx,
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
        s4_query_prefix(i1, cx_w, cy_w, s_xy, s_mx, s_my, s_mxx, s_myy, s_mxy,
                        Mx, My, Mxx, Myy, Mxy);
        if (i0 > 0u) {
            float ax, ay, axx, ayy, axy;
            s4_query_prefix(i0 - 1u, cx_w, cy_w, s_xy, s_mx, s_my, s_mxx, s_myy, s_mxy,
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
        float tx, ty, txx, tyy, txy;
        uint32_t last_b = (N - 1u) >> 2u;
        tx  = s_mx[last_b];
        ty  = s_my[last_b];
        txx = s_mxx[last_b];
        tyy = s_myy[last_b];
        txy = s_mxy[last_b];

        float ax, ay, axx, ayy, axy;
        s4_query_prefix(i0 - 1u, cx_w, cy_w, s_xy, s_mx, s_my, s_mxx, s_myy, s_mxy,
                        ax, ay, axx, ayy, axy);

        float bx, by, bxx, byy, bxy;
        s4_query_prefix(i1, cx_w, cy_w, s_xy, s_mx, s_my, s_mxx, s_myy, s_mxy,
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
    //   s_buf[1024] : 4,096 B  reused: Phase 2 pseudo-angle -> Phase 5 corner error
    //   s_mx..mxy   : 5,120 B  5 * 256 * 4 B blocked cumulative FP32 moments
    //   scratch     :   256 B  reductions + top-K maxima indices
    // =========================================================================
    threadgroup uint32_t s_xy[1024];
    threadgroup float    s_buf[1024];
    threadgroup uint32_t s_raw_moments[5 * 256];
    threadgroup float*   s_mx  = reinterpret_cast<threadgroup float*>(s_raw_moments + 0);
    threadgroup float*   s_my  = reinterpret_cast<threadgroup float*>(s_raw_moments + 256);
    threadgroup float*   s_mxx = reinterpret_cast<threadgroup float*>(s_raw_moments + 512);
    threadgroup float*   s_myy = reinterpret_cast<threadgroup float*>(s_raw_moments + 768);
    threadgroup float*   s_mxy = reinterpret_cast<threadgroup float*>(s_raw_moments + 1024);

    threadgroup float    s_sg_f[8];
    threadgroup uint32_t s_sg_u[8];
    threadgroup uint16_t s_maxima[16];
    threadgroup uint32_t s_num_maxima;
    threadgroup float4   s_best_lines[4];

    // -------------------------------------------------------------------------
    // Phase 1 & 2: Order-Independent BBox, Polarity, & Bit-Exact Angular Ordering
    //   - span.count <= 1024: exact load + bitonic sort with (theta, xy) tie-break
    //   - span.count >  1024: exact full-cluster bbox + 1024-bin atomic_min angular
    //     bucketing + compaction (100% order-independent, skips bitonic sort!)
    // -------------------------------------------------------------------------
    uint32_t N = 0u;
    float cx_w = 0.0f;
    float cy_w = 0.0f;
    bool reversed_border = false;

    if (span.count <= uint32_t(GPU_APRILTAG_MAX_CLUSTER_POINTS)) {
        N = span.count;
        uint32_t M = 1u;
        while (M < N) {
            M <<= 1u;
        }

        uint16_t r_x2[4];
        uint16_t r_y2[4];
        int8_t   r_gx[4];
        int8_t   r_gy[4];

        uint32_t l_min_x = 0xFFFFFFFFu;
        uint32_t l_max_x = 0u;
        uint32_t l_min_y = 0xFFFFFFFFu;
        uint32_t l_max_y = 0u;

        for (uint32_t k = 0u; k < 4u; ++k) {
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

        const uint32_t min_x2 = s4_tg_min_u256(l_min_x, sg_id, lane_id, s_sg_u);
        const uint32_t max_x2 = s4_tg_max_u256(l_max_x, sg_id, lane_id, s_sg_u);
        const uint32_t min_y2 = s4_tg_min_u256(l_min_y, sg_id, lane_id, s_sg_u);
        const uint32_t max_y2 = s4_tg_max_u256(l_max_y, sg_id, lane_id, s_sg_u);

        const float dx_bb = float(max_x2 - min_x2);
        const float dy_bb = float(max_y2 - min_y2);
        const float min_side_w = max(params.min_side_length, 2.0f);
        if (dx_bb < 4.0f || dy_bb < 4.0f || (dx_bb * dy_bb) < (min_side_w * min_side_w)) {
            return;
        }

        const float cx2 = 0.5f * float(min_x2 + max_x2) + 0.05118f;
        const float cy2 = 0.5f * float(min_y2 + max_y2) - 0.028581f;
        cx_w = 0.25f * float(min_x2 + max_x2) + 0.5f;
        cy_w = 0.25f * float(min_y2 + max_y2) + 0.5f;

        float local_dot = 0.0f;
        for (uint32_t k = 0u; k < 4u; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < N) {
                float dx2 = float(r_x2[k]) - cx2;
                float dy2 = float(r_y2[k]) - cy2;
                local_dot += dx2 * float(r_gx[k]) + dy2 * float(r_gy[k]);
                s_buf[i] = s4_pseudo_angle(dx2, dy2);
                s_xy[i]  = (uint32_t(r_y2[k]) << 16u) | uint32_t(r_x2[k]);
            } else if (i < M) {
                s_buf[i] = 1e30f;
                s_xy[i]  = 0xFFFFFFFFu;
            }
        }

        const float total_dot = s4_tg_sum_f256(local_dot, sg_id, lane_id, s_sg_f);
        reversed_border = (total_dot < 0.0f);

        // Parallel Bitonic Sort with deterministic (theta, xy) tie-breaking.
        const uint32_t half_M = M >> 1u;
        for (uint32_t k = 2u; k <= M; k <<= 1u) {
            for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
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
        }
    } else {
        // Large cluster (span.count > 1024): scan all points for exact bbox, then
        // bucket into 1024 uniform angular bins with commutative atomic_min.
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

        const uint32_t min_x2 = s4_tg_min_u256(l_min_x, sg_id, lane_id, s_sg_u);
        const uint32_t max_x2 = s4_tg_max_u256(l_max_x, sg_id, lane_id, s_sg_u);
        const uint32_t min_y2 = s4_tg_min_u256(l_min_y, sg_id, lane_id, s_sg_u);
        const uint32_t max_y2 = s4_tg_max_u256(l_max_y, sg_id, lane_id, s_sg_u);

        const float dx_bb = float(max_x2 - min_x2);
        const float dy_bb = float(max_y2 - min_y2);
        const float min_side_w = max(params.min_side_length, 2.0f);
        if (dx_bb < 4.0f || dy_bb < 4.0f || (dx_bb * dy_bb) < (min_side_w * min_side_w)) {
            return;
        }

        const float cx2 = 0.5f * float(min_x2 + max_x2) + 0.05118f;
        const float cy2 = 0.5f * float(min_y2 + max_y2) - 0.028581f;
        cx_w = 0.25f * float(min_x2 + max_x2) + 0.5f;
        cy_w = 0.25f * float(min_y2 + max_y2) + 0.5f;

        // Large cluster (span.count > 1024): accumulate exact order-independent per-bin
        // centroids (sum_dx2, sum_dy2, count) into 1024 uniform angular bins — zero top-left bias!
        // Reuses s_xy (sum_dx2), s_buf (sum_dy2), and s_raw_moments[0..1023] (count) in Phase 1/2.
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

            // atan2(dy2, dx2) + pi spans [0, 2*pi] from West -> North -> East -> South -> West
            // (exact same positive y-down cross-product winding as s4_pseudo_angle).
            float ang = atan2(dy2, dx2) + 3.14159265f;
            uint32_t bin = uint32_t(clamp(int(ang * (1024.0f / 6.28318531f)), 0, 1023));
            atomic_fetch_add_explicit(&s_bin_x[bin], uint32_t(ep.x2) - min_x2, memory_order_relaxed);
            atomic_fetch_add_explicit(&s_bin_y[bin], uint32_t(ep.y2) - min_y2, memory_order_relaxed);
            atomic_fetch_add_explicit(&s_bin_c[bin], 1u, memory_order_relaxed);
        }

        const float total_dot = s4_tg_sum_f256(local_dot, sg_id, lane_id, s_sg_f);
        reversed_border = (total_dot < 0.0f);

        // Compact non-empty bins in strictly ascending angular bin order (4 contiguous bins/thread),
        // storing rounded unbiased per-bin centroid (mean_y2 << 16) | mean_x2.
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
    // Phase 3: Centroid-Centered FP32 Blocked Cumulative Moments (4 pts/block)
    // -------------------------------------------------------------------------
    float b_mx = 0.0f, b_my = 0.0f, b_mxx = 0.0f, b_myy = 0.0f, b_mxy = 0.0f;
    const uint32_t p_base = tid * 4u;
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

    s_mx[tid]  = s4_tg_inclusive_scan_f256(b_mx,  sg_id, lane_id, s_sg_f);
    s_my[tid]  = s4_tg_inclusive_scan_f256(b_my,  sg_id, lane_id, s_sg_f);
    s_mxx[tid] = s4_tg_inclusive_scan_f256(b_mxx, sg_id, lane_id, s_sg_f);
    s_myy[tid] = s4_tg_inclusive_scan_f256(b_myy, sg_id, lane_id, s_sg_f);
    s_mxy[tid] = s4_tg_inclusive_scan_f256(b_mxy, sg_id, lane_id, s_sg_f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // -------------------------------------------------------------------------
    // Phase 4: Corner Error Curve, [0.25, 0.5, 0.25] Smoothing, Top-K Local Maxima
    // -------------------------------------------------------------------------
    for (uint32_t k = 0u; k < 4u; ++k) {
        uint32_t i = tid + k * 256u;
        if (i < N) {
            uint32_t i0 = (i + N - ksz) % N;
            uint32_t i1 = (i + ksz) % N;
            float err = 0.0f, mse = 0.0f;
            s4_fit_line(i0, i1, N, cx_w, cy_w, s_xy, s_mx, s_my, s_mxx, s_myy, s_mxy,
                        false, err, mse);
            s_buf[i] = err;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Two passes of [0.25, 0.5, 0.25] smoothing (binomial sigma = 1.0 matching AprilTag 3)
    float r_sm[4];
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        for (uint32_t k = 0u; k < 4u; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < N) {
                uint32_t prev = (i == 0u) ? (N - 1u) : (i - 1u);
                uint32_t next = (i + 1u == N) ? 0u : (i + 1u);
                r_sm[k] = 0.25f * s_buf[prev] + 0.5f * s_buf[i] + 0.25f * s_buf[next];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint32_t k = 0u; k < 4u; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < N) {
                s_buf[i] = r_sm[k];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Identify strict local maxima into registers.
    float r_max_val[4];
    for (uint32_t k = 0u; k < 4u; ++k) {
        uint32_t i = tid + k * 256u;
        if (i < N) {
            uint32_t prev = (i == 0u) ? (N - 1u) : (i - 1u);
            uint32_t next = (i + 1u == N) ? 0u : (i + 1u);
            float e = s_buf[i];
            r_max_val[k] = (e > s_buf[prev] && e > s_buf[next]) ? e : -1.0f;
        } else {
            r_max_val[k] = -1.0f;
        }
    }

    // Parallel top-K argmax selection (K <= min(max_nmaxima, 10)).
    const uint32_t max_k = clamp(params.max_nmaxima, 4u, 10u);
    if (tid == 0u) {
        s_num_maxima = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t m = 0u; m < max_k; ++m) {
        float best_v = -1.0f;
        uint32_t best_i = 0xFFFFFFFFu;
        uint32_t best_k = 4u;
        for (uint32_t k = 0u; k < 4u; ++k) {
            if (r_max_val[k] > best_v) {
                best_v = r_max_val[k];
                best_i = tid + k * 256u;
                best_k = k;
            }
        }

        // SIMD-group max reduction
        float sg_max_v = simd_max(best_v);
        uint32_t cand_i = (best_v == sg_max_v && best_v >= 0.0f) ? best_i : 0xFFFFFFFFu;
        uint32_t sg_best_i = simd_min(cand_i);
        if (lane_id == 0u) {
            s_sg_f[sg_id] = sg_max_v;
            s_sg_u[sg_id] = sg_best_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id == 0u) {
            float x = (lane_id < 8u) ? s_sg_f[lane_id] : -1.0f;
            uint32_t xi = (lane_id < 8u) ? s_sg_u[lane_id] : 0xFFFFFFFFu;
            float g_max_v = simd_max(x);
            uint32_t g_cand = (x == g_max_v && g_max_v >= 0.0f) ? xi : 0xFFFFFFFFu;
            uint32_t g_best_i = simd_min(g_cand);
            if (lane_id == 0u) {
                s_sg_f[0] = g_max_v;
                s_sg_u[0] = g_best_i;
                if (g_max_v >= 0.0f && g_best_i < N) {
                    s_maxima[m] = uint16_t(g_best_i);
                    s_num_maxima = m + 1u;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (s_sg_f[0] < 0.0f) {
            break;
        }
        if (best_k < 4u && best_i == s_sg_u[0]) {
            r_max_val[best_k] = -1.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint32_t K = s_num_maxima;
    if (K < 4u) {
        return;
    }

    // Sort the K <= 10 corner maxima into ascending perimeter index order.
    if (tid == 0u) {
        for (uint32_t i = 1u; i < K; ++i) {
            uint16_t key = s_maxima[i];
            int j = int(i) - 1;
            while (j >= 0 && s_maxima[j] > key) {
                s_maxima[j + 1] = s_maxima[j];
                j--;
            }
            s_maxima[j + 1] = key;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // -------------------------------------------------------------------------
    // Phase 5: Parallel C(K, 4) <= 210 Tuple Evaluation (1 thread per tuple)
    // -------------------------------------------------------------------------
    const uint32_t total_tuples = (K * (K - 1u) * (K - 2u) * (K - 3u)) / 24u;
    float my_err = 1e30f;
    float4 my_lines[4];

    if (tid < total_tuples) {
        uint32_t m0, m1, m2, m3;
        s4_decode_comb4(tid, K, m0, m1, m2, m3);

        uint32_t idx[4] = {
            uint32_t(s_maxima[m0]),
            uint32_t(s_maxima[m1]),
            uint32_t(s_maxima[m2]),
            uint32_t(s_maxima[m3])
        };

        float err_sum = 0.0f;
        bool ok = true;

        for (uint32_t e = 0u; e < 4u; ++e) {
            float e_err = 0.0f, e_mse = 0.0f;
            my_lines[e] = s4_fit_line(
                idx[e], idx[(e + 1u) & 3u], N, cx_w, cy_w,
                s_xy, s_mx, s_my, s_mxx, s_myy, s_mxy,
                true, e_err, e_mse);
            if (e_mse > params.max_line_fit_mse ||
                (my_lines[e].z == 0.0f && my_lines[e].w == 0.0f)) {
                ok = false;
                break;
            }
            err_sum += e_err;
        }

        if (ok) {
            // Check all 4 adjacent edge normal angles against cos_critical_rad.
            for (uint32_t e = 0u; e < 4u; ++e) {
                uint32_t en = (e + 1u) & 3u;
                float d = my_lines[e].z * my_lines[en].z + my_lines[e].w * my_lines[en].w;
                if (fabs(d) > params.cos_critical_rad) {
                    ok = false;
                    break;
                }
            }
        }

        if (ok && (err_sum / float(N)) < params.max_line_fit_mse) {
            my_err = err_sum;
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

    if (sg_id == 0u) {
        float x = (lane_id < 8u) ? s_sg_f[lane_id] : 1e30f;
        uint32_t xt = (lane_id < 8u) ? s_sg_u[lane_id] : 0xFFFFFFFFu;
        float g_min_e = simd_min(x);
        uint32_t g_cand = (x == g_min_e && g_min_e < 1e29f) ? xt : 0xFFFFFFFFu;
        uint32_t g_best_t = simd_min(g_cand);
        if (lane_id == 0u) {
            s_sg_f[0] = g_min_e;
            s_sg_u[0] = g_best_t;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float best_err = s_sg_f[0];
    const uint32_t best_tid = s_sg_u[0];
    if (best_err >= 1e29f || best_tid >= total_tuples) {
        return;
    }

    // -------------------------------------------------------------------------
    // Phase 6: Parallel 4-Line Intersection, Geometric Validation, Scaling & Append
    // Winning thread publishes its already-fitted 4 lines (zero re-fitting!),
    // then lanes 0..3 of SIMDgroup 0 intersect & validate all 4 corners in parallel.
    // -------------------------------------------------------------------------
    if (tid == best_tid) {
        s_best_lines[0] = my_lines[0];
        s_best_lines[1] = my_lines[1];
        s_best_lines[2] = my_lines[2];
        s_best_lines[3] = my_lines[3];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id != 0u) {
        return;
    }

    float my_px = 0.0f;
    float my_py = 0.0f;
    bool lane_ok = true;

    if (lane_id < 4u) {
        uint32_t e  = lane_id;
        uint32_t en = (e + 1u) & 3u;
        float4 le  = s_best_lines[e];
        float4 len = s_best_lines[en];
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

    const float px1 = simd_shuffle(my_px, uint16_t((lane_id + 1u) & 3u));
    const float py1 = simd_shuffle(my_py, uint16_t((lane_id + 1u) & 3u));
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
        q.line_mse    = best_err / float(N);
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
