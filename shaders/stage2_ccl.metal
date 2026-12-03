// =============================================================================
// Stage 2: Two-Level GPU Union-Find Connected Components & Blob Compaction
// =============================================================================
// Concatenated after `include/gpu_apriltags/gpu_types.h` into a single MSL 3.2 library.
// All file-local helpers are `static inline` with `s2_` prefix.
// Kernel signatures and buffer bindings strictly follow `docs/kernel_abi.md`.
//
// Connectivity rules (exact AprilTag 3 semantics):
//   - White (255): 8-connectivity
//   - Black (0):   4-connectivity
//   - Uncertain (127): ignored (uf_parent = GPU_APRILTAG_INVALID_PIXEL)

// 32-lane SIMD ballot bitmask extraction (Apple Silicon SIMD width = 32).
static inline uint32_t s2_simd_ballot_u32(bool pred) {
    return uint32_t(simd_vote::vote_t(simd_ballot(pred)));
}

// Lock-free find with safe CAS path halving in threadgroup SRAM.
// Monotonicity invariant: 0 <= parent[x] <= x, strictly decreasing on every write.
static inline uint32_t s2_tg_find(threadgroup atomic_uint* parent, uint32_t x) {
    uint32_t p = atomic_load_explicit(&parent[x], memory_order_relaxed);
    while (p != x) {
        uint32_t gp = atomic_load_explicit(&parent[p], memory_order_relaxed);
        if (gp != p) {
            uint32_t expected = p;
            atomic_compare_exchange_weak_explicit(
                &parent[x], &expected, gp,
                memory_order_relaxed, memory_order_relaxed);
        }
        x = p;
        p = gp;
    }
    return x;
}

// Lock-free canonical-min union in threadgroup SRAM (wait-free progress: max(ra, rb)
// strictly decreases on every contention retry).
static inline void s2_tg_union(threadgroup atomic_uint* parent, uint32_t a, uint32_t b) {
    while (true) {
        uint32_t ra = s2_tg_find(parent, a);
        uint32_t rb = s2_tg_find(parent, b);
        if (ra == rb) {
            return;
        }
        uint32_t lo = min(ra, rb);
        uint32_t hi = max(ra, rb);
        uint32_t old = atomic_fetch_min_explicit(&parent[hi], lo, memory_order_relaxed);
        if (old == hi) {
            return;
        }
        a = lo;
        b = old;
    }
}

// Lock-free find with safe CAS path halving in device memory.
static inline uint32_t s2_global_find(device atomic_uint* parent, uint32_t x) {
    uint32_t p = atomic_load_explicit(&parent[x], memory_order_relaxed);
    while (p != x) {
        uint32_t gp = atomic_load_explicit(&parent[p], memory_order_relaxed);
        if (gp != p) {
            uint32_t expected = p;
            atomic_compare_exchange_weak_explicit(
                &parent[x], &expected, gp,
                memory_order_relaxed, memory_order_relaxed);
        }
        x = p;
        p = gp;
    }
    return x;
}

// Lock-free canonical-min union in device memory (exact race-free GPU UF).
static inline void s2_global_union(device atomic_uint* parent, uint32_t a, uint32_t b) {
    while (true) {
        uint32_t ra = s2_global_find(parent, a);
        uint32_t rb = s2_global_find(parent, b);
        if (ra == rb) {
            return;
        }
        uint32_t lo = min(ra, rb);
        uint32_t hi = max(ra, rb);
        uint32_t old = atomic_fetch_min_explicit(&parent[hi], lo, memory_order_relaxed);
        if (old == hi) {
            return;
        }
        a = lo;
        b = old;
    }
}

// =============================================================================
// 2a. ccl_tile_local_uf
// Dispatch: Indirect (indirect_args, offset 0 = active_tiles_tg), TG = (16, 16, 1)
//
// Threadgroup SRAM:
//   s_val[16][16] =  256 B
//   s_parent[256] = 1024 B (atomic_uint)
//   Total         = 1280 B
// =============================================================================
kernel void ccl_tile_local_uf(
    constant GpuFrameParams&  params           [[buffer(0)]],
    device const uint8_t*     thresh_img       [[buffer(1)]],
    device const GpuRoiTile*  active_tile_list [[buffer(2)]],
    device uint32_t*          uf_parent        [[buffer(3)]],
    device uint32_t*          uf_size          [[buffer(4)]],
    device uint16_t*          root_to_blob     [[buffer(5)]],
    uint2                     lid              [[thread_position_in_threadgroup]],
    uint2                     tgid             [[threadgroup_position_in_grid]],
    uint                      lane_id          [[thread_index_in_simdgroup]]) {

    if (params.work_width == 0u || params.work_height == 0u) {
        return;
    }

    threadgroup uint8_t     s_val[16][16];
    threadgroup atomic_uint s_parent[256];

    const GpuRoiTile tile = active_tile_list[tgid.x];
    const int ox = int(tile.tile_x) * int(GPU_APRILTAG_ROI_TILE_SIZE);
    const int oy = int(tile.tile_y) * int(GPU_APRILTAG_ROI_TILE_SIZE);
    const int gx = ox + int(lid.x);
    const int gy = oy + int(lid.y);
    const bool in_bounds = (gx < int(params.work_width) && gy < int(params.work_height));
    const uint32_t gidx = in_bounds ? (uint32_t(gy) * params.work_width + uint32_t(gx)) : 0u;
    const uint32_t lidx = lid.y * 16u + lid.x;

    uint8_t v = 127u;
    if (in_bounds) {
        v = thresh_img[gidx];
    }
    s_val[lid.y][lid.x] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Zero-atomic horizontal run-length union within each 16-pixel row via SIMD ballot + clz.
    // On Apple Silicon (SIMD width = 32), each SIMD group spans 2 rows of 16 pixels.
    const uint32_t lx = lid.x;
    const uint32_t ly = lid.y;
    const uint8_t v_l = (lx > 0u) ? s_val[ly][lx - 1u] : 127u;
    const bool run_start = (lx == 0u) || (v != v_l);
    const uint32_t starts_mask = s2_simd_ballot_u32(run_start);
    const uint32_t mask_le = starts_mask & (0xFFFFFFFFu >> (31u - lane_id));
    const uint32_t run_head_lx = (31u - clz(mask_le)) & 15u;
    const uint32_t init_parent = (v == 127u) ? 0xFFFFu : (ly * 16u + run_head_lx);
    atomic_store_explicit(&s_parent[lidx], init_parent, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Connect vertical and (for white=255) diagonal edges inside this 16x16 tile in SRAM.
    // Horizontal edges are already 100% connected by the SIMD run-head initialization above.
    if (v != 127u && ly < 15u) {
        const uint8_t v_r = (lx < 15u) ? s_val[ly][lx + 1u] : 127u;
        const uint8_t v_d = s_val[ly + 1u][lx];

        // Vertical (0, +1): skip if left pixel + down-left pixel already bridge us.
        if (v_d == v) {
            const uint8_t v_dl = (lx > 0u) ? s_val[ly + 1u][lx - 1u] : 127u;
            if (!(v_l == v && v_dl == v)) {
                s2_tg_union(s_parent, lidx, lidx + 16u);
            }
        }

        // Diagonals (+1, +1) and (-1, +1): 8-connectivity for white (255) ONLY.
        if (v == 255u) {
            if (lx < 15u && s_val[ly + 1u][lx + 1u] == 255u && v_r != 255u && v_d != 255u) {
                s2_tg_union(s_parent, lidx, lidx + 17u);
            }
            if (lx > 0u && s_val[ly + 1u][lx - 1u] == 255u && v_l != 255u && v_d != 255u) {
                s2_tg_union(s_parent, lidx, lidx + 15u);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Emit flattened tile-local global root into uf_parent and zero uf_size / root_to_blob.
    if (in_bounds) {
        if (v == 127u) {
            uf_parent[gidx] = GPU_APRILTAG_INVALID_PIXEL;
        } else {
            uint32_t r_loc = lidx;
            while (true) {
                uint32_t p = atomic_load_explicit(&s_parent[r_loc], memory_order_relaxed);
                if (p == r_loc) {
                    break;
                }
                r_loc = p;
            }
            const uint32_t r_ly = r_loc >> 4u;
            const uint32_t r_lx = r_loc & 15u;
            const uint32_t r_glob = uint32_t(oy + int(r_ly)) * params.work_width + uint32_t(ox + int(r_lx));
            uf_parent[gidx] = r_glob;
        }
        uf_size[gidx] = 0u;
        root_to_blob[gidx] = 0u;
    }
}

// =============================================================================
// 2b. ccl_seam_stitch
// Dispatch: Indirect (indirect_args, offset 0 = active_tiles_tg), TG = (64, 1, 1)
//
// Thread layout (64 threads = 2 SIMD groups):
//   [ 0..15]: Top seam vertical edges   (ox+i, oy) <-> (ox+i, oy-1)       [0 & 255]
//   [16..31]: Left seam horizontal edges (ox, oy+i) <-> (ox-1, oy+i)      [0 & 255]
//   [32..47]: Top seam diagonals        (ox+i, oy) <-> (ox+i±1, oy-1)     [255 only]
//   [48..63]: Left seam diagonals       (ox, oy+i) <-> (ox-1, oy+i±1)     [255 only]
// =============================================================================
kernel void ccl_seam_stitch(
    constant GpuFrameParams&  params           [[buffer(0)]],
    device const uint8_t*     thresh_img       [[buffer(1)]],
    device const GpuRoiTile*  active_tile_list [[buffer(2)]],
    device atomic_uint*       uf_parent        [[buffer(3)]],
    uint                      tid              [[thread_position_in_threadgroup]],
    uint                      tgid             [[threadgroup_position_in_grid]]) {

    if (params.work_width == 0u || params.work_height == 0u) {
        return;
    }

    const GpuRoiTile tile = active_tile_list[tgid];
    const int ox = int(tile.tile_x) * int(GPU_APRILTAG_ROI_TILE_SIZE);
    const int oy = int(tile.tile_y) * int(GPU_APRILTAG_ROI_TILE_SIZE);
    const int W  = int(params.work_width);
    const int H  = int(params.work_height);
    const uint32_t W_u = params.work_width;

    const uint32_t lane16 = tid & 15u;

    if (tid < 16u) {
        // Top seam vertical: (ox + i, oy) <-> (ox + i, oy - 1)
        const int gx = ox + int(lane16);
        const int gy = oy;
        if (oy > 0 && gx < W && gy < H) {
            const uint32_t gidx = uint32_t(gy) * W_u + uint32_t(gx);
            const uint8_t v = thresh_img[gidx];
            if (v != 127u) {
                const uint32_t uidx = gidx - W_u;
                if (thresh_img[uidx] == v) {
                    // Skip if previous pixel along top seam already bridged this run.
                    bool skip = false;
                    if (lane16 > 0u) {
                        skip = (thresh_img[gidx - 1u] == v && thresh_img[uidx - 1u] == v);
                    }
                    if (!skip) {
                        s2_global_union(uf_parent, gidx, uidx);
                    }
                }
            }
        }
    } else if (tid < 32u) {
        // Left seam horizontal: (ox, oy + i) <-> (ox - 1, oy + i)
        const int gx = ox;
        const int gy = oy + int(lane16);
        if (ox > 0 && gx < W && gy < H) {
            const uint32_t gidx = uint32_t(gy) * W_u + uint32_t(gx);
            const uint8_t v = thresh_img[gidx];
            if (v != 127u) {
                const uint32_t lidx = gidx - 1u;
                if (thresh_img[lidx] == v) {
                    // Skip if previous pixel along left seam already bridged this run.
                    bool skip = false;
                    if (lane16 > 0u) {
                        skip = (thresh_img[gidx - W_u] == v && thresh_img[lidx - W_u] == v);
                    }
                    if (!skip) {
                        s2_global_union(uf_parent, gidx, lidx);
                    }
                }
            }
        }
    } else if (tid < 48u) {
        // Top seam diagonals (white = 255 only): up-left & up-right
        const int gx = ox + int(lane16);
        const int gy = oy;
        if (oy > 0 && gx < W && gy < H) {
            const uint32_t gidx = uint32_t(gy) * W_u + uint32_t(gx);
            if (thresh_img[gidx] == 255u) {
                const uint32_t uidx = gidx - W_u;
                const uint8_t v_u = thresh_img[uidx];
                if (v_u != 255u) {
                    if (gx > 0 && thresh_img[uidx - 1u] == 255u && thresh_img[gidx - 1u] != 255u) {
                        s2_global_union(uf_parent, gidx, uidx - 1u);
                    }
                    if (gx + 1 < W && thresh_img[uidx + 1u] == 255u && thresh_img[gidx + 1u] != 255u) {
                        s2_global_union(uf_parent, gidx, uidx + 1u);
                    }
                }
            }
        }
    } else {
        // Left seam diagonals (white = 255 only): up-left (lane16 > 0) & down-left
        const int gx = ox;
        const int gy = oy + int(lane16);
        if (ox > 0 && gx < W && gy < H) {
            const uint32_t gidx = uint32_t(gy) * W_u + uint32_t(gx);
            if (thresh_img[gidx] == 255u) {
                const uint32_t lidx = gidx - 1u;
                const uint8_t v_l = thresh_img[lidx];
                if (v_l != 255u) {
                    // Up-left: lane16 == 0 is already covered by top seam lane16 == 0.
                    if (lane16 > 0u && thresh_img[lidx - W_u] == 255u && thresh_img[gidx - W_u] != 255u) {
                        s2_global_union(uf_parent, gidx, lidx - W_u);
                    }
                    // Down-left: covers diagonals from left seam into tile (tx-1, ty) and (tx-1, ty+1).
                    if (gy + 1 < H && thresh_img[lidx + W_u] == 255u && thresh_img[gidx + W_u] != 255u) {
                        s2_global_union(uf_parent, gidx, lidx + W_u);
                    }
                }
            }
        }
    }
}

// =============================================================================
// 2c. ccl_flatten_and_count
// Dispatch: Indirect (indirect_args, offset 0 = active_tiles_tg), TG = (16, 16, 1)
//
// Flattens uf_parent[gidx] to canonical root and accumulates uf_size[root]
// with 32-lane SIMD ballot coalescing (up to 32x fewer global atomics).
// =============================================================================
kernel void ccl_flatten_and_count(
    constant GpuFrameParams&  params           [[buffer(0)]],
    device const GpuRoiTile*  active_tile_list [[buffer(1)]],
    device uint32_t*          uf_parent        [[buffer(2)]],
    device atomic_uint*       uf_size          [[buffer(3)]],
    uint2                     lid              [[thread_position_in_threadgroup]],
    uint2                     tgid             [[threadgroup_position_in_grid]],
    uint                      lane_id          [[thread_index_in_simdgroup]]) {

    if (params.work_width == 0u || params.work_height == 0u) {
        return;
    }

    const GpuRoiTile tile = active_tile_list[tgid.x];
    const int ox = int(tile.tile_x) * int(GPU_APRILTAG_ROI_TILE_SIZE);
    const int oy = int(tile.tile_y) * int(GPU_APRILTAG_ROI_TILE_SIZE);
    const int gx = ox + int(lid.x);
    const int gy = oy + int(lid.y);

    bool valid = false;
    uint32_t root = 0u;

    if (gx < int(params.work_width) && gy < int(params.work_height)) {
        const uint32_t gidx = uint32_t(gy) * params.work_width + uint32_t(gx);
        device atomic_uint* a_parent = reinterpret_cast<device atomic_uint*>(uf_parent);
        uint32_t p = atomic_load_explicit(&a_parent[gidx], memory_order_relaxed);
        if (p != GPU_APRILTAG_INVALID_PIXEL) {
            uint32_t cur = p;
            while (true) {
                uint32_t next = atomic_load_explicit(&a_parent[cur], memory_order_relaxed);
                if (next == cur) {
                    break;
                }
                cur = next;
            }
            root = cur;
            if (root != p) {
                atomic_store_explicit(&a_parent[gidx], root, memory_order_relaxed);
            }
            valid = true;
        }
    }

    // Bounded SIMD-group ballot coalescing:
    // Up to 4 uniform iterations coalesce solid interiors (32x) and tag borders (8-16x).
    // If a noisy SIMD group still has >4 distinct tiny roots remaining, all remaining
    // lanes flush in parallel in a single step instead of serializing up to 32 iterations.
    uint32_t active_mask = s2_simd_ballot_u32(valid);
    for (uint32_t iter = 0u; iter < 4u && active_mask != 0u; ++iter) {
        const uint32_t leader = ctz(active_mask);
        const uint32_t target_root = simd_broadcast(root, uint16_t(leader));
        const bool match = valid && (root == target_root);
        const uint32_t match_mask = s2_simd_ballot_u32(match);
        if (lane_id == leader) {
            atomic_fetch_add_explicit(&uf_size[target_root], popcount(match_mask), memory_order_relaxed);
        }
        active_mask &= ~match_mask;
    }
    if ((active_mask & (1u << lane_id)) != 0u) {
        atomic_fetch_add_explicit(&uf_size[root], 1u, memory_order_relaxed);
    }
}

// =============================================================================
// 2d. ccl_compact_blobs
// Dispatch: Indirect (indirect_args, offset 0 = active_tiles_tg), TG = (16, 16, 1)
//
// Filters canonical roots with uf_parent[gidx] == gidx && uf_size[gidx] >= max(min_cluster_pixels, 25u)
// (matching official AprilTag 3 apriltag_quad_thresh.c L1581/L1613 component size gate),
// assigns dense 1-based 16-bit IDs 1..max_blobs via 3-tier SIMD compaction,
// writes root_to_blob[gidx] and blob_extents[id - 1].
// =============================================================================
kernel void ccl_compact_blobs(
    constant GpuFrameParams&     params           [[buffer(0)]],
    device const GpuRoiTile*     active_tile_list [[buffer(1)]],
    device const uint32_t*       uf_parent        [[buffer(2)]],
    device const uint32_t*       uf_size          [[buffer(3)]],
    device uint16_t*             root_to_blob     [[buffer(4)]],
    device GpuBlobExtent*        blob_extents     [[buffer(5)]],
    device GpuPipelineCounters*  counters         [[buffer(6)]],
    uint2                        lid              [[thread_position_in_threadgroup]],
    uint2                        tgid             [[threadgroup_position_in_grid]],
    uint                         sg_id            [[simdgroup_index_in_threadgroup]],
    uint                         lane_id          [[thread_index_in_simdgroup]]) {

    if (params.work_width == 0u || params.work_height == 0u) {
        return;
    }
    if (tgid.x >= counters->active_tile_count) {
        return;
    }

    threadgroup uint32_t s_sg_sums[8];
    threadgroup uint32_t s_tg_total;
    threadgroup uint32_t s_tg_base;

    const GpuRoiTile tile = active_tile_list[tgid.x];
    const int ox = int(tile.tile_x) * int(GPU_APRILTAG_ROI_TILE_SIZE);
    const int oy = int(tile.tile_y) * int(GPU_APRILTAG_ROI_TILE_SIZE);
    const int gx = ox + int(lid.x);
    const int gy = oy + int(lid.y);

    bool is_root = false;
    uint32_t gidx = 0u;
    uint32_t sz = 0u;

    if (gx < int(params.work_width) && gy < int(params.work_height)) {
        gidx = uint32_t(gy) * params.work_width + uint32_t(gx);
        if (uf_parent[gidx] == gidx) {
            sz = uf_size[gidx];
            if (sz >= max(params.min_cluster_pixels, 25u)) {
                is_root = true;
            }
        }
    }

    // 3-tier SIMD prefix-sum compaction (256 threads = 8 SIMD groups).
    const uint32_t flag = is_root ? 1u : 0u;
    const uint32_t lane_off = simd_prefix_exclusive_sum(flag);
    const uint32_t sg_cnt = simd_sum(flag);
    if (lane_id == 0u) {
        s_sg_sums[sg_id] = sg_cnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        const uint32_t x = (lane_id < 8u) ? s_sg_sums[lane_id] : 0u;
        const uint32_t x_excl = simd_prefix_exclusive_sum(x);
        const uint32_t tg_total = simd_sum(x);
        if (lane_id < 8u) {
            s_sg_sums[lane_id] = x_excl;
        }
        if (lane_id == 0u) {
            s_tg_total = tg_total;
            if (tg_total > 0u) {
                device atomic_uint* a_cnt = reinterpret_cast<device atomic_uint*>(&counters->valid_blob_count);
                const uint32_t base = atomic_fetch_add_explicit(a_cnt, tg_total, memory_order_relaxed);
                s_tg_base = base;
                const uint32_t max_b = min(params.max_blobs, 65535u);
                if (base + tg_total > max_b) {
                    device atomic_uint* a_ovf = reinterpret_cast<device atomic_uint*>(&counters->overflow_flags);
                    atomic_fetch_or_explicit(a_ovf, GPU_APRILTAG_OVERFLOW_BLOBS, memory_order_relaxed);
                }
            } else {
                s_tg_base = 0u;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (s_tg_total == 0u) {
        return;
    }

    if (is_root) {
        const uint32_t zero_idx = s_tg_base + s_sg_sums[sg_id] + lane_off;
        const uint32_t max_b = min(params.max_blobs, 65535u);
        if (zero_idx < max_b) {
            root_to_blob[gidx] = uint16_t(zero_idx + 1u);

            GpuBlobExtent ext;
            ext.root_pixel  = gidx;
            ext.pixel_count = sz;
            ext.min_x       = uint16_t(gx);
            ext.min_y       = uint16_t(gy);
            ext.max_x       = uint16_t(gx);
            ext.max_y       = uint16_t(gy);
            blob_extents[zero_idx] = ext;
        }
    }
}
