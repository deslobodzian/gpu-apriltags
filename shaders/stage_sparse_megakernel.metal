// =============================================================================
// Phase 3B: Sparse Multi-Scale Proposal + 32 KB SRAM Crop Megakernel
// =============================================================================
// Clean-room GPU implementation of:
//   - Multi-scale strided sparse image pyramid (L0..L3) built in a single pass
//   - Regional sensor noise floor estimation + noise-adapted 4x4 tile contrast gating
//   - HA4 warp-run-length connected-component labeling (Hennequin et al., DASIP 2018)
//   - Block-border component graph stitching + cross-scale crop deduplication
//   - Localized <= 32 KB SRAM crop refinement & soft-decision LLR decoding (MTLMathModeSafe)
//
// Compiled twice:
//   - library_fast_ (MTLMathModeFast): S1, S2a, S2b proposal kernels
//   - library_safe_ (MTLMathModeSafe, GPU_APRILTAG_SAFE_MATH=1): S3 SRAM megakernel
//
// All file-local helpers use the `sm_` prefix to avoid any symbol collisions.

#ifndef GPU_APRILTAG_SAFE_MATH
// =============================================================================
// FAST-MATH PROPOSAL KERNELS (S1, S2a, S2b)
// =============================================================================

static inline uint32_t sm_simd_ballot_u32(bool pred) {
  return uint32_t(simd_vote::vote_t(simd_ballot(pred)));
}

static inline uint32_t sm_tg_uf_find(threadgroup atomic_uint* parent, uint32_t x) {
  uint32_t p = atomic_load_explicit(&parent[x], memory_order_relaxed);
  while (p != x) {
    uint32_t gp = atomic_load_explicit(&parent[p], memory_order_relaxed);
    if (gp != p) {
      atomic_fetch_min_explicit(&parent[x], gp, memory_order_relaxed);
    }
    x = p;
    p = gp;
  }
  return x;
}

static inline void sm_tg_uf_union(threadgroup atomic_uint* parent, uint32_t a, uint32_t b) {
  while (true) {
    a = sm_tg_uf_find(parent, a);
    b = sm_tg_uf_find(parent, b);
    if (a == b) return;
    uint32_t hi = max(a, b);
    uint32_t lo = min(a, b);
    uint32_t old = atomic_fetch_min_explicit(&parent[hi], lo, memory_order_relaxed);
    if (old == hi) return;
    a = old;
    b = lo;
  }
}

static inline uint32_t sm_dev_uf_find(device GpuSparseBlob* blobs, uint32_t x) {
  device atomic_uint* p_arr;
  uint32_t cur = x;
  while (true) {
    p_arr = reinterpret_cast<device atomic_uint*>(&blobs[cur].parent);
    uint32_t p = atomic_load_explicit(p_arr, memory_order_relaxed);
    if (p == cur) return cur;
    device atomic_uint* gp_arr = reinterpret_cast<device atomic_uint*>(&blobs[p].parent);
    uint32_t gp = atomic_load_explicit(gp_arr, memory_order_relaxed);
    if (gp != p) {
      atomic_fetch_min_explicit(p_arr, gp, memory_order_relaxed);
    }
    cur = p;
  }
}

static inline void sm_dev_uf_union(device GpuSparseBlob* blobs, uint32_t a, uint32_t b) {
  while (true) {
    a = sm_dev_uf_find(blobs, a);
    b = sm_dev_uf_find(blobs, b);
    if (a == b) return;
    uint32_t hi = max(a, b);
    uint32_t lo = min(a, b);
    device atomic_uint* hi_ptr = reinterpret_cast<device atomic_uint*>(&blobs[hi].parent);
    uint32_t old = atomic_fetch_min_explicit(hi_ptr, lo, memory_order_relaxed);
    if (old == hi) return;
    a = old;
    b = lo;
  }
}

// Per-level size-band, aspect-ratio, and fill-density filter.
// Returns true and outputs full-resolution pixel bbox [x0, y0, x1, y1] if blob is a plausible tag.
static inline bool sm_filter_blob_to_crop(
    constant GpuFrameParams& params,
    constant GpuSparseParams& sp,
    uint32_t level,
    uint32_t polarity,
    uint32_t min_x,
    uint32_t min_y,
    uint32_t max_x,
    uint32_t max_y,
    uint32_t fg_count,
    thread GpuSparseCrop& out_crop)
{
  const uint32_t bw = max_x - min_x + 1u;
  const uint32_t bh = max_y - min_y + 1u;
  const uint32_t min_span = min(bw, bh);
  const uint32_t max_span = max(bw, bh);
  const uint32_t stride_l = sp.base_stride << level;

  // Overlapping per-level size band in level-sample coordinates:
  // Level 0 starts just below min_tag_px (accounting for foreshortening);
  // Levels 1..3 start at 6..10 samples and overlap generously with the finer level.
  uint32_t req_min_span = 6u;
  uint32_t req_max_span = 10u;
  uint32_t cap_max_span = (level + 1u < sp.num_levels) ? 52u : 512u;

  if (level == 0u) {
    req_min_span = max(4u, (sp.min_tag_px * 45u) / (100u * stride_l));
    req_max_span = max(7u, (sp.min_tag_px * 70u) / (100u * stride_l));
  }

  if (min_span < req_min_span || max_span < req_max_span || max_span > cap_max_span) {
    return false;
  }

  // Enforce global minimum tag dimension in full-res pixels (with tilt margin).
  const uint32_t full_max_span = max_span * stride_l;
  const uint32_t full_min_span = min_span * stride_l;
  if (full_max_span * 100u < sp.min_tag_px * 70u ||
      full_min_span * 100u < sp.min_tag_px * 40u) {
    return false;
  }

  // Aspect ratio <= 6:1 (rejects wires, shelf bars, long edges)
  if (max_span > 6u * min_span) {
    return false;
  }

  // Fill density check: rejects sparse 1D diagonal clutter and solid filled rectangles.
  const uint32_t bbox_area = bw * bh;
  if (fg_count * 100u < bbox_area * 10u) {
    return false;
  }
  if (min_span >= 12u && fg_count * 100u > bbox_area * 93u) {
    return false;
  }
  // Minimum foreground count relative to perimeter
  if (fg_count + 4u < (bw + bh)) {
    return false;
  }

  const uint32_t x0 = min_x * stride_l;
  const uint32_t y0 = min_y * stride_l;
  const uint32_t x1 = min((max_x + 1u) * stride_l - 1u, params.full_width - 1u);
  const uint32_t y1 = min((max_y + 1u) * stride_l - 1u, params.full_height - 1u);

  out_crop.x0 = x0;
  out_crop.y0 = y0;
  out_crop.x1 = x1;
  out_crop.y1 = y1;
  out_crop.scale = level;
  out_crop.polarity = polarity;
  out_crop.flags = 0u;
  out_crop._pad = 0u;
  return true;
}

static inline void sm_append_raw_crop(
    constant GpuSparseParams& sp,
    device GpuSparseCrop* raw_crops,
    device GpuPipelineCounters* counters,
    GpuSparseCrop crop)
{
  device atomic_uint* cnt_ptr =
      reinterpret_cast<device atomic_uint*>(&counters->sparse_raw_crop_count);
  uint32_t idx = atomic_fetch_add_explicit(cnt_ptr, 1u, memory_order_relaxed);
  if (idx < sp.max_raw_crops) {
    raw_crops[idx] = crop;
  }
}

// =============================================================================
// Kernel S1: sparse_pyramid_and_tile_gate
// Dispatch: grid = (sp.lvl_blk_w[0], sp.lvl_blk_h[0], 1), TG = (16, 16, 1)
//
// Each 16x16 threadgroup owns a 32x32 block of L0 samples (= 16x16 L1 = 8x8 L2 = 4x4 L3):
//   - Reads full_gray once (coalesced), builds L0..L3 pyramid in SRAM + writes compact levels
//   - Estimates regional sensor noise floor via 32-bin histogram of horizontal pair diffs
//   - Computes 4x4 tile (min, max) for ALL active levels L0..L3 in one pass
// =============================================================================
kernel void sparse_pyramid_and_tile_gate(
    constant GpuFrameParams&   params              [[buffer(0)]],
    constant GpuSparseParams&  sp                  [[buffer(1)]],
    device const uint8_t*      full_gray           [[buffer(2)]],
    device uint8_t*            sparse_pyr          [[buffer(3)]],
    device uchar4*             sparse_tile_mm      [[buffer(4)]],
    device uint8_t*            sparse_region_noise [[buffer(5)]],
    uint2                      tgid                [[threadgroup_position_in_grid]],
    uint2                      lid2                [[thread_position_in_threadgroup]])
{
  const uint32_t bx = tgid.x;
  const uint32_t by = tgid.y;
  if (bx >= sp.lvl_blk_w[0] || by >= sp.lvl_blk_h[0]) {
    return;
  }

  const uint32_t lx = lid2.x;
  const uint32_t ly = lid2.y;
  const uint32_t lid = ly * 16u + lx;

  const uint32_t s0 = sp.base_stride;
  const uint32_t w0 = sp.lvl_w[0];
  const uint32_t h0 = sp.lvl_h[0];
  const uint32_t fw = params.full_width;
  const uint32_t fh = params.full_height;
  const uint32_t fstride = params.full_stride;

  const uint32_t x0 = bx * 32u + lx * 2u;
  const uint32_t y0 = by * 32u + ly * 2u;

  threadgroup atomic_uint s_nhist[32];
  threadgroup uint8_t     s_l0_min[16][16];
  threadgroup uint8_t     s_l0_max[16][16];
  threadgroup uint8_t     s_l1[16][16];
  threadgroup uint8_t     s_l1_min[8][8];
  threadgroup uint8_t     s_l1_max[8][8];
  threadgroup uint8_t     s_l2[8][8];
  threadgroup uint8_t     s_l2_min[4][4];
  threadgroup uint8_t     s_l2_max[4][4];
  threadgroup uint8_t     s_l3[4][4];

  if (lid < 32u) {
    atomic_store_explicit(&s_nhist[lid], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Sample 2x2 patch of L0 samples per thread (replicate-clamped at image borders).
  uint32_t v[4];
  for (uint32_t dy = 0u; dy < 2u; ++dy) {
    const uint32_t py = min(y0 + dy, h0 - 1u);
    const uint32_t fy0 = min(py * s0, fh - 1u);
    const uint32_t fy1 = min(fy0 + 1u, fh - 1u);
    const uint32_t row0 = fy0 * fstride;
    const uint32_t row1 = fy1 * fstride;
    for (uint32_t dx = 0u; dx < 2u; ++dx) {
      const uint32_t px = min(x0 + dx, w0 - 1u);
      uint32_t val;
      if (s0 == 1u) {
        val = uint32_t(full_gray[row0 + px]);
      } else {
        const uint32_t fx0 = min(px * s0, fw - 1u);
        const uint32_t fx1 = min(fx0 + 1u, fw - 1u);
        val = (uint32_t(full_gray[row0 + fx0]) + uint32_t(full_gray[row0 + fx1]) +
               uint32_t(full_gray[row1 + fx0]) + uint32_t(full_gray[row1 + fx1]) + 2u) >> 2u;
      }
      v[dy * 2u + dx] = val;
      // Write L0 only when s0 > 1 (for s0 == 1, S2a reads full_gray directly).
      if (s0 > 1u && (x0 + dx) < w0 && (y0 + dy) < h0) {
        sparse_pyr[sp.lvl_pyr_off[0] + (y0 + dy) * w0 + (x0 + dx)] = uint8_t(val);
      }
    }
  }

  // Regional noise histogram from horizontal adjacent pairs inside this 32x32 L0 block
  // (1-gray-level bins 0..31 so median directly estimates 0.954 * sigma).
  if (x0 + 1u < w0) {
    if (y0 < h0) {
      uint32_t d0 = uint32_t(abs(int(v[1]) - int(v[0])));
      atomic_fetch_add_explicit(&s_nhist[min(d0, 31u)], 1u, memory_order_relaxed);
    }
    if (y0 + 1u < h0) {
      uint32_t d1 = uint32_t(abs(int(v[3]) - int(v[2])));
      atomic_fetch_add_explicit(&s_nhist[min(d1, 31u)], 1u, memory_order_relaxed);
    }
  }

  // Store 2x2 L0 min/max and L1 average into SRAM.
  const uint32_t mn0 = min(min(v[0], v[1]), min(v[2], v[3]));
  const uint32_t mx0 = max(max(v[0], v[1]), max(v[2], v[3]));
  const uint32_t v1 = (v[0] + v[1] + v[2] + v[3] + 2u) >> 2u;
  s_l0_min[ly][lx] = uint8_t(mn0);
  s_l0_max[ly][lx] = uint8_t(mx0);
  s_l1[ly][lx] = uint8_t(v1);

  if (sp.num_levels > 1u) {
    const uint32_t x1 = bx * 16u + lx;
    const uint32_t y1 = by * 16u + ly;
    if (x1 < sp.lvl_w[1] && y1 < sp.lvl_h[1]) {
      sparse_pyr[sp.lvl_pyr_off[1] + y1 * sp.lvl_w[1] + x1] = uint8_t(v1);
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Thread 0 computes 35th-percentile horizontal pair diff (robust to up to 50% tag edges in block).
  if (lid == 0u) {
    uint32_t total_pairs = 0u;
    uint32_t hist[32];
    for (uint32_t b = 0u; b < 32u; ++b) {
      hist[b] = atomic_load_explicit(&s_nhist[b], memory_order_relaxed);
      total_pairs += hist[b];
    }
    uint32_t target = (total_pairs * 35u) / 100u;
    uint32_t acc = 0u;
    uint32_t q35_bin = 0u;
    for (uint32_t b = 0u; b < 32u; ++b) {
      acc += hist[b];
      if (acc >= target) {
        q35_bin = b;
        break;
      }
    }
    sparse_region_noise[by * sp.region_w + bx] = uint8_t(q35_bin);
  }

  // 8x8 threads: emit L0 4x4 tile (min, max, mean) AND build L2 + L1 2x2 min/max.
  if (lx < 8u && ly < 8u) {
    uint32_t a0 = uint32_t(s_l1[2u * ly][2u * lx]);
    uint32_t a1 = uint32_t(s_l1[2u * ly][2u * lx + 1u]);
    uint32_t a2 = uint32_t(s_l1[2u * ly + 1u][2u * lx]);
    uint32_t a3 = uint32_t(s_l1[2u * ly + 1u][2u * lx + 1u]);
    uint8_t v2 = uint8_t((a0 + a1 + a2 + a3 + 2u) >> 2u);

    const uint32_t tx0 = bx * 8u + lx;
    const uint32_t ty0 = by * 8u + ly;
    if (tx0 < sp.lvl_tile_w[0] && ty0 < sp.lvl_tile_h[0]) {
      uint8_t tmn = min(min(s_l0_min[2u * ly][2u * lx],      s_l0_min[2u * ly][2u * lx + 1u]),
                        min(s_l0_min[2u * ly + 1u][2u * lx], s_l0_min[2u * ly + 1u][2u * lx + 1u]));
      uint8_t tmx = max(max(s_l0_max[2u * ly][2u * lx],      s_l0_max[2u * ly][2u * lx + 1u]),
                        max(s_l0_max[2u * ly + 1u][2u * lx], s_l0_max[2u * ly + 1u][2u * lx + 1u]));
      sparse_tile_mm[sp.lvl_tmm_off[0] + ty0 * sp.lvl_tile_w[0] + tx0] = uchar4(tmn, tmx, v2, 0u);
    }

    if (sp.num_levels > 1u) {
      s_l1_min[ly][lx] = uint8_t(min(min(a0, a1), min(a2, a3)));
      s_l1_max[ly][lx] = uint8_t(max(max(a0, a1), max(a2, a3)));
      s_l2[ly][lx] = v2;
      if (sp.num_levels > 2u) {
        const uint32_t x2 = bx * 8u + lx;
        const uint32_t y2 = by * 8u + ly;
        if (x2 < sp.lvl_w[2] && y2 < sp.lvl_h[2]) {
          sparse_pyr[sp.lvl_pyr_off[2] + y2 * sp.lvl_w[2] + x2] = v2;
        }
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 4x4 threads: emit L1 4x4 tile (min, max, mean) AND build L3 + L2 2x2 min/max.
  if (lx < 4u && ly < 4u) {
    uint32_t a0 = uint32_t(s_l2[2u * ly][2u * lx]);
    uint32_t a1 = uint32_t(s_l2[2u * ly][2u * lx + 1u]);
    uint32_t a2 = uint32_t(s_l2[2u * ly + 1u][2u * lx]);
    uint32_t a3 = uint32_t(s_l2[2u * ly + 1u][2u * lx + 1u]);
    uint8_t v3 = uint8_t((a0 + a1 + a2 + a3 + 2u) >> 2u);

    if (sp.num_levels > 1u) {
      const uint32_t tx1 = bx * 4u + lx;
      const uint32_t ty1 = by * 4u + ly;
      if (tx1 < sp.lvl_tile_w[1] && ty1 < sp.lvl_tile_h[1]) {
        uint8_t tmn = min(min(s_l1_min[2u * ly][2u * lx],      s_l1_min[2u * ly][2u * lx + 1u]),
                          min(s_l1_min[2u * ly + 1u][2u * lx], s_l1_min[2u * ly + 1u][2u * lx + 1u]));
        uint8_t tmx = max(max(s_l1_max[2u * ly][2u * lx],      s_l1_max[2u * ly][2u * lx + 1u]),
                          max(s_l1_max[2u * ly + 1u][2u * lx], s_l1_max[2u * ly + 1u][2u * lx + 1u]));
        sparse_tile_mm[sp.lvl_tmm_off[1] + ty1 * sp.lvl_tile_w[1] + tx1] = uchar4(tmn, tmx, v3, 0u);
      }
    }

    if (sp.num_levels > 2u) {
      s_l2_min[ly][lx] = uint8_t(min(min(a0, a1), min(a2, a3)));
      s_l2_max[ly][lx] = uint8_t(max(max(a0, a1), max(a2, a3)));
      s_l3[ly][lx] = v3;
      if (sp.num_levels > 3u) {
        const uint32_t x3 = bx * 4u + lx;
        const uint32_t y3 = by * 4u + ly;
        if (x3 < sp.lvl_w[3] && y3 < sp.lvl_h[3]) {
          sparse_pyr[sp.lvl_pyr_off[3] + y3 * sp.lvl_w[3] + x3] = v3;
        }
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 2x2 threads: emit L2 4x4 tile (min, max, mean).
  if (lx < 2u && ly < 2u && sp.num_levels > 2u) {
    const uint32_t tx2 = bx * 2u + lx;
    const uint32_t ty2 = by * 2u + ly;
    if (tx2 < sp.lvl_tile_w[2] && ty2 < sp.lvl_tile_h[2]) {
      uint8_t tmn = min(min(s_l2_min[2u * ly][2u * lx],      s_l2_min[2u * ly][2u * lx + 1u]),
                        min(s_l2_min[2u * ly + 1u][2u * lx], s_l2_min[2u * ly + 1u][2u * lx + 1u]));
      uint8_t tmx = max(max(s_l2_max[2u * ly][2u * lx],      s_l2_max[2u * ly][2u * lx + 1u]),
                        max(s_l2_max[2u * ly + 1u][2u * lx], s_l2_max[2u * ly + 1u][2u * lx + 1u]));
      uint32_t msum = uint32_t(s_l3[2u * ly][2u * lx]) + uint32_t(s_l3[2u * ly][2u * lx + 1u]) +
                      uint32_t(s_l3[2u * ly + 1u][2u * lx]) + uint32_t(s_l3[2u * ly + 1u][2u * lx + 1u]);
      uint8_t tmean = uint8_t((msum + 2u) >> 2u);
      sparse_tile_mm[sp.lvl_tmm_off[2] + ty2 * sp.lvl_tile_w[2] + tx2] = uchar4(tmn, tmx, tmean, 0u);
    }
  }

  // Thread (0,0): emit L3 4x4 tile (min, max, mean).
  if (lid == 0u && sp.num_levels > 3u) {
    if (bx < sp.lvl_tile_w[3] && by < sp.lvl_tile_h[3]) {
      uint8_t tmn = 255u;
      uint8_t tmx = 0u;
      uint32_t msum = 0u;
      for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t c = 0u; c < 4u; ++c) {
          uint8_t val = s_l3[r][c];
          tmn = min(tmn, val);
          tmx = max(tmx, val);
          msum += uint32_t(val);
        }
      }
      sparse_tile_mm[sp.lvl_tmm_off[3] + by * sp.lvl_tile_w[3] + bx] =
          uchar4(tmn, tmx, uint8_t((msum + 8u) >> 4u), 0u);
    }
  }
}

// =============================================================================
// Kernel S2a: sparse_ha4_block_ccl
// Dispatch: grid = (sp.total_blocks_per_pol, 1, num_pols), TG = (32, 4, 1) (128 threads)
//
// Per 32x32 block across all pyramid levels L0..L3:
//   - Early-outs in ~15 cycles when zero 4x4 tiles pass noise-adapted 3x3 contrast gate
//   - Thresholds directly into 32x32 SIMD ballot bitmask (zero global thresh_img!)
//   - Runs HA4 warp-run-length 8-connected CCL in threadgroup SRAM (<= 17 KB)
//   - Emits complete interior blobs directly to sparse_raw_crops[]
//   - Records border-touching components + 128-entry border ID map for seam stitching
// =============================================================================
kernel void sparse_ha4_block_ccl(
    constant GpuFrameParams&     params               [[buffer(0)]],
    constant GpuSparseParams&    sp                   [[buffer(1)]],
    device const uint8_t*        full_gray            [[buffer(2)]],
    device const uint8_t*        sparse_pyr           [[buffer(3)]],
    device const uchar4*         sparse_tile_mm       [[buffer(4)]],
    device const uint8_t*        sparse_region_noise  [[buffer(5)]],
    device uint8_t*              sparse_block_active  [[buffer(6)]],
    device uint32_t*             sparse_border_blocks [[buffer(7)]],
    device uint32_t*             sparse_border_ids    [[buffer(8)]],
    device GpuSparseBlob*        sparse_blobs         [[buffer(9)]],
    device GpuSparseCrop*        sparse_raw_crops     [[buffer(10)]],
    device GpuPipelineCounters*  counters             [[buffer(11)]],
    uint3                        tgid3                [[threadgroup_position_in_grid]],
    uint3                        lid3                 [[thread_position_in_threadgroup]],
    uint                         sg_id                [[simdgroup_index_in_threadgroup]],
    uint                         lane_id              [[thread_index_in_simdgroup]])
{
  const uint32_t b_local = tgid3.x;
  const uint32_t pol_slice = tgid3.z;
  if (b_local >= sp.total_blocks_per_pol) {
    return;
  }

  const uint32_t lid = lid3.y * 32u + lid3.x;  // 0..127
  const uint32_t block_slot = pol_slice * sp.total_blocks_per_pol + b_local;
  const uint32_t pol = (sp.polarity_mask == 2u) ? 1u : pol_slice;

  // Locate pyramid level L for this block index.
  uint32_t L = 0u;
  for (uint32_t lv = 1u; lv < sp.num_levels; ++lv) {
    if (b_local >= sp.lvl_blk_off[lv]) {
      L = lv;
    }
  }
  const uint32_t rel = b_local - sp.lvl_blk_off[L];
  const uint32_t bx = rel % sp.lvl_blk_w[L];
  const uint32_t by = rel / sp.lvl_blk_w[L];

  const uint32_t w_L = sp.lvl_w[L];
  const uint32_t h_L = sp.lvl_h[L];
  const uint32_t tw_L = sp.lvl_tile_w[L];
  const uint32_t th_L = sp.lvl_tile_h[L];
  const uint32_t tmm_off = sp.lvl_tmm_off[L];

  // Regional noise-adapted dual contrast threshold:
  //   1. Peak-to-peak 3x3 range (nb_max - nb_min) >= local_min_contrast
  //   2. 4x4 tile-mean 3x3 range (nb_max_mean - nb_min_mean) >= local_mean_contrast
  // Tile means suppress high-frequency Gaussian noise by 4x-8x while preserving sharp tag borders!
  const uint32_t rx = min(bx << L, sp.region_w - 1u);
  const uint32_t ry = min(by << L, sp.region_h - 1u);
  const uint32_t raw_noise = uint32_t(sparse_region_noise[ry * sp.region_w + rx]);
  const uint32_t eff_noise = raw_noise >> L;
  const uint32_t local_min_contrast =
      min(110u, max(sp.base_min_contrast, eff_noise * 8u + 12u));
  const uint32_t local_mean_contrast =
      min(64u, max(14u, eff_noise * 4u + 10u));

  // Step 1: Load 10x10 4x4-tile (min, max, mean) neighborhood (8x8 block tiles + 1-tile halo).
  threadgroup uchar4   s_tmm[100];
  threadgroup uint16_t s_tile_thresh[64];  // packed (T << 8) | deadband; 0xFFFF = inactive
  threadgroup uint32_t s_any_active[4];

  uchar4 my_t = uchar4(255u, 0u, 255u, 0u);
  if (lid < 100u) {
    const int ty = int(by * 8u) + int(lid / 10u) - 1;
    const int tx = int(bx * 8u) + int(lid % 10u) - 1;
    const uint32_t cty = uint32_t(clamp(ty, 0, int(th_L) - 1));
    const uint32_t ctx = uint32_t(clamp(tx, 0, int(tw_L) - 1));
    my_t = sparse_tile_mm[tmm_off + cty * tw_L + ctx];
    s_tmm[lid] = my_t;
  }
  // Exact necessary condition across the entire 10x10 neighborhood before running 64 3x3 loops.
  {
    const uint32_t sg_bmin  = simd_min(uint32_t(my_t.x));
    const uint32_t sg_bmax  = simd_max(uint32_t(my_t.y));
    const uint32_t sg_bmmin = simd_min(uint32_t(my_t.z));
    const uint32_t sg_bmmax = simd_max(uint32_t((lid < 100u) ? my_t.z : 0u));
    if (lane_id == 0u) {
      s_any_active[sg_id] = (sg_bmin & 0xFFu) | ((sg_bmax & 0xFFu) << 8u) |
                            ((sg_bmmin & 0xFFu) << 16u) | ((sg_bmmax & 0xFFu) << 24u);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  {
    uint32_t bmin = 255u, bmax = 0u, bmmin = 255u, bmmax = 0u;
    for (uint32_t g = 0u; g < 4u; ++g) {
      const uint32_t p = s_any_active[g];
      bmin  = min(bmin,  p & 0xFFu);
      bmax  = max(bmax,  (p >> 8u) & 0xFFu);
      bmmin = min(bmmin, (p >> 16u) & 0xFFu);
      bmmax = max(bmmax, (p >> 24u) & 0xFFu);
    }
    if (bmax < bmin + local_min_contrast || bmmax < bmmin + local_mean_contrast) {
      if (lid == 0u) {
        sparse_block_active[block_slot] = 0u;
      }
      return;
    }
  }

  bool my_tile_active = false;
  if (lid < 64u) {
    const uint32_t ty = lid >> 3u;
    const uint32_t tx = lid & 7u;
    const uint32_t gtx = bx * 8u + tx;
    const uint32_t gty = by * 8u + ty;
    if (gtx < tw_L && gty < th_L) {
      uint8_t nb_min = 255u;
      uint8_t nb_max = 0u;
      uint8_t nb_mmin = 255u;
      uint8_t nb_mmax = 0u;
      for (uint32_t dy = 0u; dy < 3u; ++dy) {
        const uint32_t row_off = (ty + dy) * 10u + tx;
        uchar4 a = s_tmm[row_off + 0u];
        uchar4 b = s_tmm[row_off + 1u];
        uchar4 c = s_tmm[row_off + 2u];
        nb_min  = min(nb_min,  min(a.x, min(b.x, c.x)));
        nb_max  = max(nb_max,  max(a.y, max(b.y, c.y)));
        nb_mmin = min(nb_mmin, min(a.z, min(b.z, c.z)));
        nb_mmax = max(nb_mmax, max(a.z, max(b.z, c.z)));
      }
      const uint32_t contrast = uint32_t(nb_max) - uint32_t(nb_min);
      const uint32_t mean_contrast = uint32_t(nb_mmax) - uint32_t(nb_mmin);
      if (contrast >= local_min_contrast && mean_contrast >= local_mean_contrast) {
        const uint32_t T = (uint32_t(nb_min) + uint32_t(nb_max)) >> 1u;
        const uint32_t db = min(14u, max(min(eff_noise, 5u), contrast >> 4u));
        s_tile_thresh[lid] = uint16_t((T << 8u) | (db & 0xFFu));
        my_tile_active = true;
      } else {
        s_tile_thresh[lid] = 0xFFFFu;
      }
    } else {
      s_tile_thresh[lid] = 0xFFFFu;
    }
  }

  bool sg_active = simd_any(my_tile_active);
  if (lane_id == 0u) {
    s_any_active[sg_id] = sg_active ? 1u : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if ((s_any_active[0] | s_any_active[1]) == 0u) {
    if (lid == 0u) {
      sparse_block_active[block_slot] = 0u;
    }
    return;
  }

  // Step 2: Threshold 32x32 block into 32-bit row bitmasks via simd_ballot + HA4 run init.
  // SRAM <= 12.8 KB (strictly <= 16 KB for 2x+ TG occupancy on Apple Silicon!):
  // fg_count is packed into the upper 16 bits of s_parent[root] after flattening!
  threadgroup uint32_t    s_mask[32];
  threadgroup atomic_uint s_parent[1024];
  threadgroup atomic_uint s_xmask[1024];
  threadgroup atomic_uint s_ymask[1024];
  threadgroup atomic_uint s_has_border;

  if (lid == 0u) {
    atomic_store_explicit(&s_has_border, 0u, memory_order_relaxed);
  }

  const bool read_full = (L == 0u && sp.base_stride == 1u);
  const uint32_t pyr_off = sp.lvl_pyr_off[L];
  const uint32_t x_glob = bx * 32u + lane_id;

  // Each of the 4 SIMD groups processes 8 rows (y = sg_id*8 + r).
  for (uint32_t r = 0u; r < 8u; ++r) {
    const uint32_t y = sg_id * 8u + r;
    const uint32_t y_glob = by * 32u + y;
    bool fg = false;
    if (x_glob < w_L && y_glob < h_L) {
      const uint16_t packed_t = s_tile_thresh[(y >> 2u) * 8u + (lane_id >> 2u)];
      if (packed_t != 0xFFFFu) {
        const uint32_t T = uint32_t(packed_t >> 8u);
        const uint32_t db = uint32_t(packed_t & 0xFFu);
        const uint32_t px_val = read_full
            ? uint32_t(full_gray[y_glob * params.full_stride + x_glob])
            : uint32_t(sparse_pyr[pyr_off + y_glob * w_L + x_glob]);
        fg = (pol == 0u) ? (px_val + db < T) : (px_val > T + db);
      }
    }

    const uint32_t row_mask = sm_simd_ballot_u32(fg);
    if (lane_id == 0u) {
      s_mask[y] = row_mask;
    }

    const uint32_t idx = y * 32u + lane_id;
    if (fg) {
      // HA4 horizontal run-start in 2 bit ops (safe for lane_id in 0..31).
      const uint32_t before = (~row_mask) & ((1u << lane_id) - 1u);
      const uint32_t run_start = (before == 0u) ? 0u : (32u - clz(before));
      atomic_store_explicit(&s_parent[idx], y * 32u + run_start, memory_order_relaxed);
    } else {
      atomic_store_explicit(&s_parent[idx], 0xFFFFu, memory_order_relaxed);
    }
    atomic_store_explicit(&s_xmask[idx], 0u, memory_order_relaxed);
    atomic_store_explicit(&s_ymask[idx], 0u, memory_order_relaxed);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 3: HA4 vertical run merging (8-connected across rows 1..31, lock-free atomic-min UF).
  for (uint32_t r = 0u; r < 8u; ++r) {
    const uint32_t y = sg_id * 8u + r;
    if (y == 0u) continue;
    const uint32_t curr = s_mask[y];
    const uint32_t prev = s_mask[y - 1u];
    if (curr == 0u || prev == 0u) continue;

    const uint32_t prev_dil = prev | (prev << 1u) | (prev >> 1u);
    const uint32_t ov = curr & prev_dil;
    // Trigger union only at the first lane of each overlapping segment.
    const uint32_t bit = 1u << lane_id;
    const bool is_ov_start = ((ov & bit) != 0u) &&
                             (lane_id == 0u || ((ov & (bit >> 1u)) == 0u));
    if (is_ov_start) {
      uint32_t xp = lane_id;
      if ((prev & bit) != 0u) {
        xp = lane_id;
      } else if (lane_id > 0u && ((prev & (bit >> 1u)) != 0u)) {
        xp = lane_id - 1u;
      } else {
        xp = lane_id + 1u;
      }
      const uint32_t a = atomic_load_explicit(&s_parent[y * 32u + lane_id], memory_order_relaxed);
      const uint32_t b = atomic_load_explicit(&s_parent[(y - 1u) * 32u + xp], memory_order_relaxed);
      sm_tg_uf_union(s_parent, a, b);
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 4a: Flatten s_parent (low 16 bits = root in [0..1023] or 0xFFFF).
  uint32_t my_roots[8];
  for (uint32_t r = 0u; r < 8u; ++r) {
    const uint32_t y = sg_id * 8u + r;
    const uint32_t idx = y * 32u + lane_id;
    uint32_t p = atomic_load_explicit(&s_parent[idx], memory_order_relaxed);
    if (p != 0xFFFFu) {
      uint32_t root = sm_tg_uf_find(s_parent, p);
      atomic_store_explicit(&s_parent[idx], root, memory_order_relaxed);
      my_roots[r] = root;
    } else {
      my_roots[r] = 0xFFFFu;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 4b: Accumulate xmask, ymask, and fg_count (in upper 16 bits of s_parent[root]).
  for (uint32_t r = 0u; r < 8u; ++r) {
    const uint32_t root = my_roots[r];
    if (root != 0xFFFFu) {
      const uint32_t y = sg_id * 8u + r;
      atomic_fetch_or_explicit(&s_xmask[root], 1u << lane_id, memory_order_relaxed);
      atomic_fetch_or_explicit(&s_ymask[root], 1u << y, memory_order_relaxed);
      atomic_fetch_add_explicit(&s_parent[root], 1u << 16u, memory_order_relaxed);
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 5: Classify roots: emit complete interior blobs directly, allocate global IDs for border blobs.
  for (uint32_t r = 0u; r < 8u; ++r) {
    const uint32_t idx = sg_id * 256u + r * 32u + lane_id;
    const uint32_t cnt = atomic_load_explicit(&s_parent[idx], memory_order_relaxed) >> 16u;
    if (cnt == 0u) continue;

    const uint32_t xm = atomic_load_explicit(&s_xmask[idx], memory_order_relaxed);
    const uint32_t ym = atomic_load_explicit(&s_ymask[idx], memory_order_relaxed);
    const uint32_t min_x = ctz(xm);
    const uint32_t max_x = 31u - clz(xm);
    const uint32_t min_y = ctz(ym);
    const uint32_t max_y = 31u - clz(ym);

    const bool touch_l = (min_x == 0u)  && (bx > 0u);
    const bool touch_r = (max_x == 31u) && ((bx * 32u + 32u) < w_L);
    const bool touch_t = (min_y == 0u)  && (by > 0u);
    const bool touch_b = (max_y == 31u) && ((by * 32u + 32u) < h_L);
    const bool touches_seam = touch_l || touch_r || touch_t || touch_b;

    const uint32_t gmin_x = bx * 32u + min_x;
    const uint32_t gmax_x = bx * 32u + max_x;
    const uint32_t gmin_y = by * 32u + min_y;
    const uint32_t gmax_y = by * 32u + max_y;

    if (!touches_seam) {
      GpuSparseCrop crop;
      if (sm_filter_blob_to_crop(params, sp, L, pol, gmin_x, gmin_y, gmax_x, gmax_y, cnt, crop)) {
        sm_append_raw_crop(sp, sparse_raw_crops, counters, crop);
      }
      atomic_store_explicit(&s_xmask[idx], 0xFFFFFFFFu, memory_order_relaxed);
    } else if (cnt < 2u) {
      // Isolated 1-pixel seam specks cannot materially affect any tag bbox (crop padding >= 4 px).
      atomic_store_explicit(&s_xmask[idx], 0xFFFFFFFFu, memory_order_relaxed);
    } else {
      device atomic_uint* blob_cnt_ptr =
          reinterpret_cast<device atomic_uint*>(&counters->sparse_blob_count);
      uint32_t gid = atomic_fetch_add_explicit(blob_cnt_ptr, 1u, memory_order_relaxed);
      if (gid < sp.max_sparse_blobs) {
        GpuSparseBlob b;
        b.parent = gid;
        b.min_x = gmin_x;
        b.min_y = gmin_y;
        b.max_x = gmax_x;
        b.max_y = gmax_y;
        b.fg_count = cnt;
        b.level_pol = (pol << 8u) | L;
        b._pad = 0u;
        sparse_blobs[gid] = b;
        atomic_store_explicit(&s_xmask[idx], gid, memory_order_relaxed);
        atomic_store_explicit(&s_has_border, 1u, memory_order_relaxed);
      } else {
        atomic_store_explicit(&s_xmask[idx], 0xFFFFFFFFu, memory_order_relaxed);
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint32_t has_border = atomic_load_explicit(&s_has_border, memory_order_relaxed);
  if (has_border == 0u) {
    if (lid == 0u) {
      sparse_block_active[block_slot] = 0u;
    }
    return;
  }

  // Write 128 border pixel global IDs: [0..31]=top, [32..63]=bottom, [64..95]=left, [96..127]=right.
  uint32_t px_idx;
  if (lid < 32u) {
    px_idx = lid;                       // y = 0, x = lid
  } else if (lid < 64u) {
    px_idx = 31u * 32u + (lid - 32u);   // y = 31, x = lid - 32
  } else if (lid < 96u) {
    px_idx = (lid - 64u) * 32u;         // y = lid - 64, x = 0
  } else {
    px_idx = (lid - 96u) * 32u + 31u;   // y = lid - 96, x = 31
  }

  const uint32_t root = atomic_load_explicit(&s_parent[px_idx], memory_order_relaxed) & 0xFFFFu;
  const uint32_t out_gid = (root == 0xFFFFu)
      ? 0xFFFFFFFFu
      : atomic_load_explicit(&s_xmask[root], memory_order_relaxed);
  sparse_border_ids[block_slot * 128u + lid] = out_gid;

  if (lid == 0u) {
    sparse_block_active[block_slot] = 1u;
    device atomic_uint* bb_ptr =
        reinterpret_cast<device atomic_uint*>(&counters->sparse_border_block_count);
    uint32_t bpos = atomic_fetch_add_explicit(bb_ptr, 1u, memory_order_relaxed);
    sparse_border_blocks[bpos] = block_slot;
  }
}

// =============================================================================
// Kernel S2b: sparse_stitch_and_propose
// Dispatch: grid = (1, 1, 1), TG = (512, 1, 1) — single threadgroup!
//
// Because all threads execute within ONE threadgroup, threadgroup_barrier(mem_device)
// strictly synchronizes all 4 phases with ZERO extra Metal dispatches:
//   Phase 1: 8-connected seam stitching across active 32x32 block borders
//   Phase 2: Path compression + atomic bbox/count merge into component roots
//   Phase 3: Size/aspect/density filtering -> append to sparse_raw_crops[]
//   Phase 4: Cross-scale AABB IoU deduplication -> emit sparse_crops[] + crops_tg indirect args
// =============================================================================
kernel void sparse_stitch_and_propose(
    constant GpuFrameParams&     params               [[buffer(0)]],
    constant GpuSparseParams&    sp                   [[buffer(1)]],
    device const uint8_t*        sparse_block_active  [[buffer(2)]],
    device const uint32_t*       sparse_border_blocks [[buffer(3)]],
    device const uint32_t*       sparse_border_ids    [[buffer(4)]],
    device GpuSparseBlob*        sparse_blobs         [[buffer(5)]],
    device GpuSparseCrop*        sparse_raw_crops     [[buffer(6)]],
    device GpuSparseCrop*        sparse_crops         [[buffer(7)]],
    device GpuPipelineCounters*  counters             [[buffer(8)]],
    device GpuIndirectArgTable*  indirect_args        [[buffer(9)]],
    uint                         lid                  [[thread_index_in_threadgroup]],
    uint                         sg_id                [[simdgroup_index_in_threadgroup]],
    uint                         lane_id              [[thread_index_in_simdgroup]])
{
  const uint32_t num_bb = counters->sparse_border_block_count;
  const uint32_t num_blobs = min(counters->sparse_blob_count, sp.max_sparse_blobs);

  // Shared 28 KB SRAM pool (1 TG total -> zero occupancy penalty!):
  //   Phases 1-3: s_uf[7168] (SRAM Union-Find when num_blobs <= 7168 -> 10x faster than device atomics!)
  //   Phase 4:    s_rc[1792] (uint4 compact crop cache for zero-DRAM O(N^2) dedup!)
  threadgroup uint32_t s_pool_b[7168];
  threadgroup atomic_uint* s_uf = reinterpret_cast<threadgroup atomic_uint*>(s_pool_b);
  const bool use_sram_uf = (num_blobs <= 7168u);

  if (use_sram_uf) {
    for (uint32_t i = lid; i < num_blobs; i += 512u) {
      atomic_store_explicit(&s_uf[i], i, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // ---------------------------------------------------------------------------
  // Phase 1: SIMD-coalesced 8-connected seam stitching (16 SIMD groups = 16 blocks/step,
  // 32 lanes = 32 seam pixels, run-deduplicated via simd_shuffle_up -> 10x fewer atomics!)
  // ---------------------------------------------------------------------------
  for (uint32_t idx = sg_id; idx < num_bb; idx += 16u) {
    const uint32_t block_slot = sparse_border_blocks[idx];
    const uint32_t pol_slice = block_slot / sp.total_blocks_per_pol;
    const uint32_t b_local = block_slot - pol_slice * sp.total_blocks_per_pol;

    uint32_t L = 0u;
    for (uint32_t lv = 1u; lv < sp.num_levels; ++lv) {
      if (b_local >= sp.lvl_blk_off[lv]) {
        L = lv;
      }
    }
    const uint32_t bw_L = sp.lvl_blk_w[L];
    const uint32_t bh_L = sp.lvl_blk_h[L];
    const uint32_t rel = b_local - sp.lvl_blk_off[L];
    const uint32_t bx = rel % bw_L;
    const uint32_t by = rel / bw_L;

    const uint32_t base_off = block_slot * 128u;
    const uint32_t pol_base = pol_slice * sp.total_blocks_per_pol + sp.lvl_blk_off[L];

    // Right seam: skip neighbor read completely if our right border has 0 foreground pixels!
    if (bx + 1u < bw_L) {
      const uint32_t nb_slot = pol_base + by * bw_L + (bx + 1u);
      if (sparse_block_active[nb_slot] != 0u) {
        const uint32_t a = sparse_border_ids[base_off + 96u + lane_id];
        if (simd_any(a != 0xFFFFFFFFu)) {
          const uint32_t b = sparse_border_ids[nb_slot * 128u + 64u + lane_id];
          const uint32_t b_up = simd_shuffle_up(b, 1u);
          const uint32_t b_dn = simd_shuffle_down(b, 1u);
          uint32_t target_b = b;
          if (target_b == 0xFFFFFFFFu) {
            if (lane_id > 0u && b_up != 0xFFFFFFFFu)       target_b = b_up;
            else if (lane_id < 31u && b_dn != 0xFFFFFFFFu) target_b = b_dn;
          }
          const uint32_t prev_a = simd_shuffle_up(a, 1u);
          const uint32_t prev_tb = simd_shuffle_up(target_b, 1u);
          if (a != 0xFFFFFFFFu && target_b != 0xFFFFFFFFu &&
              (lane_id == 0u || a != prev_a || target_b != prev_tb)) {
            if (use_sram_uf) sm_tg_uf_union(s_uf, a, target_b);
            else             sm_dev_uf_union(sparse_blobs, a, target_b);
          }
        }
      }
    }

    // Bottom seam: skip neighbor read completely if our bottom border has 0 foreground pixels!
    if (by + 1u < bh_L) {
      const uint32_t nb_slot = pol_base + (by + 1u) * bw_L + bx;
      if (sparse_block_active[nb_slot] != 0u) {
        const uint32_t a = sparse_border_ids[base_off + 32u + lane_id];
        if (simd_any(a != 0xFFFFFFFFu)) {
          const uint32_t b = sparse_border_ids[nb_slot * 128u + lane_id];
          const uint32_t b_up = simd_shuffle_up(b, 1u);
          const uint32_t b_dn = simd_shuffle_down(b, 1u);
          uint32_t target_b = b;
          if (target_b == 0xFFFFFFFFu) {
            if (lane_id > 0u && b_up != 0xFFFFFFFFu)       target_b = b_up;
            else if (lane_id < 31u && b_dn != 0xFFFFFFFFu) target_b = b_dn;
          }
          const uint32_t prev_a = simd_shuffle_up(a, 1u);
          const uint32_t prev_tb = simd_shuffle_up(target_b, 1u);
          if (a != 0xFFFFFFFFu && target_b != 0xFFFFFFFFu &&
              (lane_id == 0u || a != prev_a || target_b != prev_tb)) {
            if (use_sram_uf) sm_tg_uf_union(s_uf, a, target_b);
            else             sm_dev_uf_union(sparse_blobs, a, target_b);
          }
        }
      }

      // Diagonal corners (only lanes 0 and 1 needed)
      if (lane_id == 0u && bx + 1u < bw_L) {
        const uint32_t nb_slot = pol_base + (by + 1u) * bw_L + (bx + 1u);
        if (sparse_block_active[nb_slot] != 0u) {
          const uint32_t a = sparse_border_ids[base_off + 32u + 31u];
          if (a != 0xFFFFFFFFu) {
            const uint32_t b = sparse_border_ids[nb_slot * 128u + 0u];
            if (b != 0xFFFFFFFFu) {
              if (use_sram_uf) sm_tg_uf_union(s_uf, a, b);
              else             sm_dev_uf_union(sparse_blobs, a, b);
            }
          }
        }
      }
      if (lane_id == 1u && bx > 0u) {
        const uint32_t nb_slot = pol_base + (by + 1u) * bw_L + (bx - 1u);
        if (sparse_block_active[nb_slot] != 0u) {
          const uint32_t a = sparse_border_ids[base_off + 32u + 0u];
          if (a != 0xFFFFFFFFu) {
            const uint32_t b = sparse_border_ids[nb_slot * 128u + 31u];
            if (b != 0xFFFFFFFFu) {
              if (use_sram_uf) sm_tg_uf_union(s_uf, a, b);
              else             sm_dev_uf_union(sparse_blobs, a, b);
            }
          }
        }
      }
    }
  }

  if (use_sram_uf) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    threadgroup_barrier(mem_flags::mem_device);
  }

  // ---------------------------------------------------------------------------
  // Phase 2: Flatten roots & atomically merge bboxes + fg_count into root blobs
  // ---------------------------------------------------------------------------
  for (uint32_t i = lid; i < num_blobs; i += 512u) {
    const uint32_t r = use_sram_uf ? sm_tg_uf_find(s_uf, i) : sm_dev_uf_find(sparse_blobs, i);
    if (r != i) {
      if (use_sram_uf) {
        atomic_store_explicit(&s_uf[i], r, memory_order_relaxed);
      } else {
        device atomic_uint* p_ptr = reinterpret_cast<device atomic_uint*>(&sparse_blobs[i].parent);
        atomic_store_explicit(p_ptr, r, memory_order_relaxed);
      }
      const GpuSparseBlob bi = sparse_blobs[i];
      atomic_fetch_min_explicit(reinterpret_cast<device atomic_uint*>(&sparse_blobs[r].min_x),
                                bi.min_x, memory_order_relaxed);
      atomic_fetch_min_explicit(reinterpret_cast<device atomic_uint*>(&sparse_blobs[r].min_y),
                                bi.min_y, memory_order_relaxed);
      atomic_fetch_max_explicit(reinterpret_cast<device atomic_uint*>(&sparse_blobs[r].max_x),
                                bi.max_x, memory_order_relaxed);
      atomic_fetch_max_explicit(reinterpret_cast<device atomic_uint*>(&sparse_blobs[r].max_y),
                                bi.max_y, memory_order_relaxed);
      atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>(&sparse_blobs[r].fg_count),
                                bi.fg_count, memory_order_relaxed);
    }
  }

  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  // ---------------------------------------------------------------------------
  // Phase 3: Filter merged root blobs and append to sparse_raw_crops[]
  // ---------------------------------------------------------------------------
  for (uint32_t i = lid; i < num_blobs; i += 512u) {
    if (use_sram_uf) {
      if (atomic_load_explicit(&s_uf[i], memory_order_relaxed) != i) continue;
    }
    const GpuSparseBlob b = sparse_blobs[i];
    if (!use_sram_uf && b.parent != i) continue;
    const uint32_t L = b.level_pol & 0xFFu;
    const uint32_t pol = (b.level_pol >> 8u) & 0xFFu;
    GpuSparseCrop crop;
    if (sm_filter_blob_to_crop(params, sp, L, pol,
                               b.min_x, b.min_y, b.max_x, b.max_y, b.fg_count, crop)) {
      sm_append_raw_crop(sp, sparse_raw_crops, counters, crop);
    }
  }

  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  // ---------------------------------------------------------------------------
  // Phase 4: SRAM-cached cross-scale AABB IoU deduplication & indirect arg write
  // Reuses s_pool_b as split s_rc_box[1792] (8B) + s_rc_meta[1792] (8B) so the
  // 99% of non-overlapping pairs read only 8 bytes from SRAM!
  // ---------------------------------------------------------------------------
  const uint32_t raw_cnt = min(counters->sparse_raw_crop_count, sp.max_raw_crops);
  threadgroup atomic_uint s_out_cnt;
  threadgroup uint2* s_rc_box  = reinterpret_cast<threadgroup uint2*>(s_pool_b);
  threadgroup uint2* s_rc_meta = reinterpret_cast<threadgroup uint2*>(s_pool_b + 3584);
  if (lid == 0u) {
    atomic_store_explicit(&s_out_cnt, 0u, memory_order_relaxed);
  }
  const uint32_t sram_cnt = min(raw_cnt, 1792u);
  if (raw_cnt > 0u) {
    for (uint32_t i = lid; i < sram_cnt; i += 512u) {
      const GpuSparseCrop c = sparse_raw_crops[i];
      const uint32_t bw = c.x1 - c.x0 + 1u;
      const uint32_t bh = c.y1 - c.y0 + 1u;
      const uint32_t span = max(bw, bh) / (sp.base_stride << c.scale);
      const uint32_t dist = uint32_t(abs(int(span) - 24));
      s_rc_box[i]  = uint2((c.x0 & 0xFFFFu) | (c.y0 << 16u),
                           (c.x1 & 0xFFFFu) | (c.y1 << 16u));
      s_rc_meta[i] = uint2((dist & 0xFFFFu) | (c.scale << 16u) | (c.polarity << 24u),
                           bw * bh);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint32_t i = lid; i < raw_cnt; i += 512u) {
    uint32_t ix0_a, iy0_a, ix1_a, iy1_a, dist_i, scale_i, pol_i, area_iu;
    if (i < sram_cnt) {
      const uint2 pb = s_rc_box[i];
      const uint2 pm = s_rc_meta[i];
      ix0_a = pb.x & 0xFFFFu; iy0_a = pb.x >> 16u;
      ix1_a = pb.y & 0xFFFFu; iy1_a = pb.y >> 16u;
      dist_i = pm.x & 0xFFFFu; scale_i = (pm.x >> 16u) & 0xFFu; pol_i = pm.x >> 24u;
      area_iu = pm.y;
    } else {
      const GpuSparseCrop ci = sparse_raw_crops[i];
      ix0_a = ci.x0; iy0_a = ci.y0; ix1_a = ci.x1; iy1_a = ci.y1;
      const uint32_t bw = ix1_a - ix0_a + 1u;
      const uint32_t bh = iy1_a - iy0_a + 1u;
      dist_i = uint32_t(abs(int(max(bw, bh) / (sp.base_stride << ci.scale)) - 24));
      scale_i = ci.scale; pol_i = ci.polarity;
      area_iu = bw * bh;
    }

    const float area_i = float(area_iu);
    bool suppressed = false;

    for (uint32_t j = 0u; j < raw_cnt; ++j) {
      if (j == i) continue;
      uint32_t jx0, jy0, jx1, jy1, dist_j, scale_j, pol_j, area_ju;
      if (j < sram_cnt) {
        const uint2 qb = s_rc_box[j];
        jx0 = qb.x & 0xFFFFu; jy0 = qb.x >> 16u;
        jx1 = qb.y & 0xFFFFu; jy1 = qb.y >> 16u;
        if (jx1 < ix0_a || ix1_a < jx0 || jy1 < iy0_a || iy1_a < jy0) continue;
        const uint2 qm = s_rc_meta[j];
        dist_j = qm.x & 0xFFFFu; scale_j = (qm.x >> 16u) & 0xFFu; pol_j = qm.x >> 24u;
        area_ju = qm.y;
      } else {
        const GpuSparseCrop cj = sparse_raw_crops[j];
        jx0 = cj.x0; jy0 = cj.y0; jx1 = cj.x1; jy1 = cj.y1;
        if (jx1 < ix0_a || ix1_a < jx0 || jy1 < iy0_a || iy1_a < jy0) continue;
        const uint32_t bw = jx1 - jx0 + 1u;
        const uint32_t bh = jy1 - jy0 + 1u;
        dist_j = uint32_t(abs(int(max(bw, bh) / (sp.base_stride << cj.scale)) - 24));
        scale_j = cj.scale; pol_j = cj.polarity;
        area_ju = bw * bh;
      }

      if (pol_j != pol_i) continue;
      const bool j_better = (dist_j < dist_i) ||
                            (dist_j == dist_i && (scale_j < scale_i ||
                            (scale_j == scale_i && (area_ju > area_iu || (area_ju == area_iu && j < i)))));
      if (!j_better) continue;

      const uint32_t ox0 = max(ix0_a, jx0);
      const uint32_t oy0 = max(iy0_a, jy0);
      const uint32_t ox1 = min(ix1_a, jx1);
      const uint32_t oy1 = min(iy1_a, jy1);
      const float inter = float((ox1 - ox0 + 1u) * (oy1 - oy0 + 1u));
      const float uni = area_i + float(area_ju) - inter;
      if (uni > 0.0f && (inter / uni) > 0.55f) {
        suppressed = true;
        break;
      }
    }

    if (!suppressed) {
      uint32_t dst = atomic_fetch_add_explicit(&s_out_cnt, 1u, memory_order_relaxed);
      if (dst < sp.max_sparse_crops) {
        sparse_crops[dst] = sparse_raw_crops[i];
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (lid == 0u) {
    uint32_t final_crops = atomic_load_explicit(&s_out_cnt, memory_order_relaxed);
    if (final_crops > sp.max_sparse_crops) {
      final_crops = sp.max_sparse_crops;
      counters->overflow_flags |= GPU_APRILTAG_OVERFLOW_SPARSE_CROPS;
    }
    const uint32_t num_pols = (sp.polarity_mask == 3u) ? 2u : 1u;
    const uint32_t total_blocks = sp.total_blocks_per_pol * num_pols;
    counters->sparse_crop_count = final_crops;
    counters->candidate_quad_count = final_crops;
    counters->valid_blob_count = num_blobs;
    counters->total_tiles = total_blocks;
    counters->active_tile_count = min(num_bb, total_blocks);
    indirect_args->crops_tg.threadgroups_x = final_crops;
    indirect_args->crops_tg.threadgroups_y = 1u;
    indirect_args->crops_tg.threadgroups_z = 1u;
  }
}

#else
// =============================================================================
// SAFE-MATH 32 KB SRAM CROP REFINEMENT & DECODE MEGAKERNEL (S3)
// Compiled in library_safe_ with MTLMathModeSafe!
//
// Dispatch: Indirect (indirect_args->crops_tg), TG = (128, 1, 1) (4 SIMD groups)
// Peak Threadgroup SRAM: ~15.7 KB (strictly <= 16 KB for 2x+ TG occupancy!).
//
// Phase A: Adaptive-stride <= 48x48 crop load + 4x4 adaptive threshold + run-collapsed UF
//          + target border isolation + exterior-only boundary edge extraction
// Phase B: 512-bin angular bucketing + batched moments + 1-barrier maxima + C(K,4) quad fit
// Phase C: Full-res Stage 5 edge refinement (edge-local (s,n) Huber IRLS + blur-adaptive
//          centroid/midpoint locator + CameraIntrinsics undistortion + corner_cov[4][3])
// Phase D: Full-res Stage 6 homography + bilinear graymodel + Laplacian sharpening
//          + 2-stage Hamming shortlist + FP32 Soft-Decision LLR + 8-connected 3-bit gate
// =============================================================================

static inline float sm_cross2(float2 a, float2 b) {
  return a.x * b.y - a.y * b.x;
}

static inline uint32_t sm_crop_uf_find(threadgroup atomic_uint* parent, uint32_t x) {
  uint32_t p = atomic_load_explicit(&parent[x], memory_order_relaxed);
  while (p != x) {
    uint32_t gp = atomic_load_explicit(&parent[p], memory_order_relaxed);
    if (gp != p) {
      atomic_fetch_min_explicit(&parent[x], gp, memory_order_relaxed);
    }
    x = p;
    p = gp;
  }
  return x;
}

static inline void sm_crop_uf_union(threadgroup atomic_uint* parent, uint32_t a, uint32_t b) {
  while (true) {
    a = sm_crop_uf_find(parent, a);
    b = sm_crop_uf_find(parent, b);
    if (a == b) return;
    uint32_t hi = max(a, b);
    uint32_t lo = min(a, b);
    uint32_t old = atomic_fetch_min_explicit(&parent[hi], lo, memory_order_relaxed);
    if (old == hi) return;
    a = old;
    b = lo;
  }
}

static inline uint4 sm_tg_bbox_u128(
    uint32_t l_min_x,
    uint32_t l_max_x,
    uint32_t l_min_y,
    uint32_t l_max_y,
    uint32_t sg_id,
    uint32_t lane_id,
    threadgroup uint4* s_sg4)
{
  uint4 sg_v = uint4(simd_min(l_min_x), simd_max(l_max_x),
                     simd_min(l_min_y), simd_max(l_max_y));
  if (lane_id == 0u) s_sg4[sg_id] = sg_v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint4 out = uint4(0xFFFFFFFFu, 0u, 0xFFFFFFFFu, 0u);
  for (uint32_t g = 0u; g < 4u; ++g) {
    uint4 v = s_sg4[g];
    out.x = min(out.x, v.x);
    out.y = max(out.y, v.y);
    out.z = min(out.z, v.z);
    out.w = max(out.w, v.w);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return out;
}

static inline uint32_t sm_tg_exclusive_scan_u128(
    uint32_t val,
    uint32_t sg_id,
    uint32_t lane_id,
    threadgroup uint32_t* s_sg,
    thread uint32_t& out_total)
{
  uint32_t lane_excl = simd_prefix_exclusive_sum(val);
  uint32_t sg_tot = simd_sum(val);
  if (lane_id == 0u) s_sg[sg_id] = sg_tot;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint32_t prefix = 0u;
  uint32_t total = 0u;
  for (uint32_t g = 0u; g < 4u; ++g) {
    if (g < sg_id) prefix += s_sg[g];
    total += s_sg[g];
  }
  out_total = total;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return lane_excl + prefix;
}

static inline void sm_query_prefix(
    uint32_t idx,
    float cx_w,
    float cy_w,
    threadgroup const uint32_t* s_xy,
    threadgroup const float* s_mx,
    threadgroup const float* s_my,
    threadgroup const float* s_mxx,
    threadgroup const float* s_myy,
    threadgroup const float* s_mxy,
    thread float& out_mx,
    thread float& out_my,
    thread float& out_mxx,
    thread float& out_myy,
    thread float& out_mxy)
{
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
    out_mx = 0.0f; out_my = 0.0f; out_mxx = 0.0f; out_myy = 0.0f; out_mxy = 0.0f;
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

static inline float4 sm_fit_line(
    uint32_t i0,
    uint32_t i1,
    uint32_t N,
    float cx_w,
    float cy_w,
    threadgroup const uint32_t* s_xy,
    threadgroup const float* s_mx,
    threadgroup const float* s_my,
    threadgroup const float* s_mxx,
    threadgroup const float* s_myy,
    threadgroup const float* s_mxy,
    bool need_params,
    thread float& err_out,
    thread float& mse_out)
{
  float Mx, My, Mxx, Myy, Mxy;
  uint32_t count;

  if (i0 < i1) {
    count = i1 - i0 + 1u;
    sm_query_prefix(i1, cx_w, cy_w, s_xy, s_mx, s_my, s_mxx, s_myy, s_mxy,
                    Mx, My, Mxx, Myy, Mxy);
    if (i0 > 0u) {
      float ax, ay, axx, ayy, axy;
      sm_query_prefix(i0 - 1u, cx_w, cy_w, s_xy, s_mx, s_my, s_mxx, s_myy, s_mxy,
                      ax, ay, axx, ayy, axy);
      Mx -= ax; My -= ay; Mxx -= axx; Myy -= ayy; Mxy -= axy;
    }
  } else {
    count = N - i0 + i1 + 1u;
    uint32_t last_b = (N - 1u) >> 2u;
    float tx = s_mx[last_b], ty = s_my[last_b], txx = s_mxx[last_b], tyy = s_myy[last_b], txy = s_mxy[last_b];
    float ax, ay, axx, ayy, axy;
    sm_query_prefix(i0 - 1u, cx_w, cy_w, s_xy, s_mx, s_my, s_mxx, s_myy, s_mxy,
                    ax, ay, axx, ayy, axy);
    float bx, by, bxx, byy, bxy;
    sm_query_prefix(i1, cx_w, cy_w, s_xy, s_mx, s_my, s_mxx, s_myy, s_mxy,
                    bx, by, bxx, byy, bxy);
    Mx  = (tx  - ax)  + bx;
    My  = (ty  - ay)  + by;
    Mxx = (txx - axx) + bxx;
    Myy = (tyy - ayy) + byy;
    Mxy = (txy - axy) + bxy;
  }

  float inv_n = 1.0f / float(max(count, 1u));
  float Ex = Mx * inv_n;
  float Ey = My * inv_n;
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
  float nx1 = Cxx - eig_big, ny1 = Cxy, m1 = nx1 * nx1 + ny1 * ny1;
  float nx2 = Cxy, ny2 = Cyy - eig_big, m2 = nx2 * nx2 + ny2 * ny2;

  float nx, ny, m;
  if (m1 > m2) { nx = nx1; ny = ny1; m = m1; }
  else         { nx = nx2; ny = ny2; m = m2; }

  float len = sqrt(m);
  if (len < 1e-7f) {
    nx = 0.0f; ny = 0.0f;
  } else {
    float inv_len = 1.0f / len;
    nx *= inv_len;
    ny *= inv_len;
  }
  return float4(Ex + cx_w, Ey + cy_w, nx, ny);
}

static inline void sm_decode_comb4(
    uint32_t tid,
    uint32_t K,
    thread uint32_t& m0,
    thread uint32_t& m1,
    thread uint32_t& m2,
    thread uint32_t& m3)
{
  uint32_t rem = tid;
  m0 = 0u;
  for (uint32_t a = 0u; a + 3u < K; ++a) {
    uint32_t n = K - 1u - a;
    uint32_t c = (n * (n - 1u) * (n - 2u)) / 6u;
    if (rem < c) { m0 = a; break; }
    rem -= c;
  }
  m1 = m0 + 1u;
  for (uint32_t b = m0 + 1u; b + 2u < K; ++b) {
    uint32_t n = K - 1u - b;
    uint32_t c = (n * (n - 1u)) / 2u;
    if (rem < c) { m1 = b; break; }
    rem -= c;
  }
  m2 = m1 + 1u;
  for (uint32_t c_idx = m1 + 1u; c_idx + 1u < K; ++c_idx) {
    uint32_t cnt = K - 1u - c_idx;
    if (rem < cnt) { m2 = c_idx; break; }
    rem -= cnt;
  }
  m3 = m2 + 1u + rem;
}

kernel void sram_crop_refine_and_decode(
    constant GpuFrameParams&          params       [[buffer(0)]],
    device const uint8_t*             full_gray    [[buffer(1)]],
    device const GpuSparseCrop*       sparse_crops [[buffer(2)]],
    device const GpuTagFamilyDesc*    family_descs [[buffer(3)]],
    device const uint64_t*            family_codes [[buffer(4)]],
    device GpuTagDetection*           detections   [[buffer(5)]],
    device GpuPipelineCounters*       counters     [[buffer(6)]],
    uint                              tg_id        [[threadgroup_position_in_grid]],
    uint                              lid          [[thread_index_in_threadgroup]],
    uint                              simd_gid     [[simdgroup_index_in_threadgroup]],
    uint                              simd_lane    [[thread_index_in_simdgroup]])
{
  const uint32_t crop_count = counters->sparse_crop_count;
  if (tg_id >= crop_count) {
    return;
  }

  // ===========================================================================
  // Unified <= 15.6 KB Threadgroup SRAM Pool (<= 16 KB -> 2x occupancy on Apple Silicon!)
  // TG = 128 threads (4 SIMD groups), max crop = 48x48 (2,304 pixels).
  //   s_pool[3456] = 13,824 bytes, reused cleanly across Phase A, Phase B, Phase D:
  //     Phase A:
  //       s_gray   [0..575]      (2,304 B, uint8_t[2304]) -> reused for s_xy[512] during edge extract!
  //       s_thresh [576..1151]   (2,304 B, uint8_t[2304])
  //       s_parent [1152..3455]  (9,216 B, atomic_uint[2304])
  //     Phase B:
  //       s_xy          [0..511]     (2,048 B, uint32_t[512])
  //       s_buf         [512..1023]  (2,048 B, float[512])
  //       s_raw_moments [1024..1663] (2,560 B, 5 * 128 floats)
  //     Phase D:
  //       s_grid    [0..143]   (576 B)
  //       s_llr_rot [256..511] (1,024 B, 4 x 64 floats)
  // ===========================================================================
  threadgroup uint32_t s_pool[3456];
  threadgroup uint8_t  s_tmin[144];
  threadgroup uint8_t  s_tmax[144];
  threadgroup uint8_t  s_tthr[144];
  threadgroup float    s_sg_f[4];
  threadgroup uint32_t s_sg_u[4];
  threadgroup uint4    s_sg_u4[4];
  threadgroup uint16_t s_maxima[16];
  threadgroup uint32_t s_scalar[8];
  threadgroup float4   s_lines[4];
  threadgroup float2   s_tangents[4];
  threadgroup float2   s_var_bs[4];
  threadgroup uint32_t s_line_ok[4];
  threadgroup float2   s_quad_pts[4];
  threadgroup float2   s_u_pts[4];
  threadgroup float3   s_quad_cov[4];
  threadgroup float    s_H[9];
  threadgroup float    s_H_sample[9];
  threadgroup float    s_gm[2][18];
  threadgroup float    s_white_C[3];
  threadgroup float    s_black_C[3];
  threadgroup uint32_t s_gm_ok[2];
  threadgroup uint32_t s_code_lo[2];
  threadgroup uint32_t s_code_hi[2];
  threadgroup float    s_scores[2][4];
  threadgroup uint64_t s_rcodes[4];
  threadgroup float    s_margin;

  const GpuSparseCrop crop = sparse_crops[tg_id];
  const uint32_t fw = params.full_width;
  const uint32_t fh = params.full_height;
  const uint32_t fstride = params.full_stride;

  const uint32_t bw_full = crop.x1 - crop.x0 + 1u;
  const uint32_t bh_full = crop.y1 - crop.y0 + 1u;
  const uint32_t max_full = max(bw_full, bh_full);
  const uint32_t pad = clamp(max_full / 7u, 4u, 20u);

  const uint32_t wx0 = (crop.x0 > pad) ? (crop.x0 - pad) : 0u;
  const uint32_t wy0 = (crop.y0 > pad) ? (crop.y0 - pad) : 0u;
  const uint32_t wx1 = min(crop.x1 + pad, fw - 1u);
  const uint32_t wy1 = min(crop.y1 + pad, fh - 1u);

  const uint32_t win_w = wx1 - wx0 + 1u;
  const uint32_t win_h = wy1 - wy0 + 1u;
  const uint32_t crop_step = max(1u, (max(win_w, win_h) + 47u) / 48u);
  const uint32_t cw = min(48u, (win_w + crop_step - 1u) / crop_step);
  const uint32_t ch = min(48u, (win_h + crop_step - 1u) / crop_step);
  if (cw < 8u || ch < 8u) {
    return;
  }

  // ===========================================================================
  // Phase A: Load <= 48x48 Crop -> 4x4 Adaptive Threshold -> Run-Collapsed UF -> Outer Edges
  // ===========================================================================
  threadgroup uint8_t*     s_gray   = reinterpret_cast<threadgroup uint8_t*>(s_pool + 0);
  threadgroup uint8_t*     s_thresh = reinterpret_cast<threadgroup uint8_t*>(s_pool + 576);
  threadgroup atomic_uint* s_parent = reinterpret_cast<threadgroup atomic_uint*>(s_pool + 1152);

  const uint32_t total_px = cw * ch;

  for (uint32_t i = lid; i < total_px; i += 128u) {
    const uint32_t cy = i / cw;
    const uint32_t cx = i - cy * cw;
    uint8_t val;
    if (crop_step == 1u) {
      const uint32_t fx = min(wx0 + cx, fw - 1u);
      const uint32_t fy = min(wy0 + cy, fh - 1u);
      val = full_gray[fy * fstride + fx];
    } else if ((crop_step & 1u) == 1u) {
      const uint32_t off = crop_step >> 1u;
      const uint32_t fx = min(wx0 + cx * crop_step + off, fw - 1u);
      const uint32_t fy = min(wy0 + cy * crop_step + off, fh - 1u);
      val = full_gray[fy * fstride + fx];
    } else {
      const uint32_t off = (crop_step >> 1u) - 1u;
      const uint32_t fx0 = min(wx0 + cx * crop_step + off, fw - 1u);
      const uint32_t fx1 = min(fx0 + 1u, fw - 1u);
      const uint32_t fy0 = min(wy0 + cy * crop_step + off, fh - 1u);
      const uint32_t fy1 = min(fy0 + 1u, fh - 1u);
      uint32_t sum = uint32_t(full_gray[fy0 * fstride + fx0]) +
                     uint32_t(full_gray[fy0 * fstride + fx1]) +
                     uint32_t(full_gray[fy1 * fstride + fx0]) +
                     uint32_t(full_gray[fy1 * fstride + fx1]);
      val = uint8_t((sum + 2u) >> 2u);
    }
    s_gray[i] = val;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Compute 4x4 tile min/max (<= 12x12 = 144 tiles).
  const uint32_t tw = (cw + 3u) >> 2u;
  const uint32_t th = (ch + 3u) >> 2u;
  const uint32_t ntiles = tw * th;
  for (uint32_t t = lid; t < ntiles; t += 128u) {
    const uint32_t ty = t / tw;
    const uint32_t tx = t - ty * tw;
    const uint32_t y_end = min(ty * 4u + 4u, ch);
    const uint32_t x_end = min(tx * 4u + 4u, cw);
    uint8_t mn = 255u;
    uint8_t mx = 0u;
    for (uint32_t y = ty * 4u; y < y_end; ++y) {
      const uint32_t ro = y * cw;
      for (uint32_t x = tx * 4u; x < x_end; ++x) {
        uint8_t v = s_gray[ro + x];
        mn = min(mn, v);
        mx = max(mx, v);
      }
    }
    s_tmin[t] = mn;
    s_tmax[t] = mx;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Precompute 3x3 tile-neighborhood threshold ONCE per tile (144 tiles instead of 2304 pixels!).
  const uint32_t min_wb = max(params.min_white_black_diff, 5u);
  const uint8_t fg_val = (crop.polarity != 0u) ? 255u : 0u;
  const uint8_t bg_val = 255u - fg_val;

  for (uint32_t t = lid; t < ntiles; t += 128u) {
    const int ty = int(t / tw);
    const int tx = int(t - uint32_t(ty) * tw);
    uint8_t nb_min = 255u;
    uint8_t nb_max = 0u;
    for (int dy = -1; dy <= 1; ++dy) {
      const int nty = clamp(ty + dy, 0, int(th) - 1);
      for (int dx = -1; dx <= 1; ++dx) {
        const int ntx = clamp(tx + dx, 0, int(tw) - 1);
        const uint32_t tidx = uint32_t(nty) * tw + uint32_t(ntx);
        nb_min = min(nb_min, s_tmin[tidx]);
        nb_max = max(nb_max, s_tmax[tidx]);
      }
    }
    if (uint32_t(nb_max) - uint32_t(nb_min) >= min_wb) {
      s_tthr[t] = uint8_t((uint32_t(nb_min) + uint32_t(nb_max)) >> 1u);
    } else {
      s_tthr[t] = 0xFFu;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint32_t i = lid; i < total_px; i += 128u) {
    const uint32_t cy = i / cw;
    const uint32_t cx = i - cy * cw;
    const uint8_t thr = s_tthr[(cy >> 2u) * tw + (cx >> 2u)];
    s_thresh[i] = (thr == 0xFFu) ? 127u : ((s_gray[i] > thr) ? 255u : 0u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Horizontal run-length parent init (0 atomics! Collapses every row run to its left start).
  for (uint32_t row = lid; row < ch; row += 128u) {
    const uint32_t base = row * cw;
    uint8_t prev_v = 127u;
    uint32_t run_head = base;
    for (uint32_t cx = 0u; cx < cw; ++cx) {
      const uint32_t idx = base + cx;
      const uint8_t v = s_thresh[idx];
      if (v != prev_v) {
        run_head = idx;
        prev_v = v;
      }
      atomic_store_explicit(&s_parent[idx], run_head, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Vertical-only run merging (8-connected for fg_val, 4-connected for bg_val):
  // Only union when vertical neighbor starts a new overlap segment -> ~15x fewer SRAM atomics!
  for (uint32_t i = lid; i < total_px; i += 128u) {
    const uint8_t v0 = s_thresh[i];
    if (v0 == 127u) continue;
    const uint32_t cy = i / cw;
    if (cy + 1u >= ch) continue;
    const uint32_t cx = i - cy * cw;

    const uint32_t dn = i + cw;
    const bool same_dn = (s_thresh[dn] == v0);
    if (same_dn) {
      const bool prev_same = (cx > 0u && s_thresh[i - 1u] == v0 && s_thresh[dn - 1u] == v0);
      if (!prev_same) {
        sm_crop_uf_union(s_parent,
                         atomic_load_explicit(&s_parent[i], memory_order_relaxed),
                         atomic_load_explicit(&s_parent[dn], memory_order_relaxed));
      }
    } else if (v0 == fg_val) {
      if (cx + 1u < cw && s_thresh[dn + 1u] == v0) {
        sm_crop_uf_union(s_parent,
                         atomic_load_explicit(&s_parent[i], memory_order_relaxed),
                         atomic_load_explicit(&s_parent[dn + 1u], memory_order_relaxed));
      }
      if (cx > 0u && s_thresh[dn - 1u] == v0) {
        sm_crop_uf_union(s_parent,
                         atomic_load_explicit(&s_parent[i], memory_order_relaxed),
                         atomic_load_explicit(&s_parent[dn - 1u], memory_order_relaxed));
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Flatten UF parents completely (low 12 bits hold root index in [0..2303]).
  for (uint32_t i = lid; i < total_px; i += 128u) {
    if (s_thresh[i] != 127u) {
      uint32_t r = sm_crop_uf_find(s_parent, i);
      atomic_store_explicit(&s_parent[i], r, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Vote for target foreground root inside the proposal bbox (using upper 20 bits of s_parent[r]).
  const uint32_t bx0 = (crop.x0 - wx0) / crop_step;
  const uint32_t by0 = (crop.y0 - wy0) / crop_step;
  const uint32_t bx1 = min(cw - 1u, (crop.x1 - wx0) / crop_step);
  const uint32_t by1 = min(ch - 1u, (crop.y1 - wy0) / crop_step);

  for (uint32_t i = lid; i < total_px; i += 128u) {
    if (s_thresh[i] != fg_val) continue;
    const uint32_t cy = i / cw;
    const uint32_t cx = i - cy * cw;
    if (cx >= bx0 && cx <= bx1 && cy >= by0 && cy <= by1) {
      const uint32_t r = atomic_load_explicit(&s_parent[i], memory_order_relaxed) & 0xFFFu;
      atomic_fetch_add_explicit(&s_parent[r], 1u << 12u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint32_t best_cnt = 0u;
  uint32_t best_root = 0xFFFFFFFFu;
  for (uint32_t i = lid; i < total_px; i += 128u) {
    const uint32_t val = atomic_load_explicit(&s_parent[i], memory_order_relaxed);
    const uint32_t cnt = val >> 12u;
    if (cnt > best_cnt) {
      best_cnt = cnt;
      best_root = i;
    }
  }
  {
    const uint32_t sg_max = simd_max(best_cnt);
    const uint32_t cand = (best_cnt == sg_max && best_cnt > 0u) ? best_root : 0xFFFFFFFFu;
    const uint32_t sg_r = simd_min(cand);
    if (simd_lane == 0u) {
      s_sg_u[simd_gid] = sg_max;
      s_sg_f[simd_gid] = as_type<float>(sg_r);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0u) {
      uint32_t c = (simd_lane < 4u) ? s_sg_u[simd_lane] : 0u;
      uint32_t r = (simd_lane < 4u) ? as_type<uint32_t>(s_sg_f[simd_lane]) : 0xFFFFFFFFu;
      uint32_t gm = simd_max(c);
      uint32_t gr = simd_min((c == gm && gm > 0u) ? r : 0xFFFFFFFFu);
      if (simd_lane == 0u) {
        s_scalar[0] = gr;
        s_scalar[1] = gm;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint32_t target_root = s_scalar[0];
  if (target_root >= total_px || s_scalar[1] < 8u) {
    return;
  }

  uint32_t l_fmin_x = 0xFFFFFFFFu, l_fmax_x = 0u, l_fmin_y = 0xFFFFFFFFu, l_fmax_y = 0u;
  for (uint32_t i = lid; i < total_px; i += 128u) {
    const uint32_t r = atomic_load_explicit(&s_parent[i], memory_order_relaxed) & 0xFFFu;
    atomic_store_explicit(&s_parent[i], r, memory_order_relaxed);
    if (s_thresh[i] == fg_val && r == target_root) {
      const uint32_t cy = i / cw;
      const uint32_t cx = i - cy * cw;
      l_fmin_x = min(l_fmin_x, cx);
      l_fmax_x = max(l_fmax_x, cx);
      l_fmin_y = min(l_fmin_y, cy);
      l_fmax_y = max(l_fmax_y, cy);
    }
  }
  const uint4 fg_bb = sm_tg_bbox_u128(l_fmin_x, l_fmax_x, l_fmin_y, l_fmax_y,
                                      simd_gid, simd_lane, s_sg_u4);
  const uint32_t fg_min_x = fg_bb.x;
  const uint32_t fg_max_x = fg_bb.y;
  const uint32_t fg_min_y = fg_bb.z;
  const uint32_t fg_max_y = fg_bb.w;

  const uint32_t fg_w = fg_max_x - fg_min_x + 1u;
  const uint32_t fg_h = fg_max_y - fg_min_y + 1u;
  if (fg_w < 5u || fg_h < 5u || fg_w > fg_h * 6u || fg_h > fg_w * 6u ||
      s_scalar[1] * 100u > fg_w * fg_h * 92u) {
    return;
  }

  // Mark exterior background roots with bit 31 in s_parent[bg_root].
  for (uint32_t i = lid; i < total_px; i += 128u) {
    if (s_thresh[i] != bg_val) continue;
    const uint32_t cy = i / cw;
    const uint32_t cx = i - cy * cw;
    if (cx <= fg_min_x || cx >= fg_max_x || cy <= fg_min_y || cy >= fg_max_y ||
        cx == 0u || cy == 0u || cx + 1u == cw || cy + 1u == ch) {
      const uint32_t br = atomic_load_explicit(&s_parent[i], memory_order_relaxed) & 0xFFFu;
      atomic_fetch_or_explicit(&s_parent[br], 1u << 31u, memory_order_relaxed);
    }
  }
  if (lid == 0u) {
    s_scalar[2] = 0u;  // edge_count
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Extract exterior boundary edges into s_xy[512] (overlaid on s_gray at s_pool[0..511]).
  threadgroup uint32_t* s_xy = s_pool + 0;
  threadgroup atomic_uint* a_edge_cnt = reinterpret_cast<threadgroup atomic_uint*>(&s_scalar[2]);

  const int8_t dx_lut[4] = { 1, 0, 1, -1 };
  const int8_t dy_lut[4] = { 0, 1, 1,  1 };

  for (uint32_t i = lid; i < total_px; i += 128u) {
    const uint8_t v0 = s_thresh[i];
    if (v0 == 127u) continue;
    const uint32_t cy = i / cw;
    const uint32_t cx = i - cy * cw;
    const uint32_t r0 = atomic_load_explicit(&s_parent[i], memory_order_relaxed) & 0xFFFu;
    const bool is_fg0 = (v0 == fg_val && r0 == target_root);
    const bool is_bg0 = (v0 == bg_val &&
                         (atomic_load_explicit(&s_parent[r0], memory_order_relaxed) & (1u << 31u)) != 0u);
    if (!is_fg0 && !is_bg0) continue;

    bool prev_diag_connected = false;
    if (cx > 0u && cy + 1u < ch) {
      const uint8_t vp0 = s_thresh[i - 1u];
      const uint8_t vp1 = s_thresh[i + cw];
      if (uint32_t(vp0) + uint32_t(vp1) == 255u) {
        const uint32_t rp0 = atomic_load_explicit(&s_parent[i - 1u], memory_order_relaxed) & 0xFFFu;
        const uint32_t rp1 = atomic_load_explicit(&s_parent[i + cw], memory_order_relaxed) & 0xFFFu;
        bool p0_ok = (vp0 == fg_val && rp0 == target_root) ||
                     (vp0 == bg_val && (atomic_load_explicit(&s_parent[rp0], memory_order_relaxed) & (1u << 31u)) != 0u);
        bool p1_ok = (vp1 == fg_val && rp1 == target_root) ||
                     (vp1 == bg_val && (atomic_load_explicit(&s_parent[rp1], memory_order_relaxed) & (1u << 31u)) != 0u);
        prev_diag_connected = p0_ok && p1_ok;
      }
    }

    for (uint32_t k = 0u; k < 4u; ++k) {
      if (k == 3u && prev_diag_connected) continue;
      const int nx = int(cx) + int(dx_lut[k]);
      const int ny = int(cy) + int(dy_lut[k]);
      if (nx < 0 || nx >= int(cw) || ny < 0 || ny >= int(ch)) continue;
      const uint32_t ni = uint32_t(ny) * cw + uint32_t(nx);
      const uint8_t v1 = s_thresh[ni];
      if (uint32_t(v0) + uint32_t(v1) != 255u) continue;
      const uint32_t r1 = atomic_load_explicit(&s_parent[ni], memory_order_relaxed) & 0xFFFu;
      const bool ok1 = is_fg0
          ? ((atomic_load_explicit(&s_parent[r1], memory_order_relaxed) & (1u << 31u)) != 0u)
          : (r1 == target_root);
      if (!ok1) continue;

      const uint32_t x2 = uint32_t(2 * int(cx) + int(dx_lut[k]));
      const uint32_t y2 = uint32_t(2 * int(cy) + int(dy_lut[k]));
      const uint32_t eidx = atomic_fetch_add_explicit(a_edge_cnt, 1u, memory_order_relaxed);
      if (eidx < 512u) {
        s_xy[eidx] = (y2 << 16u) | (x2 & 0xFFFFu);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint32_t N = atomic_load_explicit(a_edge_cnt, memory_order_relaxed);
  const uint32_t ksz = min(20u, N / 12u);
  if (N < 12u || N > 512u || ksz < 2u || 2u * ksz >= N) {
    return;
  }

  // ===========================================================================
  // Phase B: Ultra-Low-Barrier Stage 4 Quad Fit in SRAM (128 threads, N <= 512)
  //   - 512-bin angular bucketing + prefix compaction (3 barriers vs 36-45 for Bitonic Sort!)
  //   - Batched 5-moment prefix scan (2 barriers vs 15!)
  //   - 1-barrier local maxima extraction + warp top-K (1 barrier vs 30!)
  // ===========================================================================
  threadgroup float* s_buf = reinterpret_cast<threadgroup float*>(s_pool + 512);
  threadgroup float* s_mx  = reinterpret_cast<threadgroup float*>(s_pool + 1024);
  threadgroup float* s_my  = reinterpret_cast<threadgroup float*>(s_pool + 1152);
  threadgroup float* s_mxx = reinterpret_cast<threadgroup float*>(s_pool + 1280);
  threadgroup float* s_myy = reinterpret_cast<threadgroup float*>(s_pool + 1408);
  threadgroup float* s_mxy = reinterpret_cast<threadgroup float*>(s_pool + 1536);
  threadgroup atomic_uint* s_bins = reinterpret_cast<threadgroup atomic_uint*>(s_pool + 1664);

  uint32_t l_min_x2 = 0xFFFFFFFFu, l_max_x2 = 0u, l_min_y2 = 0xFFFFFFFFu, l_max_y2 = 0u;
  for (uint32_t k = 0u; k < 8u; ++k) {
    atomic_store_explicit(&s_bins[lid + k * 128u], 0xFFFFFFFFu, memory_order_relaxed);
  }
  for (uint32_t k = 0u; k < 4u; ++k) {
    const uint32_t i = lid + k * 128u;
    if (i < N) {
      const uint32_t xy = s_xy[i];
      const uint32_t ex = xy & 0xFFFFu;
      const uint32_t ey = xy >> 16u;
      l_min_x2 = min(l_min_x2, ex);
      l_max_x2 = max(l_max_x2, ex);
      l_min_y2 = min(l_min_y2, ey);
      l_max_y2 = max(l_max_y2, ey);
    }
  }
  const uint4 e_bb = sm_tg_bbox_u128(l_min_x2, l_max_x2, l_min_y2, l_max_y2,
                                     simd_gid, simd_lane, s_sg_u4);
  const uint32_t min_x2 = e_bb.x;
  const uint32_t max_x2 = e_bb.y;
  const uint32_t min_y2 = e_bb.z;
  const uint32_t max_y2 = e_bb.w;

  const float min_side_w = max(3.5f, params.min_side_length / float(crop_step));
  if (float(max_x2 - min_x2) < 4.0f || float(max_y2 - min_y2) < 4.0f) {
    return;
  }

  const float cx2 = 0.5f * float(min_x2 + max_x2) + 0.05118f;
  const float cy2 = 0.5f * float(min_y2 + max_y2) - 0.028581f;
  const float cx_w = 0.25f * float(min_x2 + max_x2) + 0.5f;
  const float cy_w = 0.25f * float(min_y2 + max_y2) + 0.5f;

  // 1024-bin angular bucketing (0.35 deg/bin): O(1) collision-free angular sort in 1 pass!
  for (uint32_t k = 0u; k < 4u; ++k) {
    const uint32_t i = lid + k * 128u;
    if (i < N) {
      const uint32_t xy = s_xy[i];
      const float dx2 = float(xy & 0xFFFFu) - cx2;
      const float dy2 = float(xy >> 16u)    - cy2;
      const float ang = atan2(dy2, dx2);  // [-pi, pi]
      const uint32_t bin = uint32_t(clamp(int((ang + 3.14159265f) * 162.9746617f), 0, 1023));
      atomic_fetch_min_explicit(&s_bins[bin], xy, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Prefix-compact non-empty bins back into s_xy[0..Ns-1] in strictly ascending angle order.
  uint32_t b_vals[8];
  uint32_t b_cnt = 0u;
  const uint32_t bin_base = lid * 8u;
  for (uint32_t r = 0u; r < 8u; ++r) {
    const uint32_t v = atomic_load_explicit(&s_bins[bin_base + r], memory_order_relaxed);
    b_vals[r] = v;
    if (v != 0xFFFFFFFFu) b_cnt++;
  }
  uint32_t Ns = 0u;
  uint32_t dst_off = sm_tg_exclusive_scan_u128(b_cnt, simd_gid, simd_lane, s_sg_u, Ns);
  for (uint32_t r = 0u; r < 8u; ++r) {
    if (b_vals[r] != 0xFFFFFFFFu && dst_off < 512u) {
      s_xy[dst_off++] = b_vals[r];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint32_t N_use = min(Ns, 512u);
  const uint32_t ksz_use = min(20u, N_use / 12u);
  if (N_use < 12u || ksz_use < 2u || 2u * ksz_use >= N_use) {
    return;
  }

  // Batched 5-moment centroid-centered blocked cumulative scan (2 barriers total instead of 15!).
  float b_mx = 0.0f, b_my = 0.0f, b_mxx = 0.0f, b_myy = 0.0f, b_mxy = 0.0f;
  const uint32_t p_base = lid * 4u;
  for (uint32_t r = 0u; r < 4u; ++r) {
    const uint32_t pi = p_base + r;
    if (pi < N_use) {
      const uint32_t xy = s_xy[pi];
      const float dx = (0.5f * float(xy & 0xFFFFu) + 0.5f) - cx_w;
      const float dy = (0.5f * float(xy >> 16u)    + 0.5f) - cy_w;
      b_mx += dx; b_my += dy; b_mxx += dx * dx; b_myy += dy * dy; b_mxy += dx * dy;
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
  threadgroup float* s_m_sg = reinterpret_cast<threadgroup float*>(s_pool + 1664);  // 5 x 4 floats
  if (simd_lane == 0u) {
    s_m_sg[0u  + simd_gid] = t_mx;
    s_m_sg[4u  + simd_gid] = t_my;
    s_m_sg[8u  + simd_gid] = t_mxx;
    s_m_sg[12u + simd_gid] = t_myy;
    s_m_sg[16u + simd_gid] = t_mxy;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float p_mx = 0.0f, p_my = 0.0f, p_mxx = 0.0f, p_myy = 0.0f, p_mxy = 0.0f;
  for (uint32_t g = 0u; g < simd_gid; ++g) {
    p_mx  += s_m_sg[0u  + g];
    p_my  += s_m_sg[4u  + g];
    p_mxx += s_m_sg[8u  + g];
    p_myy += s_m_sg[12u + g];
    p_mxy += s_m_sg[16u + g];
  }
  s_mx[lid]  = i_mx  + p_mx;
  s_my[lid]  = i_my  + p_my;
  s_mxx[lid] = i_mxx + p_mxx;
  s_myy[lid] = i_myy + p_myy;
  s_mxy[lid] = i_mxy + p_mxy;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Corner error curve + 2 passes of [0.25, 0.5, 0.25] smoothing.
  for (uint32_t k = 0u; k < 4u; ++k) {
    const uint32_t i = lid + k * 128u;
    if (i < N_use) {
      const uint32_t i0 = (i + N_use - ksz_use) % N_use;
      const uint32_t i1 = (i + ksz_use) % N_use;
      float err = 0.0f, mse = 0.0f;
      sm_fit_line(i0, i1, N_use, cx_w, cy_w, s_xy, s_mx, s_my, s_mxx, s_myy, s_mxy, false, err, mse);
      s_buf[i] = err;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float r_sm[4];
  for (uint32_t pass = 0u; pass < 2u; ++pass) {
    for (uint32_t k = 0u; k < 4u; ++k) {
      const uint32_t i = lid + k * 128u;
      if (i < N_use) {
        const uint32_t prev = (i == 0u) ? (N_use - 1u) : (i - 1u);
        const uint32_t next = (i + 1u == N_use) ? 0u : (i + 1u);
        r_sm[k] = 0.25f * s_buf[prev] + 0.5f * s_buf[i] + 0.25f * s_buf[next];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint32_t k = 0u; k < 4u; ++k) {
      const uint32_t i = lid + k * 128u;
      if (i < N_use) s_buf[i] = r_sm[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // 1-barrier local maxima collection + warp top-K selection (2 barriers total vs 30!).
  threadgroup float*    s_cand_v = reinterpret_cast<threadgroup float*>(s_pool + 1728);     // 128 floats
  threadgroup uint32_t* s_cand_i = s_pool + 1856;                                            // 128 uints
  threadgroup atomic_uint* a_cand_cnt = reinterpret_cast<threadgroup atomic_uint*>(&s_scalar[3]);
  if (lid == 0u) {
    atomic_store_explicit(a_cand_cnt, 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint32_t k = 0u; k < 4u; ++k) {
    const uint32_t i = lid + k * 128u;
    if (i < N_use) {
      const uint32_t prev = (i == 0u) ? (N_use - 1u) : (i - 1u);
      const uint32_t next = (i + 1u == N_use) ? 0u : (i + 1u);
      const float e = s_buf[i];
      if (e > s_buf[prev] && e > s_buf[next]) {
        const uint32_t slot = atomic_fetch_add_explicit(a_cand_cnt, 1u, memory_order_relaxed);
        if (slot < 128u) {
          s_cand_v[slot] = e;
          s_cand_i[slot] = i;
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint32_t max_k = clamp(params.max_nmaxima, 4u, 10u);
  const uint32_t num_cands = min(atomic_load_explicit(a_cand_cnt, memory_order_relaxed), 128u);
  if (num_cands < 4u) return;

  // Single SIMD group (32 threads, 0 barriers!) extracts top max_k maxima and sorts them.
  if (simd_gid == 0u) {
    float cv[4];
    uint32_t ci[4];
    for (uint32_t k = 0u; k < 4u; ++k) {
      const uint32_t idx_c = simd_lane + k * 32u;
      if (idx_c < num_cands) {
        cv[k] = s_cand_v[idx_c];
        ci[k] = s_cand_i[idx_c];
      } else {
        cv[k] = -1.0f;
        ci[k] = 0xFFFFFFFFu;
      }
    }
    uint32_t found_k = 0u;
    for (uint32_t m = 0u; m < max_k; ++m) {
      float bv = -1.0f;
      uint32_t bi = 0xFFFFFFFFu;
      uint32_t bk = 4u;
      for (uint32_t k = 0u; k < 4u; ++k) {
        if (cv[k] > bv) { bv = cv[k]; bi = ci[k]; bk = k; }
      }
      const float gm = simd_max(bv);
      if (gm < 0.0f) break;
      const uint32_t gi = simd_min((bv == gm) ? bi : 0xFFFFFFFFu);
      if (simd_lane == 0u) {
        s_maxima[m] = uint16_t(gi);
      }
      found_k = m + 1u;
      if (bk < 4u && bi == gi) cv[bk] = -1.0f;
    }
    if (simd_lane == 0u) {
      for (uint32_t i = 1u; i < found_k; ++i) {
        uint16_t key = s_maxima[i];
        int j = int(i) - 1;
        while (j >= 0 && s_maxima[j] > key) {
          s_maxima[j + 1] = s_maxima[j];
          j--;
        }
        s_maxima[j + 1] = key;
      }
      s_scalar[3] = found_k;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint32_t K = s_scalar[3];
  if (K < 4u) return;

  // Parallel C(K, 4) <= 210 tuple evaluation across 128 threads (at most 2 tuples/thread).
  const uint32_t total_tuples = (K * (K - 1u) * (K - 2u) * (K - 3u)) / 24u;
  float my_err = 1e30f;
  uint32_t my_best_t = 0xFFFFFFFFu;
  float4 my_lines[4];

  for (uint32_t t = lid; t < total_tuples; t += 128u) {
    uint32_t m0, m1, m2, m3;
    sm_decode_comb4(t, K, m0, m1, m2, m3);
    uint32_t idx[4] = {
      uint32_t(s_maxima[m0]), uint32_t(s_maxima[m1]),
      uint32_t(s_maxima[m2]), uint32_t(s_maxima[m3])
    };
    float err_sum = 0.0f;
    bool ok = true;
    float4 cand_lines[4];
    for (uint32_t e = 0u; e < 4u; ++e) {
      float e_err = 0.0f, e_mse = 0.0f;
      cand_lines[e] = sm_fit_line(idx[e], idx[(e + 1u) & 3u], N_use, cx_w, cy_w,
                                  s_xy, s_mx, s_my, s_mxx, s_myy, s_mxy, true, e_err, e_mse);
      if (e_mse > params.max_line_fit_mse || (cand_lines[e].z == 0.0f && cand_lines[e].w == 0.0f)) {
        ok = false;
        break;
      }
      err_sum += e_err;
    }
    if (ok) {
      for (uint32_t e = 0u; e < 4u; ++e) {
        uint32_t en = (e + 1u) & 3u;
        float d = cand_lines[e].z * cand_lines[en].z + cand_lines[e].w * cand_lines[en].w;
        if (fabs(d) > params.cos_critical_rad) {
          ok = false;
          break;
        }
      }
    }
    if (ok && (err_sum / float(N_use)) < params.max_line_fit_mse && err_sum < my_err) {
      my_err = err_sum;
      my_best_t = t;
      for (uint32_t e = 0u; e < 4u; ++e) my_lines[e] = cand_lines[e];
    }
  }

  {
    const float sg_min_e = simd_min(my_err);
    const uint32_t sg_best_t = simd_min((my_err == sg_min_e && my_err < 1e29f) ? my_best_t : 0xFFFFFFFFu);
    if (simd_lane == 0u) {
      s_sg_f[simd_gid] = sg_min_e;
      s_sg_u[simd_gid] = sg_best_t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0u) {
      const float x = (simd_lane < 4u) ? s_sg_f[simd_lane] : 1e30f;
      const uint32_t xt = (simd_lane < 4u) ? s_sg_u[simd_lane] : 0xFFFFFFFFu;
      const float g_min_e = simd_min(x);
      const uint32_t g_best_t = simd_min((x == g_min_e && g_min_e < 1e29f) ? xt : 0xFFFFFFFFu);
      if (simd_lane == 0u) {
        s_sg_f[0] = g_min_e;
        s_sg_u[0] = g_best_t;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const float best_err = s_sg_f[0];
  const uint32_t best_tid = s_sg_u[0];
  if (best_err >= 1e29f || best_tid >= total_tuples) {
    return;
  }

  if (my_best_t == best_tid) {
    for (uint32_t e = 0u; e < 4u; ++e) s_lines[e] = my_lines[e];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Intersect 4 fitted lines -> full-res initial quad corners s_quad_pts[0..3].
  if (lid == 0u) {
    float2 q_w[4];
    bool q_ok = true;
    for (uint32_t e = 0u; e < 4u; ++e) {
      uint32_t en = (e + 1u) & 3u;
      float4 le = s_lines[e];
      float4 len = s_lines[en];
      float A00 = le.w,  A01 = -len.w;
      float A10 = -le.z, A11 = len.z;
      float B0 = len.x - le.x, B1 = len.y - le.y;
      float det = A00 * A11 - A10 * A01;
      if (fabs(det) < 1e-3f) { q_ok = false; break; }
      float L0 = (A11 * B0 - A01 * B1) / det;
      float px = le.x + L0 * A00;
      float py = le.y + L0 * A10;
      if (!isfinite(px) || !isfinite(py)) { q_ok = false; break; }
      q_w[e] = float2(px, py);
    }
    const float min_side_sq = min_side_w * min_side_w;
    float shoelace = 0.0f;
    if (q_ok) {
      for (uint32_t e = 0u; e < 4u; ++e) {
        float2 d1 = q_w[(e + 1u) & 3u] - q_w[e];
        float2 d2 = q_w[(e + 2u) & 3u] - q_w[(e + 1u) & 3u];
        float l1 = dot(d1, d1);
        float l2 = dot(d2, d2);
        float cr = sm_cross2(d1, d2);
        if (l1 < min_side_sq || l2 < min_side_sq || cr <= 0.0f) { q_ok = false; break; }
        float cos_d = dot(d1, d2) * rsqrt(l1 * l2);
        if (fabs(cos_d) > params.cos_critical_rad) { q_ok = false; break; }
        shoelace += 0.5f * sm_cross2(q_w[e], q_w[(e + 1u) & 3u]);
      }
    }
    if (q_ok && shoelace >= 0.95f * min_side_sq) {
      const float step_f = float(crop_step);
      for (uint32_t e = 0u; e < 4u; ++e) {
        s_quad_pts[e] = float2(float(wx0) + q_w[e].x * step_f,
                               float(wy0) + q_w[e].y * step_f);
        s_quad_cov[e] = float3(0.0f);
      }
      s_scalar[4] = 1u;  // quad_ok
      s_scalar[5] = 0u;  // has_corner_cov
    } else {
      s_scalar[4] = 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (s_scalar[4] == 0u) {
    return;
  }

  // ===========================================================================
  // Phase C: Full-Resolution Stage 5 Subpixel Gradient Edge Refinement
  // Reuses s5_* helpers from stage5_refine_edges.metal (same MTLMathModeSafe lib!).
  // ===========================================================================
  const bool use_dist = s5_has_distortion(params);
  const bool reversed_border = (crop.polarity != 0u);

  if (params.refine_edges != 0u) {
    // Single fine pass for crop_step <= 5 (1-2 samples/lane); 2 passes only for huge tags (>240 px).
    const uint32_t num_passes = (crop_step > 5u) ? 2u : 1u;

    for (uint32_t rpass = 0u; rpass < num_passes; ++rpass) {
      const bool is_coarse = (num_passes == 2u && rpass == 0u);
      const float2 pts0 = s_quad_pts[0];
      const float2 pts1 = s_quad_pts[1];
      const float2 pts2 = s_quad_pts[2];
      const float2 pts3 = s_quad_pts[3];
      float double_area = sm_cross2(pts0, pts1) + sm_cross2(pts1, pts2) +
                          sm_cross2(pts2, pts3) + sm_cross2(pts3, pts0);
      if (!isfinite(double_area) || fabs(double_area) < 1e-2f) {
        break;
      }
      const float winding_sign = (double_area >= 0.0f) ? 1.0f : -1.0f;

      if (lid < 4u) {
        s_u_pts[lid] = use_dist ? s5_undistort(params, s_quad_pts[lid]) : s_quad_pts[lid];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // 4 SIMD groups (128 threads): 1 SIMD group per quad edge.
      if (simd_gid < 4u) {
        const uint32_t e = simd_gid;
        const float2 u_pa = s_u_pts[e];
        const float2 u_pb = s_u_pts[(e + 1u) & 3u];
        const float2 u_edge_vec = u_pb - u_pa;
        const float  u_edge_len = length(u_edge_vec);

        const float inv_len = (u_edge_len > 1e-5f) ? (1.0f / u_edge_len) : 0.0f;
        const float2 t_hat = u_edge_vec * inv_len;
        const float2 n_hat = float2(t_hat.y, -t_hat.x) * winding_sign;
        const float pol_s = reversed_border ? -1.0f : 1.0f;
        const float2 grad_n = pol_s * n_hat;
        const float2 u_mid = 0.5f * (u_pa + u_pb);

        float reg_s[2];
        float reg_n[2];
        float reg_w[2];
        uint32_t reg_cnt = 0u;

        if (u_edge_len >= 4.0f && isfinite(u_edge_len)) {
          const uint32_t nsamples = is_coarse ? 32u : clamp(uint32_t(u_edge_len * 0.25f), 32u, 64u);
          const float corner_inset = clamp(2.0f * inv_len, 1.0f / float(nsamples + 1u), 0.14f);
          const float span = 1.0f - 2.0f * corner_inset;

          const float step_len = is_coarse ? 0.5f : 0.25f;
          const int diff_stride = is_coarse ? 4 : 8;  // 2.0 px central difference
          int max_range;
          if (is_coarse) {
            max_range = clamp(int(crop_step) + 1, 6, 12);
          } else if (num_passes == 2u) {
            max_range = use_dist ? 4 : 3;
          } else {
            const int br = clamp(int(crop_step) + 1, 2, 6);
            max_range = use_dist ? min(br + 1, 7) : br;
          }
          const int steps_per_px = is_coarse ? 2 : 4;
          const int max_steps = 2 * steps_per_px * max_range + 1;
          const int total_prof = max_steps + diff_stride;

          // Zero-stack-spill streaming 1D normal profile (replaces float prof[72] register spill!).
          for (uint32_t s = simd_lane; s < nsamples; s += 32u) {
            const float t = (float(s) + 0.5f) / float(nsamples);
            const float alpha = corner_inset + t * span;
            const float2 u_p0 = u_pa + alpha * u_edge_vec;

            float2 p0_d = u_p0;
            float2 n_d = grad_n;
            if (use_dist) {
              float J00, J01, J10, J11;
              p0_d = s5_distort_with_jacobian(params, u_p0, J00, J01, J10, J11);
              float2 nd_raw = float2(J00 * grad_n.x + J01 * grad_n.y,
                                     J10 * grad_n.x + J11 * grad_n.y);
              float nd_len = length(nd_raw);
              if (nd_len > 1e-5f) n_d = nd_raw / nd_len;
            }

            const float n_start = -float(max_range + 1);
            float Mn = 0.0f, Mnn = 0.0f, Mw = 0.0f, peak_diff = 0.0f;
            int peak_step = max_steps / 2;

            // Scalar 8-slot shift register (0 indexed arrays -> 0 thread-local memory spill!)
            float r0 = -1.0f, r1 = -1.0f, r2 = -1.0f, r3 = -1.0f;
            float r4 = -1.0f, r5 = -1.0f, r6 = -1.0f, r7 = -1.0f;
            for (int k = 0; k < total_prof; ++k) {
              const float nk = n_start + step_len * float(k);
              const float vk = s5_sample_bilinear(full_gray, fw, fh, fstride,
                                                  p0_d.x + nk * n_d.x, p0_d.y + nk * n_d.y);
              if (k >= diff_stride) {
                const float g2 = is_coarse ? r4 : r0;
                const float g1 = vk;
                if (g1 >= 0.0f && g2 >= 0.0f) {
                  const float diff = g1 - g2;
                  if (diff > 0.0f) {
                    const int step = k - diff_stride;
                    const float n = -float(max_range) + step_len * float(step);
                    const float w = diff * diff;
                    Mn += w * n;
                    Mnn += w * n * n;
                    Mw += w;
                    if (diff > peak_diff) {
                      peak_diff = diff;
                      peak_step = step;
                    }
                  }
                }
              }
              r0 = r1; r1 = r2; r2 = r3; r3 = r4;
              r4 = r5; r5 = r6; r6 = r7; r7 = vk;
            }

            if (Mw > 0.0f && peak_diff >= 3.0f) {
              float n_grad = Mn / Mw;
              float lobe_std = sqrt(max(0.0f, Mnn / Mw - n_grad * n_grad));
              float n0 = n_grad;

              // Rare wide-lobe blur fallback: streaming midpoint crossing at 0.5 px step.
              if (!is_coarse && lobe_std > 1.15f) {
                const float b_step = 0.5f;
                const int b_prof = 4 * max_range + 5;
                const int center_k = (peak_step + (diff_stride / 2)) >> 1;
                float i_black = 255.0f, i_white = 0.0f;
                bool has_b = false, has_w = false;
                for (int k = 0; k < b_prof; ++k) {
                  const float nk = n_start + b_step * float(k);
                  const float vk = s5_sample_bilinear(full_gray, fw, fh, fstride,
                                                      p0_d.x + nk * n_d.x, p0_d.y + nk * n_d.y);
                  if (vk >= 0.0f) {
                    if (k <= center_k) { i_black = min(i_black, vk); has_b = true; }
                    if (k >= center_k) { i_white = max(i_white, vk); has_w = true; }
                  }
                }
                if (has_b && has_w && (i_white - i_black) >= 12.0f) {
                  const float i_mid = 0.5f * (i_black + i_white);
                  float best_dist = 1e9f, n_mid = n_grad;
                  bool found_mid = false;
                  float prev_v = -1.0f;
                  for (int k = 0; k < b_prof; ++k) {
                    const float nk = n_start + b_step * float(k);
                    const float cur_v = s5_sample_bilinear(full_gray, fw, fh, fstride,
                                                           p0_d.x + nk * n_d.x, p0_d.y + nk * n_d.y);
                    if (k > 0 && prev_v >= 0.0f && cur_v >= 0.0f &&
                        prev_v <= i_mid && cur_v >= i_mid && (cur_v - prev_v) > 1e-3f) {
                      const float cand_n = n_start + b_step * (float(k - 1) + (i_mid - prev_v) / (cur_v - prev_v));
                      const float d_peak = fabs(cand_n - n_grad);
                      if (d_peak < best_dist) { best_dist = d_peak; n_mid = cand_n; found_mid = true; }
                    }
                    prev_v = cur_v;
                  }
                  if (found_mid && best_dist <= 2.5f) {
                    n0 = mix(n_grad, n_mid, clamp((lobe_std - 1.15f) / 0.85f, 0.0f, 1.0f));
                  }
                }
              }

              float2 best_d = p0_d + n0 * n_d;
              float2 best_u = use_dist ? s5_undistort(params, best_d) : best_d;
              if (isfinite(best_u.x) && isfinite(best_u.y) && reg_cnt < 2u) {
                float2 rel = best_u - u_mid;
                reg_s[reg_cnt] = dot(rel, t_hat);
                reg_n[reg_cnt] = dot(rel, n_hat);
                reg_w[reg_cnt] = min(peak_diff, 160.0f);
                reg_cnt++;
              }
            }
          }
        }

        const uint32_t total_valid = simd_sum(reg_cnt);
        bool fit_ok = false;
        float a = 0.0f, b = 0.0f, s_bar = 0.0f, n_bar = 0.0f;
        float var_b = 0.25f;
        float var_s = max(u_edge_len * u_edge_len / 12.0f, 1.0f);

        if (total_valid >= 4u) {
          float cur_rms = 0.5f;
          fit_ok = true;
          for (int irls = 0; irls < 3; ++irls) {
            const float delta = (irls == 1) ? 0.50f : max(0.30f, 1.345f * cur_rms);
            const float inv_norm = rsqrt(1.0f + a * a);
            float lw = 0.0f, ls = 0.0f, ln = 0.0f;
            for (uint32_t k = 0u; k < reg_cnt; ++k) {
              float hw = 1.0f;
              if (irls > 0) {
                float ar = fabs((reg_n[k] - (a * reg_s[k] + b)) * inv_norm);
                hw = (ar <= delta) ? 1.0f : (delta / ar);
              }
              float ew = reg_w[k] * hw;
              lw += ew; ls += ew * reg_s[k]; ln += ew * reg_n[k];
            }
            float sum_w = simd_sum(lw);
            if (sum_w <= 1e-5f || !isfinite(sum_w)) { fit_ok = false; break; }
            float inv_sw = 1.0f / sum_w;
            s_bar = simd_sum(ls) * inv_sw;
            n_bar = simd_sum(ln) * inv_sw;

            float lss = 0.0f, lsn = 0.0f, lwr2 = 0.0f;
            for (uint32_t k = 0u; k < reg_cnt; ++k) {
              float hw = 1.0f;
              if (irls > 0) {
                float ar = fabs((reg_n[k] - (a * reg_s[k] + b)) * inv_norm);
                hw = (ar <= delta) ? 1.0f : (delta / ar);
              }
              float ew = reg_w[k] * hw;
              float ds = reg_s[k] - s_bar;
              float dn = reg_n[k] - n_bar;
              lss += ew * ds * ds;
              lsn += ew * ds * dn;
            }
            float sum_ss = simd_sum(lss);
            float sum_sn = simd_sum(lsn);
            if (sum_ss <= 1e-4f || !isfinite(sum_ss) || !isfinite(sum_sn)) { fit_ok = false; break; }
            a = sum_sn / sum_ss;
            b = n_bar - a * s_bar;
            if (!isfinite(a) || !isfinite(b) || fabs(a) > 1.0f) { fit_ok = false; break; }

            float new_inv_norm = rsqrt(1.0f + a * a);
            float lw2 = 0.0f;
            for (uint32_t k = 0u; k < reg_cnt; ++k) {
              float hw = 1.0f;
              if (irls > 0) {
                float ar = fabs((reg_n[k] - (a * reg_s[k] + b)) * new_inv_norm);
                hw = (ar <= delta) ? 1.0f : (delta / ar);
              }
              float ew = reg_w[k] * hw;
              float r = (reg_n[k] - (a * reg_s[k] + b)) * new_inv_norm;
              lwr2 += ew * r * r;
              lw2 += ew * ew;
            }
            float sum_wr2 = simd_sum(lwr2);
            cur_rms = sqrt(max(0.0f, sum_wr2 * inv_sw));
            if (irls == 2) {
              float sum_w2 = simd_sum(lw2);
              float n_eff = (sum_w * sum_w) / max(sum_w2, 1e-8f);
              float dof = max(n_eff - 2.0f, 1.0f);
              float sample_var = max((n_eff / dof) * (sum_wr2 * inv_sw), 0.0225f);
              var_b = sample_var / max(n_eff, 1.0f);
              var_s = max(sum_ss * inv_sw, 1.0f);
            }
          }
        }

        if (simd_lane == 0u) {
          if (fit_ok) {
            float inv_nrm = rsqrt(1.0f + a * a);
            float2 P = u_mid + s_bar * t_hat + n_bar * n_hat;
            float2 l_n = (n_hat - a * t_hat) * inv_nrm;
            float2 l_t = (t_hat + a * n_hat) * inv_nrm;
            s_lines[e] = float4(P.x, P.y, l_n.x, l_n.y);
            s_tangents[e] = l_t;
            s_var_bs[e] = float2(var_b, var_s);
            s_line_ok[e] = 1u;
          } else {
            s_lines[e] = float4(u_mid.x, u_mid.y, n_hat.x, n_hat.y);
            s_tangents[e] = t_hat;
            float fb_vb = max(0.25f, 0.25f * float(crop_step * crop_step));
            s_var_bs[e] = float2(fb_vb, max(u_edge_len * u_edge_len / 12.0f, 1.0f));
            s_line_ok[e] = 0u;
          }
        }
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (lid == 0u) {
        uint32_t valid_edges = s_line_ok[0] + s_line_ok[1] + s_line_ok[2] + s_line_ok[3];
        if (valid_edges > 0u) {
          float4 orig_lines[4], active_lines[4];
          float2 orig_tangents[4], active_tangents[4];
          float2 orig_var_bs[4], active_var_bs[4];
          bool is_refined[4];
          const float fb_vb = max(0.25f, 0.25f * float(crop_step * crop_step));
          for (uint32_t e = 0u; e < 4u; ++e) {
            float2 u_pa = s_u_pts[e];
            float2 u_pb = s_u_pts[(e + 1u) & 3u];
            float2 ev = u_pb - u_pa;
            float el = max(length(ev), 1e-4f);
            float2 th = ev / el;
            float2 nh = float2(th.y, -th.x) * winding_sign;
            float2 um = 0.5f * (u_pa + u_pb);
            orig_lines[e] = float4(um.x, um.y, nh.x, nh.y);
            orig_tangents[e] = th;
            orig_var_bs[e] = float2(fb_vb, max(el * el / 12.0f, 1.0f));
            active_lines[e] = s_lines[e];
            active_tangents[e] = s_tangents[e];
            active_var_bs[e] = s_var_bs[e];
            is_refined[e] = (s_line_ok[e] != 0u);
          }

          const float eff_step = is_coarse ? float(crop_step) : max(1.0f, float(crop_step));
          const float max_shift = use_dist ? max(10.0f, 5.0f * eff_step) : max(4.5f, 4.0f * eff_step);
          const float max_shift_sq = max_shift * max_shift;

          float2 new_u_pts[4], new_d_pts[4];
          float dets[4];
          float4 J_dist[4];
          bool solved = false;

          for (uint32_t attempt = 0u; attempt < 3u; ++attempt) {
            bool corner_ok[4] = { true, true, true, true };
            bool all_corners = true;
            for (uint32_t i = 0u; i < 4u; ++i) {
              uint32_t j = (i + 1u) & 3u;
              float2 cand_u;
              float det = 0.0f;
              if (!s5_intersect_lines(active_lines[i], active_lines[j], cand_u, det)) {
                corner_ok[j] = false; all_corners = false; continue;
              }
              float J00, J01, J10, J11;
              float2 cand_d = s5_distort_with_jacobian(params, cand_u, J00, J01, J10, J11);
              float2 delta = cand_d - s_quad_pts[j];
              if (!isfinite(cand_d.x) || !isfinite(cand_d.y) || dot(delta, delta) > max_shift_sq) {
                corner_ok[j] = false; all_corners = false; continue;
              }
              new_u_pts[j] = cand_u;
              new_d_pts[j] = cand_d;
              dets[j] = det;
              J_dist[j] = float4(J00, J01, J10, J11);
            }
            if (all_corners && s5_check_convex(new_d_pts, winding_sign)) {
              solved = true;
              break;
            }
            bool any_reverted = false;
            if (!all_corners) {
              for (uint32_t j = 0u; j < 4u; ++j) {
                if (corner_ok[j]) continue;
                uint32_t i = (j + 3u) & 3u;
                float di = fabs(dot(s_u_pts[j] - active_lines[i].xy, active_lines[i].zw));
                float dj = fabs(dot(s_u_pts[j] - active_lines[j].xy, active_lines[j].zw));
                if (attempt == 0u) {
                  if (is_refined[i] && (!is_refined[j] || di >= dj)) {
                    active_lines[i] = orig_lines[i]; active_tangents[i] = orig_tangents[i];
                    active_var_bs[i] = orig_var_bs[i]; is_refined[i] = false; any_reverted = true;
                  }
                  if (is_refined[j] && (!is_refined[i] || dj > di || dj > 0.5f * max_shift)) {
                    active_lines[j] = orig_lines[j]; active_tangents[j] = orig_tangents[j];
                    active_var_bs[j] = orig_var_bs[j]; is_refined[j] = false; any_reverted = true;
                  }
                } else {
                  if (is_refined[i]) {
                    active_lines[i] = orig_lines[i]; active_tangents[i] = orig_tangents[i];
                    active_var_bs[i] = orig_var_bs[i]; is_refined[i] = false; any_reverted = true;
                  }
                  if (is_refined[j]) {
                    active_lines[j] = orig_lines[j]; active_tangents[j] = orig_tangents[j];
                    active_var_bs[j] = orig_var_bs[j]; is_refined[j] = false; any_reverted = true;
                  }
                }
              }
            } else {
              uint32_t worst_e = 4u;
              float worst_cos = 2.0f;
              for (uint32_t e = 0u; e < 4u; ++e) {
                if (!is_refined[e]) continue;
                float c = fabs(dot(active_lines[e].zw, orig_lines[e].zw));
                if (c < worst_cos) { worst_cos = c; worst_e = e; }
              }
              if (worst_e < 4u) {
                active_lines[worst_e] = orig_lines[worst_e];
                active_tangents[worst_e] = orig_tangents[worst_e];
                active_var_bs[worst_e] = orig_var_bs[worst_e];
                is_refined[worst_e] = false;
                any_reverted = true;
              }
            }
            if (!any_reverted) break;
          }

          if (solved) {
            for (uint32_t j = 0u; j < 4u; ++j) {
              s_quad_pts[j] = new_d_pts[j];
            }
            if (!is_coarse) {
              bool cov_ok = true;
              float3 cov_tmp[4];
              for (uint32_t j = 0u; j < 4u; ++j) {
                uint32_t i = (j + 3u) & 3u;
                float4 li = active_lines[i];
                float4 lj = active_lines[j];
                float inv_det = 1.0f / dets[j];
                float sci = dot(new_u_pts[j] - li.xy, active_tangents[i]);
                float scj = dot(new_u_pts[j] - lj.xy, active_tangents[j]);
                float sig_i2 = active_var_bs[i].x * (1.0f + (sci * sci) / active_var_bs[i].y);
                float sig_j2 = active_var_bs[j].x * (1.0f + (scj * scj) / active_var_bs[j].y);
                float2 gi = float2( lj.w, -lj.z) * inv_det;
                float2 gj = float2(-li.w,  li.z) * inv_det;
                float u_xx = sig_i2 * gi.x * gi.x + sig_j2 * gj.x * gj.x;
                float u_xy = sig_i2 * gi.x * gi.y + sig_j2 * gj.x * gj.y;
                float u_yy = sig_i2 * gi.y * gi.y + sig_j2 * gj.y * gj.y;

                float J00 = J_dist[j].x, J01 = J_dist[j].y, J10 = J_dist[j].z, J11 = J_dist[j].w;
                float t00 = J00 * u_xx + J01 * u_xy;
                float t01 = J00 * u_xy + J01 * u_yy;
                float t10 = J10 * u_xx + J11 * u_xy;
                float t11 = J10 * u_xy + J11 * u_yy;
                float d_xx = t00 * J00 + t01 * J01;
                float d_xy = t00 * J10 + t01 * J11;
                float d_yy = t10 * J10 + t11 * J11;
                if (!isfinite(d_xx) || !isfinite(d_xy) || !isfinite(d_yy) ||
                    d_xx <= 0.0f || d_yy <= 0.0f || (d_xx * d_yy - d_xy * d_xy) <= 0.0f) {
                  cov_ok = false;
                }
                cov_tmp[j] = float3(d_xx, d_xy, d_yy);
              }
              if (cov_ok) {
                for (uint32_t j = 0u; j < 4u; ++j) s_quad_cov[j] = cov_tmp[j];
                s_scalar[5] = 1u;
              }
            }
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  // ===========================================================================
  // Phase D: Full-Res Stage 6 Homography, Graymodel, Soft-Decision LLR Decode
  // First 64 threads (2 SIMD groups) perform decode work; all 256 threads stay
  // active at every threadgroup_barrier for strict Metal barrier uniformity.
  // Reuses s_pool[0..143] for s_grid and s_pool[256..511] for s_llr_rot[4][64].
  // ===========================================================================
  threadgroup float* s_grid    = reinterpret_cast<threadgroup float*>(s_pool + 0);
  threadgroup float* s_llr_rot = reinterpret_cast<threadgroup float*>(s_pool + 256);

  if (lid == 0u) {
    float2 p0 = s_quad_pts[0], p1 = s_quad_pts[1], p2 = s_quad_pts[2], p3 = s_quad_pts[3];
    float3 c0 = s_quad_cov[0], c1 = s_quad_cov[1], c2 = s_quad_cov[2], c3 = s_quad_cov[3];
    float da = sm_cross2(p0, p1) + sm_cross2(p1, p2) + sm_cross2(p2, p3) + sm_cross2(p3, p0);
    if (da < 0.0f) {
      float2 t0 = p0; p0 = p3; p3 = t0;
      float2 t1 = p1; p1 = p2; p2 = t1;
      float3 tc0 = c0; c0 = c3; c3 = tc0;
      float3 tc1 = c1; c1 = c2; c2 = tc1;
    }
    s_quad_pts[0] = p0; s_quad_pts[1] = p1; s_quad_pts[2] = p2; s_quad_pts[3] = p3;
    s_quad_cov[0] = c0; s_quad_cov[1] = c1; s_quad_cov[2] = c2; s_quad_cov[3] = c3;

    bool ok = (fabs(da) >= 1.0f) && s6_compute_homography(p0, p1, p2, p3, s_H);
    if (ok) {
      if (use_dist) {
        float2 u0 = s6_undistort(params, p0);
        float2 u1 = s6_undistort(params, p1);
        float2 u2 = s6_undistort(params, p2);
        float2 u3 = s6_undistort(params, p3);
        if (!s6_compute_homography(u0, u1, u2, u3, s_H_sample)) {
          for (uint32_t k = 0u; k < 9u; ++k) s_H_sample[k] = s_H[k];
        }
      } else {
        for (uint32_t k = 0u; k < 9u; ++k) s_H_sample[k] = s_H[k];
      }
    }
    s_scalar[6] = ok ? 1u : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (s_scalar[6] == 0u) {
    return;
  }

  const uint32_t quad_rev = reversed_border ? 1u : 0u;
  const uint32_t quad_has_cov = s_scalar[5];
  const uint32_t num_fams = min(params.num_families, GPU_APRILTAG_MAX_FAMILIES);

  for (uint32_t fidx = 0u; fidx < num_fams; ++fidx) {
    const uint32_t fam_rev = (family_descs[fidx].reversed_border != 0u) ? 1u : 0u;
    if (fam_rev != quad_rev) continue;

    const uint32_t wb = family_descs[fidx].width_at_border;
    const uint32_t tw_f = family_descs[fidx].total_width;
    const uint32_t nbits = family_descs[fidx].nbits;
    const uint32_t ncodes = family_descs[fidx].ncodes;
    if (wb == 0u || nbits == 0u || nbits > GPU_APRILTAG_MAX_TAG_BITS || ncodes == 0u) continue;

    // Border illumination graymodel (exact AprilTag 3 8-line bilinear border sampling)
    const float fwb = float(wb);
    const float inv_wb = 1.0f / fwb;
    const uint32_t total_border_samples = 8u * wb;

    if (lid < 64u) {
      float wa00 = 0.0f, wa01 = 0.0f, wa02 = 0.0f, wa11 = 0.0f, wa12 = 0.0f, wa22 = 0.0f;
      float wb0 = 0.0f, wb1 = 0.0f, wb2 = 0.0f;
      float ba00 = 0.0f, ba01 = 0.0f, ba02 = 0.0f, ba11 = 0.0f, ba12 = 0.0f, ba22 = 0.0f;
      float bb0 = 0.0f, bb1 = 0.0f, bb2 = 0.0f;

      for (uint32_t s = lid; s < total_border_samples; s += 64u) {
        const uint32_t pat = s / wb;
        const float fi = float(s - pat * wb);
        float bx = 0.0f, by = 0.0f;
        bool is_white = false;
        switch (pat) {
          case 0u: bx = -0.5f;      by = 0.5f + fi;  is_white = true;  break;
          case 1u: bx =  0.5f;      by = 0.5f + fi;  is_white = false; break;
          case 2u: bx = fwb + 0.5f; by = 0.5f + fi;  is_white = true;  break;
          case 3u: bx = fwb - 0.5f; by = 0.5f + fi;  is_white = false; break;
          case 4u: bx = 0.5f + fi;  by = -0.5f;      is_white = true;  break;
          case 5u: bx = 0.5f + fi;  by =  0.5f;      is_white = false; break;
          case 6u: bx = 0.5f + fi;  by = fwb + 0.5f; is_white = true;  break;
          default: bx = 0.5f + fi;  by = fwb - 0.5f; is_white = false; break;
        }
        const float tagx = (2.0f * bx - fwb) * inv_wb;
        const float tagy = (2.0f * by - fwb) * inv_wb;
        float2 img_p = s6_project(s_H_sample, tagx, tagy);
        if (use_dist) img_p = s6_distort(params, img_p);
        const float v = s6_sample_bilinear(full_gray, fw, fh, fstride, img_p.x, img_p.y);
        if (s < 96u) {
          s_llr_rot[s] = v;  // temporarily cache border sample for consistency verification
        }
        if (v < 0.0f) continue;

        if (is_white) {
          wa00 += tagx * tagx; wa01 += tagx * tagy; wa02 += tagx;
          wa11 += tagy * tagy; wa12 += tagy;        wa22 += 1.0f;
          wb0  += tagx * v;    wb1  += tagy * v;    wb2  += v;
        } else {
          ba00 += tagx * tagx; ba01 += tagx * tagy; ba02 += tagx;
          ba11 += tagy * tagy; ba12 += tagy;        ba22 += 1.0f;
          bb0  += tagx * v;    bb1  += tagy * v;    bb2  += v;
        }
      }

      wa00 = simd_sum(wa00); wa01 = simd_sum(wa01); wa02 = simd_sum(wa02);
      wa11 = simd_sum(wa11); wa12 = simd_sum(wa12); wa22 = simd_sum(wa22);
      wb0  = simd_sum(wb0);  wb1  = simd_sum(wb1);  wb2  = simd_sum(wb2);
      ba00 = simd_sum(ba00); ba01 = simd_sum(ba01); ba02 = simd_sum(ba02);
      ba11 = simd_sum(ba11); ba12 = simd_sum(ba12); ba22 = simd_sum(ba22);
      bb0  = simd_sum(bb0);  bb1  = simd_sum(bb1);  bb2  = simd_sum(bb2);

      if (simd_lane == 0u) {
        s_gm[simd_gid][0]  = wa00; s_gm[simd_gid][1]  = wa01; s_gm[simd_gid][2]  = wa02;
        s_gm[simd_gid][3]  = wa11; s_gm[simd_gid][4]  = wa12; s_gm[simd_gid][5]  = wa22;
        s_gm[simd_gid][6]  = wb0;  s_gm[simd_gid][7]  = wb1;  s_gm[simd_gid][8]  = wb2;
        s_gm[simd_gid][9]  = ba00; s_gm[simd_gid][10] = ba01; s_gm[simd_gid][11] = ba02;
        s_gm[simd_gid][12] = ba11; s_gm[simd_gid][13] = ba12; s_gm[simd_gid][14] = ba22;
        s_gm[simd_gid][15] = bb0;  s_gm[simd_gid][16] = bb1;  s_gm[simd_gid][17] = bb2;
      }
      const uint32_t grid_cells = min(tw_f * tw_f, S6_MAX_GRID_CELLS);
      for (uint32_t cidx = lid; cidx < grid_cells; cidx += 64u) s_grid[cidx] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid == 0u) {
      s_gm_ok[0] = s6_solve_graymodel(
          s_gm[0][0] + s_gm[1][0], s_gm[0][1] + s_gm[1][1], s_gm[0][2] + s_gm[1][2],
          s_gm[0][3] + s_gm[1][3], s_gm[0][4] + s_gm[1][4], s_gm[0][5] + s_gm[1][5],
          s_gm[0][6] + s_gm[1][6], s_gm[0][7] + s_gm[1][7], s_gm[0][8] + s_gm[1][8],
          true, s_white_C) ? 1u : 0u;
    } else if (lid == 1u) {
      s_gm_ok[1] = s6_solve_graymodel(
          s_gm[0][9]  + s_gm[1][9],  s_gm[0][10] + s_gm[1][10], s_gm[0][11] + s_gm[1][11],
          s_gm[0][12] + s_gm[1][12], s_gm[0][13] + s_gm[1][13], s_gm[0][14] + s_gm[1][14],
          s_gm[0][15] + s_gm[1][15], s_gm[0][16] + s_gm[1][16], s_gm[0][17] + s_gm[1][17],
          wb > 1u, s_black_C) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool polarity_ok = (s_gm_ok[0] != 0u && s_gm_ok[1] != 0u) &&
                             (((s_white_C[2] - s_black_C[2]) < 0.0f) == (fam_rev != 0u)) &&
                             (fabs(s_white_C[2] - s_black_C[2]) >= 12.0f);
    if (!polarity_ok) continue;

    // Verify continuous AprilTag border integrity (rejects checkerboards & clutter quads):
    // >= 72% of both inner border cells AND outer quiet-zone cells must agree with local graymodel.
    if (lid < 64u) {
      uint32_t w_ok = 0u, b_ok = 0u;
      for (uint32_t s = lid; s < min(total_border_samples, 96u); s += 64u) {
        const float v = s_llr_rot[s];
        if (v < 0.0f) continue;
        const uint32_t pat = s / wb;
        const float fi = float(s - pat * wb);
        float bx = 0.0f, by = 0.0f;
        bool is_white = false;
        switch (pat) {
          case 0u: bx = -0.5f;      by = 0.5f + fi;  is_white = true;  break;
          case 1u: bx =  0.5f;      by = 0.5f + fi;  is_white = false; break;
          case 2u: bx = fwb + 0.5f; by = 0.5f + fi;  is_white = true;  break;
          case 3u: bx = fwb - 0.5f; by = 0.5f + fi;  is_white = false; break;
          case 4u: bx = 0.5f + fi;  by = -0.5f;      is_white = true;  break;
          case 5u: bx = 0.5f + fi;  by =  0.5f;      is_white = false; break;
          case 6u: bx = 0.5f + fi;  by = fwb + 0.5f; is_white = true;  break;
          default: bx = 0.5f + fi;  by = fwb - 0.5f; is_white = false; break;
        }
        const float tagx = (2.0f * bx - fwb) * inv_wb;
        const float tagy = (2.0f * by - fwb) * inv_wb;
        const float wv = s_white_C[0] * tagx + s_white_C[1] * tagy + s_white_C[2];
        const float bv = s_black_C[0] * tagx + s_black_C[1] * tagy + s_black_C[2];
        const float mid = 0.5f * (wv + bv);
        const bool expect_bright = (is_white != (fam_rev != 0u));
        const bool agrees = expect_bright ? (v > mid) : (v < mid);
        if (agrees) {
          if (is_white) w_ok += 1u;
          else          b_ok += 1u;
        }
      }
      w_ok = simd_sum(w_ok);
      b_ok = simd_sum(b_ok);
      if (simd_lane == 0u) {
        s_code_lo[simd_gid] = w_ok;
        s_code_hi[simd_gid] = b_ok;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
      const uint32_t tot_w_ok = s_code_lo[0] + s_code_lo[1];
      const uint32_t tot_b_ok = s_code_hi[0] + s_code_hi[1];
      const uint32_t req = (4u * wb * 72u) / 100u;
      s_scalar[7] = (tot_w_ok >= req && tot_b_ok >= req) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s_scalar[7] == 0u) continue;

    // Payload bit sampling + optional Laplacian sharpening + soft LLR computation
    const int min_coord = (int(wb) - int(tw_f)) / 2;
    const bool use_grid = (tw_f > 0u && tw_f <= S6_MAX_GRID_WIDTH);
    int gx = -1, gy = -1;
    float my_raw_val = 0.0f, my_contrast = 4.0f;

    if (lid < nbits) {
      const int bitx = int(family_descs[fidx].bit_x[lid]);
      const int bity = int(family_descs[fidx].bit_y[lid]);
      const float tagx = (2.0f * (float(bitx) + 0.5f) - fwb) * inv_wb;
      const float tagy = (2.0f * (float(bity) + 0.5f) - fwb) * inv_wb;
      float2 img_p = s6_project(s_H_sample, tagx, tagy);
      if (use_dist) img_p = s6_distort(params, img_p);
      const float v = s6_sample_bilinear(full_gray, fw, fh, fstride, img_p.x, img_p.y);
      if (v >= 0.0f) {
        const float wv = s_white_C[0] * tagx + s_white_C[1] * tagy + s_white_C[2];
        const float bv = s_black_C[0] * tagx + s_black_C[1] * tagy + s_black_C[2];
        my_raw_val = v - 0.5f * (wv + bv);
        my_contrast = max(fabs(wv - bv), 4.0f);
      }
      gx = bitx - min_coord;
      gy = bity - min_coord;
      if (use_grid && gx >= 0 && gy >= 0 && gx < int(tw_f) && gy < int(tw_f)) {
        s_grid[uint32_t(gy) * tw_f + uint32_t(gx)] = my_raw_val;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < 64u) {
      uint64_t my_bit = 0ull;
      float ws = 0.0f, wc = 0.0f, bs = 0.0f, bc = 0.0f;
      if (lid < nbits) {
        float val = my_raw_val;
        if (use_grid && params.decode_sharpening != 0.0f &&
            gx >= 0 && gy >= 0 && gx < int(tw_f) && gy < int(tw_f)) {
          const float center = s_grid[uint32_t(gy) * tw_f + uint32_t(gx)];
          float lap = 4.0f * center;
          if (gx > 0)             lap -= s_grid[uint32_t(gy) * tw_f + uint32_t(gx - 1)];
          if (gx + 1 < int(tw_f)) lap -= s_grid[uint32_t(gy) * tw_f + uint32_t(gx + 1)];
          if (gy > 0)             lap -= s_grid[uint32_t(gy - 1) * tw_f + uint32_t(gx)];
          if (gy + 1 < int(tw_f)) lap -= s_grid[uint32_t(gy + 1) * tw_f + uint32_t(gx)];
          val = center + params.decode_sharpening * lap;
        }
        s_llr_rot[lid] = clamp((2.0f * val) / my_contrast, -1.0f, 1.0f);
        if (val > 0.0f) {
          my_bit = 1ull << (nbits - 1u - lid);
          ws = val; wc = 1.0f;
        } else {
          bs = -val; bc = 1.0f;
        }
      }

      const uint32_t lo = simd_or(uint32_t(my_bit & 0xFFFFFFFFull));
      const uint32_t hi = simd_or(uint32_t(my_bit >> 32));
      ws = simd_sum(ws); wc = simd_sum(wc); bs = simd_sum(bs); bc = simd_sum(bc);
      if (simd_lane == 0u) {
        s_code_lo[simd_gid] = lo;
        s_code_hi[simd_gid] = hi;
        s_scores[simd_gid][0] = ws; s_scores[simd_gid][1] = wc;
        s_scores[simd_gid][2] = bs; s_scores[simd_gid][3] = bc;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < nbits) {
      const uint32_t p1 = uint32_t(family_descs[fidx].rot90_perm[lid]);
      s_llr_rot[64u + lid] = s_llr_rot[p1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < nbits) {
      const uint32_t p1 = uint32_t(family_descs[fidx].rot90_perm[lid]);
      s_llr_rot[128u + lid] = s_llr_rot[64u + p1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < nbits) {
      const uint32_t p1 = uint32_t(family_descs[fidx].rot90_perm[lid]);
      s_llr_rot[192u + lid] = s_llr_rot[128u + p1];
    }

    if (lid == 0u) {
      const float tot_ws = s_scores[0][0] + s_scores[1][0];
      const float tot_wc = s_scores[0][1] + s_scores[1][1] + 1.0f;
      const float tot_bs = s_scores[0][2] + s_scores[1][2];
      const float tot_bc = s_scores[0][3] + s_scores[1][3] + 1.0f;
      const float margin = min(tot_ws / tot_wc, tot_bs / tot_bc);
      s_margin = margin;
      if (margin >= max(0.0f, params.min_decision_margin)) {
        const uint64_t r0 = (uint64_t(s_code_hi[0] | s_code_hi[1]) << 32) |
                             uint64_t(s_code_lo[0] | s_code_lo[1]);
        device const uint8_t* perm = family_descs[fidx].rot90_perm;
        const uint64_t r1 = s6_apply_rot90(r0, nbits, perm);
        const uint64_t r2 = s6_apply_rot90(r1, nbits, perm);
        const uint64_t r3 = s6_apply_rot90(r2, nbits, perm);
        s_rcodes[0] = r0; s_rcodes[1] = r1; s_rcodes[2] = r2; s_rcodes[3] = r3;
        s_scalar[7] = 1u;
      } else {
        s_scalar[7] = 0u;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s_scalar[7] == 0u) continue;

    // 2-Stage Soft-Decision LLR Decode + 8-Connected 3-Bit Occlusion Gate
    // Parallelized across ALL 256 threads (8 SIMD groups) for ultra-fast dictionary lookup!
    const uint32_t fam_min_h = family_descs[fidx].min_hamming;
    const uint32_t max_corr = (fam_min_h > 0u) ? ((fam_min_h - 1u) / 2u) : params.max_hamming;
    const uint32_t max_h = min(params.max_hamming, max_corr);
    uint32_t shortlist_h = max(max_h + 2u, 5u);
    if (fam_min_h > 1u) shortlist_h = min(shortlist_h, fam_min_h / 2u);
    shortlist_h = max(shortlist_h, max_h);
    const bool allow_3bit_cluster =
        (params.allow_contiguous_3bit != 0u) && (fam_min_h >= 11u) && (max_corr >= 3u);

    const uint64_t rcs[4] = { s_rcodes[0], s_rcodes[1], s_rcodes[2], s_rcodes[3] };
    const uint32_t code_base = family_descs[fidx].code_offset;
    float best_soft = -1e30f;
    uint32_t best_meta = 0xFFFFFFFFu;

    for (uint32_t idx = lid; idx < ncodes; idx += 128u) {
      const uint64_t ref = family_codes[code_base + idx];
      const uint32_t hs[4] = {
        uint32_t(popcount(rcs[0] ^ ref)), uint32_t(popcount(rcs[1] ^ ref)),
        uint32_t(popcount(rcs[2] ^ ref)), uint32_t(popcount(rcs[3] ^ ref))
      };
      const uint32_t h_min = min(min(hs[0], hs[1]), min(hs[2], hs[3]));
      if (h_min > shortlist_h) continue;

      for (uint32_t r = 0u; r < 4u; ++r) {
        const uint32_t h = hs[r];
        if (h > shortlist_h) continue;
        bool accept = (h <= max_h);
        bool is_3bit_gate = false;
        if (!accept && h == 3u && allow_3bit_cluster) {
          if (s6_is_8connected_3bit(rcs[r] ^ ref, nbits,
                                    family_descs[fidx].bit_x, family_descs[fidx].bit_y)) {
            accept = true;
            is_3bit_gate = true;
          }
        }
        if (!accept) continue;

        float soft = 0.0f;
        const uint32_t r_off = r * 64u;
        for (uint32_t b = 0u; b < nbits; ++b) {
          const float sb = (((ref >> (nbits - 1u - b)) & 1ull) != 0ull) ? 1.0f : -1.0f;
          soft += sb * s_llr_rot[r_off + b];
        }
        if (is_3bit_gate && soft < 0.55f * float(nbits)) continue;

        const uint32_t meta = (h << 24) | (idx << 2) | r;
        if (soft > best_soft || (soft == best_soft && meta < best_meta)) {
          best_soft = soft;
          best_meta = meta;
        }
      }
    }

    const float sg_max_soft = simd_max(best_soft);
    const uint32_t sg_best_meta = simd_min(
        (best_meta != 0xFFFFFFFFu && best_soft == sg_max_soft) ? best_meta : 0xFFFFFFFFu);
    if (simd_lane == 0u) {
      s_sg_f[simd_gid] = (sg_best_meta != 0xFFFFFFFFu) ? sg_max_soft : -1e30f;
      s_sg_u[simd_gid] = sg_best_meta;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid == 0u) {
      float best_s = -1e30f;
      uint32_t best = 0xFFFFFFFFu;
      for (uint32_t g = 0u; g < 4u; ++g) {
        uint32_t m = s_sg_u[g];
        if (m == 0xFFFFFFFFu) continue;
        float sv = s_sg_f[g];
        if (sv > best_s || (sv == best_s && m < best)) {
          best_s = sv;
          best = m;
        }
      }
      if (best != 0xFFFFFFFFu) {
        const uint32_t best_h = best >> 24;
        const uint32_t best_id = (best >> 2) & 0x3FFFFFu;
        const uint32_t best_rot = best & 3u;

        const float c_rot = (best_rot == 0u) ? 1.0f : ((best_rot == 2u) ? -1.0f : 0.0f);
        const float s_rot = (best_rot == 1u) ? 1.0f : ((best_rot == 3u) ? -1.0f : 0.0f);

        float H_det[9];
        H_det[0] =  c_rot * s_H[0] + s_rot * s_H[1];
        H_det[1] = -s_rot * s_H[0] + c_rot * s_H[1];
        H_det[2] = s_H[2];
        H_det[3] =  c_rot * s_H[3] + s_rot * s_H[4];
        H_det[4] = -s_rot * s_H[3] + c_rot * s_H[4];
        H_det[5] = s_H[5];
        H_det[6] =  c_rot * s_H[6] + s_rot * s_H[7];
        H_det[7] = -s_rot * s_H[6] + c_rot * s_H[7];
        H_det[8] = s_H[8];

        float2 center, c0, c1, c2, c3;
        if (use_dist) {
          c0 = s_quad_pts[(3u + best_rot - 0u) & 3u];
          c1 = s_quad_pts[(3u + best_rot - 1u) & 3u];
          c2 = s_quad_pts[(3u + best_rot - 2u) & 3u];
          c3 = s_quad_pts[(3u + best_rot - 3u) & 3u];
          center = s6_distort(params, s6_project(s_H_sample, 0.0f, 0.0f));
        } else {
          center = s6_project_priv(H_det,  0.0f,  0.0f);
          c0     = s6_project_priv(H_det, -1.0f,  1.0f);
          c1     = s6_project_priv(H_det,  1.0f,  1.0f);
          c2     = s6_project_priv(H_det,  1.0f, -1.0f);
          c3     = s6_project_priv(H_det, -1.0f, -1.0f);
        }

        device atomic_uint* raw_cnt_ptr =
            reinterpret_cast<device atomic_uint*>(&counters->raw_detection_count);
        const uint32_t slot = atomic_fetch_add_explicit(raw_cnt_ptr, 1u, memory_order_relaxed);
        if (slot < params.max_detections) {
          GpuTagDetection det;
          det.tag_id          = int32_t(best_id);
          det.family_id       = family_descs[fidx].family_id;
          det.hamming         = best_h;
          det.rotation        = best_rot;
          det.decision_margin = s_margin;
          det.goodness        = 0.0f;
          det.center[0]       = center.x; det.center[1] = center.y;
          det.corners[0]      = c0.x;     det.corners[1] = c0.y;
          det.corners[2]      = c1.x;     det.corners[3] = c1.y;
          det.corners[4]      = c2.x;     det.corners[5] = c2.y;
          det.corners[6]      = c3.x;     det.corners[7] = c3.y;
          for (uint32_t k = 0u; k < 9u; ++k) det.homography[k] = H_det[k];
          det.valid     = 1u;
          det.cov_valid = quad_has_cov;
          det._pad0     = 0u;
          if (quad_has_cov != 0u) {
            for (uint32_t k = 0u; k < 4u; ++k) {
              const float3 cv = s_quad_cov[(3u + best_rot - k) & 3u];
              det.corner_cov[3u * k + 0u] = cv.x;
              det.corner_cov[3u * k + 1u] = cv.y;
              det.corner_cov[3u * k + 2u] = cv.z;
            }
          } else {
            for (uint32_t k = 0u; k < 12u; ++k) det.corner_cov[k] = 0.0f;
          }
          detections[slot] = det;
        } else {
          device atomic_uint* ovf_ptr =
              reinterpret_cast<device atomic_uint*>(&counters->overflow_flags);
          atomic_fetch_or_explicit(ovf_ptr, GPU_APRILTAG_OVERFLOW_DETECTIONS, memory_order_relaxed);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

#endif  // GPU_APRILTAG_SAFE_MATH
