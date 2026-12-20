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

static inline uint32_t sm_tg_uf_find_ro(threadgroup atomic_uint* parent, uint32_t x) {
  uint32_t p = atomic_load_explicit(&parent[x], memory_order_relaxed);
  while (p != x) {
    x = p;
    p = atomic_load_explicit(&parent[x], memory_order_relaxed);
  }
  return x;
}

static inline uint32_t sm_tg_uf16_load(threadgroup atomic_uint* parent, uint32_t x) {
  uint32_t w = atomic_load_explicit(&parent[x >> 1u], memory_order_relaxed);
  return ((x & 1u) == 0u) ? (w & 0xFFFFu) : (w >> 16u);
}

static inline uint32_t sm_tg_uf16_fetch_min(threadgroup atomic_uint* parent, uint32_t x, uint32_t val) {
  const uint32_t shift = (x & 1u) * 16u;
  const uint32_t mask = 0xFFFFu << shift;
  threadgroup atomic_uint* addr = &parent[x >> 1u];
  uint32_t cur_w = atomic_load_explicit(addr, memory_order_relaxed);
  while (true) {
    uint32_t cur_v = (cur_w >> shift) & 0xFFFFu;
    if (cur_v <= val) return cur_v;
    uint32_t next_w = (cur_w & ~mask) | ((val & 0xFFFFu) << shift);
    if (atomic_compare_exchange_weak_explicit(addr, &cur_w, next_w,
                                              memory_order_relaxed, memory_order_relaxed)) {
      return cur_v;
    }
  }
}

static inline uint32_t sm_tg_uf16_find(threadgroup atomic_uint* parent, uint32_t x) {
  uint32_t p = sm_tg_uf16_load(parent, x);
  while (p != x) {
    uint32_t gp = sm_tg_uf16_load(parent, p);
    if (gp != p) {
      sm_tg_uf16_fetch_min(parent, x, gp);
    }
    x = p;
    p = gp;
  }
  return x;
}

static inline uint32_t sm_tg_uf16_find_ro(threadgroup atomic_uint* parent, uint32_t x) {
  uint32_t p = sm_tg_uf16_load(parent, x);
  while (p != x) {
    x = p;
    p = sm_tg_uf16_load(parent, x);
  }
  return x;
}

static inline void sm_tg_uf16_union(threadgroup atomic_uint* parent, uint32_t a, uint32_t b) {
  while (true) {
    a = sm_tg_uf16_find(parent, a);
    b = sm_tg_uf16_find(parent, b);
    if (a == b) return;
    uint32_t hi = max(a, b);
    uint32_t lo = min(a, b);
    uint32_t old = sm_tg_uf16_fetch_min(parent, hi, lo);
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

static inline void sm_s2b_uf_union(
    uint32_t uf_mode,
    threadgroup atomic_uint* s_uf,
    device GpuSparseBlob* sparse_blobs,
    uint32_t a,
    uint32_t b)
{
  if (uf_mode == 0u)      sm_tg_uf_union(s_uf, a, b);
  else if (uf_mode == 1u) sm_tg_uf16_union(s_uf, a, b);
  else                    sm_dev_uf_union(sparse_blobs, a, b);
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
  // Cap min_span <= 52 and max_span <= 96 so foreshortened steep-angle tags (up to 6:1)
  // never fall into the inter-level gap between L and L+1!
  uint32_t cap_min_span = (level + 1u < sp.num_levels) ? 52u : 512u;
  uint32_t cap_max_span = (level + 1u < sp.num_levels) ? 96u : 512u;

  if (level == 0u) {
    req_min_span = max(4u, (sp.min_tag_px * 45u) / (100u * stride_l));
    req_max_span = max(7u, (sp.min_tag_px * 70u) / (100u * stride_l));
  }

  if (min_span < req_min_span || max_span < req_max_span ||
      min_span > cap_min_span || max_span > cap_max_span) {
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
  const uint32_t mean_floor = (L >= 2u) ? 10u : 14u;
  const uint32_t local_mean_contrast =
      min(64u, max(mean_floor, eff_noise * 4u + 10u));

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
      uint8_t max_tile_rng = 0u;
      for (uint32_t dy = 0u; dy < 3u; ++dy) {
        const uint32_t row_off = (ty + dy) * 10u + tx;
        uchar4 a = s_tmm[row_off + 0u];
        uchar4 b = s_tmm[row_off + 1u];
        uchar4 c = s_tmm[row_off + 2u];
        nb_min  = min(nb_min,  min(a.x, min(b.x, c.x)));
        nb_max  = max(nb_max,  max(a.y, max(b.y, c.y)));
        nb_mmin = min(nb_mmin, min(a.z, min(b.z, c.z)));
        nb_mmax = max(nb_mmax, max(a.z, max(b.z, c.z)));
        max_tile_rng = max(max_tile_rng,
                           max(uint8_t(a.y - a.x), max(uint8_t(b.y - b.x), uint8_t(c.y - c.x))));
      }
      const uint32_t contrast = uint32_t(nb_max) - uint32_t(nb_min);
      const uint32_t mean_contrast = uint32_t(nb_mmax) - uint32_t(nb_mmin);
      // At finest level L0, require a step-like edge inside at least one 4x4 tile
      // (max_tile_rng / contrast >= sharp_pct%): suppresses smooth low-frequency texture
      // waves without touching real AprilTag borders. Full-res (base_stride == 1) uses 70%
      // (medium/large tags also appear at L1); 2x box-decimated L0 (base_stride > 1) uses
      // 58% to account for 2x2 low-pass smoothing across blurred or 3-level transitions.
      const uint32_t sharp_pct = (sp.base_stride == 1u) ? 70u : 58u;
      const bool sharp_ok = (L > 0u) || (uint32_t(max_tile_rng) * 100u >= contrast * sharp_pct);
      if (contrast >= local_min_contrast && mean_contrast >= local_mean_contrast && sharp_ok) {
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
  // Symmetric 2-check (curr vs prev_dil AND prev vs curr_dil) ensures runs separated by
  // a 1-2 px gap bridged by the adjacent row are always unioned (provably exact 8-CCL!).
  for (uint32_t r = 0u; r < 8u; ++r) {
    const uint32_t y = sg_id * 8u + r;
    if (y == 0u) continue;
    const uint32_t curr = s_mask[y];
    const uint32_t prev = s_mask[y - 1u];
    if (curr == 0u || prev == 0u) continue;

    const uint32_t bit = 1u << lane_id;
    const uint32_t prev_dil = prev | (prev << 1u) | (prev >> 1u);
    const uint32_t ov = curr & prev_dil;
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

    const uint32_t curr_dil = curr | (curr << 1u) | (curr >> 1u);
    const uint32_t ov_p = prev & curr_dil;
    const bool is_ov_p_start = ((ov_p & bit) != 0u) &&
                               (lane_id == 0u || ((ov_p & (bit >> 1u)) == 0u));
    if (is_ov_p_start && !is_ov_start) {
      uint32_t xc = lane_id;
      if ((curr & bit) != 0u) {
        xc = lane_id;
      } else if (lane_id > 0u && ((curr & (bit >> 1u)) != 0u)) {
        xc = lane_id - 1u;
      } else {
        xc = lane_id + 1u;
      }
      const uint32_t a = atomic_load_explicit(&s_parent[y * 32u + xc], memory_order_relaxed);
      const uint32_t b = atomic_load_explicit(&s_parent[(y - 1u) * 32u + lane_id], memory_order_relaxed);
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

  // Shared 30 KB SRAM pool (1 TG total -> zero occupancy penalty!):
  //   Phases 1-3:
  //     uf_mode == 0 (num_blobs <=  7680): direct 32-bit atomic_fetch_min UF in s_pool_b
  //     uf_mode == 1 (num_blobs <= 15360): packed 16-bit half-word CAS UF in s_pool_b
  //     uf_mode == 2 (num_blobs >  15360): device UF fallback in sparse_blobs[]
  //   Phase 4:
  //     raw_cnt <= 256: fast SRAM all-pairs dedup in s_pool_b
  //     raw_cnt >  256: exact 32x16+1 spatial-grid bucketed dedup (scatters packed uint4 into dead sparse_blobs[])
  threadgroup uint32_t s_pool_b[7680];
  threadgroup atomic_uint* s_uf = reinterpret_cast<threadgroup atomic_uint*>(s_pool_b);
  const uint32_t uf_mode = (num_blobs <= 7680u) ? 0u : ((num_blobs <= 15360u) ? 1u : 2u);

  if (uf_mode == 0u) {
    for (uint32_t i = lid; i < num_blobs; i += 512u) {
      atomic_store_explicit(&s_uf[i], i, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else if (uf_mode == 1u) {
    const uint32_t words = (num_blobs + 1u) >> 1u;
    for (uint32_t w = lid; w < words; w += 512u) {
      const uint32_t p0 = w * 2u;
      const uint32_t p1 = min(p0 + 1u, num_blobs - 1u);
      atomic_store_explicit(&s_uf[w], (p0 & 0xFFFFu) | ((p1 & 0xFFFFu) << 16u), memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // ---------------------------------------------------------------------------
  // Phase 1: SIMD-coalesced 8-connected seam stitching (16 SIMD groups = 16 blocks/step,
  // 32 lanes = 32 seam pixels, exact 8-connected diagonal gap bridging + run dedup!)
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
          const uint32_t prev_a = simd_shuffle_up(a, 1u);
          const uint32_t b_up = simd_shuffle_up(b, 1u);
          const uint32_t b_dn = simd_shuffle_down(b, 1u);
          if (a != 0xFFFFFFFFu) {
            if (b != 0xFFFFFFFFu) {
              if (lane_id == 0u || a != prev_a || b != b_up) {
                sm_s2b_uf_union(uf_mode, s_uf, sparse_blobs, a, b);
              }
            } else {
              // 1-px gap in neighbor border: union BOTH upper and lower diagonal neighbors!
              if (lane_id > 0u && b_up != 0xFFFFFFFFu) {
                sm_s2b_uf_union(uf_mode, s_uf, sparse_blobs, a, b_up);
              }
              if (lane_id < 31u && b_dn != 0xFFFFFFFFu && b_dn != b_up) {
                sm_s2b_uf_union(uf_mode, s_uf, sparse_blobs, a, b_dn);
              }
            }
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
          const uint32_t prev_a = simd_shuffle_up(a, 1u);
          const uint32_t b_up = simd_shuffle_up(b, 1u);
          const uint32_t b_dn = simd_shuffle_down(b, 1u);
          if (a != 0xFFFFFFFFu) {
            if (b != 0xFFFFFFFFu) {
              if (lane_id == 0u || a != prev_a || b != b_up) {
                sm_s2b_uf_union(uf_mode, s_uf, sparse_blobs, a, b);
              }
            } else {
              if (lane_id > 0u && b_up != 0xFFFFFFFFu) {
                sm_s2b_uf_union(uf_mode, s_uf, sparse_blobs, a, b_up);
              }
              if (lane_id < 31u && b_dn != 0xFFFFFFFFu && b_dn != b_up) {
                sm_s2b_uf_union(uf_mode, s_uf, sparse_blobs, a, b_dn);
              }
            }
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
              sm_s2b_uf_union(uf_mode, s_uf, sparse_blobs, a, b);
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
              sm_s2b_uf_union(uf_mode, s_uf, sparse_blobs, a, b);
            }
          }
        }
      }
    }
  }

  if (uf_mode < 2u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    threadgroup_barrier(mem_flags::mem_device);
  }

  // ---------------------------------------------------------------------------
  // Phase 2: Read-only root resolution & atomic merge of bboxes + fg_count into root blobs
  // (With union-by-min, i is a root iff parent[i] == i, so no s_uf writes needed in Phase 2!)
  // ---------------------------------------------------------------------------
  for (uint32_t i = lid; i < num_blobs; i += 512u) {
    const uint32_t r = (uf_mode == 0u) ? sm_tg_uf_find_ro(s_uf, i)
                     : ((uf_mode == 1u) ? sm_tg_uf16_find_ro(s_uf, i)
                                        : sm_dev_uf_find(sparse_blobs, i));
    if (r != i) {
      if (uf_mode == 2u) {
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
    if (uf_mode == 0u) {
      if (atomic_load_explicit(&s_uf[i], memory_order_relaxed) != i) continue;
    } else if (uf_mode == 1u) {
      if (sm_tg_uf16_load(s_uf, i) != i) continue;
    }
    const GpuSparseBlob b = sparse_blobs[i];
    if (uf_mode == 2u && b.parent != i) continue;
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
  // Phase 4: Exact Cross-Scale AABB IoU Deduplication & Indirect Arg Write
  //   - raw_cnt <= 256: zero-DRAM SRAM all-pairs dedup (< 5 us)
  //   - raw_cnt >  256: exact 32x16+1 spatial-grid bucketed dedup (eliminates O(N^2) tail spike!)
  //     Reuses dead sparse_blobs[] as L2-resident packed uint4 box array (16 B/crop).
  //     Mathematically identical to all-pairs for IoU > 0.55!
  // ---------------------------------------------------------------------------
  const uint32_t raw_cnt = min(counters->sparse_raw_crop_count, sp.max_raw_crops);
  threadgroup atomic_uint s_out_cnt;
  if (lid == 0u) {
    atomic_store_explicit(&s_out_cnt, 0u, memory_order_relaxed);
  }

  if (raw_cnt > 0u && raw_cnt <= 256u) {
    threadgroup uint2* s_rc_box  = reinterpret_cast<threadgroup uint2*>(s_pool_b);
    threadgroup uint2* s_rc_meta = reinterpret_cast<threadgroup uint2*>(s_pool_b + 512);
    if (lid < raw_cnt) {
      const GpuSparseCrop c = sparse_raw_crops[lid];
      const uint32_t bw = c.x1 - c.x0 + 1u;
      const uint32_t bh = c.y1 - c.y0 + 1u;
      const uint32_t span = max(bw, bh) / (sp.base_stride << c.scale);
      const uint32_t dist = uint32_t(abs(int(span) - 24));
      s_rc_box[lid]  = uint2((c.x0 & 0xFFFFu) | (c.y0 << 16u),
                             (c.x1 & 0xFFFFu) | (c.y1 << 16u));
      s_rc_meta[lid] = uint2((dist & 0xFFFFu) | (c.scale << 16u) | (c.polarity << 24u),
                             bw * bh);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < raw_cnt) {
      const uint2 pb = s_rc_box[lid];
      const uint2 pm = s_rc_meta[lid];
      const uint32_t ix0_a = pb.x & 0xFFFFu, iy0_a = pb.x >> 16u;
      const uint32_t ix1_a = pb.y & 0xFFFFu, iy1_a = pb.y >> 16u;
      const uint32_t dist_i = pm.x & 0xFFFFu;
      const uint32_t scale_i = (pm.x >> 16u) & 0xFFu;
      const uint32_t pol_i = pm.x >> 24u;
      const uint32_t area_iu = pm.y;
      const float area_i = float(area_iu);
      bool suppressed = false;

      for (uint32_t j = 0u; j < raw_cnt; ++j) {
        if (j == lid) continue;
        const uint2 qb = s_rc_box[j];
        const uint32_t jx0 = qb.x & 0xFFFFu, jy0 = qb.x >> 16u;
        const uint32_t jx1 = qb.y & 0xFFFFu, jy1 = qb.y >> 16u;
        if (jx1 < ix0_a || ix1_a < jx0 || jy1 < iy0_a || iy1_a < jy0) continue;

        const uint2 qm = s_rc_meta[j];
        const uint32_t pol_j = qm.x >> 24u;
        if (pol_j != pol_i) continue;
        const uint32_t scale_j = (qm.x >> 16u) & 0xFFu;
        const uint32_t area_ju = qm.y;
        // Never let a smaller coarse-level partial blob suppress a larger finer-level blob!
        if (scale_j > scale_i && area_ju * 100u < area_iu * 88u) continue;
        const uint32_t dist_j = qm.x & 0xFFFFu;
        const bool j_better = (dist_j < dist_i) ||
                              (dist_j == dist_i && (scale_j < scale_i ||
                              (scale_j == scale_i && (area_ju > area_iu || (area_ju == area_iu && j < lid)))));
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
          sparse_crops[dst] = sparse_raw_crops[lid];
        }
      }
    }
  } else if (raw_cnt > 256u && raw_cnt <= sp.max_sparse_blobs * 2u) {
    // 32x16 spatial grid (512 cells) + bucket 512 for oversized crops (bw > 2*cell_w || bh > 2*cell_h).
    const uint32_t cell_w = max(1u, (params.full_width  + 31u) >> 5u);
    const uint32_t cell_h = max(1u, (params.full_height + 15u) >> 4u);
    threadgroup atomic_uint* s_cell_cnt = reinterpret_cast<threadgroup atomic_uint*>(s_pool_b + 0);     // [513]
    threadgroup uint32_t*    s_cell_off = s_pool_b + 514;                                               // [514]
    threadgroup atomic_uint* s_cell_cur = reinterpret_cast<threadgroup atomic_uint*>(s_pool_b + 1028);  // [513]
    threadgroup uint32_t*    s_sg_scan  = s_pool_b + 1544;                                              // [16]
    device uint4*            grid_boxes = reinterpret_cast<device uint4*>(sparse_blobs);

    atomic_store_explicit(&s_cell_cnt[lid], 0u, memory_order_relaxed);
    if (lid == 0u) {
      atomic_store_explicit(&s_cell_cnt[512u], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 1: Count crops per spatial bucket.
    for (uint32_t i = lid; i < raw_cnt; i += 512u) {
      const GpuSparseCrop c = sparse_raw_crops[i];
      const uint32_t bw = c.x1 - c.x0 + 1u;
      const uint32_t bh = c.y1 - c.y0 + 1u;
      uint32_t bkt = 512u;
      if (bw <= 2u * cell_w && bh <= 2u * cell_h) {
        const uint32_t gx = min(((c.x0 + c.x1) >> 1u) / cell_w, 31u);
        const uint32_t gy = min(((c.y0 + c.y1) >> 1u) / cell_h, 15u);
        bkt = (gy << 5u) | gx;
      }
      atomic_fetch_add_explicit(&s_cell_cnt[bkt], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 2: 512-thread exclusive prefix scan over buckets 0..512.
    const uint32_t my_cnt = atomic_load_explicit(&s_cell_cnt[lid], memory_order_relaxed);
    const uint32_t lane_excl = simd_prefix_exclusive_sum(my_cnt);
    const uint32_t sg_tot = simd_sum(my_cnt);
    if (lane_id == 0u) {
      s_sg_scan[sg_id] = sg_tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t sg_pref = 0u;
    for (uint32_t g = 0u; g < sg_id; ++g) {
      sg_pref += s_sg_scan[g];
    }
    const uint32_t my_off = sg_pref + lane_excl;
    s_cell_off[lid] = my_off;
    atomic_store_explicit(&s_cell_cur[lid], my_off, memory_order_relaxed);
    if (lid == 0u) {
      uint32_t tot512 = 0u;
      for (uint32_t g = 0u; g < 16u; ++g) tot512 += s_sg_scan[g];
      const uint32_t cnt512 = atomic_load_explicit(&s_cell_cnt[512u], memory_order_relaxed);
      s_cell_off[512u] = tot512;
      atomic_store_explicit(&s_cell_cur[512u], tot512, memory_order_relaxed);
      s_cell_off[513u] = tot512 + cnt512;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 3: Scatter packed 16-byte uint4 boxes into L2-resident grid_boxes[].
    for (uint32_t i = lid; i < raw_cnt; i += 512u) {
      const GpuSparseCrop c = sparse_raw_crops[i];
      const uint32_t bw = c.x1 - c.x0 + 1u;
      const uint32_t bh = c.y1 - c.y0 + 1u;
      const uint32_t span = max(bw, bh) / (sp.base_stride << c.scale);
      const uint32_t dist = uint32_t(abs(int(span) - 24));
      uint32_t bkt = 512u;
      if (bw <= 2u * cell_w && bh <= 2u * cell_h) {
        const uint32_t gx = min(((c.x0 + c.x1) >> 1u) / cell_w, 31u);
        const uint32_t gy = min(((c.y0 + c.y1) >> 1u) / cell_h, 15u);
        bkt = (gy << 5u) | gx;
      }
      const uint32_t dst = atomic_fetch_add_explicit(&s_cell_cur[bkt], 1u, memory_order_relaxed);
      grid_boxes[dst] = uint4((c.x0 & 0xFFFFu) | (c.y0 << 16u),
                              (c.x1 & 0xFFFFu) | (c.y1 << 16u),
                              (dist & 0xFFFFu) | (c.scale << 16u) | (c.polarity << 24u),
                              i);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    // Pass 4: Warp-coherent spatial-neighborhood dedup (reads contiguous cell ranges from L2!).
    const uint32_t large_beg = s_cell_off[512u];
    const uint32_t large_end = s_cell_off[513u];

    for (uint32_t idx = lid; idx < raw_cnt; idx += 512u) {
      const uint4 pb = grid_boxes[idx];
      const uint32_t ix0_a = pb.x & 0xFFFFu, iy0_a = pb.x >> 16u;
      const uint32_t ix1_a = pb.y & 0xFFFFu, iy1_a = pb.y >> 16u;
      const uint32_t dist_i = pb.z & 0xFFFFu;
      const uint32_t scale_i = (pb.z >> 16u) & 0xFFu;
      const uint32_t pol_i = pb.z >> 24u;
      const uint32_t orig_i = pb.w;
      const uint32_t bw_i = ix1_a - ix0_a + 1u;
      const uint32_t bh_i = iy1_a - iy0_a + 1u;
      const uint32_t area_iu = bw_i * bh_i;
      const float area_i = float(area_iu);
      const bool is_large = (idx >= large_beg);

      const int gx_i = int(min(((ix0_a + ix1_a) >> 1u) / cell_w, 31u));
      const int gy_i = int(min(((iy0_a + iy1_a) >> 1u) / cell_h, 15u));
      bool suppressed = false;

      // Check oversized bucket 512 if this crop is oversized OR large enough to achieve IoU > 0.55 with one.
      if (is_large || bw_i > cell_w || bh_i > cell_h) {
        for (uint32_t j = large_beg; j < large_end; ++j) {
          if (j == idx) continue;
          const uint4 qb = grid_boxes[j];
          const uint32_t jx0 = qb.x & 0xFFFFu, jy0 = qb.x >> 16u;
          const uint32_t jx1 = qb.y & 0xFFFFu, jy1 = qb.y >> 16u;
          if (jx1 < ix0_a || ix1_a < jx0 || jy1 < iy0_a || iy1_a < jy0) continue;
          const uint32_t pol_j = qb.z >> 24u;
          if (pol_j != pol_i) continue;
          const uint32_t scale_j = (qb.z >> 16u) & 0xFFu;
          const uint32_t area_ju = (jx1 - jx0 + 1u) * (jy1 - jy0 + 1u);
          if (scale_j > scale_i && area_ju * 100u < area_iu * 88u) continue;
          const uint32_t dist_j = qb.z & 0xFFFFu;
          const uint32_t orig_j = qb.w;
          const bool j_better = (dist_j < dist_i) ||
                                (dist_j == dist_i && (scale_j < scale_i ||
                                (scale_j == scale_i && (area_ju > area_iu || (area_ju == area_iu && orig_j < orig_i)))));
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
      }

      // Check local grid neighborhood: 3x3 for grid-small crops, 5x5 for medium-large crops (<= 4*cell).
      if (!suppressed && (!is_large || (bw_i <= 4u * cell_w && bh_i <= 4u * cell_h))) {
        const int rad = is_large ? 2 : 1;
        const int x_lo = max(0, gx_i - rad);
        const int x_hi = min(31, gx_i + rad);
        const int y_lo = max(0, gy_i - rad);
        const int y_hi = min(15, gy_i + rad);
        for (int cy = y_lo; cy <= y_hi && !suppressed; ++cy) {
          // Contiguous cell range [x_lo..x_hi] in row cy -> single contiguous slice in grid_boxes[]!
          const uint32_t beg = s_cell_off[(uint32_t(cy) << 5u) | uint32_t(x_lo)];
          const uint32_t end = s_cell_off[((uint32_t(cy) << 5u) | uint32_t(x_hi)) + 1u];
          for (uint32_t j = beg; j < end; ++j) {
            if (j == idx) continue;
            const uint4 qb = grid_boxes[j];
            const uint32_t jx0 = qb.x & 0xFFFFu, jy0 = qb.x >> 16u;
            const uint32_t jx1 = qb.y & 0xFFFFu, jy1 = qb.y >> 16u;
            if (jx1 < ix0_a || ix1_a < jx0 || jy1 < iy0_a || iy1_a < jy0) continue;
            const uint32_t pol_j = qb.z >> 24u;
            if (pol_j != pol_i) continue;
            const uint32_t scale_j = (qb.z >> 16u) & 0xFFu;
            const uint32_t area_ju = (jx1 - jx0 + 1u) * (jy1 - jy0 + 1u);
            if (scale_j > scale_i && area_ju * 100u < area_iu * 88u) continue;
            const uint32_t dist_j = qb.z & 0xFFFFu;
            const uint32_t orig_j = qb.w;
            const bool j_better = (dist_j < dist_i) ||
                                  (dist_j == dist_i && (scale_j < scale_i ||
                                  (scale_j == scale_i && (area_ju > area_iu || (area_ju == area_iu && orig_j < orig_i)))));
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
        }
      }

      if (!suppressed) {
        uint32_t dst = atomic_fetch_add_explicit(&s_out_cnt, 1u, memory_order_relaxed);
        if (dst < sp.max_sparse_crops) {
          sparse_crops[dst] = sparse_raw_crops[orig_i];
        }
      }
    }
  } else if (raw_cnt > 256u) {
    // Defensive DRAM all-pairs fallback if caller configured max_sparse_blobs * 2 < max_raw_crops.
    for (uint32_t i = lid; i < raw_cnt; i += 512u) {
      const GpuSparseCrop ci = sparse_raw_crops[i];
      const uint32_t bw_i = ci.x1 - ci.x0 + 1u;
      const uint32_t bh_i = ci.y1 - ci.y0 + 1u;
      const uint32_t area_iu = bw_i * bh_i;
      const float area_i = float(area_iu);
      const uint32_t span_i = max(bw_i, bh_i) / (sp.base_stride << ci.scale);
      const uint32_t dist_i = uint32_t(abs(int(span_i) - 24));
      bool suppressed = false;
      for (uint32_t j = 0u; j < raw_cnt; ++j) {
        if (j == i) continue;
        const GpuSparseCrop cj = sparse_raw_crops[j];
        if (cj.polarity != ci.polarity) continue;
        if (cj.x1 < ci.x0 || ci.x1 < cj.x0 || cj.y1 < ci.y0 || ci.y1 < cj.y0) continue;
        const uint32_t bw_j = cj.x1 - cj.x0 + 1u;
        const uint32_t bh_j = cj.y1 - cj.y0 + 1u;
        const uint32_t area_ju = bw_j * bh_j;
        if (cj.scale > ci.scale && area_ju * 100u < area_iu * 88u) continue;
        const uint32_t span_j = max(bw_j, bh_j) / (sp.base_stride << cj.scale);
        const uint32_t dist_j = uint32_t(abs(int(span_j) - 24));
        const bool j_better = (dist_j < dist_i) ||
                              (dist_j == dist_i && (cj.scale < ci.scale ||
                              (cj.scale == ci.scale && (area_ju > area_iu || (area_ju == area_iu && j < i)))));
        if (!j_better) continue;
        const uint32_t ox0 = max(ci.x0, cj.x0), oy0 = max(ci.y0, cj.y0);
        const uint32_t ox1 = min(ci.x1, cj.x1), oy1 = min(ci.y1, cj.y1);
        const float inter = float((ox1 - ox0 + 1u) * (oy1 - oy0 + 1u));
        const float uni = area_i + float(area_ju) - inter;
        if (uni > 0.0f && (inter / uni) > 0.55f) { suppressed = true; break; }
      }
      if (!suppressed) {
        uint32_t dst = atomic_fetch_add_explicit(&s_out_cnt, 1u, memory_order_relaxed);
        if (dst < sp.max_sparse_crops) sparse_crops[dst] = ci;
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

// Exact 6-step Kogge-Stone masked horizontal bitmask fill inside mask `m` (100% branchless & exact for all 64-bit masks).
static inline uint64_t sm_hfill64(uint64_t s, uint64_t m) {
  uint64_t fl = s & m;
  uint64_t ml = m;
  fl |= (fl << 1ull)  & ml; ml &= (ml << 1ull);
  fl |= (fl << 2ull)  & ml; ml &= (ml << 2ull);
  fl |= (fl << 4ull)  & ml; ml &= (ml << 4ull);
  fl |= (fl << 8ull)  & ml; ml &= (ml << 8ull);
  fl |= (fl << 16ull) & ml; ml &= (ml << 16ull);
  fl |= (fl << 32ull) & ml;

  uint64_t fr = s & m;
  uint64_t mr = m;
  fr |= (fr >> 1ull)  & mr; mr &= (mr >> 1ull);
  fr |= (fr >> 2ull)  & mr; mr &= (mr >> 2ull);
  fr |= (fr >> 4ull)  & mr; mr &= (mr >> 4ull);
  fr |= (fr >> 8ull)  & mr; mr &= (mr >> 8ull);
  fr |= (fr >> 16ull) & mr; mr &= (mr >> 16ull);
  fr |= (fr >> 32ull) & mr;
  return fl | fr;
}

static inline float4 sm_fit_line(
    uint32_t i0,
    uint32_t i1,
    uint32_t N,
    float cx_w,
    float cy_w,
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

  // O(1) prefix moment query directly from full 512-entry inclusive prefix tables!
  if (i0 < i1) {
    count = i1 - i0 + 1u;
    Mx  = s_mx[i1];
    My  = s_my[i1];
    Mxx = s_mxx[i1];
    Myy = s_myy[i1];
    Mxy = s_mxy[i1];
    if (i0 > 0u) {
      const uint32_t im = i0 - 1u;
      Mx  -= s_mx[im];
      My  -= s_my[im];
      Mxx -= s_mxx[im];
      Myy -= s_myy[im];
      Mxy -= s_mxy[im];
    }
  } else {
    count = N - i0 + i1 + 1u;
    const uint32_t last = N - 1u;
    const uint32_t im = i0 - 1u;
    Mx  = (s_mx[last]  - s_mx[im])  + s_mx[i1];
    My  = (s_my[last]  - s_my[im])  + s_my[i1];
    Mxx = (s_mxx[last] - s_mxx[im]) + s_mxx[i1];
    Myy = (s_myy[last] - s_myy[im]) + s_myy[i1];
    Mxy = (s_mxy[last] - s_mxy[im]) + s_mxy[i1];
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
  // Unified <= 16.0 KB Threadgroup SRAM Pool (strictly <= 16 KB -> 2+ TGs/core on Apple Silicon!)
  // TG = 128 threads (4 SIMD groups), max crop = 48x48 (stride 48, 2,304 pixels).
  //   s_pool64[1920] = 15,360 bytes (8-byte aligned, 3,840 uint32 words), reused across phases:
  //     Phase A:
  //       s_gray      [0..575]      (2,304 B, uint8_t[48*48]) -> reused for s_xy[512] in A6!
  //       s_fg_mask   [576..671]    (384 B, uint64_t[48])
  //       s_bg_mask   [672..767]    (384 B, uint64_t[48])
  //       s_ext_bg    [768..863]    (384 B, uint64_t[48])
  //       s_target_fg [864..959]    (384 B, uint64_t[48])
  //       s_tmin/max/thr [960..1067] (432 B) + s_dhist [1072..1135] (256 B)
  //       s_parent    [1152..3455]  (9,216 B, atomic_uint[48*48], fg-only!)
  //     Phase B:
  //       s_xy        [0..511]      (2,048 B, uint32_t[512])
  //       s_bins      [512..1535]   (4,096 B, angular bucketing only)
  //       s_mx..s_mxy [512..3071]   (10,240 B, full 512-entry O(1) prefix moments!)
  //       s_buf       [3072..3583]  (2,048 B, float[512])
  //       s_cand_v/i  [3584..3839]  (1,024 B, 128 maxima)
  //     Phase C:
  //       s_prof      [0..3839]     (15,360 B, float[30][128], bank-conflict-free!)
  //     Phase D:
  //       s_grid      [0..143]      (576 B)
  //       s_llr_rot   [256..511]    (1,024 B, 4 x 64 floats)
  //       s_gm        [512..547]    (144 B, 2 x 18 floats)
  //       s_rot_lo/hi [560..571]    (48 B, 2 x 3 lo + 2 x 3 hi)
  // ===========================================================================
  threadgroup uint64_t s_pool64[1920];
  threadgroup uint32_t* s_pool = reinterpret_cast<threadgroup uint32_t*>(s_pool64);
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
  threadgroup float    s_white_C[3];
  threadgroup float    s_black_C[3];
  threadgroup uint32_t s_gm_ok[2];
  threadgroup uint32_t s_code_lo[2];
  threadgroup uint32_t s_code_hi[2];
  threadgroup float    s_scores[2][4];
  threadgroup float    s_goodness;

  const GpuSparseCrop crop = sparse_crops[tg_id];
  const uint32_t fw = params.full_width;
  const uint32_t fh = params.full_height;
  const uint32_t fstride = params.full_stride;

  const uint32_t bw_full = crop.x1 - crop.x0 + 1u;
  const uint32_t bh_full = crop.y1 - crop.y0 + 1u;
  const uint32_t min_full = min(bw_full, bh_full);
  const uint32_t max_full = max(bw_full, bh_full);
  // Proportional 1-module quiet-zone padding scaled by min_full (not max_full!) so large tags
  // keep full white quiet zone while foreshortened steep-angle tags keep sharp crop resolution!
  const uint32_t pad = max(4u, min_full / 10u);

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
  // Phase A: 2D Coalesced Crop Load + Diamond-Clamped 4x4 Threshold + SWAR 64-bit
  //          fg-only HA4 CCL + 0-Atomic Kogge-Stone ext_bg + 0-Atomic SWAR Edge Extract
  // ===========================================================================
  threadgroup uint8_t*     s_gray      = reinterpret_cast<threadgroup uint8_t*>(s_pool + 0);
  threadgroup uint64_t*    s_fg_mask   = s_pool64 + 288;  // [48]
  threadgroup uint64_t*    s_bg_mask   = s_pool64 + 336;  // [48]
  threadgroup uint64_t*    s_ext_bg    = s_pool64 + 384;  // [48]
  threadgroup uint64_t*    s_target_fg = s_pool64 + 432;  // [48]
  threadgroup uint8_t*     s_tmin      = reinterpret_cast<threadgroup uint8_t*>(s_pool + 960);
  threadgroup uint8_t*     s_tmax      = reinterpret_cast<threadgroup uint8_t*>(s_pool + 996);
  threadgroup uint8_t*     s_tthr      = reinterpret_cast<threadgroup uint8_t*>(s_pool + 1032);
  threadgroup atomic_uint* s_dhist     = reinterpret_cast<threadgroup atomic_uint*>(s_pool + 1072);
  threadgroup atomic_uint* s_parent    = reinterpret_cast<threadgroup atomic_uint*>(s_pool + 1152);

  if (lid < 64u) {
    atomic_store_explicit(&s_dhist[lid], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint32_t bx0 = (crop.x0 - wx0) / crop_step;
  const uint32_t by0 = (crop.y0 - wy0) / crop_step;
  const uint32_t bx1 = min(cw - 1u, (crop.x1 - wx0) / crop_step);
  const uint32_t by1 = min(ch - 1u, (crop.y1 - wy0) / crop_step);
  const int d_cx2 = int(bx0 + bx1);
  const int d_cy2 = int(by0 + by1);
  const int d_bw  = max(1, int(bx1 - bx0));
  const int d_bh  = max(1, int(by1 - by0));
  const int d_lim = (d_bw * d_bh * 85) / 100;

  // Phase A1: 2D warp-coalesced crop load (0 integer divisions!) + inscribed-diamond histogram.
  for (uint32_t cy = simd_gid; cy < ch; cy += 4u) {
    const uint32_t row_dst = cy * 48u;
    uint32_t fy0, fy1;
    if (crop_step == 1u) {
      fy0 = min(wy0 + cy, fh - 1u);
      fy1 = fy0;
    } else if ((crop_step & 1u) == 1u) {
      fy0 = min(wy0 + cy * crop_step + (crop_step >> 1u), fh - 1u);
      fy1 = fy0;
    } else {
      fy0 = min(wy0 + cy * crop_step + ((crop_step >> 1u) - 1u), fh - 1u);
      fy1 = min(fy0 + 1u, fh - 1u);
    }
    const uint32_t frow0 = fy0 * fstride;
    const uint32_t frow1 = fy1 * fstride;
    const int dy_term = abs(2 * int(cy) - d_cy2) * d_bw;

    for (uint32_t cx = simd_lane; cx < cw; cx += 32u) {
      uint8_t val;
      if (crop_step == 1u) {
        val = full_gray[frow0 + min(wx0 + cx, fw - 1u)];
      } else if ((crop_step & 1u) == 1u) {
        val = full_gray[frow0 + min(wx0 + cx * crop_step + (crop_step >> 1u), fw - 1u)];
      } else {
        const uint32_t fx0 = min(wx0 + cx * crop_step + ((crop_step >> 1u) - 1u), fw - 1u);
        const uint32_t fx1 = min(fx0 + 1u, fw - 1u);
        const uint32_t sum = uint32_t(full_gray[frow0 + fx0]) + uint32_t(full_gray[frow0 + fx1]) +
                             uint32_t(full_gray[frow1 + fx0]) + uint32_t(full_gray[frow1 + fx1]);
        val = uint8_t((sum + 2u) >> 2u);
      }
      s_gray[row_dst + cx] = val;
      if (abs(2 * int(cx) - d_cx2) * d_bh + dy_term <= d_lim) {
        atomic_fetch_add_explicit(&s_dhist[val >> 2u], 1u, memory_order_relaxed);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase A2: Compute 4x4 tile min/max (<= 12x12 = 144 tiles) AND interior diamond p98/p02 clamp.
  const uint32_t tw = (cw + 3u) >> 2u;
  const uint32_t th = (ch + 3u) >> 2u;
  const uint32_t ntiles = tw * th;
  const uint32_t min_wb = max(params.min_white_black_diff, 5u);

  for (uint32_t t = lid; t < ntiles; t += 128u) {
    const uint32_t ty = t / tw;
    const uint32_t tx = t - ty * tw;
    const uint32_t y_end = min(ty * 4u + 4u, ch);
    const uint32_t x_end = min(tx * 4u + 4u, cw);
    uint8_t mn = 255u;
    uint8_t mx = 0u;
    for (uint32_t y = ty * 4u; y < y_end; ++y) {
      const uint32_t ro = y * 48u;
      for (uint32_t x = tx * 4u; x < x_end; ++x) {
        const uint8_t v = s_gray[ro + x];
        mn = min(mn, v);
        mx = max(mx, v);
      }
    }
    s_tmin[t] = mn;
    s_tmax[t] = mx;
  }

  // Thread 0 computes inscribed-diamond p02/p98 clamp in parallel with tile min/max:
  // prevents bright exterior backgrounds from inflating tile thresholds on low-contrast tags
  // while leaving uneven-light and noisy tags untouched!
  if (lid == 0u) {
    uint32_t d_tot = 0u;
    uint32_t dh[64];
    for (uint32_t b = 0u; b < 64u; ++b) {
      dh[b] = atomic_load_explicit(&s_dhist[b], memory_order_relaxed);
      d_tot += dh[b];
    }
    uint32_t clamp_en = 0u;
    uint32_t clamp_val = (crop.polarity == 0u) ? 255u : 0u;
    if (d_tot >= 16u) {
      const uint32_t t02 = max(1u, (d_tot * 2u) / 100u);
      const uint32_t t98 = max(1u, (d_tot * 98u + 99u) / 100u);
      uint32_t acc = 0u, b02 = 0u, b98 = 63u;
      bool got02 = false;
      for (uint32_t b = 0u; b < 64u; ++b) {
        acc += dh[b];
        if (!got02 && acc >= t02) { b02 = b; got02 = true; }
        if (acc >= t98) { b98 = b; break; }
      }
      if ((b98 * 4u + 3u) >= (b02 * 4u + min_wb)) {
        clamp_en = 1u;
        if (crop.polarity == 0u) {
          clamp_val = min(255u, b98 * 4u + 6u);
        } else {
          clamp_val = (b02 * 4u > 4u) ? (b02 * 4u - 4u) : 0u;
        }
      }
    }
    s_scalar[0] = clamp_en;
    s_scalar[1] = clamp_val;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase A3: Precompute 3x3 tile-neighborhood threshold ONCE per tile (with diamond clamp).
  const uint32_t d_clamp_en = s_scalar[0];
  const uint32_t d_clamp_val = s_scalar[1];
  const bool is_rev = (crop.polarity != 0u);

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
    uint32_t c_min = uint32_t(nb_min);
    uint32_t c_max = uint32_t(nb_max);
    if (d_clamp_en != 0u) {
      if (!is_rev) {
        if (c_max > d_clamp_val) c_max = d_clamp_val;
      } else {
        if (c_min < d_clamp_val) c_min = d_clamp_val;
      }
    }
    if (c_max >= c_min + min_wb) {
      s_tthr[t] = uint8_t((c_min + c_max) >> 1u);
    } else {
      s_tthr[t] = 0xFFu;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase A4a: Threshold directly into 64-bit s_fg_mask[48] & s_bg_mask[48] via simd_ballot
  // AND initialize fg-only HA4 horizontal run-starts in parallel across all 128 threads!
  for (uint32_t cy = simd_gid; cy < ch; cy += 4u) {
    const uint32_t row_off = cy * 48u;
    const uint32_t ty_off = (cy >> 2u) * tw;

    bool fg_lo = false, bg_lo = false;
    if (simd_lane < cw) {
      const uint8_t thr = s_tthr[ty_off + (simd_lane >> 2u)];
      if (thr != 0xFFu) {
        const bool bright = (s_gray[row_off + simd_lane] > thr);
        fg_lo = is_rev ? bright : !bright;
        bg_lo = !fg_lo;
      }
    }
    const uint32_t fg_lo_m = uint32_t(simd_vote::vote_t(simd_ballot(fg_lo)));
    const uint32_t bg_lo_m = uint32_t(simd_vote::vote_t(simd_ballot(bg_lo)));

    bool fg_hi = false, bg_hi = false;
    uint32_t fg_hi_m = 0u, bg_hi_m = 0u;
    if (cw > 32u) {
      const uint32_t cx_hi = simd_lane + 32u;
      if (cx_hi < cw) {
        const uint8_t thr = s_tthr[ty_off + (cx_hi >> 2u)];
        if (thr != 0xFFu) {
          const bool bright = (s_gray[row_off + cx_hi] > thr);
          fg_hi = is_rev ? bright : !bright;
          bg_hi = !fg_hi;
        }
      }
      fg_hi_m = uint32_t(simd_vote::vote_t(simd_ballot(fg_hi)));
      bg_hi_m = uint32_t(simd_vote::vote_t(simd_ballot(bg_hi)));
    }

    const uint64_t fg_row = uint64_t(fg_lo_m) | (uint64_t(fg_hi_m) << 32ull);
    const uint64_t bg_row = uint64_t(bg_lo_m) | (uint64_t(bg_hi_m) << 32ull);
    if (simd_lane == 0u) {
      s_fg_mask[cy] = fg_row;
      s_bg_mask[cy] = bg_row;
    }

    if (fg_lo) {
      const uint32_t before = (~fg_lo_m) & ((1u << simd_lane) - 1u);
      const uint32_t run_start = (before == 0u) ? 0u : (32u - clz(before));
      atomic_store_explicit(&s_parent[row_off + simd_lane], row_off + run_start, memory_order_relaxed);
    }
    if (fg_hi) {
      const uint32_t cx_hi = simd_lane + 32u;
      const uint64_t before64 = (~fg_row) & ((1ull << cx_hi) - 1ull);
      const uint32_t run_start = (before64 == 0ull) ? 0u : (64u - uint32_t(clz(before64)));
      atomic_store_explicit(&s_parent[row_off + cx_hi], row_off + run_start, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase A4b: fg-only symmetric HA4 vertical run merging (8-connected across cy = 1..ch-1).
  // Eliminates 100% of bg union-find contention on s_parent[0]!
  for (uint32_t cy = simd_gid; cy < ch; cy += 4u) {
    if (cy == 0u) continue;
    const uint64_t curr = s_fg_mask[cy];
    const uint64_t prev = s_fg_mask[cy - 1u];
    if (curr == 0ull || prev == 0ull) continue;

    const uint64_t prev_dil = prev | (prev << 1ull) | (prev >> 1ull);
    const uint64_t curr_dil = curr | (curr << 1ull) | (curr >> 1ull);
    const uint64_t ov = curr & prev_dil;
    const uint64_t ov_p = prev & curr_dil;
    const uint64_t ov_starts = ov & ~(ov << 1ull);
    const uint64_t ov_p_starts = (ov_p & ~(ov_p << 1ull)) & ~ov_starts;

    const uint32_t row_c = cy * 48u;
    const uint32_t row_p = (cy - 1u) * 48u;

    for (uint32_t cx = simd_lane; cx < cw; cx += 32u) {
      const uint64_t bit = 1ull << cx;
      if ((ov_starts & bit) != 0ull) {
        uint32_t xp = cx;
        if ((prev & bit) != 0ull) {
          xp = cx;
        } else if (cx > 0u && ((prev & (bit >> 1ull)) != 0ull)) {
          xp = cx - 1u;
        } else {
          xp = cx + 1u;
        }
        sm_crop_uf_union(s_parent,
                         atomic_load_explicit(&s_parent[row_c + cx], memory_order_relaxed),
                         atomic_load_explicit(&s_parent[row_p + xp], memory_order_relaxed));
      }
      if ((ov_p_starts & bit) != 0ull) {
        uint32_t xc = cx;
        if ((curr & bit) != 0ull) {
          xc = cx;
        } else if (cx > 0u && ((curr & (bit >> 1ull)) != 0ull)) {
          xc = cx - 1u;
        } else {
          xc = cx + 1u;
        }
        sm_crop_uf_union(s_parent,
                         atomic_load_explicit(&s_parent[row_c + xc], memory_order_relaxed),
                         atomic_load_explicit(&s_parent[row_p + cx], memory_order_relaxed));
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase A5a: Flatten fg roots (low 12 bits = root in [0..2303], upper 20 bits cleared to 0).
  for (uint32_t cy = simd_gid; cy < ch; cy += 4u) {
    const uint64_t fg_row = s_fg_mask[cy];
    if (fg_row == 0ull) continue;
    const uint32_t row_off = cy * 48u;
    for (uint32_t cx = simd_lane; cx < cw; cx += 32u) {
      if (((fg_row >> cx) & 1ull) != 0ull) {
        const uint32_t r = sm_crop_uf_find(s_parent, row_off + cx);
        atomic_store_explicit(&s_parent[row_off + cx], r, memory_order_relaxed);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase A5b: Warp-coalesced vote for target foreground root inside proposal bbox [bx0..bx1, by0..by1].
  for (uint32_t cy = simd_gid; cy < ch; cy += 4u) {
    if (cy < by0 || cy > by1) continue;
    const uint64_t fg_row = s_fg_mask[cy];
    if (fg_row == 0ull) continue;
    const uint32_t row_off = cy * 48u;

    // Lower 32 cols
    {
      const uint32_t cx = simd_lane;
      const bool has_v = (cx >= bx0 && cx <= bx1 && ((fg_row >> cx) & 1ull) != 0ull);
      const uint32_t r = has_v ? (atomic_load_explicit(&s_parent[row_off + cx], memory_order_relaxed) & 0xFFFu) : 0xFFFFFFFFu;
      const uint32_t am = uint32_t(simd_vote::vote_t(simd_ballot(has_v)));
      if (am != 0u) {
        const uint32_t fl = ctz(am);
        const uint32_t r0 = simd_broadcast(r, ushort(fl));
        if (simd_all(!has_v || r == r0)) {
          if (simd_lane == fl) {
            atomic_fetch_add_explicit(&s_parent[r0], uint32_t(popcount(am)) << 12u, memory_order_relaxed);
          }
        } else if (has_v) {
          atomic_fetch_add_explicit(&s_parent[r], 1u << 12u, memory_order_relaxed);
        }
      }
    }
    // Upper 16 cols (when bx1 >= 32)
    if (bx1 >= 32u) {
      const uint32_t cx = simd_lane + 32u;
      const bool has_v = (cx >= bx0 && cx <= bx1 && cx < cw && ((fg_row >> cx) & 1ull) != 0ull);
      const uint32_t r = has_v ? (atomic_load_explicit(&s_parent[row_off + cx], memory_order_relaxed) & 0xFFFu) : 0xFFFFFFFFu;
      const uint32_t am = uint32_t(simd_vote::vote_t(simd_ballot(has_v)));
      if (am != 0u) {
        const uint32_t fl = ctz(am);
        const uint32_t r0 = simd_broadcast(r, ushort(fl));
        if (simd_all(!has_v || r == r0)) {
          if (simd_lane == fl) {
            atomic_fetch_add_explicit(&s_parent[r0], uint32_t(popcount(am)) << 12u, memory_order_relaxed);
          }
        } else if (has_v) {
          atomic_fetch_add_explicit(&s_parent[r], 1u << 12u, memory_order_relaxed);
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase A5c: Select winning target_root (only reading initialized fg entries in s_parent!).
  uint32_t best_cnt = 0u;
  uint32_t best_root = 0xFFFFFFFFu;
  for (uint32_t cy = simd_gid; cy < ch; cy += 4u) {
    const uint64_t fg_row = s_fg_mask[cy];
    if (fg_row == 0ull) continue;
    const uint32_t row_off = cy * 48u;
    for (uint32_t cx = simd_lane; cx < cw; cx += 32u) {
      if (((fg_row >> cx) & 1ull) != 0ull) {
        const uint32_t idx = row_off + cx;
        const uint32_t cnt = atomic_load_explicit(&s_parent[idx], memory_order_relaxed) >> 12u;
        if (cnt > best_cnt) {
          best_cnt = cnt;
          best_root = idx;
        }
      }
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
  if (target_root >= ch * 48u || s_scalar[1] < 8u) {
    return;
  }

  // Build s_target_fg[48] bitmask AND compute fg bounding box in 1 pass (0 atomics!).
  uint32_t l_fmin_x = 0xFFFFFFFFu, l_fmax_x = 0u, l_fmin_y = 0xFFFFFFFFu, l_fmax_y = 0u;
  for (uint32_t cy = simd_gid; cy < ch; cy += 4u) {
    const uint64_t fg_row = s_fg_mask[cy];
    uint64_t tfg_row = 0ull;
    if (fg_row != 0ull) {
      const uint32_t row_off = cy * 48u;
      bool t_lo = false;
      if (simd_lane < cw && ((fg_row >> simd_lane) & 1ull) != 0ull) {
        t_lo = ((atomic_load_explicit(&s_parent[row_off + simd_lane], memory_order_relaxed) & 0xFFFu) == target_root);
      }
      const uint32_t t_lo_m = uint32_t(simd_vote::vote_t(simd_ballot(t_lo)));
      uint32_t t_hi_m = 0u;
      if (cw > 32u) {
        const uint32_t cx_hi = simd_lane + 32u;
        bool t_hi = false;
        if (cx_hi < cw && ((fg_row >> cx_hi) & 1ull) != 0ull) {
          t_hi = ((atomic_load_explicit(&s_parent[row_off + cx_hi], memory_order_relaxed) & 0xFFFu) == target_root);
        }
        t_hi_m = uint32_t(simd_vote::vote_t(simd_ballot(t_hi)));
      }
      tfg_row = uint64_t(t_lo_m) | (uint64_t(t_hi_m) << 32ull);
    }
    if (simd_lane == 0u) {
      s_target_fg[cy] = tfg_row;
      if (tfg_row != 0ull) {
        l_fmin_x = min(l_fmin_x, uint32_t(ctz(tfg_row)));
        l_fmax_x = max(l_fmax_x, 63u - uint32_t(clz(tfg_row)));
        l_fmin_y = min(l_fmin_y, cy);
        l_fmax_y = max(l_fmax_y, cy);
      }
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

  // Phase A5d: 0-Atomic SWAR 64-bit Kogge-Stone 4-connected exterior background flood-fill!
  {
    const uint64_t row_valid = (cw >= 64u) ? ~0ull : ((1ull << cw) - 1ull);
    const uint64_t left_mask = (fg_min_x >= 63u) ? row_valid : (((1ull << (fg_min_x + 1u)) - 1ull) & row_valid);
    const uint64_t right_mask = (fg_max_x < cw) ? ((~0ull << fg_max_x) & row_valid) : 0ull;
    const uint64_t x_seed_mask = left_mask | right_mask | 1ull | (1ull << (cw - 1u));

    if (lid < ch) {
      const uint64_t bg_m = s_bg_mask[lid];
      const uint64_t seed = ((lid <= fg_min_y || lid >= fg_max_y || lid == 0u || lid + 1u == ch)
                             ? row_valid : x_seed_mask) & bg_m;
      s_ext_bg[lid] = sm_hfill64(seed, bg_m);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool converged = false;
    for (uint32_t iter = 0u; iter < 4u; ++iter) {
      uint64_t new_e = 0ull;
      bool my_chg = false;
      if (lid < ch) {
        const uint64_t old_e = s_ext_bg[lid];
        uint64_t nb = old_e;
        if (lid > 0u)      nb |= s_ext_bg[lid - 1u];
        if (lid + 1u < ch) nb |= s_ext_bg[lid + 1u];
        new_e = sm_hfill64(nb, s_bg_mask[lid]);
        my_chg = (new_e != old_e);
      }
      const bool sg_chg = simd_any(my_chg);
      if (simd_lane == 0u) s_sg_u[simd_gid] = sg_chg ? 1u : 0u;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (lid < ch && my_chg) s_ext_bg[lid] = new_e;
      const bool any_chg = ((s_sg_u[0] | s_sg_u[1]) != 0u);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (!any_chg) {
        converged = true;
        break;
      }
    }
    if (!converged) {
      if (lid == 0u) {
        for (uint32_t sweep = 0u; sweep < 24u; ++sweep) {
          bool chg = false;
          for (uint32_t r = 1u; r < ch; ++r) {
            const uint64_t old_e = s_ext_bg[r];
            const uint64_t ne = sm_hfill64(old_e | s_ext_bg[r - 1u], s_bg_mask[r]);
            if (ne != old_e) { s_ext_bg[r] = ne; chg = true; }
          }
          for (int r = int(ch) - 2; r >= 0; --r) {
            const uint64_t old_e = s_ext_bg[r];
            const uint64_t ne = sm_hfill64(old_e | s_ext_bg[r + 1], s_bg_mask[r]);
            if (ne != old_e) { s_ext_bg[r] = ne; chg = true; }
          }
          if (!chg) break;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  // Phase A6 + Phase B1 (Fused!): 0-Atomic SWAR 64-bit exterior boundary edge extraction
  // directly into 1024-bin angular buckets s_bins[] (eliminates intermediate s_xy write/read,
  // removes the N <= 512 pre-bucketing cap so dense/tilted contours up to N = 1024 succeed,
  // and saves 2 threadgroup barriers!).
  threadgroup uint32_t*    s_xy   = s_pool + 0;                                              // [512]
  threadgroup atomic_uint* s_bins = reinterpret_cast<threadgroup atomic_uint*>(s_pool + 1024); // [1024] (disjoint from s_ext_bg/s_target_fg at 768..959!)

  for (uint32_t k = 0u; k < 8u; ++k) {
    atomic_store_explicit(&s_bins[lid + k * 128u], 0xFFFFFFFFu, memory_order_relaxed);
  }

  uint64_t e_right = 0ull, e_down = 0ull, e_se = 0ull, e_sw = 0ull;
  uint32_t my_edge_cnt = 0u;
  uint32_t l_min_x2 = 0xFFFFFFFFu, l_max_x2 = 0u, l_min_y2 = 0xFFFFFFFFu, l_max_y2 = 0u;
  if (lid < ch) {
    const uint64_t F0 = s_target_fg[lid];
    const uint64_t B0 = s_ext_bg[lid];
    const uint64_t F1 = (lid + 1u < ch) ? s_target_fg[lid + 1u] : 0ull;
    const uint64_t B1 = (lid + 1u < ch) ? s_ext_bg[lid + 1u]    : 0ull;
    e_right = (F0 & (B0 >> 1ull)) | (B0 & (F0 >> 1ull));
    e_down  = (F0 & B1)           | (B0 & F1);
    e_se    = (F0 & (B1 >> 1ull)) | (B0 & (F1 >> 1ull));
    const uint64_t e_sw_raw  = ((F0 & (B1 << 1ull)) | (B0 & (F1 << 1ull))) & ~1ull;
    const uint64_t prev_diag = ((F0 << 1ull) & B1)  | ((B0 << 1ull) & F1);
    e_sw    = e_sw_raw & ~prev_diag;
    my_edge_cnt = uint32_t(popcount(e_right)) + uint32_t(popcount(e_down)) +
                  uint32_t(popcount(e_se))    + uint32_t(popcount(e_sw));

    if (e_right != 0ull) {
      l_min_x2 = min(l_min_x2, uint32_t(ctz(e_right)) * 2u + 1u);
      l_max_x2 = max(l_max_x2, (63u - uint32_t(clz(e_right))) * 2u + 1u);
      l_min_y2 = min(l_min_y2, lid * 2u);
      l_max_y2 = max(l_max_y2, lid * 2u);
    }
    const uint64_t e_row1 = e_down | e_se | e_sw;
    if (e_row1 != 0ull) {
      l_min_y2 = min(l_min_y2, lid * 2u + 1u);
      l_max_y2 = max(l_max_y2, lid * 2u + 1u);
      if (e_down != 0ull) {
        l_min_x2 = min(l_min_x2, uint32_t(ctz(e_down)) * 2u);
        l_max_x2 = max(l_max_x2, (63u - uint32_t(clz(e_down))) * 2u);
      }
      if (e_se != 0ull) {
        l_min_x2 = min(l_min_x2, uint32_t(ctz(e_se)) * 2u + 1u);
        l_max_x2 = max(l_max_x2, (63u - uint32_t(clz(e_se))) * 2u + 1u);
      }
      if (e_sw != 0ull) {
        l_min_x2 = min(l_min_x2, uint32_t(ctz(e_sw)) * 2u - 1u);
        l_max_x2 = max(l_max_x2, (63u - uint32_t(clz(e_sw))) * 2u - 1u);
      }
    }
  }

  // Single-barrier reduction for BOTH total edge count N AND edge bounding box e_bb!
  {
    const uint32_t sg_cnt = simd_sum(my_edge_cnt);
    const uint4 sg_bb = uint4(simd_min(l_min_x2), simd_max(l_max_x2),
                              simd_min(l_min_y2), simd_max(l_max_y2));
    if (simd_lane == 0u) {
      s_sg_u[simd_gid] = sg_cnt;
      s_sg_u4[simd_gid] = sg_bb;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint32_t N = s_sg_u[0] + s_sg_u[1];  // lid < ch <= 48 lives only in SIMD groups 0..1
  uint4 e_bb = uint4(0xFFFFFFFFu, 0u, 0xFFFFFFFFu, 0u);
  for (uint32_t g = 0u; g < 2u; ++g) {
    const uint4 v = s_sg_u4[g];
    e_bb.x = min(e_bb.x, v.x);
    e_bb.y = max(e_bb.y, v.y);
    e_bb.z = min(e_bb.z, v.z);
    e_bb.w = max(e_bb.w, v.w);
  }

  const uint32_t min_x2 = e_bb.x;
  const uint32_t max_x2 = e_bb.y;
  const uint32_t min_y2 = e_bb.z;
  const uint32_t max_y2 = e_bb.w;
  const float min_side_w = max(3.5f, params.min_side_length / float(crop_step));
  if (N < 12u || N > 1024u || max_x2 <= min_x2 || max_y2 <= min_y2 ||
      float(max_x2 - min_x2) < 4.0f || float(max_y2 - min_y2) < 4.0f) {
    return;
  }

  const float cx2 = 0.5f * float(min_x2 + max_x2) + 0.05118f;
  const float cy2 = 0.5f * float(min_y2 + max_y2) - 0.028581f;
  const float cx_w = 0.25f * float(min_x2 + max_x2) + 0.5f;
  const float cy_w = 0.25f * float(min_y2 + max_y2) + 0.5f;

  // Direct 1024-bin angular bucketing (0.35 deg/bin) straight from row bitmasks!
  if (lid < ch && my_edge_cnt > 0u) {
    const uint32_t y2_0 = lid * 2u;
    const uint32_t y2_1 = y2_0 + 1u;
    const float dy_0 = float(y2_0) - cy2;
    const float dy_1 = float(y2_1) - cy2;
    const uint32_t y2_0_hi = y2_0 << 16u;
    const uint32_t y2_1_hi = y2_1 << 16u;

    uint64_t m = e_right;
    while (m != 0ull) {
      const uint32_t cx = uint32_t(ctz(m)); m &= (m - 1ull);
      const uint32_t x2 = cx * 2u + 1u;
      const uint32_t bin = uint32_t(clamp(int((atan2(dy_0, float(x2) - cx2) + 3.14159265f) * 162.9746617f), 0, 1023));
      atomic_fetch_min_explicit(&s_bins[bin], y2_0_hi | (x2 & 0xFFFFu), memory_order_relaxed);
    }
    m = e_down;
    while (m != 0ull) {
      const uint32_t cx = uint32_t(ctz(m)); m &= (m - 1ull);
      const uint32_t x2 = cx * 2u;
      const uint32_t bin = uint32_t(clamp(int((atan2(dy_1, float(x2) - cx2) + 3.14159265f) * 162.9746617f), 0, 1023));
      atomic_fetch_min_explicit(&s_bins[bin], y2_1_hi | (x2 & 0xFFFFu), memory_order_relaxed);
    }
    m = e_se;
    while (m != 0ull) {
      const uint32_t cx = uint32_t(ctz(m)); m &= (m - 1ull);
      const uint32_t x2 = cx * 2u + 1u;
      const uint32_t bin = uint32_t(clamp(int((atan2(dy_1, float(x2) - cx2) + 3.14159265f) * 162.9746617f), 0, 1023));
      atomic_fetch_min_explicit(&s_bins[bin], y2_1_hi | (x2 & 0xFFFFu), memory_order_relaxed);
    }
    m = e_sw;
    while (m != 0ull) {
      const uint32_t cx = uint32_t(ctz(m)); m &= (m - 1ull);
      const uint32_t x2 = cx * 2u - 1u;
      const uint32_t bin = uint32_t(clamp(int((atan2(dy_1, float(x2) - cx2) + 3.14159265f) * 162.9746617f), 0, 1023));
      atomic_fetch_min_explicit(&s_bins[bin], y2_1_hi | (x2 & 0xFFFFu), memory_order_relaxed);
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

  // Full 512-entry O(1) centroid-centered inclusive prefix scan (2 barriers total!).
  threadgroup float* s_mx  = reinterpret_cast<threadgroup float*>(s_pool + 512);
  threadgroup float* s_my  = reinterpret_cast<threadgroup float*>(s_pool + 1024);
  threadgroup float* s_mxx = reinterpret_cast<threadgroup float*>(s_pool + 1536);
  threadgroup float* s_myy = reinterpret_cast<threadgroup float*>(s_pool + 2048);
  threadgroup float* s_mxy = reinterpret_cast<threadgroup float*>(s_pool + 2560);
  threadgroup float* s_buf = reinterpret_cast<threadgroup float*>(s_pool + 3072);

  float r_mx[4], r_my[4], r_mxx[4], r_myy[4], r_mxy[4];
  float ax = 0.0f, ay = 0.0f, axx = 0.0f, ayy = 0.0f, axy = 0.0f;
  const uint32_t p_base = lid * 4u;
  for (uint32_t r = 0u; r < 4u; ++r) {
    const uint32_t pi = p_base + r;
    if (pi < N_use) {
      const uint32_t xy = s_xy[pi];
      const float dx = (0.5f * float(xy & 0xFFFFu) + 0.5f) - cx_w;
      const float dy = (0.5f * float(xy >> 16u)    + 0.5f) - cy_w;
      ax += dx; ay += dy; axx += dx * dx; ayy += dy * dy; axy += dx * dy;
    }
    r_mx[r] = ax; r_my[r] = ay; r_mxx[r] = axx; r_myy[r] = ayy; r_mxy[r] = axy;
  }
  const float e_mx  = simd_prefix_exclusive_sum(ax);
  const float e_my  = simd_prefix_exclusive_sum(ay);
  const float e_mxx = simd_prefix_exclusive_sum(axx);
  const float e_myy = simd_prefix_exclusive_sum(ayy);
  const float e_mxy = simd_prefix_exclusive_sum(axy);
  const float t_mx  = simd_sum(ax);
  const float t_my  = simd_sum(ay);
  const float t_mxx = simd_sum(axx);
  const float t_myy = simd_sum(ayy);
  const float t_mxy = simd_sum(axy);
  if (simd_lane == 0u) {
    s_buf[0u  + simd_gid] = t_mx;
    s_buf[4u  + simd_gid] = t_my;
    s_buf[8u  + simd_gid] = t_mxx;
    s_buf[12u + simd_gid] = t_myy;
    s_buf[16u + simd_gid] = t_mxy;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float p_mx = e_mx, p_my = e_my, p_mxx = e_mxx, p_myy = e_myy, p_mxy = e_mxy;
  for (uint32_t g = 0u; g < simd_gid; ++g) {
    p_mx  += s_buf[0u  + g];
    p_my  += s_buf[4u  + g];
    p_mxx += s_buf[8u  + g];
    p_myy += s_buf[12u + g];
    p_mxy += s_buf[16u + g];
  }
  for (uint32_t r = 0u; r < 4u; ++r) {
    const uint32_t pi = p_base + r;
    s_mx[pi]  = p_mx  + r_mx[r];
    s_my[pi]  = p_my  + r_my[r];
    s_mxx[pi] = p_mxx + r_mxx[r];
    s_myy[pi] = p_myy + r_myy[r];
    s_mxy[pi] = p_mxy + r_mxy[r];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Corner error curve (pure O(1)!) + 2 passes of [0.25, 0.5, 0.25] smoothing.
  for (uint32_t k = 0u; k < 4u; ++k) {
    const uint32_t i = lid + k * 128u;
    if (i < N_use) {
      const uint32_t i0 = (i + N_use - ksz_use) % N_use;
      const uint32_t i1 = (i + ksz_use) % N_use;
      float err = 0.0f, mse = 0.0f;
      sm_fit_line(i0, i1, N_use, cx_w, cy_w, s_mx, s_my, s_mxx, s_myy, s_mxy, false, err, mse);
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

  // 1-barrier local maxima collection + warp top-K selection (2 barriers total!).
  threadgroup float*    s_cand_v = reinterpret_cast<threadgroup float*>(s_pool + 3584);     // 128 floats
  threadgroup uint32_t* s_cand_i = s_pool + 3712;                                           // 128 uints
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

  // Single SIMD group (32 threads, 0 barriers!) extracts top max_k maxima and prepares sorted Tier-1 (K=6) & Tier-2 (K<=10).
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

  // Exact C(K, 4) tuple evaluation using O(1) 512-entry prefix moments:
  //   - K <= 6 (<= 15 tuples): 1 SIMD group, 1 barrier total!
  //   - K >  6 (<= 210 tuples): all 128 threads (<= 2 tuples/thread), exact global minimum!
  const uint32_t total_tuples = (K * (K - 1u) * (K - 2u) * (K - 3u)) / 24u;
  if (K <= 6u) {
    if (simd_gid == 0u) {
      float my_err = 1e30f;
      uint32_t my_best_t = 0xFFFFFFFFu;
      float4 my_lines[4];
      if (simd_lane < total_tuples) {
        uint32_t m0, m1, m2, m3;
        sm_decode_comb4(simd_lane, K, m0, m1, m2, m3);
        const uint32_t idx[4] = {
          uint32_t(s_maxima[m0]), uint32_t(s_maxima[m1]),
          uint32_t(s_maxima[m2]), uint32_t(s_maxima[m3])
        };
        float err_sum = 0.0f;
        bool ok = true;
        for (uint32_t e = 0u; e < 4u; ++e) {
          float e_err = 0.0f, e_mse = 0.0f;
          my_lines[e] = sm_fit_line(idx[e], idx[(e + 1u) & 3u], N_use, cx_w, cy_w,
                                    s_mx, s_my, s_mxx, s_myy, s_mxy, true, e_err, e_mse);
          if (e_mse > params.max_line_fit_mse || (my_lines[e].z == 0.0f && my_lines[e].w == 0.0f)) {
            ok = false;
            break;
          }
          err_sum += e_err;
        }
        if (ok) {
          for (uint32_t e = 0u; e < 4u; ++e) {
            const uint32_t en = (e + 1u) & 3u;
            const float d = my_lines[e].z * my_lines[en].z + my_lines[e].w * my_lines[en].w;
            if (fabs(d) > params.cos_critical_rad) {
              ok = false;
              break;
            }
          }
        }
        if (ok && (err_sum / float(N_use)) < params.max_line_fit_mse) {
          my_err = err_sum;
          my_best_t = simd_lane;
        }
      }
      const float sg_min_e = simd_min(my_err);
      const uint32_t sg_best_t = simd_min((my_err == sg_min_e && my_err < 1e29f) ? my_best_t : 0xFFFFFFFFu);
      if (sg_best_t < total_tuples && my_best_t == sg_best_t) {
        for (uint32_t e = 0u; e < 4u; ++e) s_lines[e] = my_lines[e];
      }
      if (simd_lane == 0u) {
        s_scalar[4] = (sg_best_t < total_tuples) ? 1u : 0u;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s_scalar[4] == 0u) return;
  } else {
    float my_err = 1e30f;
    uint32_t my_best_t = 0xFFFFFFFFu;
    float4 my_lines[4];

    for (uint32_t t = lid; t < total_tuples; t += 128u) {
      uint32_t m0, m1, m2, m3;
      sm_decode_comb4(t, K, m0, m1, m2, m3);
      const uint32_t idx[4] = {
        uint32_t(s_maxima[m0]), uint32_t(s_maxima[m1]),
        uint32_t(s_maxima[m2]), uint32_t(s_maxima[m3])
      };
      float err_sum = 0.0f;
      bool ok = true;
      float4 cand_lines[4];
      for (uint32_t e = 0u; e < 4u; ++e) {
        float e_err = 0.0f, e_mse = 0.0f;
        cand_lines[e] = sm_fit_line(idx[e], idx[(e + 1u) & 3u], N_use, cx_w, cy_w,
                                    s_mx, s_my, s_mxx, s_myy, s_mxy, true, e_err, e_mse);
        if (e_mse > params.max_line_fit_mse || (cand_lines[e].z == 0.0f && cand_lines[e].w == 0.0f)) {
          ok = false;
          break;
        }
        err_sum += e_err;
      }
      if (ok) {
        for (uint32_t e = 0u; e < 4u; ++e) {
          const uint32_t en = (e + 1u) & 3u;
          const float d = cand_lines[e].z * cand_lines[en].z + cand_lines[e].w * cand_lines[en].w;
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
  }

  // Intersect 4 fitted lines -> full-res initial quad corners s_quad_pts[0..3].
  // Also reject runaway extrapolated clutter quads whose corners shoot outside the padded crop window!
  if (lid == 0u) {
    float2 q_w[4];
    bool q_ok = true;
    for (uint32_t e = 0u; e < 4u; ++e) {
      const uint32_t en = (e + 1u) & 3u;
      const float4 le = s_lines[e];
      const float4 len = s_lines[en];
      const float A00 = le.w,  A01 = -len.w;
      const float A10 = -le.z, A11 = len.z;
      const float B0 = len.x - le.x, B1 = len.y - le.y;
      const float det = A00 * A11 - A10 * A01;
      if (fabs(det) < 1e-3f) { q_ok = false; break; }
      const float L0 = (A11 * B0 - A01 * B1) / det;
      const float px = le.x + L0 * A00;
      const float py = le.y + L0 * A10;
      if (!isfinite(px) || !isfinite(py)) { q_ok = false; break; }
      q_w[e] = float2(px, py);
    }
    const float min_side_sq = min_side_w * min_side_w;
    float shoelace = 0.0f;
    if (q_ok) {
      for (uint32_t e = 0u; e < 4u; ++e) {
        const float2 d1 = q_w[(e + 1u) & 3u] - q_w[e];
        const float2 d2 = q_w[(e + 2u) & 3u] - q_w[(e + 1u) & 3u];
        const float l1 = dot(d1, d1);
        const float l2 = dot(d2, d2);
        const float cr = sm_cross2(d1, d2);
        if (l1 < min_side_sq || l2 < min_side_sq || cr <= 0.0f) { q_ok = false; break; }
        const float cos_d = dot(d1, d2) * rsqrt(l1 * l2);
        if (fabs(cos_d) > params.cos_critical_rad) { q_ok = false; break; }
        shoelace += 0.5f * sm_cross2(q_w[e], q_w[(e + 1u) & 3u]);
      }
    }
    if (q_ok && shoelace >= 0.95f * min_side_sq) {
      const float step_f = float(crop_step);
      // Generous pre-refinement bound: allows acute steep-angle corners to overshoot slightly
      // before Phase C snaps them back, while still blocking extreme degenerate line intersections!
      const float c_tol = max(24.0f, 0.5f * float(max_full));
      const float min_qx = float(wx0) - c_tol;
      const float max_qx = float(wx1) + c_tol;
      const float min_qy = float(wy0) - c_tol;
      const float max_qy = float(wy1) + c_tol;
      bool in_crop = true;
      for (uint32_t e = 0u; e < 4u; ++e) {
        const float2 qp = float2(float(wx0) + q_w[e].x * step_f,
                                 float(wy0) + q_w[e].y * step_f);
        if (qp.x < min_qx || qp.x > max_qx || qp.y < min_qy || qp.y > max_qy) {
          in_crop = false;
          break;
        }
        s_quad_pts[e] = qp;
        s_quad_cov[e] = float3(0.0f);
      }
      s_scalar[4] = in_crop ? 1u : 0u;  // quad_ok
      s_scalar[5] = 0u;                 // has_corner_cov
      s_goodness  = 0.0f;
    } else {
      s_scalar[4] = 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (s_scalar[4] == 0u) {
    return;
  }

  const bool use_dist = s5_has_distortion(params);
  const bool reversed_border = (crop.polarity != 0u);

  // ===========================================================================
  // Phase C: Single-Pass 2-Stage Subpixel Gradient Edge Refinement
  //   - Coarse 1.0 px scan across [-max_range, +max_range] + fine 0.25 px scan in SRAM
  //   - Tiny-tag 1.0 px diff (u_edge_len < 36) + single contiguous positive-gradient lobe
  //   - Overexposed/underexposed saturation 0.5 px unclipped slope fallback
  //   - Symmetric motion-blur plateau midpoint crossing
  //   - Eliminates redundant 2nd refinement pass & all thread-local stack spills!
  // ===========================================================================
  if (params.refine_edges != 0u) {
    threadgroup float* s_prof = reinterpret_cast<threadgroup float*>(s_pool + 0);  // [30][128]

    const float2 pts0 = s_quad_pts[0];
    const float2 pts1 = s_quad_pts[1];
    const float2 pts2 = s_quad_pts[2];
    const float2 pts3 = s_quad_pts[3];
    const float double_area = sm_cross2(pts0, pts1) + sm_cross2(pts1, pts2) +
                              sm_cross2(pts2, pts3) + sm_cross2(pts3, pts0);

    if (isfinite(double_area) && fabs(double_area) >= 1e-2f) {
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
          const uint32_t nsamples = clamp(uint32_t(u_edge_len * 0.25f), 32u, 64u);
          const float corner_inset = clamp(2.0f * inv_len, 1.0f / float(nsamples + 1u), 0.14f);
          const float span = 1.0f - 2.0f * corner_inset;

          int max_range;
          if (u_edge_len < 20.0f) {
            max_range = 2;
          } else if (u_edge_len < 36.0f) {
            max_range = clamp(int(crop_step) + 1, 2, 3);
          } else {
            max_range = clamp(int(crop_step) + 1, 3, 12);
            if (use_dist) max_range = min(max_range + 1, 13);
          }

          // Tighter 1.0 px central diff on tiny/small tags (< 36 px) avoids adjacent payload-bit bias;
          // wider +-2.5 px fine window (29 <= 30 SRAM slots/thread) preserves symmetric Gaussian/motion-blur lobes!
          const int fine_diff_stride = (u_edge_len < 36.0f) ? 4 : 8;
          const int fine_half_steps = (u_edge_len < 36.0f) ? 8 : 10;                    // +-2.0 px or +-2.5 px
          const int fine_steps = 2 * fine_half_steps + 1;                               // 17 or 21
          const int total_fine = fine_steps + fine_diff_stride;                         // 21 or 29 (<= 30!)
          const float fine_half_px = 0.25f * float(fine_half_steps);
          const float half_ds_px = 0.125f * float(fine_diff_stride);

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

            // Stage 1: Coarse 1.0 px scan across [-max_range, +max_range] into s_prof (<= 29 samples <= 30!).
            // Computes single-lobe subpixel coarse_center_n & coarse_lobe_std so Stage 2 is strictly
            // centered on Gaussian blur and flat motion-blur plateaus (zero integer truncation bias!).
            float coarse_center_n = 0.0f;
            float coarse_lobe_std = 0.0f;
            bool coarse_ok = true;
            if (max_range >= 3) {
              const int c_steps = 2 * max_range + 1;
              const int total_c = c_steps + 2;  // <= 29 <= 30
              for (int k = 0; k < total_c; ++k) {
                const float nk = float(k - max_range - 1);
                s_prof[uint32_t(k) * 128u + lid] = s5_sample_bilinear(
                    full_gray, fw, fh, fstride, p0_d.x + nk * n_d.x, p0_d.y + nk * n_d.y);
              }
              float c_pk_d = 0.0f;
              int c_pk_s = max_range;
              for (int cs = 0; cs < c_steps; ++cs) {
                const float g2 = s_prof[uint32_t(cs) * 128u + lid];
                const float g1 = s_prof[uint32_t(cs + 2) * 128u + lid];
                if (g1 >= 0.0f && g2 >= 0.0f) {
                  const float dc = g1 - g2;
                  if (dc > c_pk_d) {
                    c_pk_d = dc;
                    c_pk_s = cs;
                  }
                }
              }
              coarse_ok = (c_pk_d >= 2.5f);
              if (coarse_ok) {
                const float cn_pk = float(c_pk_s - max_range);
                const float cw_pk = c_pk_d * c_pk_d;
                float cMn = cw_pk * cn_pk, cMnn = cw_pk * cn_pk * cn_pk, cMw = cw_pk;
                float prev_d = c_pk_d;
                for (int cs = c_pk_s - 1; cs >= 0; --cs) {
                  const float g2 = s_prof[uint32_t(cs) * 128u + lid];
                  const float g1 = s_prof[uint32_t(cs + 2) * 128u + lid];
                  if (g1 < 0.0f || g2 < 0.0f) break;
                  const float dc = g1 - g2;
                  if (dc <= 0.0f || (dc > prev_d && prev_d < 0.35f * c_pk_d)) break;
                  const float cn = float(cs - max_range);
                  const float cw_i = dc * dc;
                  cMn += cw_i * cn; cMnn += cw_i * cn * cn; cMw += cw_i;
                  prev_d = dc;
                }
                prev_d = c_pk_d;
                for (int cs = c_pk_s + 1; cs < c_steps; ++cs) {
                  const float g2 = s_prof[uint32_t(cs) * 128u + lid];
                  const float g1 = s_prof[uint32_t(cs + 2) * 128u + lid];
                  if (g1 < 0.0f || g2 < 0.0f) break;
                  const float dc = g1 - g2;
                  if (dc <= 0.0f || (dc > prev_d && prev_d < 0.35f * c_pk_d)) break;
                  const float cn = float(cs - max_range);
                  const float cw_i = dc * dc;
                  cMn += cw_i * cn; cMnn += cw_i * cn * cn; cMw += cw_i;
                  prev_d = dc;
                }
                coarse_center_n = cMn / cMw;
                coarse_lobe_std = sqrt(max(0.0f, cMnn / cMw - coarse_center_n * coarse_center_n));
              }
            }
            if (!coarse_ok) continue;

            // Stage 2: Fine 0.25 px scan centered at subpixel coarse_center_n into zero-bank-conflict s_prof[].
            const float fine_n0 = coarse_center_n - fine_half_px;
            const float prof_start = fine_n0 - half_ds_px;
            for (int k = 0; k < total_fine; ++k) {
              const float nk = prof_start + 0.25f * float(k);
              s_prof[uint32_t(k) * 128u + lid] = s5_sample_bilinear(
                  full_gray, fw, fh, fstride, p0_d.x + nk * n_d.x, p0_d.y + nk * n_d.y);
            }

            float peak_diff = 0.0f;
            int peak_step = fine_half_steps;
            for (int step = 0; step < fine_steps; ++step) {
              const float g2 = s_prof[uint32_t(step) * 128u + lid];
              const float g1 = s_prof[uint32_t(step + fine_diff_stride) * 128u + lid];
              if (g1 >= 0.0f && g2 >= 0.0f) {
                const float d = g1 - g2;
                if (d > peak_diff) {
                  peak_diff = d;
                  peak_step = step;
                }
              }
            }
            if (peak_diff < 3.0f) continue;

            // Valley-stop single positive-gradient lobe centroid (zero discrete threshold cutoff jitter,
            // while isolating the border transition from adjacent payload-bit lobes on tiny tags!).
            const float n_pk = fine_n0 + 0.25f * float(peak_step);
            const float w_pk = peak_diff * peak_diff;
            float Mn = w_pk * n_pk;
            float Mnn = w_pk * n_pk * n_pk;
            float Mw = w_pk;

            float prev_d = peak_diff;
            for (int step = peak_step - 1; step >= 0; --step) {
              const float g2 = s_prof[uint32_t(step) * 128u + lid];
              const float g1 = s_prof[uint32_t(step + fine_diff_stride) * 128u + lid];
              if (g1 < 0.0f || g2 < 0.0f) break;
              const float d = g1 - g2;
              if (d <= 0.0f || (d > prev_d && prev_d < 0.35f * peak_diff)) break;
              const float n = fine_n0 + 0.25f * float(step);
              const float w = d * d;
              Mn += w * n; Mnn += w * n * n; Mw += w;
              prev_d = d;
            }
            prev_d = peak_diff;
            for (int step = peak_step + 1; step < fine_steps; ++step) {
              const float g2 = s_prof[uint32_t(step) * 128u + lid];
              const float g1 = s_prof[uint32_t(step + fine_diff_stride) * 128u + lid];
              if (g1 < 0.0f || g2 < 0.0f) break;
              const float d = g1 - g2;
              if (d <= 0.0f || (d > prev_d && prev_d < 0.35f * peak_diff)) break;
              const float n = fine_n0 + 0.25f * float(step);
              const float w = d * d;
              Mn += w * n; Mnn += w * n * n; Mw += w;
              prev_d = d;
            }

            if (Mw > 0.0f) {
              const float n_grad = Mn / Mw;
              const float lobe_std = sqrt(max(0.0f, Mnn / Mw - n_grad * n_grad));
              const float eff_std = max(lobe_std, coarse_lobe_std);
              const float v_hi_pk = s_prof[uint32_t(peak_step + fine_diff_stride) * 128u + lid];
              float n0 = (coarse_lobe_std > 1.50f) ? coarse_center_n : n_grad;

              // Symmetric motion-blur plateau fallback (centered on wide-lobe center -> zero truncation drift!).
              if (v_hi_pk < 253.0f && eff_std > 1.15f) {
                const float n_ref = n0;
                const float b_step = 0.5f;
                const int half_k = clamp(int(ceil(2.5f * eff_std * 2.0f)), 8, 16);  // +-4.0 to +-8.0 px
                float i_black = 255.0f, i_white = 0.0f;
                float v_far_b = -1.0f, v_far_w = -1.0f;
                bool has_b = false, has_w = false;
                for (int k = -half_k; k <= half_k; ++k) {
                  const float nk = n_ref + b_step * float(k);
                  const float vk = s5_sample_bilinear(full_gray, fw, fh, fstride,
                                                      p0_d.x + nk * n_d.x, p0_d.y + nk * n_d.y);
                  if (vk >= 0.0f) {
                    if (k <= 0) { i_black = min(i_black, vk); has_b = true; }
                    if (k >= 0) { i_white = max(i_white, vk); has_w = true; }
                    if (k == -half_k) v_far_b = vk;
                    if (k ==  half_k) v_far_w = vk;
                  }
                }
                const float contrast_bw = i_white - i_black;
                const bool plateau_ok = has_b && has_w && contrast_bw >= 12.0f &&
                                        (v_far_b < 0.0f || v_far_b <= i_black + 0.25f * contrast_bw) &&
                                        (v_far_w < 0.0f || v_far_w >= i_white - 0.25f * contrast_bw);
                if (plateau_ok) {
                  const float i_mid = 0.5f * (i_black + i_white);
                  float best_dist = 1e9f, n_mid = n_ref;
                  bool found_mid = false;
                  float prev_v = -1.0f;
                  for (int k = -half_k; k <= half_k; ++k) {
                    const float nk = n_ref + b_step * float(k);
                    const float cur_v = s5_sample_bilinear(full_gray, fw, fh, fstride,
                                                           p0_d.x + nk * n_d.x, p0_d.y + nk * n_d.y);
                    if (k > -half_k && prev_v >= 0.0f && cur_v >= 0.0f &&
                        prev_v <= i_mid && cur_v >= i_mid && (cur_v - prev_v) > 1e-3f) {
                      const float cand_n = n_ref + b_step * (float(k - 1) + (i_mid - prev_v) / (cur_v - prev_v));
                      const float d_peak = fabs(cand_n - n_ref);
                      if (d_peak < best_dist) { best_dist = d_peak; n_mid = cand_n; found_mid = true; }
                    }
                    prev_v = cur_v;
                  }
                  if (found_mid && best_dist <= 2.5f) {
                    n0 = mix(n_ref, n_mid, clamp((eff_std - 1.15f) / 0.85f, 0.0f, 1.0f));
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

          const float eff_step = max(1.0f, float(crop_step));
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
            bool cov_ok = true;
            float3 cov_tmp[4];
            uint32_t refined_cnt = 0u;
            float sum_var_b = 0.0f;
            for (uint32_t j = 0u; j < 4u; ++j) {
              if (is_refined[j]) refined_cnt++;
              sum_var_b += active_var_bs[j].x;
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
            s_goodness = float(refined_cnt) / (1.0f + 0.25f * sum_var_b);
            if (cov_ok) {
              for (uint32_t j = 0u; j < 4u; ++j) s_quad_cov[j] = cov_tmp[j];
              s_scalar[5] = 1u;
            }
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  // ===========================================================================
  // Phase D: Full-Res Stage 6 Homography, Graymodel, Soft-Decision LLR Decode
  // Reuses s_pool[0..143] for s_grid, [256..511] for s_llr_rot, [512..547] for s_gm.
  // ===========================================================================
  threadgroup float*    s_grid    = reinterpret_cast<threadgroup float*>(s_pool + 0);
  threadgroup float*    s_llr_rot = reinterpret_cast<threadgroup float*>(s_pool + 256);
  threadgroup float*    s_gm      = reinterpret_cast<threadgroup float*>(s_pool + 512);  // 2 x 18
  threadgroup uint32_t* s_rot_lo  = s_pool + 560;                                        // 2 x 3
  threadgroup uint32_t* s_rot_hi  = s_pool + 568;                                        // 2 x 3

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

    // Post-refinement crop containment check: with proportional pad = max(4, min_full/10),
    // every genuine unclipped tag's refined corners lie cleanly inside [wx0-4, wx1+4] x [wy0-4, wy1+4].
    // Rejects clipped partial crops whose extrapolated edge landed on interior payload bits!
    const float r_tol = max(4.0f, float(crop_step));
    const float r_min_x = float(wx0) - r_tol, r_max_x = float(wx1) + r_tol;
    const float r_min_y = float(wy0) - r_tol, r_max_y = float(wy1) + r_tol;
    const bool refined_in_crop =
        (p0.x >= r_min_x && p0.x <= r_max_x && p0.y >= r_min_y && p0.y <= r_max_y) &&
        (p1.x >= r_min_x && p1.x <= r_max_x && p1.y >= r_min_y && p1.y <= r_max_y) &&
        (p2.x >= r_min_x && p2.x <= r_max_x && p2.y >= r_min_y && p2.y <= r_max_y) &&
        (p3.x >= r_min_x && p3.x <= r_max_x && p3.y >= r_min_y && p3.y <= r_max_y);

    bool ok = refined_in_crop && (fabs(da) >= 1.0f) && s6_compute_homography(p0, p1, p2, p3, s_H);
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
        const uint32_t goff = simd_gid * 18u;
        s_gm[goff + 0u]  = wa00; s_gm[goff + 1u]  = wa01; s_gm[goff + 2u]  = wa02;
        s_gm[goff + 3u]  = wa11; s_gm[goff + 4u]  = wa12; s_gm[goff + 5u]  = wa22;
        s_gm[goff + 6u]  = wb0;  s_gm[goff + 7u]  = wb1;  s_gm[goff + 8u]  = wb2;
        s_gm[goff + 9u]  = ba00; s_gm[goff + 10u] = ba01; s_gm[goff + 11u] = ba02;
        s_gm[goff + 12u] = ba11; s_gm[goff + 13u] = ba12; s_gm[goff + 14u] = ba22;
        s_gm[goff + 15u] = bb0;  s_gm[goff + 16u] = bb1;  s_gm[goff + 17u] = bb2;
      }
      const uint32_t grid_cells = min(tw_f * tw_f, S6_MAX_GRID_CELLS);
      for (uint32_t cidx = lid; cidx < grid_cells; cidx += 64u) s_grid[cidx] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid == 0u) {
      s_gm_ok[0] = s6_solve_graymodel(
          s_gm[0] + s_gm[18], s_gm[1] + s_gm[19], s_gm[2] + s_gm[20],
          s_gm[3] + s_gm[21], s_gm[4] + s_gm[22], s_gm[5] + s_gm[23],
          s_gm[6] + s_gm[24], s_gm[7] + s_gm[25], s_gm[8] + s_gm[26],
          true, s_white_C) ? 1u : 0u;
    } else if (lid == 1u) {
      s_gm_ok[1] = s6_solve_graymodel(
          s_gm[9]  + s_gm[27], s_gm[10] + s_gm[28], s_gm[11] + s_gm[29],
          s_gm[12] + s_gm[30], s_gm[13] + s_gm[31], s_gm[14] + s_gm[32],
          s_gm[15] + s_gm[33], s_gm[16] + s_gm[34], s_gm[17] + s_gm[35],
          wb > 1u, s_black_C) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool polarity_ok = (s_gm_ok[0] != 0u && s_gm_ok[1] != 0u) &&
                             (((s_white_C[2] - s_black_C[2]) < 0.0f) == (fam_rev != 0u)) &&
                             (fabs(s_white_C[2] - s_black_C[2]) >= 12.0f);
    if (!polarity_ok) continue;

    // Verify continuous AprilTag border integrity (rejects checkerboards, clutter & partial/clipped quads):
    //   1. >= 72% of BOTH inner border cells AND outer quiet-zone cells overall
    //   2. >= 38% per side individually (prevents 3 good sides carrying 1 bogus edge sitting inside payload!)
    if (lid < 64u) {
      uint32_t w_pack = 0u, b_pack = 0u;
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
          const uint32_t side_shift = (pat >> 1u) * 8u;
          if (is_white) w_pack += (1u << side_shift);
          else          b_pack += (1u << side_shift);
        }
      }
      w_pack = simd_sum(w_pack);
      b_pack = simd_sum(b_pack);
      if (simd_lane == 0u) {
        s_code_lo[simd_gid] = w_pack;
        s_code_hi[simd_gid] = b_pack;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
      const uint32_t wp = s_code_lo[0] + s_code_lo[1];
      const uint32_t bp = s_code_hi[0] + s_code_hi[1];
      const uint32_t w0 = wp & 0xFFu, w1 = (wp >> 8u) & 0xFFu, w2 = (wp >> 16u) & 0xFFu, w3 = wp >> 24u;
      const uint32_t b0 = bp & 0xFFu, b1 = (bp >> 8u) & 0xFFu, b2 = (bp >> 16u) & 0xFFu, b3 = bp >> 24u;
      const uint32_t tot_w_ok = w0 + w1 + w2 + w3;
      const uint32_t tot_b_ok = b0 + b1 + b2 + b3;
      const uint32_t req = (4u * wb * 72u) / 100u;
      const uint32_t min_side_req = (wb >= 4u) ? ((wb * 38u) / 100u) : 0u;
      const bool sides_ok = (min(min(w0, w1), min(w2, w3)) >= min_side_req) &&
                            (min(min(b0, b1), min(b2, b3)) >= min_side_req);
      s_scalar[7] = (tot_w_ok >= req && tot_b_ok >= req && sides_ok) ? 1u : 0u;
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

    // Uniform margin gate BEFORE any rotation work (0 barriers on reject!).
    const float tot_ws = s_scores[0][0] + s_scores[1][0];
    const float tot_wc = s_scores[0][1] + s_scores[1][1] + 1.0f;
    const float tot_bs = s_scores[0][2] + s_scores[1][2];
    const float tot_bc = s_scores[0][3] + s_scores[1][3] + 1.0f;
    const float margin = min(tot_ws / tot_wc, tot_bs / tot_bc);
    if (margin < max(0.0f, params.min_decision_margin)) continue;

    // Parallel 1-barrier computation of ALL 3 rotated LLR tables AND ALL 3 rotated codewords
    // via composed perm[p] + simd_or (eliminates 3 barriers + 108 serial loads on lid == 0!).
    const uint64_t r0 = (uint64_t(s_code_hi[0] | s_code_hi[1]) << 32) |
                         uint64_t(s_code_lo[0] | s_code_lo[1]);
    if (lid < 64u) {
      uint64_t b1 = 0ull, b2 = 0ull, b3 = 0ull;
      if (lid < nbits) {
        device const uint8_t* perm = family_descs[fidx].rot90_perm;
        const uint32_t p1 = uint32_t(perm[lid]);
        const uint32_t p2 = uint32_t(perm[p1]);
        const uint32_t p3 = uint32_t(perm[p2]);
        s_llr_rot[64u  + lid] = s_llr_rot[p1];
        s_llr_rot[128u + lid] = s_llr_rot[p2];
        s_llr_rot[192u + lid] = s_llr_rot[p3];
        const uint32_t dst_shift = nbits - 1u - lid;
        b1 = ((r0 >> (nbits - 1u - p1)) & 1ull) << dst_shift;
        b2 = ((r0 >> (nbits - 1u - p2)) & 1ull) << dst_shift;
        b3 = ((r0 >> (nbits - 1u - p3)) & 1ull) << dst_shift;
      }
      const uint32_t lo1 = simd_or(uint32_t(b1 & 0xFFFFFFFFull));
      const uint32_t hi1 = simd_or(uint32_t(b1 >> 32));
      const uint32_t lo2 = simd_or(uint32_t(b2 & 0xFFFFFFFFull));
      const uint32_t hi2 = simd_or(uint32_t(b2 >> 32));
      const uint32_t lo3 = simd_or(uint32_t(b3 & 0xFFFFFFFFull));
      const uint32_t hi3 = simd_or(uint32_t(b3 >> 32));
      if (simd_lane == 0u) {
        const uint32_t roff = simd_gid * 3u;
        s_rot_lo[roff + 0u] = lo1; s_rot_hi[roff + 0u] = hi1;
        s_rot_lo[roff + 1u] = lo2; s_rot_hi[roff + 1u] = hi2;
        s_rot_lo[roff + 2u] = lo3; s_rot_hi[roff + 2u] = hi3;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2-Stage Soft-Decision LLR Decode + 8-Connected 3-Bit Occlusion Gate
    const uint32_t fam_min_h = family_descs[fidx].min_hamming;
    const uint32_t max_corr = (fam_min_h > 0u) ? ((fam_min_h - 1u) / 2u) : params.max_hamming;
    const uint32_t max_h = min(params.max_hamming, max_corr);
    uint32_t shortlist_h = max(max_h + 2u, 5u);
    if (fam_min_h > 1u) shortlist_h = min(shortlist_h, fam_min_h / 2u);
    shortlist_h = max(shortlist_h, max_h);
    const bool allow_3bit_cluster =
        (params.allow_contiguous_3bit != 0u) && (fam_min_h >= 11u) && (max_corr >= 3u);

    const uint64_t rcs[4] = {
      r0,
      (uint64_t(s_rot_hi[0] | s_rot_hi[3]) << 32) | uint64_t(s_rot_lo[0] | s_rot_lo[3]),
      (uint64_t(s_rot_hi[1] | s_rot_hi[4]) << 32) | uint64_t(s_rot_lo[1] | s_rot_lo[4]),
      (uint64_t(s_rot_hi[2] | s_rot_hi[5]) << 32) | uint64_t(s_rot_lo[2] | s_rot_lo[5])
    };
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
          det.decision_margin = margin;
          det.goodness        = s_goodness;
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
