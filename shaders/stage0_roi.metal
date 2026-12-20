// Stage 0: Decimation / Blur & GPU Feasible-Region / ROI Tile Prefilter
//
// Concatenated after include/gpu_apriltags/gpu_types.h into a single MSL 3.2 library.
// Do NOT #include "gpu_types.h" here. All file-local helpers use static inline s0_*.
//
// Implements:
//   0a. decimate_and_blur       - subpixel-exact decimation, Gaussian blur / unsharp, stride repack
//   0b. roi_raster_mask         - fast O(tiles) mask rasterizer for Disabled / Temporal / External
//   0b. roi_pyr2x_downsample    - vectorized uchar4 2x box downsample (+6 dB SNR fast-path)
//   0b. roi_score_tiles_pyr2x   - 8x8-TG Sobel + unit-normalized structure tensor on 2x pyramid
//   0b. roi_score_tiles         - 8x8-TG (2x2 px/thread) Sobel + unit-normalized tensor on work_gray
//   0b. roi_tensor_pool_h       - separable macro structure tensor horizontal box sum
//   0b. roi_tensor_pool_v_gate  - separable macro structure tensor vertical box sum & dual-orient gate
//   0c. roi_dilate_and_compact  - halo dilation + 2-level SIMD prefix-sum active-tile compaction
//   0d. roi_write_indirect_args - populates GpuIndirectArgTable::active_tiles_tg

// ============================================================================
// File-local helpers (prefixed s0_ to prevent symbol collisions)
// ============================================================================

static inline uint8_t s0_load_clamped(
    device const uint8_t* img,
    int x,
    int y,
    int width,
    int height,
    uint32_t stride)
{
  int cx = clamp(x, 0, width - 1);
  int cy = clamp(y, 0, height - 1);
  return img[uint32_t(cy) * stride + uint32_t(cx)];
}

static inline float s0_sample_bilinear_clamped(
    device const uint8_t* img,
    float fx,
    float fy,
    int width,
    int height,
    uint32_t stride)
{
  float cx = clamp(fx, 0.0f, float(width - 1));
  float cy = clamp(fy, 0.0f, float(height - 1));
  int x0 = int(floor(cx));
  int y0 = int(floor(cy));
  int x1 = min(x0 + 1, width - 1);
  int y1 = min(y0 + 1, height - 1);
  float ax = cx - float(x0);
  float ay = cy - float(y0);

  uint32_t r0 = uint32_t(y0) * stride;
  uint32_t r1 = uint32_t(y1) * stride;
  float v00 = float(img[r0 + uint32_t(x0)]);
  float v10 = float(img[r0 + uint32_t(x1)]);
  float v01 = float(img[r1 + uint32_t(x0)]);
  float v11 = float(img[r1 + uint32_t(x1)]);
  float top = v00 + ax * (v10 - v00);
  float bot = v01 + ax * (v11 - v01);
  return top + ay * (bot - top);
}

static inline int s0_macro_pool_radius(uint32_t work_width)
{
  // R = 6 tiles @ 640p/720p, R = 10 tiles (336px window) @ 1080p, up to R = 12 tiles (400px window) @ 4K
  // to bridge 2-cell black interior moats on 460-640px+ tags while keeping 1D stripes strictly rank-1.
  return int(clamp(work_width / 192u, 6u, 12u));
}

// ============================================================================
// 0a. decimate_and_blur
// Encoded only when quad_decimate > 1.0f || quad_sigma != 0.0f || full_stride != full_width.
// Preserves exact AprilTag pixel-corner coordinate mapping:
//   work pixel (wx, wy) has center (wx + 0.5, wy + 0.5) -> full ((wx + 0.5)*dec, (wy + 0.5)*dec).
// ============================================================================
kernel void decimate_and_blur(
    constant GpuFrameParams& params    [[buffer(0)]],
    device const uint8_t*    full_gray [[buffer(1)]],
    device uint8_t*          work_gray [[buffer(2)]],
    uint2                    gid       [[thread_position_in_grid]])
{
  if (gid.x >= params.work_width || gid.y >= params.work_height) {
    return;
  }

  const int fw = int(params.full_width);
  const int fh = int(params.full_height);
  const uint32_t fstride = params.full_stride;
  const float dec = params.quad_decimate;
  const float sigma_signed = params.quad_sigma;

  // Fast path: no blur
  if (sigma_signed == 0.0f) {
    uint8_t out_v;
    if (dec <= 1.0001f) {
      // Stride repack only
      out_v = s0_load_clamped(full_gray, int(gid.x), int(gid.y), fw, fh, fstride);
    } else if (fabs(dec - 2.0f) < 1e-4f) {
      // Subpixel-exact 2x2 box average centered at (2*wx + 1.0, 2*wy + 1.0)
      int bx = int(gid.x * 2u);
      int by = int(gid.y * 2u);
      uint32_t s;
      if (bx + 1 < fw && by + 1 < fh) {
        uint32_t r0 = uint32_t(by) * fstride + uint32_t(bx);
        uint32_t r1 = r0 + fstride;
        s = uint32_t(full_gray[r0]) + uint32_t(full_gray[r0 + 1u])
          + uint32_t(full_gray[r1]) + uint32_t(full_gray[r1 + 1u]);
      } else {
        s = uint32_t(s0_load_clamped(full_gray, bx,     by,     fw, fh, fstride))
          + uint32_t(s0_load_clamped(full_gray, bx + 1, by,     fw, fh, fstride))
          + uint32_t(s0_load_clamped(full_gray, bx,     by + 1, fw, fh, fstride))
          + uint32_t(s0_load_clamped(full_gray, bx + 1, by + 1, fw, fh, fstride));
      }
      out_v = uint8_t((s + 2u) >> 2u);
    } else {
      // General decimation factor: bilinear sample at exact mapped pixel center
      float fx = (float(gid.x) + 0.5f) * dec - 0.5f;
      float fy = (float(gid.y) + 0.5f) * dec - 0.5f;
      out_v = uint8_t(clamp(rint(s0_sample_bilinear_clamped(full_gray, fx, fy, fw, fh, fstride)), 0.0f, 255.0f));
    }
    work_gray[gid.y * params.work_width + gid.x] = out_v;
    return;
  }

  // Gaussian blur (quad_sigma > 0) or unsharp mask (quad_sigma < 0) in working-pixel units
  const float sigma = fabs(sigma_signed);
  const int rad = clamp(int(ceil(2.0f * sigma)), 1, 3);
  const float inv_2sig2 = 0.5f / max(sigma * sigma, 1e-4f);

  float sum = 0.0f;
  float wsum = 0.0f;
  float center_v = 0.0f;

  for (int dy = -rad; dy <= rad; ++dy) {
    float wy = float(int(gid.y) + dy);
    float fy = (wy + 0.5f) * dec - 0.5f;
    for (int dx = -rad; dx <= rad; ++dx) {
      float wx = float(int(gid.x) + dx);
      float fx = (wx + 0.5f) * dec - 0.5f;
      float v = (dec <= 1.0001f)
          ? float(s0_load_clamped(full_gray, int(gid.x) + dx, int(gid.y) + dy, fw, fh, fstride))
          : s0_sample_bilinear_clamped(full_gray, fx, fy, fw, fh, fstride);
      float w = exp(-float(dx * dx + dy * dy) * inv_2sig2);
      sum += w * v;
      wsum += w;
      if (dx == 0 && dy == 0) {
        center_v = v;
      }
    }
  }

  float blurred = sum / max(wsum, 1e-6f);
  float final_v = (sigma_signed > 0.0f) ? blurred : (2.0f * center_v - blurred);
  work_gray[gid.y * params.work_width + gid.x] = uint8_t(clamp(rint(final_v), 0.0f, 255.0f));
}

// ============================================================================
// 0b-fast. roi_raster_mask
// Ultra-fast O(tiles) mask builder for Disabled, TemporalTracking, ExternalMask.
// Reads ZERO image pixels (~0.006 ms on Apple M4 Pro).
// ============================================================================
kernel void roi_raster_mask(
    constant GpuFrameParams&     params        [[buffer(0)]],
    device const GpuRoiHintRect* roi_hints     [[buffer(1)]],
    device uint8_t*              tile_mask_raw [[buffer(2)]],
    uint2                        gid           [[thread_position_in_grid]])
{
  if (gid.x >= params.tiles_x || gid.y >= params.tiles_y) {
    return;
  }

  const uint32_t idx = gid.y * params.tiles_x + gid.x;

  if (params.roi_mode == GPU_APRILTAG_ROI_MODE_DISABLED) {
    tile_mask_raw[idx] = 1u;
    return;
  }

  // TemporalTracking or ExternalMask: rasterize tile-space hint rectangles
  uint8_t active = 0u;
  const uint32_t tx = gid.x;
  const uint32_t ty = gid.y;
  const uint32_t n = params.num_roi_hints;
  for (uint32_t i = 0u; i < n; ++i) {
    GpuRoiHintRect h = roi_hints[i];
    if (tx >= uint32_t(h.min_tile_x) && tx <= uint32_t(h.max_tile_x) &&
        ty >= uint32_t(h.min_tile_y) && ty <= uint32_t(h.max_tile_y)) {
      active = 1u;
      break;
    }
  }
  tile_mask_raw[idx] = active;
}

// ============================================================================
// 0b-pyr2x step 1. roi_pyr2x_downsample
// Vectorized uchar4 2x box downsample (4x4 input -> 2x2 output per thread).
// Dispatched only when work_width % 4 == 0 && work_height % 4 == 0.
// ============================================================================
kernel void roi_pyr2x_downsample(
    constant GpuFrameParams& params        [[buffer(0)]],
    device const uint8_t*    work_gray     [[buffer(1)]],
    device uint8_t*          roi_half_gray [[buffer(2)]],
    uint2                    gid           [[thread_position_in_grid]])
{
  const uint32_t w4 = params.work_width >> 2u;
  const uint32_t h4 = params.work_height >> 2u;
  if (gid.x >= w4 || gid.y >= h4) {
    return;
  }

  device const uchar4* img4 = reinterpret_cast<device const uchar4*>(work_gray);
  const uint32_t s4 = params.work_stride >> 2u;
  const uint32_t hw = params.work_width >> 1u;
  const uint32_t y = gid.y * 4u;

  uchar4 r0 = img4[(y + 0u) * s4 + gid.x];
  uchar4 r1 = img4[(y + 1u) * s4 + gid.x];
  uchar4 r2 = img4[(y + 2u) * s4 + gid.x];
  uchar4 r3 = img4[(y + 3u) * s4 + gid.x];

  uint8_t p00 = uint8_t((uint32_t(r0.x) + uint32_t(r0.y) + uint32_t(r1.x) + uint32_t(r1.y) + 2u) >> 2u);
  uint8_t p01 = uint8_t((uint32_t(r0.z) + uint32_t(r0.w) + uint32_t(r1.z) + uint32_t(r1.w) + 2u) >> 2u);
  uint8_t p10 = uint8_t((uint32_t(r2.x) + uint32_t(r2.y) + uint32_t(r3.x) + uint32_t(r3.y) + 2u) >> 2u);
  uint8_t p11 = uint8_t((uint32_t(r2.z) + uint32_t(r2.w) + uint32_t(r3.z) + uint32_t(r3.w) + 2u) >> 2u);

  const uint32_t oy = gid.y * 2u;
  const uint32_t ox = gid.x * 2u;
  roi_half_gray[(oy + 0u) * hw + (ox + 0u)] = p00;
  roi_half_gray[(oy + 0u) * hw + (ox + 1u)] = p01;
  roi_half_gray[(oy + 1u) * hw + (ox + 0u)] = p10;
  roi_half_gray[(oy + 1u) * hw + (ox + 1u)] = p11;
}

// ============================================================================
// 0b-pyr2x step 2. roi_score_tiles_pyr2x
// 8x8 threads/TG (= 2 SIMDgroups) analyzing 8x8 tiles on roi_half_gray
// (= exact 16x16 working-image tile grid).
// Emits tile_mask_raw (bit 0 = weak, bit 1 = local_strong) and unit-normalized
// half4 structure tensor into roi_tensor_a.
// ============================================================================
kernel void roi_score_tiles_pyr2x(
    constant GpuFrameParams& params        [[buffer(0)]],
    device const uint8_t*    roi_half_gray [[buffer(1)]],
    device uint8_t*          tile_mask_raw [[buffer(2)]],
    device half4*            roi_tensor_a  [[buffer(3)]],
    uint2                    tg_id         [[threadgroup_position_in_grid]],
    uint2                    tid           [[thread_position_in_threadgroup]],
    uint                     t_idx         [[thread_index_in_threadgroup]],
    uint                     simd_lane     [[thread_index_in_simdgroup]],
    uint                     simd_id       [[simdgroup_index_in_threadgroup]])
{
  if (tg_id.x >= params.tiles_x || tg_id.y >= params.tiles_y) {
    return;
  }

  threadgroup uint8_t patch[10][10];
  const int hw = int(params.work_width >> 1u);
  const int hh = int(params.work_height >> 1u);
  const int base_x = int(tg_id.x * 8u) - 1;
  const int base_y = int(tg_id.y * 8u) - 1;

  for (uint idx = t_idx; idx < 100u; idx += 64u) {
    uint py = idx / 10u;
    uint px = idx % 10u;
    patch[py][px] = s0_load_clamped(roi_half_gray, base_x + int(px), base_y + int(py), hw, hh, uint32_t(hw));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint lx = tid.x + 1u;
  const uint ly = tid.y + 1u;
  const uint8_t v = patch[ly][lx];

  const int gx4 = (int(patch[ly - 1u][lx + 1u]) + 2 * int(patch[ly][lx + 1u]) + int(patch[ly + 1u][lx + 1u]))
                - (int(patch[ly - 1u][lx - 1u]) + 2 * int(patch[ly][lx - 1u]) + int(patch[ly + 1u][lx - 1u]));
  const int gy4 = (int(patch[ly + 1u][lx - 1u]) + 2 * int(patch[ly + 1u][lx]) + int(patch[ly + 1u][lx + 1u]))
                - (int(patch[ly - 1u][lx - 1u]) + 2 * int(patch[ly - 1u][lx]) + int(patch[ly - 1u][lx + 1u]));
  const int mag4 = max(abs(gx4), abs(gy4));

  // Thresholded Sobel (4 * min_grad = 40 -> scaled grad >= 10)
  const uint32_t is_edge = (mag4 >= 40) ? 1u : 0u;
  const float gx = float(gx4) * 0.25f;
  const float gy = float(gy4) * 0.25f;
  const float jxx = is_edge ? (gx * gx) : 0.0f;
  const float jyy = is_edge ? (gy * gy) : 0.0f;
  const float jxy = is_edge ? (gx * gy) : 0.0f;

  const uint8_t smin = simd_min(v);
  const uint8_t smax = simd_max(v);
  const uint32_t sedge = simd_sum(is_edge);
  const float sjxx = simd_sum(jxx);
  const float sjyy = simd_sum(jyy);
  const float sjxy = simd_sum(jxy);

  threadgroup uint8_t  sg_min[2];
  threadgroup uint8_t  sg_max[2];
  threadgroup uint32_t sg_edge[2];
  threadgroup float    sg_jxx[2];
  threadgroup float    sg_jyy[2];
  threadgroup float    sg_jxy[2];

  if (simd_lane == 0u) {
    sg_min[simd_id] = smin;
    sg_max[simd_id] = smax;
    sg_edge[simd_id] = sedge;
    sg_jxx[simd_id] = sjxx;
    sg_jyy[simd_id] = sjyy;
    sg_jxy[simd_id] = sjxy;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (t_idx == 0u) {
    const uint8_t tmin = min(sg_min[0], sg_min[1]);
    const uint8_t tmax = max(sg_max[0], sg_max[1]);
    const uint32_t edge_cnt = sg_edge[0] + sg_edge[1];
    const float Jxx = sg_jxx[0] + sg_jxx[1];
    const float Jyy = sg_jyy[0] + sg_jyy[1];
    const float Jxy = sg_jxy[0] + sg_jxy[1];

    const uint32_t min_contrast = max(params.roi_min_contrast, 10u);
    const float min_lambda2 = (params.roi_min_edge_energy > 0.0f) ? params.roi_min_edge_energy : 180.0f;
    const float min_aniso = (params.roi_min_ortho_ratio > 0.0f) ? params.roi_min_ortho_ratio : 0.06f;

    const bool pass_weak = (uint32_t(tmax - tmin) >= min_contrast) && (edge_cnt >= 3u);
    bool pass_local_strong = false;
    half4 norm_t = half4(0.0h);

    if (pass_weak) {
      const float trace = Jxx + Jyy;
      const float inv_tr = 1.0f / (trace + 1e-4f);
      norm_t = half4(half(Jxx * inv_tr), half(Jyy * inv_tr), half(Jxy * inv_tr), 1.0h);

      const float diff = Jxx - Jyy;
      const float disc = sqrt(max(0.0f, diff * diff + 4.0f * Jxy * Jxy));
      const float l1 = 0.5f * (trace + disc);
      const float l2 = 0.5f * (trace - disc);
      pass_local_strong = (l2 >= min_lambda2) && (l2 / (l1 + 1e-3f) >= min_aniso);
    }

    const uint32_t out_idx = tg_id.y * params.tiles_x + tg_id.x;
    tile_mask_raw[out_idx] = (pass_weak ? 1u : 0u) | (pass_local_strong ? 2u : 0u);
    roi_tensor_a[out_idx] = norm_t;
  }
}

// ============================================================================
// 0b-general. roi_score_tiles (FastFull-Macro on work_gray)
// Handles ANY arbitrary resolution (including odd non-multiple-of-16 dimensions)
// and quad_decimate >= 2.0f with zero intermediate pyramid buffer.
// 8x8 threads/TG (= 2 SIMDgroups), each thread processes a 2x2 pixel sub-block.
// ============================================================================
kernel void roi_score_tiles(
    constant GpuFrameParams& params        [[buffer(0)]],
    device const uint8_t*    work_gray     [[buffer(1)]],
    device uint8_t*          tile_mask_raw [[buffer(2)]],
    device half4*            roi_tensor_a  [[buffer(3)]],
    uint2                    tg_id         [[threadgroup_position_in_grid]],
    uint2                    tid           [[thread_position_in_threadgroup]],
    uint                     t_idx         [[thread_index_in_threadgroup]],
    uint                     simd_lane     [[thread_index_in_simdgroup]],
    uint                     simd_id       [[simdgroup_index_in_threadgroup]])
{
  if (tg_id.x >= params.tiles_x || tg_id.y >= params.tiles_y) {
    return;
  }

  threadgroup uint8_t patch[18][18];
  const int W = int(params.work_width);
  const int H = int(params.work_height);
  const int tile_ox = int(tg_id.x * 16u);
  const int tile_oy = int(tg_id.y * 16u);
  const int base_x = tile_ox - 1;
  const int base_y = tile_oy - 1;

  const bool interior_patch = (base_x >= 0 && base_y >= 0 && base_x + 18 <= W && base_y + 18 <= H);
  if (interior_patch) {
    for (uint idx = t_idx; idx < 324u; idx += 64u) {
      uint py = idx / 18u;
      uint px = idx - py * 18u;
      patch[py][px] = work_gray[uint32_t(base_y + int(py)) * params.work_stride + uint32_t(base_x + int(px))];
    }
  } else {
    for (uint idx = t_idx; idx < 324u; idx += 64u) {
      uint py = idx / 18u;
      uint px = idx - py * 18u;
      patch[py][px] = s0_load_clamped(work_gray, base_x + int(px), base_y + int(py), W, H, params.work_stride);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint8_t lmin = 255u;
  uint8_t lmax = 0u;
  uint32_t ledge = 0u;
  int ljxx = 0;
  int ljyy = 0;
  int ljxy = 0;

  const uint y0 = tid.y * 2u + 1u;
  const uint x0 = tid.x * 2u + 1u;

  for (uint dy = 0u; dy < 2u; ++dy) {
    const uint ly = y0 + dy;
    const int gy_img = tile_oy + int(tid.y * 2u + dy);
    for (uint dx = 0u; dx < 2u; ++dx) {
      const uint lx = x0 + dx;
      const int gx_img = tile_ox + int(tid.x * 2u + dx);
      const uint8_t v = patch[ly][lx];
      lmin = min(lmin, v);
      lmax = max(lmax, v);

      if (gx_img < W && gy_img < H) {
        const int tl = int(patch[ly - 1u][lx - 1u]);
        const int tc = int(patch[ly - 1u][lx     ]);
        const int tr = int(patch[ly - 1u][lx + 1u]);
        const int ml = int(patch[ly     ][lx - 1u]);
        const int mr = int(patch[ly     ][lx + 1u]);
        const int bl = int(patch[ly + 1u][lx - 1u]);
        const int bc = int(patch[ly + 1u][lx     ]);
        const int br = int(patch[ly + 1u][lx + 1u]);

        const int gx4 = (tr + 2 * mr + br) - (tl + 2 * ml + bl);
        const int gy4 = (bl + 2 * bc + br) - (tl + 2 * tc + tr);
        const int mag4 = max(abs(gx4), abs(gy4));
        if (mag4 >= 48) {  // scaled Sobel >= 12
          ledge++;
          const int gx = gx4 >> 2;
          const int gy = gy4 >> 2;
          ljxx += gx * gx;
          ljyy += gy * gy;
          ljxy += gx * gy;
        }
      }
    }
  }

  const uint8_t smin = simd_min(lmin);
  const uint8_t smax = simd_max(lmax);
  const uint32_t sedge = simd_sum(ledge);
  const float sjxx = simd_sum(float(ljxx));
  const float sjyy = simd_sum(float(ljyy));
  const float sjxy = simd_sum(float(ljxy));

  threadgroup uint8_t  sg_min[2];
  threadgroup uint8_t  sg_max[2];
  threadgroup uint32_t sg_edge[2];
  threadgroup float    sg_jxx[2];
  threadgroup float    sg_jyy[2];
  threadgroup float    sg_jxy[2];

  if (simd_lane == 0u) {
    sg_min[simd_id] = smin;
    sg_max[simd_id] = smax;
    sg_edge[simd_id] = sedge;
    sg_jxx[simd_id] = sjxx;
    sg_jyy[simd_id] = sjyy;
    sg_jxy[simd_id] = sjxy;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (t_idx == 0u) {
    const uint8_t tmin = min(sg_min[0], sg_min[1]);
    const uint8_t tmax = max(sg_max[0], sg_max[1]);
    const uint32_t edge_cnt = sg_edge[0] + sg_edge[1];
    const float Jxx = sg_jxx[0] + sg_jxx[1];
    const float Jyy = sg_jyy[0] + sg_jyy[1];
    const float Jxy = sg_jxy[0] + sg_jxy[1];

    // Adapt minimum edge count cleanly for partial boundary tiles on odd-sized images
    const uint32_t valid_w = uint32_t(min(16, max(1, W - tile_ox)));
    const uint32_t valid_h = uint32_t(min(16, max(1, H - tile_oy)));
    const uint32_t eff_min_edges = min(6u, max(1u, (valid_w * valid_h) / 40u));

    const uint32_t min_contrast = max(params.roi_min_contrast, 12u);
    const float min_lambda2 = (params.roi_min_edge_energy > 0.0f) ? params.roi_min_edge_energy : 600.0f;
    const float min_aniso = (params.roi_min_ortho_ratio > 0.0f) ? params.roi_min_ortho_ratio : 0.06f;

    const bool pass_weak = (uint32_t(tmax - tmin) >= min_contrast) && (edge_cnt >= eff_min_edges);
    bool pass_local_strong = false;
    half4 norm_t = half4(0.0h);

    if (pass_weak) {
      const float trace = Jxx + Jyy;
      const float inv_tr = 1.0f / (trace + 1e-4f);
      norm_t = half4(half(Jxx * inv_tr), half(Jyy * inv_tr), half(Jxy * inv_tr), 1.0h);

      const float diff = Jxx - Jyy;
      const float disc = sqrt(max(0.0f, diff * diff + 4.0f * Jxy * Jxy));
      const float l1 = 0.5f * (trace + disc);
      const float l2 = 0.5f * (trace - disc);
      pass_local_strong = (l2 >= min_lambda2) && (l2 / (l1 + 1e-3f) >= min_aniso);
    }

    const uint32_t out_idx = tg_id.y * params.tiles_x + tg_id.x;
    tile_mask_raw[out_idx] = (pass_weak ? 1u : 0u) | (pass_local_strong ? 2u : 0u);
    roi_tensor_a[out_idx] = norm_t;
  }
}

// ============================================================================
// 0b-macro step 1. roi_tensor_pool_h
// Horizontal separable box sum of unit-normalized per-tile structure tensors.
// Uses threadgroup SRAM row caching (16x40 half4 = 5 KB) to cut global reads ~8x.
// ============================================================================
kernel void roi_tensor_pool_h(
    constant GpuFrameParams& params       [[buffer(0)]],
    device const half4*      roi_tensor_a [[buffer(1)]],
    device half4*            roi_tensor_b [[buffer(2)]],
    uint2                    gid          [[thread_position_in_grid]],
    uint2                    lid          [[thread_position_in_threadgroup]],
    uint2                    tg_id        [[threadgroup_position_in_grid]],
    uint2                    tg_size      [[threads_per_threadgroup]])
{
  // Max R = 12 -> tile width 16 + 2*12 = 40 elements per row
  threadgroup half4 s_row[16][40];

  const int R = s0_macro_pool_radius(params.work_width);
  const int tx_cnt = int(params.tiles_x);
  const int ty_cnt = int(params.tiles_y);
  const int tile_x0 = int(tg_id.x * 16u);
  const int gy = int(tg_id.y * 16u + lid.y);
  const int step_x = int(tg_size.x);
  const int row_len = step_x + 2 * R;

  if (gy < ty_cnt) {
    const uint32_t row = uint32_t(gy) * params.tiles_x;
    for (int lx = int(lid.x); lx < row_len; lx += step_x) {
      int gx = tile_x0 + lx - R;
      s_row[lid.y][lx] = (gx >= 0 && gx < tx_cnt) ? roi_tensor_a[row + uint32_t(gx)] : half4(0.0h);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (gid.x >= params.tiles_x || gid.y >= params.tiles_y) {
    return;
  }

  float4 acc = float4(0.0f);
  const int c = int(lid.x) + R;
  for (int d = -R; d <= R; ++d) {
    acc += float4(s_row[lid.y][c + d]);
  }
  roi_tensor_b[gid.y * params.tiles_x + gid.x] = half4(acc);
}

// ============================================================================
// 0b-macro step 2. roi_tensor_pool_v_gate
// Vertical separable box sum + dual-orientation macro eigenvalue gate.
// Writes clean binary 0 or 1 into tile_mask_raw[idx]:
//   feasible = local_strong || (weak && macro_dual_orientation)
// ============================================================================
kernel void roi_tensor_pool_v_gate(
    constant GpuFrameParams& params        [[buffer(0)]],
    device const half4*      roi_tensor_b  [[buffer(1)]],
    device uint8_t*          tile_mask_raw [[buffer(2)]],
    uint2                    gid           [[thread_position_in_grid]],
    uint2                    lid           [[thread_position_in_threadgroup]],
    uint2                    tg_id         [[threadgroup_position_in_grid]],
    uint2                    tg_size       [[threads_per_threadgroup]])
{
  threadgroup half4 s_col[40][16];
  threadgroup atomic_uint s_need_pool;

  const bool in_bounds = (gid.x < params.tiles_x && gid.y < params.tiles_y);
  const uint32_t idx = in_bounds ? (gid.y * params.tiles_x + gid.x) : 0u;
  const uint8_t flags = in_bounds ? tile_mask_raw[idx] : 0u;
  const bool need_macro = in_bounds && ((flags & 1u) != 0u) && ((flags & 2u) == 0u);

  if (lid.x == 0u && lid.y == 0u) {
    atomic_store_explicit(&s_need_pool, 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (need_macro) {
    atomic_store_explicit(&s_need_pool, 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (atomic_load_explicit(&s_need_pool, memory_order_relaxed) == 0u) {
    if (in_bounds) {
      tile_mask_raw[idx] = ((flags & 1u) != 0u && (flags & 2u) != 0u) ? 1u : 0u;
    }
    return;
  }

  const int R = s0_macro_pool_radius(params.work_width);
  const int ty_cnt = int(params.tiles_y);
  const int tile_y0 = int(tg_id.y * 16u);
  const int gx = int(tg_id.x * 16u + lid.x);
  const int step_y = int(tg_size.y);
  const int col_len = step_y + 2 * R;

  if (gx < int(params.tiles_x)) {
    for (int ly = int(lid.y); ly < col_len; ly += step_y) {
      int gy = tile_y0 + ly - R;
      s_col[ly][lid.x] = (gy >= 0 && gy < ty_cnt)
          ? roi_tensor_b[uint32_t(gy) * params.tiles_x + uint32_t(gx)]
          : half4(0.0h);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (!in_bounds) {
    return;
  }

  // Reject tiles that have no local sharp edges themselves
  if ((flags & 1u) == 0u) {
    tile_mask_raw[idx] = 0u;
    return;
  }

  // Keep tiles that are already locally dual-orientation (e.g. tiny 20px-32px tags)
  if ((flags & 2u) != 0u) {
    tile_mask_raw[idx] = 1u;
    return;
  }

  float4 acc = float4(0.0f);
  const int c = int(lid.y) + R;
  for (int d = -R; d <= R; ++d) {
    acc += float4(s_col[c + d][lid.x]);
  }

  const float tr = acc.x + acc.y;
  const float diff = acc.x - acc.y;
  const float disc = sqrt(max(0.0f, diff * diff + 4.0f * acc.z * acc.z));
  const float l1 = 0.5f * (tr + disc);
  const float l2 = 0.5f * (tr - disc);
  const float ratio = l2 / (l1 + 1e-4f);
  const float min_aniso = (params.roi_min_ortho_ratio > 0.0f) ? params.roi_min_ortho_ratio : 0.06f;

  tile_mask_raw[idx] = (acc.w >= 2.0f && l2 >= 0.45f && ratio >= min_aniso) ? 1u : 0u;
}

// ============================================================================
// 0c. roi_dilate_and_compact
// Dilates tile_mask_raw by params.roi_halo_tiles, writes tile_mask,
// SIMD-compacts active GpuRoiTile{tile_x, tile_y} into active_tile_list[],
// increments counters->active_tile_count (1 atomic per 256 tiles), and
// sets counters->total_tiles.
// ============================================================================
kernel void roi_dilate_and_compact(
    constant GpuFrameParams&    params           [[buffer(0)]],
    device const uint8_t*       tile_mask_raw    [[buffer(1)]],
    device uint8_t*             tile_mask        [[buffer(2)]],
    device GpuRoiTile*          active_tile_list [[buffer(3)]],
    device GpuPipelineCounters* counters         [[buffer(4)]],
    uint                        gid              [[thread_position_in_grid]],
    uint                        t_idx            [[thread_index_in_threadgroup]],
    uint                        simd_lane        [[thread_index_in_simdgroup]],
    uint                        simd_id          [[simdgroup_index_in_threadgroup]])
{
  const uint32_t tx_cnt = params.tiles_x;
  const uint32_t ty_cnt = params.tiles_y;
  const uint32_t total_tiles = tx_cnt * ty_cnt;

  if (gid == 0u) {
    counters->total_tiles = total_tiles;
  }

  uint32_t is_active = 0u;
  uint32_t tx = 0u;
  uint32_t ty = 0u;

  if (gid < total_tiles) {
    tx = gid % tx_cnt;
    ty = gid / tx_cnt;

    if (params.roi_mode == GPU_APRILTAG_ROI_MODE_DISABLED) {
      is_active = 1u;
    } else if (params.roi_halo_tiles == 0u) {
      is_active = (tile_mask_raw[gid] != 0u) ? 1u : 0u;
    } else {
      const int halo = int(min(params.roi_halo_tiles, 4u));
      const int x0 = max(0, int(tx) - halo);
      const int x1 = min(int(tx_cnt) - 1, int(tx) + halo);
      const int y0 = max(0, int(ty) - halo);
      const int y1 = min(int(ty_cnt) - 1, int(ty) + halo);
      for (int ny = y0; ny <= y1 && is_active == 0u; ++ny) {
        const uint32_t row = uint32_t(ny) * tx_cnt;
        for (int nx = x0; nx <= x1; ++nx) {
          if (tile_mask_raw[row + uint32_t(nx)] != 0u) {
            is_active = 1u;
            break;
          }
        }
      }
    }

    tile_mask[gid] = uint8_t(is_active);
  }

  // 2-level SIMD prefix-sum compaction (256 threads = 8 SIMDgroups of 32)
  const uint32_t lane_off = simd_prefix_exclusive_sum(is_active);
  const uint32_t sg_sum = simd_sum(is_active);

  threadgroup uint32_t sg_totals[8];
  threadgroup uint32_t sg_offsets[8];
  threadgroup uint32_t tg_base;

  if (simd_lane == 0u) {
    sg_totals[simd_id] = sg_sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (t_idx == 0u) {
    uint32_t running = 0u;
    for (uint32_t i = 0u; i < 8u; ++i) {
      sg_offsets[i] = running;
      running += sg_totals[i];
    }
    if (running > 0u) {
      device atomic_uint* a_cnt = reinterpret_cast<device atomic_uint*>(&counters->active_tile_count);
      tg_base = atomic_fetch_add_explicit(a_cnt, running, memory_order_relaxed);
    } else {
      tg_base = 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (is_active != 0u) {
    const uint32_t out_pos = tg_base + sg_offsets[simd_id] + lane_off;
    if (out_pos < total_tiles) {
      GpuRoiTile t;
      t.tile_x = uint16_t(tx);
      t.tile_y = uint16_t(ty);
      active_tile_list[out_pos] = t;
    }
  }
}

// ============================================================================
// 0d. roi_write_indirect_args
// Writes GpuIndirectArgTable::active_tiles_tg = {active_tile_count, 1, 1}.
// When active_tile_count == 0, downstream indirect stages launch 0 threadgroups.
// ============================================================================
kernel void roi_write_indirect_args(
    constant GpuFrameParams&    params        [[buffer(0)]],
    device GpuPipelineCounters* counters      [[buffer(1)]],
    device GpuIndirectArgTable* indirect_args [[buffer(2)]])
{
  const uint32_t total_tiles = params.tiles_x * params.tiles_y;
  const uint32_t active = min(counters->active_tile_count, total_tiles);
  counters->active_tile_count = active;
  indirect_args->active_tiles_tg.threadgroups_x = active;
  indirect_args->active_tiles_tg.threadgroups_y = 1u;
  indirect_args->active_tiles_tg.threadgroups_z = 1u;
}
