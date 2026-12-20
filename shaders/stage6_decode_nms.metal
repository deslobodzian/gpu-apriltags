// Stage 6 & 7: Homography, Gray-Model Bit Decoding, Parallel Hamming Search & GPU NMS
//
// Concatenated after include/gpu_apriltags/gpu_types.h into a single MSL 3.2 library.
// Do NOT #include "gpu_types.h" here. All file-local helpers use static inline s6_*.
//
// ABI contract (docs/kernel_abi.md):
//   6a. decode_candidate_quads   — Indirect (quads_tg, offset 48), TG = (64, 1, 1)
//   6b. write_nms_indirect_args  — Direct (1, 1, 1),               TG = (1, 1, 1)
//   7.  nms_deduplicate_detections — Indirect (nms_tg, offset 64), TG = (64, 1, 1)

constant uint S6_MAX_GRID_WIDTH = 12u;
constant uint S6_MAX_GRID_CELLS = 144u; // 12 * 12
constant uint S6_MAX_NMS_DETS   = 1024u;

static inline float s6_cross2(float2 a, float2 b)
{
  return a.x * b.y - a.y * b.x;
}

// Bilinear sample from full-resolution grayscale image.
// Pixel (ix, iy) has continuous center at (ix + 0.5, iy + 0.5).
// Returns -1.0f if outside [0.5, width - 0.5] x [0.5, height - 0.5].
static inline float s6_sample_bilinear(
    device const uint8_t* img,
    uint width,
    uint height,
    uint stride,
    float px,
    float py)
{
  float fx = px - 0.5f;
  float fy = py - 0.5f;
  if (fx < 0.0f || fy < 0.0f ||
      fx > float(width - 1u) || fy > float(height - 1u)) {
    return -1.0f;
  }
  int x0 = int(floor(fx));
  int y0 = int(floor(fy));
  int x1 = min(x0 + 1, int(width) - 1);
  int y1 = min(y0 + 1, int(height) - 1);
  float a = fx - float(x0);
  float b = fy - float(y0);
  uint row0 = uint(y0) * stride;
  uint row1 = uint(y1) * stride;
  float v00 = float(img[row0 + uint(x0)]);
  float v10 = float(img[row0 + uint(x1)]);
  float v01 = float(img[row1 + uint(x0)]);
  float v11 = float(img[row1 + uint(x1)]);
  float top = v00 + a * (v10 - v00);
  float bot = v01 + a * (v11 - v01);
  return top + b * (bot - top);
}

// Project canonical tag coordinate (u, v) through row-major 3x3 homography H.
static inline float2 s6_project(threadgroup const float* H, float u, float v)
{
  float x = H[0] * u + H[1] * v + H[2];
  float y = H[3] * u + H[4] * v + H[5];
  float z = H[6] * u + H[7] * v + H[8];
  float inv_z = 1.0f / z;
  return float2(x * inv_z, y * inv_z);
}

static inline float2 s6_project_priv(thread const float* H, float u, float v)
{
  float x = H[0] * u + H[1] * v + H[2];
  float y = H[3] * u + H[4] * v + H[5];
  float z = H[6] * u + H[7] * v + H[8];
  float inv_z = 1.0f / z;
  return float2(x * inv_z, y * inv_z);
}

// Closed-form projective homography mapping canonical [-1, 1]^2 corners:
//   (-1, -1) -> p0,  (+1, -1) -> p1,  (+1, +1) -> p2,  (-1, +1) -> p3
// Uses centroid centering + isotropic scaling to [-1, 1] before solving so
// FP32 maintains full machine precision even on 4K coordinates.
// Outputs row-major 3x3 H normalized with H[8] = 1.0f. Returns false if degenerate.
static inline bool s6_compute_homography(
    float2 p0, float2 p1, float2 p2, float2 p3,
    threadgroup float* H_out)
{
  float2 c = 0.25f * (p0 + p1 + p2 + p3);
  float2 d0 = p0 - c;
  float2 d1 = p1 - c;
  float2 d2 = p2 - c;
  float2 d3 = p3 - c;

  float scale = max(max(max(fabs(d0.x), fabs(d0.y)),
                        max(fabs(d1.x), fabs(d1.y))),
                    max(max(fabs(d2.x), fabs(d2.y)),
                        max(fabs(d3.x), fabs(d3.y))));
  if (scale < 1e-3f) {
    return false;
  }
  float inv_s = 1.0f / scale;
  float2 q0 = d0 * inv_s;
  float2 q1 = d1 * inv_s;
  float2 q2 = d2 * inv_s;
  float2 q3 = d3 * inv_s;

  // Solve unit square [0, 1]^2 -> (q0, q1, q2, q3):
  //   g*(q1 - q2) + h*(q3 - q2) = q0 - q1 + q2 - q3
  float dx1 = q1.x - q2.x;
  float dy1 = q1.y - q2.y;
  float dx2 = q3.x - q2.x;
  float dy2 = q3.y - q2.y;
  float sx  = q0.x - q1.x + q2.x - q3.x;
  float sy  = q0.y - q1.y + q2.y - q3.y;

  float det = dx1 * dy2 - dx2 * dy1;
  if (fabs(det) < 1e-7f) {
    return false;
  }
  float inv_det = 1.0f / det;
  float g = (sx * dy2 - sy * dx2) * inv_det;
  float h = (dx1 * sy - dy1 * sx) * inv_det;

  // Reject non-convex or horizon-crossing quads (homogeneous weights must stay > 0).
  if ((1.0f + g) <= 1e-4f || (1.0f + h) <= 1e-4f || (1.0f + g + h) <= 1e-4f) {
    return false;
  }

  // Unit square [0, 1]^2 -> normalized quad q
  float a = q1.x - q0.x + g * q1.x;
  float b = q3.x - q0.x + h * q3.x;
  float cx0 = q0.x;
  float d = q1.y - q0.y + g * q1.y;
  float e = q3.y - q0.y + h * q3.y;
  float cy0 = q0.y;

  // Compose on right with S: [-1, 1]^2 -> [0, 1]^2 (u01 = 0.5*u + 0.5, v01 = 0.5*v + 0.5)
  float m00 = 0.5f * a;
  float m01 = 0.5f * b;
  float m02 = 0.5f * (a + b) + cx0;
  float m10 = 0.5f * d;
  float m11 = 0.5f * e;
  float m12 = 0.5f * (d + e) + cy0;
  float m20 = 0.5f * g;
  float m21 = 0.5f * h;
  float m22 = 0.5f * (g + h) + 1.0f;

  if (fabs(m22) < 1e-6f) {
    return false;
  }

  // Verify M is invertible (det(M) != 0).
  float det_m = m00 * (m11 * m22 - m12 * m21)
              - m01 * (m10 * m22 - m12 * m20)
              + m02 * (m10 * m21 - m11 * m20);
  if (fabs(det_m) < 1e-7f) {
    return false;
  }

  // Compose on left with T^-1: p = scale * q + c, and normalize by m22.
  float inv_m22 = 1.0f / m22;
  H_out[0] = (scale * m00 + c.x * m20) * inv_m22;
  H_out[1] = (scale * m01 + c.x * m21) * inv_m22;
  H_out[2] = (scale * m02 + c.x * m22) * inv_m22;
  H_out[3] = (scale * m10 + c.y * m20) * inv_m22;
  H_out[4] = (scale * m11 + c.y * m21) * inv_m22;
  H_out[5] = (scale * m12 + c.y * m22) * inv_m22;
  H_out[6] = m20 * inv_m22;
  H_out[7] = m21 * inv_m22;
  H_out[8] = 1.0f;

  for (uint i = 0u; i < 8u; ++i) {
    if (!isfinite(H_out[i])) {
      return false;
    }
  }
  return true;
}

// Solve 3x3 symmetric positive-definite system A*C = B for linear graymodel
// I(u, v) = C[0]*u + C[1]*v + C[2], with safe constant-plane fallback if ill-conditioned.
static inline bool s6_solve_graymodel(
    float a00, float a01, float a02,
    float a11, float a12, float a22,
    float b0,  float b1,  float b2,
    bool allow_plane,
    threadgroup float* C_out)
{
  if (a22 < 1.0f) {
    return false;
  }
  if (allow_plane && a00 > 1e-5f) {
    float L00 = sqrt(a00);
    float L10 = a01 / L00;
    float L20 = a02 / L00;
    float d1 = a11 - L10 * L10;
    if (d1 > 1e-5f) {
      float L11 = sqrt(d1);
      float L21 = (a12 - L10 * L20) / L11;
      float d2 = a22 - L20 * L20 - L21 * L21;
      if (d2 > 1e-5f) {
        float L22 = sqrt(d2);
        // Forward substitution: L * y = B
        float y0 = b0 / L00;
        float y1 = (b1 - L10 * y0) / L11;
        float y2 = (b2 - L20 * y0 - L21 * y1) / L22;
        // Back substitution: L^T * C = y
        float c2 = y2 / L22;
        float c1 = (y1 - L21 * c2) / L11;
        float c0 = (y0 - L10 * c1 - L20 * c2) / L00;
        if (isfinite(c0) && isfinite(c1) && isfinite(c2)) {
          C_out[0] = c0;
          C_out[1] = c1;
          C_out[2] = c2;
          return true;
        }
      }
    }
  }
  // Constant illumination fallback (matching apriltag.c width_at_border == 1 case).
  C_out[0] = 0.0f;
  C_out[1] = 0.0f;
  C_out[2] = b2 / a22;
  return isfinite(C_out[2]);
}

static inline bool s6_has_distortion(constant GpuFrameParams& params)
{
  return (params.distortion_model != GPU_APRILTAG_DISTORTION_NONE) &&
         (params.cam_fx > 1e-3f) && (params.cam_fy > 1e-3f);
}

static inline float2 s6_distort(constant GpuFrameParams& params, float2 u_px)
{
  if (!s6_has_distortion(params)) {
    return u_px;
  }
  const float fx = params.cam_fx;
  const float fy = params.cam_fy;
  const float cx = params.cam_cx;
  const float cy = params.cam_cy;
  const float x = (u_px.x - cx) / fx;
  const float y = (u_px.y - cy) / fy;
  float xd = x;
  float yd = y;

  if (params.distortion_model == GPU_APRILTAG_DISTORTION_BROWN_CONRADY) {
    const float r2 = x * x + y * y;
    const float r4 = r2 * r2;
    const float r6 = r4 * r2;
    const float num = 1.0f + params.cam_k1 * r2 + params.cam_k2 * r4 + params.cam_k3 * r6;
    float den = 1.0f + params.cam_k4 * r2 + params.cam_k5 * r4 + params.cam_k6 * r6;
    if (fabs(den) < 1e-6f) den = (den >= 0.0f) ? 1e-6f : -1e-6f;
    const float K = num / den;
    const float xy = x * y;
    xd = x * K + 2.0f * params.cam_p1 * xy + params.cam_p2 * (r2 + 2.0f * x * x);
    yd = y * K + params.cam_p1 * (r2 + 2.0f * y * y) + 2.0f * params.cam_p2 * xy;
  } else if (params.distortion_model == GPU_APRILTAG_DISTORTION_KANNALA_BRANDT) {
    const float r = sqrt(x * x + y * y);
    if (r >= 1e-5f) {
      const float th = atan(r);
      const float t2 = th * th;
      const float t4 = t2 * t2;
      const float t6 = t4 * t2;
      const float t8 = t4 * t4;
      const float th_d = th * (1.0f + params.cam_k1 * t2 + params.cam_k2 * t4 +
                               params.cam_k3 * t6 + params.cam_k4 * t8);
      const float s = th_d / r;
      xd = s * x;
      yd = s * y;
    }
  }
  return float2(fx * xd + cx, fy * yd + cy);
}

static inline float2 s6_undistort(constant GpuFrameParams& params, float2 d_px)
{
  if (!s6_has_distortion(params)) {
    return d_px;
  }
  const float fx = params.cam_fx;
  const float fy = params.cam_fy;
  const float cx = params.cam_cx;
  const float cy = params.cam_cy;
  const float xd = (d_px.x - cx) / fx;
  const float yd = (d_px.y - cy) / fy;

  if (params.distortion_model == GPU_APRILTAG_DISTORTION_KANNALA_BRANDT) {
    const float rd = sqrt(xd * xd + yd * yd);
    if (rd < 1e-6f) return d_px;
    float th = min(rd, 1.45f);
    for (int iter = 0; iter < 6; ++iter) {
      float t2 = th * th;
      float t4 = t2 * t2;
      float t6 = t4 * t2;
      float t8 = t4 * t4;
      float f  = th * (1.0f + params.cam_k1 * t2 + params.cam_k2 * t4 +
                       params.cam_k3 * t6 + params.cam_k4 * t8) - rd;
      float df = 1.0f + 3.0f * params.cam_k1 * t2 + 5.0f * params.cam_k2 * t4 +
                 7.0f * params.cam_k3 * t6 + 9.0f * params.cam_k4 * t8;
      float dt = f / max(fabs(df), 1e-5f);
      th = clamp(th - dt, 0.0f, 1.52f);
      if (fabs(dt) < 1e-6f) break;
    }
    float scale = tan(th) / rd;
    return float2(fx * (xd * scale) + cx, fy * (yd * scale) + cy);
  }

  float x = xd;
  float y = yd;
  for (int iter = 0; iter < 6; ++iter) {
    float r2 = x * x + y * y;
    float r4 = r2 * r2;
    float r6 = r4 * r2;
    float num = 1.0f + params.cam_k1 * r2 + params.cam_k2 * r4 + params.cam_k3 * r6;
    float den = 1.0f + params.cam_k4 * r2 + params.cam_k5 * r4 + params.cam_k6 * r6;
    if (fabs(den) < 1e-6f) break;
    float inv_den = 1.0f / den;
    float K = num * inv_den;
    float dnum = params.cam_k1 + 2.0f * params.cam_k2 * r2 + 3.0f * params.cam_k3 * r4;
    float dden = params.cam_k4 + 2.0f * params.cam_k5 * r2 + 3.0f * params.cam_k6 * r4;
    float dK_dr2 = (dnum * den - num * dden) * (inv_den * inv_den);
    float xy = x * y;
    float fx_v = x * K + 2.0f * params.cam_p1 * xy + params.cam_p2 * (r2 + 2.0f * x * x) - xd;
    float fy_v = y * K + params.cam_p1 * (r2 + 2.0f * y * y) + 2.0f * params.cam_p2 * xy - yd;
    float j00 = K + 2.0f * x * x * dK_dr2 + 2.0f * params.cam_p1 * y + 6.0f * params.cam_p2 * x;
    float j01 =     2.0f * xy    * dK_dr2 + 2.0f * params.cam_p1 * x + 2.0f * params.cam_p2 * y;
    float j11 = K + 2.0f * y * y * dK_dr2 + 6.0f * params.cam_p1 * y + 2.0f * params.cam_p2 * x;
    float det = j00 * j11 - j01 * j01;
    if (fabs(det) < 1e-7f) break;
    float inv_det = 1.0f / det;
    float dx = ( j11 * fx_v - j01 * fy_v) * inv_det;
    float dy = (-j01 * fx_v + j00 * fy_v) * inv_det;
    float step_sq = dx * dx + dy * dy;
    if (step_sq > 0.25f) {
      float damp = 0.5f * rsqrt(step_sq);
      dx *= damp;
      dy *= damp;
    }
    x -= dx;
    y -= dy;
    if (step_sq < 1e-12f) break;
  }
  return float2(fx * x + cx, fy * y + cy);
}

// Check whether exactly 3 error bits in diff_mask form a single 8-connected cluster in tag grid coords.
static inline bool s6_is_8connected_3bit(
    uint64_t diff_mask,
    uint nbits,
    device const int8_t* bit_x,
    device const int8_t* bit_y)
{
  int bx[3];
  int by[3];
  uint64_t m = diff_mask;
  for (uint k = 0u; k < 3u; ++k) {
    if (m == 0ull) return false;
    uint pos = uint(ctz(m));
    m &= (m - 1ull);
    if (pos >= nbits) return false;
    uint b = nbits - 1u - pos;
    bx[k] = int(bit_x[b]);
    by[k] = int(bit_y[b]);
  }
  int adj = 0;
  if (abs(bx[0] - bx[1]) <= 1 && abs(by[0] - by[1]) <= 1) adj++;
  if (abs(bx[0] - bx[2]) <= 1 && abs(by[0] - by[2]) <= 1) adj++;
  if (abs(bx[1] - bx[2]) <= 1 && abs(by[1] - by[2]) <= 1) adj++;
  return adj >= 2;
}

// Rotate packed codeword by 90 degrees using GpuTagFamilyDesc::rot90_perm[].
// Bit i = 0 is MSB (bit pos nbits - 1), i = nbits - 1 is LSB (bit pos 0).
// Contract (docs/kernel_abi.md §4.3): new_bit[i] = old_bit[rot90_perm[i]].
// Also used by stage_sparse_megakernel.metal in the shared Safe MSL library.
static inline uint64_t s6_apply_rot90(
    uint64_t code,
    uint nbits,
    device const uint8_t* perm)
{
  uint64_t out = 0ull;
  for (uint i = 0u; i < nbits; ++i) {
    uint src_idx = uint(perm[i]);
    uint64_t bit = (code >> (nbits - 1u - src_idx)) & 1ull;
    out |= (bit << (nbits - 1u - i));
  }
  return out;
}

// ===========================================================================
// Stage 6a: Decode Candidate Quads (64 threads = 2 SIMD groups per quad)
// ===========================================================================
kernel void decode_candidate_quads(
    constant GpuFrameParams&          params          [[buffer(0)]],
    device const uint8_t*             full_gray       [[buffer(1)]],
    device const GpuCandidateQuad*    candidate_quads [[buffer(2)]],
    device const GpuTagFamilyDesc*    family_descs    [[buffer(3)]],
    device const uint64_t*            family_codes    [[buffer(4)]],
    device GpuTagDetection*           detections      [[buffer(5)]],
    device GpuPipelineCounters*       counters        [[buffer(6)]],
    uint                              tg_id           [[threadgroup_position_in_grid]],
    uint                              lid             [[thread_index_in_threadgroup]],
    uint                              simd_gid        [[simdgroup_index_in_threadgroup]],
    uint                              simd_lane       [[thread_index_in_simdgroup]])
{
  uint quad_count = min(counters->candidate_quad_count, params.max_quads);
  if (tg_id >= quad_count) {
    return;
  }

  threadgroup float    s_H[9];
  threadgroup float    s_H_sample[9];
  threadgroup float2   s_quad_pts[4];
  threadgroup float3   s_quad_cov[4];
  threadgroup uint     s_quad_has_cov;
  threadgroup uint     s_quad_ok;
  threadgroup uint     s_quad_reversed;
  threadgroup float    s_gm[2][18];      // 2 SIMD groups x (9 white + 9 black)
  threadgroup float    s_white_C[3];
  threadgroup float    s_black_C[3];
  threadgroup uint     s_gm_ok[2];
  threadgroup float    s_grid[S6_MAX_GRID_CELLS];
  threadgroup float    s_llr_rot[4][64]; // normalized soft bit LLRs for all 4 rotations
  threadgroup uint     s_rot_lo[4][2];
  threadgroup uint     s_rot_hi[4][2];
  threadgroup float    s_scores[2][4];   // [simd_gid][ws, wc, bs, bc]
  threadgroup float    s_margin;
  threadgroup uint     s_fam_continue;
  threadgroup float    s_sg_best_soft[2];
  threadgroup uint     s_sg_best_meta[2];

  const bool use_dist = s6_has_distortion(params);

  // Step 6a: Thread 0 loads quad corners & covariances, ensures positive y-down orientation
  // (matching quad_update_homographies), and computes exact FP32 homography H (and undistorted
  // sampling homography s_H_sample when lens distortion is enabled).
  if (lid == 0u) {
    GpuCandidateQuad q = candidate_quads[tg_id];
    float2 p0 = float2(q.corners[0], q.corners[1]);
    float2 p1 = float2(q.corners[2], q.corners[3]);
    float2 p2 = float2(q.corners[4], q.corners[5]);
    float2 p3 = float2(q.corners[6], q.corners[7]);

    float3 c0 = float3(q.corner_cov[0], q.corner_cov[1], q.corner_cov[2]);
    float3 c1 = float3(q.corner_cov[3], q.corner_cov[4], q.corner_cov[5]);
    float3 c2 = float3(q.corner_cov[6], q.corner_cov[7], q.corner_cov[8]);
    float3 c3 = float3(q.corner_cov[9], q.corner_cov[10], q.corner_cov[11]);

    float double_area = s6_cross2(p0, p1) + s6_cross2(p1, p2) +
                        s6_cross2(p2, p3) + s6_cross2(p3, p0);
    // Ensure orientation-preserving map from canonical [-1, 1]^2 (double_area > 0).
    if (double_area < 0.0f) {
      float2 t0 = p0; p0 = p3; p3 = t0;
      float2 t1 = p1; p1 = p2; p2 = t1;
      float3 tc0 = c0; c0 = c3; c3 = tc0;
      float3 tc1 = c1; c1 = c2; c2 = tc1;
    }

    s_quad_pts[0] = p0; s_quad_pts[1] = p1; s_quad_pts[2] = p2; s_quad_pts[3] = p3;
    s_quad_cov[0] = c0; s_quad_cov[1] = c1; s_quad_cov[2] = c2; s_quad_cov[3] = c3;
    s_quad_has_cov = ((q.flags & GPU_APRILTAG_FLAG_HAS_CORNER_COV) != 0u) ? 1u : 0u;
    s_quad_reversed = (q.flags & GPU_APRILTAG_FLAG_REVERSED_BORDER) != 0u ? 1u : 0u;

    bool ok = (fabs(double_area) >= 1.0f) && s6_compute_homography(p0, p1, p2, p3, s_H);
    if (ok) {
      if (use_dist) {
        float2 u0 = s6_undistort(params, p0);
        float2 u1 = s6_undistort(params, p1);
        float2 u2 = s6_undistort(params, p2);
        float2 u3 = s6_undistort(params, p3);
        if (!s6_compute_homography(u0, u1, u2, u3, s_H_sample)) {
          for (uint k = 0u; k < 9u; ++k) s_H_sample[k] = s_H[k];
        }
      } else {
        for (uint k = 0u; k < 9u; ++k) s_H_sample[k] = s_H[k];
      }
    }
    s_quad_ok = ok ? 1u : 0u;
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (s_quad_ok == 0u) {
    return;
  }

  uint num_fams = min(params.num_families, GPU_APRILTAG_MAX_FAMILIES);
  for (uint fidx = 0u; fidx < num_fams; ++fidx) {
    uint fam_rev = family_descs[fidx].reversed_border != 0u ? 1u : 0u;
    if (fam_rev != s_quad_reversed) {
      continue;
    }

    uint wb     = family_descs[fidx].width_at_border;
    uint tw     = family_descs[fidx].total_width;
    uint nbits  = family_descs[fidx].nbits;
    uint ncodes = family_descs[fidx].ncodes;
    if (wb == 0u || nbits == 0u || nbits > GPU_APRILTAG_MAX_TAG_BITS || ncodes == 0u) {
      continue;
    }

    // -----------------------------------------------------------------------
    // Step 6b: Border illumination model (white_model & black_model)
    // Exact AprilTag 3 8-line border pattern, parallelized across 64 threads.
    // -----------------------------------------------------------------------
    float wa00 = 0.0f, wa01 = 0.0f, wa02 = 0.0f, wa11 = 0.0f, wa12 = 0.0f, wa22 = 0.0f;
    float wb0  = 0.0f, wb1  = 0.0f, wb2  = 0.0f;
    float ba00 = 0.0f, ba01 = 0.0f, ba02 = 0.0f, ba11 = 0.0f, ba12 = 0.0f, ba22 = 0.0f;
    float bb0  = 0.0f, bb1  = 0.0f, bb2  = 0.0f;

    float fwb = float(wb);
    float inv_wb = 1.0f / fwb;
    uint total_border_samples = 8u * wb;

    for (uint s = lid; s < total_border_samples; s += 64u) {
      uint pat = s / wb;
      uint i   = s - pat * wb;
      float fi = float(i);
      float bx = 0.0f;
      float by = 0.0f;
      bool is_white = false;

      switch (pat) {
        case 0u: bx = -0.5f;       by = 0.5f + fi;  is_white = true;  break; // left white col
        case 1u: bx =  0.5f;       by = 0.5f + fi;  is_white = false; break; // left black col
        case 2u: bx = fwb + 0.5f;  by = 0.5f + fi;  is_white = true;  break; // right white col
        case 3u: bx = fwb - 0.5f;  by = 0.5f + fi;  is_white = false; break; // right black col
        case 4u: bx = 0.5f + fi;   by = -0.5f;      is_white = true;  break; // top white row
        case 5u: bx = 0.5f + fi;   by =  0.5f;      is_white = false; break; // top black row
        case 6u: bx = 0.5f + fi;   by = fwb + 0.5f; is_white = true;  break; // bottom white row
        default: bx = 0.5f + fi;   by = fwb - 0.5f; is_white = false; break; // bottom black row
      }

      float tagx = (2.0f * bx - fwb) * inv_wb;
      float tagy = (2.0f * by - fwb) * inv_wb;
      float2 img_p = s6_project(s_H_sample, tagx, tagy);
      if (use_dist) {
        img_p = s6_distort(params, img_p);
      }

      // Bilinear interpolation for border graymodel sampling (eliminates nearest-neighbor aliasing).
      float v = s6_sample_bilinear(
          full_gray, params.full_width, params.full_height, params.full_stride, img_p.x, img_p.y);
      if (v < 0.0f) {
        continue;
      }

      if (is_white) {
        wa00 += tagx * tagx;
        wa01 += tagx * tagy;
        wa02 += tagx;
        wa11 += tagy * tagy;
        wa12 += tagy;
        wa22 += 1.0f;
        wb0  += tagx * v;
        wb1  += tagy * v;
        wb2  += v;
      } else {
        ba00 += tagx * tagx;
        ba01 += tagx * tagy;
        ba02 += tagx;
        ba11 += tagy * tagy;
        ba12 += tagy;
        ba22 += 1.0f;
        bb0  += tagx * v;
        bb1  += tagy * v;
        bb2  += v;
      }
    }

    // Reduce 18 normal-equation accumulators within each 32-thread SIMD group.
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

    // Clear sharpening grid in parallel while waiting for graymodel barrier.
    uint grid_cells = min(tw * tw, S6_MAX_GRID_CELLS);
    for (uint cidx = lid; cidx < grid_cells; cidx += 64u) {
      s_grid[cidx] = 0.0f;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Thread 0 solves white_model, Thread 1 solves black_model in parallel.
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

    // Check graymodel validity and border polarity at tag center (0, 0).
    bool polarity_ok = (s_gm_ok[0] != 0u && s_gm_ok[1] != 0u) &&
                       (((s_white_C[2] - s_black_C[2]) < 0.0f) == (fam_rev != 0u));
    if (!polarity_ok) {
      continue;
    }

    // -----------------------------------------------------------------------
    // Step 6c: Payload bit sampling, optional Laplacian sharpening & margin
    // -----------------------------------------------------------------------
    int min_coord = (int(wb) - int(tw)) / 2;
    bool use_grid = (tw > 0u && tw <= S6_MAX_GRID_WIDTH);
    int gx = -1;
    int gy = -1;
    float my_raw_val = 0.0f;
    float my_contrast = 4.0f;

    if (lid < nbits) {
      int bitx = int(family_descs[fidx].bit_x[lid]);
      int bity = int(family_descs[fidx].bit_y[lid]);
      float tagx = (2.0f * (float(bitx) + 0.5f) - fwb) * inv_wb;
      float tagy = (2.0f * (float(bity) + 0.5f) - fwb) * inv_wb;

      float2 img_p = s6_project(s_H_sample, tagx, tagy);
      if (use_dist) {
        img_p = s6_distort(params, img_p);
      }
      float v = s6_sample_bilinear(
          full_gray, params.full_width, params.full_height, params.full_stride, img_p.x, img_p.y);

      if (v >= 0.0f) {
        float wv = s_white_C[0] * tagx + s_white_C[1] * tagy + s_white_C[2];
        float bv = s_black_C[0] * tagx + s_black_C[1] * tagy + s_black_C[2];
        float thresh = 0.5f * (wv + bv);
        my_raw_val = v - thresh;
        my_contrast = max(fabs(wv - bv), 4.0f);
      }

      gx = bitx - min_coord;
      gy = bity - min_coord;
      if (use_grid && gx >= 0 && gy >= 0 && gx < int(tw) && gy < int(tw)) {
        s_grid[uint(gy) * tw + uint(gx)] = my_raw_val;
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint64_t my_bit = 0ull;
    float ws = 0.0f, wc = 0.0f, bs = 0.0f, bc = 0.0f;

    if (lid < nbits) {
      float val = my_raw_val;
      if (use_grid && params.decode_sharpening != 0.0f &&
          gx >= 0 && gy >= 0 && gx < int(tw) && gy < int(tw)) {
        float center = s_grid[uint(gy) * tw + uint(gx)];
        float lap = 4.0f * center;
        if (gx > 0)           lap -= s_grid[uint(gy) * tw + uint(gx - 1)];
        if (gx + 1 < int(tw)) lap -= s_grid[uint(gy) * tw + uint(gx + 1)];
        if (gy > 0)           lap -= s_grid[uint(gy - 1) * tw + uint(gx)];
        if (gy + 1 < int(tw)) lap -= s_grid[uint(gy + 1) * tw + uint(gx)];
        val = center + params.decode_sharpening * lap;
      }

      // Normalized soft bit LLR in [-1, +1]: (2*y - (w + b)) / max(|w - b|, eps)
      s_llr_rot[0][lid] = clamp((2.0f * val) / my_contrast, -1.0f, 1.0f);

      if (val > 0.0f) {
        my_bit = 1ull << (nbits - 1u - lid);
        ws = val;
        wc = 1.0f;
      } else {
        bs = -val;
        bc = 1.0f;
      }
    }

    uint lo = simd_or(uint(my_bit & 0xFFFFFFFFull));
    uint hi = simd_or(uint(my_bit >> 32));
    ws = simd_sum(ws);
    wc = simd_sum(wc);
    bs = simd_sum(bs);
    bc = simd_sum(bc);

    if (simd_lane == 0u) {
      s_rot_lo[0][simd_gid] = lo;
      s_rot_hi[0][simd_gid] = hi;
      s_scores[simd_gid][0] = ws;
      s_scores[simd_gid][1] = wc;
      s_scores[simd_gid][2] = bs;
      s_scores[simd_gid][3] = bc;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Gate on min_decision_margin BEFORE computing the 3 rotated LLR/codeword passes
    // so non-tag clutter quads skip 3 barriers and all permutation loads immediately.
    if (lid == 0u) {
      float tot_ws = s_scores[0][0] + s_scores[1][0];
      float tot_wc = s_scores[0][1] + s_scores[1][1] + 1.0f;
      float tot_bs = s_scores[0][2] + s_scores[1][2];
      float tot_bc = s_scores[0][3] + s_scores[1][3] + 1.0f;
      float margin = min(tot_ws / tot_wc, tot_bs / tot_bc);
      s_margin = margin;
      float min_margin = max(0.0f, params.min_decision_margin);
      s_fam_continue = (margin >= min_margin) ? 1u : 0u;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (s_fam_continue == 0u) {
      continue;
    }

    // Parallel computation of rotated soft LLR vectors and bit-packed codewords
    // for rotations 1, 2, 3 (caches rot90_perm[lid] once per thread; eliminates
    // 3 serial s6_apply_rot90 loops in Thread 0).
    const uint p1 = (lid < nbits) ? uint(family_descs[fidx].rot90_perm[lid]) : 0u;
    const uint64_t bit_mask = (lid < nbits) ? (1ull << (nbits - 1u - lid)) : 0ull;

    for (uint r = 1u; r < 4u; ++r) {
      uint64_t rb = 0ull;
      if (lid < nbits) {
        float vr = s_llr_rot[r - 1u][p1];
        s_llr_rot[r][lid] = vr;
        if (vr > 0.0f) {
          rb = bit_mask;
        }
      }
      uint rlo = simd_or(uint(rb & 0xFFFFFFFFull));
      uint rhi = simd_or(uint(rb >> 32));
      if (simd_lane == 0u) {
        s_rot_lo[r][simd_gid] = rlo;
        s_rot_hi[r][simd_gid] = rhi;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // -----------------------------------------------------------------------
    // Step 6d: 2-Stage Soft-Decision LLR Decode + 8-Connected 3-Bit Occlusion Gate
    //   Stage 1: Fast bit-packed uint64_t Hamming scan shortlists h <= shortlist_h.
    //   Stage 2: Normalized soft LLR correlation ranks shortlisted codewords and
    //            applies the 8-connected 3-bit cluster gate for high-distance families.
    // -----------------------------------------------------------------------
    uint fam_min_h = family_descs[fidx].min_hamming;
    uint max_corr  = (fam_min_h > 0u) ? ((fam_min_h - 1u) / 2u) : params.max_hamming;
    uint max_h     = min(params.max_hamming, max_corr);
    uint shortlist_h = max(max_h + 2u, 5u);
    if (fam_min_h > 1u) {
      shortlist_h = min(shortlist_h, fam_min_h / 2u);
    }
    shortlist_h = max(shortlist_h, max_h);
    const bool allow_3bit_cluster =
        (params.allow_contiguous_3bit != 0u) && (fam_min_h >= 11u) && (max_corr >= 3u) &&
        (s_margin >= max(30.0f, 1.8f * params.min_decision_margin));

    uint64_t rcs[4] = {
      (uint64_t(s_rot_hi[0][0] | s_rot_hi[0][1]) << 32) | uint64_t(s_rot_lo[0][0] | s_rot_lo[0][1]),
      (uint64_t(s_rot_hi[1][0] | s_rot_hi[1][1]) << 32) | uint64_t(s_rot_lo[1][0] | s_rot_lo[1][1]),
      (uint64_t(s_rot_hi[2][0] | s_rot_hi[2][1]) << 32) | uint64_t(s_rot_lo[2][0] | s_rot_lo[2][1]),
      (uint64_t(s_rot_hi[3][0] | s_rot_hi[3][1]) << 32) | uint64_t(s_rot_lo[3][0] | s_rot_lo[3][1])
    };
    uint code_base = family_descs[fidx].code_offset;

    float best_soft = -1e30f;
    uint  best_meta = 0xFFFFFFFFu;

    for (uint idx = lid; idx < ncodes; idx += 64u) {
      uint64_t ref = family_codes[code_base + idx];
      uint hs[4] = {
        uint(popcount(rcs[0] ^ ref)),
        uint(popcount(rcs[1] ^ ref)),
        uint(popcount(rcs[2] ^ ref)),
        uint(popcount(rcs[3] ^ ref))
      };

      uint h_min = min(min(hs[0], hs[1]), min(hs[2], hs[3]));
      if (h_min > shortlist_h) {
        continue;
      }

      for (uint r = 0u; r < 4u; ++r) {
        uint h = hs[r];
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
        for (uint b = 0u; b < nbits; ++b) {
          float sb = (((ref >> (nbits - 1u - b)) & 1ull) != 0ull) ? 1.0f : -1.0f;
          soft += sb * s_llr_rot[r][b];
        }
        if (is_3bit_gate && soft < 0.68f * float(nbits)) {
          continue;
        }

        uint meta = (h << 24) | (idx << 2) | r;
        if (soft > best_soft || (soft == best_soft && meta < best_meta)) {
          best_soft = soft;
          best_meta = meta;
        }
      }
    }

    float sg_max_soft = simd_max(best_soft);
    uint cand_meta = (best_meta != 0xFFFFFFFFu && best_soft == sg_max_soft) ? best_meta : 0xFFFFFFFFu;
    uint sg_best_meta = simd_min(cand_meta);
    if (simd_lane == 0u) {
      s_sg_best_soft[simd_gid] = (sg_best_meta != 0xFFFFFFFFu) ? sg_max_soft : -1e30f;
      s_sg_best_meta[simd_gid] = sg_best_meta;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // -----------------------------------------------------------------------
    // Step 6e: Canonical homography, CCW corners, rotated covariances & append
    // -----------------------------------------------------------------------
    if (lid == 0u) {
      uint best = 0xFFFFFFFFu;
      if (s_sg_best_meta[0] != 0xFFFFFFFFu || s_sg_best_meta[1] != 0xFFFFFFFFu) {
        if (s_sg_best_soft[0] > s_sg_best_soft[1]) {
          best = s_sg_best_meta[0];
        } else if (s_sg_best_soft[1] > s_sg_best_soft[0]) {
          best = s_sg_best_meta[1];
        } else {
          best = min(s_sg_best_meta[0], s_sg_best_meta[1]);
        }
      }
      if (best != 0xFFFFFFFFu) {
        uint best_h   = best >> 24;
        uint best_id  = (best >> 2) & 0x3FFFFFu;
        uint best_rot = best & 3u;

        // Exact integer cosine/sine for theta = best_rot * (pi / 2):
        //   R = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        //   H_det = s_H * R
        float c_rot = (best_rot == 0u) ? 1.0f : ((best_rot == 2u) ? -1.0f : 0.0f);
        float s_rot = (best_rot == 1u) ? 1.0f : ((best_rot == 3u) ? -1.0f : 0.0f);

        float H_det[9];
        H_det[0] = c_rot * s_H[0] + s_rot * s_H[1];
        H_det[1] = -s_rot * s_H[0] + c_rot * s_H[1];
        H_det[2] = s_H[2];

        H_det[3] = c_rot * s_H[3] + s_rot * s_H[4];
        H_det[4] = -s_rot * s_H[3] + c_rot * s_H[4];
        H_det[5] = s_H[5];

        H_det[6] = c_rot * s_H[6] + s_rot * s_H[7];
        H_det[7] = -s_rot * s_H[6] + c_rot * s_H[7];
        H_det[8] = s_H[8]; // 1.0f

        float2 center;
        float2 c0, c1, c2, c3;
        if (use_dist) {
          // Exact distorted corners matching canonical CCW order and distorted center.
          c0 = s_quad_pts[(3u + best_rot - 0u) & 3u];
          c1 = s_quad_pts[(3u + best_rot - 1u) & 3u];
          c2 = s_quad_pts[(3u + best_rot - 2u) & 3u];
          c3 = s_quad_pts[(3u + best_rot - 3u) & 3u];
          center = s6_distort(params, s6_project(s_H_sample, 0.0f, 0.0f));
        } else {
          center = s6_project_priv(H_det,  0.0f,  0.0f);
          // Official AprilTag 3 CCW corner ordering (apriltag.c L1002-1012):
          //   p[0] = H(-1, +1) [BL], p[1] = H(+1, +1) [BR],
          //   p[2] = H(+1, -1) [TR], p[3] = H(-1, -1) [TL]
          c0 = s6_project_priv(H_det, -1.0f,  1.0f);
          c1 = s6_project_priv(H_det,  1.0f,  1.0f);
          c2 = s6_project_priv(H_det,  1.0f, -1.0f);
          c3 = s6_project_priv(H_det, -1.0f, -1.0f);
        }

        device atomic_uint* raw_cnt_ptr =
            reinterpret_cast<device atomic_uint*>(&counters->raw_detection_count);
        uint slot = atomic_fetch_add_explicit(raw_cnt_ptr, 1u, memory_order_relaxed);
        if (slot < params.max_detections) {
          GpuTagDetection det;
          det.tag_id          = int32_t(best_id);
          det.family_id       = family_descs[fidx].family_id;
          det.hamming         = best_h;
          det.rotation        = best_rot;
          det.decision_margin = s_margin;
          det.goodness        = 0.0f;
          det.center[0]       = center.x;
          det.center[1]       = center.y;
          det.corners[0]      = c0.x; det.corners[1] = c0.y;
          det.corners[2]      = c1.x; det.corners[3] = c1.y;
          det.corners[4]      = c2.x; det.corners[5] = c2.y;
          det.corners[6]      = c3.x; det.corners[7] = c3.y;
          for (uint k = 0u; k < 9u; ++k) {
            det.homography[k] = H_det[k];
          }
          det.valid     = 1u;
          det.cov_valid = s_quad_has_cov;
          det._pad0     = 0u;
          if (s_quad_has_cov != 0u) {
            for (uint k = 0u; k < 4u; ++k) {
              uint src = (3u + best_rot - k) & 3u;
              float3 cv = s_quad_cov[src];
              det.corner_cov[3u * k + 0u] = cv.x;
              det.corner_cov[3u * k + 1u] = cv.y;
              det.corner_cov[3u * k + 2u] = cv.z;
            }
          } else {
            for (uint k = 0u; k < 12u; ++k) {
              det.corner_cov[k] = 0.0f;
            }
          }
          detections[slot] = det;
        } else {
          device atomic_uint* ovf_ptr =
              reinterpret_cast<device atomic_uint*>(&counters->overflow_flags);
          atomic_fetch_or_explicit(ovf_ptr, GPU_APRILTAG_OVERFLOW_DETECTIONS, memory_order_relaxed);
        }
      }
    }

    // Barrier before next family reuses shared buffers.
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ===========================================================================
// Stage 6b: Write Indirect Dispatch Args for Stage 7 NMS (1 thread)
// ===========================================================================
kernel void write_nms_indirect_args(
    constant GpuFrameParams&    params        [[buffer(0)]],
    device GpuPipelineCounters* counters      [[buffer(1)]],
    device GpuIndirectArgTable* indirect_args [[buffer(2)]],
    uint                        gid           [[thread_position_in_grid]])
{
  if (gid != 0u) {
    return;
  }
  uint raw_count = counters->raw_detection_count;
  if (raw_count > params.max_detections) {
    counters->raw_detection_count = params.max_detections;
    counters->overflow_flags |= GPU_APRILTAG_OVERFLOW_DETECTIONS;
    raw_count = params.max_detections;
  }
  if (raw_count == 0u) {
    counters->final_detection_count = 0u;
  }
  indirect_args->nms_tg.threadgroups_x = (raw_count > 0u) ? 1u : 0u;
  indirect_args->nms_tg.threadgroups_y = 1u;
  indirect_args->nms_tg.threadgroups_z = 1u;
  indirect_args->photometric_tg.threadgroups_x = 0u;
  indirect_args->photometric_tg.threadgroups_y = 1u;
  indirect_args->photometric_tg.threadgroups_z = 1u;
}

// ===========================================================================
// Stage 7: GPU Non-Maximum Suppression & Deduplication (1 TG of 64 threads)
// ===========================================================================

// Exact 2D Separating Axis Theorem (SAT) overlap test for two convex quads.
static inline bool s6_quads_overlap_sat(
    thread const float2* a,
    thread const float2* b)
{
  // Test all 4 edge normals of quad A and 4 edge normals of quad B.
  for (uint pass = 0u; pass < 2u; ++pass) {
    thread const float2* poly = (pass == 0u) ? a : b;
    for (uint e = 0u; e < 4u; ++e) {
      float2 edge = poly[(e + 1u) & 3u] - poly[e];
      float2 axis = float2(-edge.y, edge.x);
      if (dot(axis, axis) < 1e-8f) {
        continue;
      }
      float min_a = dot(a[0], axis), max_a = min_a;
      float min_b = dot(b[0], axis), max_b = min_b;
      for (uint k = 1u; k < 4u; ++k) {
        float pa = dot(a[k], axis);
        float pb = dot(b[k], axis);
        min_a = min(min_a, pa); max_a = max(max_a, pa);
        min_b = min(min_b, pb); max_b = max(max_b, pb);
      }
      if (max_a < min_b || max_b < min_a) {
        return false; // Separating axis found
      }
    }
  }
  return true;
}

// Strict total order: returns true iff detection A is strictly preferred over B.
// Matches AprilTag 3 prefer_smaller: lower hamming, higher decision_margin,
// then deterministic corner/index tie-break.
static inline bool s6_det_is_better(
    device const GpuTagDetection& a, uint idx_a,
    device const GpuTagDetection& b, uint idx_b)
{
  if (a.hamming != b.hamming) {
    return a.hamming < b.hamming;
  }
  if (a.decision_margin != b.decision_margin) {
    return a.decision_margin > b.decision_margin;
  }
  for (uint k = 0u; k < 8u; ++k) {
    if (a.corners[k] != b.corners[k]) {
      return a.corners[k] < b.corners[k];
    }
  }
  return idx_a < idx_b;
}

static inline float4 s6_det_bbox(device const GpuTagDetection& d)
{
  float min_x = min(min(d.corners[0], d.corners[2]), min(d.corners[4], d.corners[6]));
  float max_x = max(max(d.corners[0], d.corners[2]), max(d.corners[4], d.corners[6]));
  float min_y = min(min(d.corners[1], d.corners[3]), min(d.corners[5], d.corners[7]));
  float max_y = max(max(d.corners[1], d.corners[3]), max(d.corners[5], d.corners[7]));
  return float4(min_x, min_y, max_x, max_y);
}

static inline bool s6_dets_conflict(
    device const GpuTagDetection& a,
    float4 bbox_a,
    device const GpuTagDetection& b,
    float4 bbox_b)
{
  // Fast AABB non-overlap reject.
  if (bbox_a.z < bbox_b.x || bbox_b.z < bbox_a.x ||
      bbox_a.w < bbox_b.y || bbox_b.w < bbox_a.y) {
    return false;
  }

  float2 qa[4] = {
    float2(a.corners[0], a.corners[1]),
    float2(a.corners[2], a.corners[3]),
    float2(a.corners[4], a.corners[5]),
    float2(a.corners[6], a.corners[7])
  };
  float2 qb[4] = {
    float2(b.corners[0], b.corners[1]),
    float2(b.corners[2], b.corners[3]),
    float2(b.corners[4], b.corners[5]),
    float2(b.corners[6], b.corners[7])
  };

  // Same family & tag_id: suppress whenever convex quads overlap (matches apriltag.c).
  if (a.family_id == b.family_id && a.tag_id == b.tag_id) {
    return s6_quads_overlap_sat(qa, qb);
  }

  // Different IDs or families: only suppress if they occupy the exact same physical quad
  // (very close centers AND >50% AABB IoU) so adjacent tags in a board never conflict.
  float inter_w = max(0.0f, min(bbox_a.z, bbox_b.z) - max(bbox_a.x, bbox_b.x));
  float inter_h = max(0.0f, min(bbox_a.w, bbox_b.w) - max(bbox_a.y, bbox_b.y));
  float inter_area = inter_w * inter_h;
  float area_a = max(1e-3f, (bbox_a.z - bbox_a.x) * (bbox_a.w - bbox_a.y));
  float area_b = max(1e-3f, (bbox_b.z - bbox_b.x) * (bbox_b.w - bbox_b.y));
  float iou = inter_area / max(1e-3f, area_a + area_b - inter_area);
  if (iou <= 0.5f) {
    return false;
  }

  float2 ca = float2(a.center[0], a.center[1]);
  float2 cb = float2(b.center[0], b.center[1]);
  float size_a = min(bbox_a.z - bbox_a.x, bbox_a.w - bbox_a.y);
  float size_b = min(bbox_b.z - bbox_b.x, bbox_b.w - bbox_b.y);
  float thresh = 0.25f * min(size_a, size_b);
  float2 cd = ca - cb;
  if (dot(cd, cd) > thresh * thresh) {
    return false;
  }
  return s6_quads_overlap_sat(qa, qb);
}

kernel void nms_deduplicate_detections(
    constant GpuFrameParams&    params        [[buffer(0)]],
    device GpuTagDetection*     detections    [[buffer(1)]],
    device GpuPipelineCounters* counters      [[buffer(2)]],
    device GpuIndirectArgTable* indirect_args [[buffer(3)]],
    uint                        lid           [[thread_index_in_threadgroup]])
{
  uint n = min(min(counters->raw_detection_count, params.max_detections), S6_MAX_NMS_DETS);
  if (n == 0u) {
    if (lid == 0u) {
      counters->final_detection_count = 0u;
      indirect_args->photometric_tg.threadgroups_x = 0u;
      indirect_args->photometric_tg.threadgroups_y = 1u;
      indirect_args->photometric_tg.threadgroups_z = 1u;
    }
    return;
  }

  threadgroup uint8_t s_suppressed[S6_MAX_NMS_DETS];

  // Parallel pairwise suppression: mark detection i suppressed if any strictly
  // preferred detection j conflicts with i.
  for (uint i = lid; i < n; i += 64u) {
    device const GpuTagDetection& det_i = detections[i];
    float4 bbox_i = s6_det_bbox(det_i);
    uint8_t suppressed = (det_i.valid == 0u) ? 1u : 0u;

    if (suppressed == 0u) {
      for (uint j = 0u; j < n; ++j) {
        if (j == i) continue;
        device const GpuTagDetection& det_j = detections[j];
        if (det_j.valid == 0u) continue;
        if (!s6_det_is_better(det_j, j, det_i, i)) {
          continue;
        }
        float4 bbox_j = s6_det_bbox(det_j);
        if (s6_dets_conflict(det_i, bbox_i, det_j, bbox_j)) {
          suppressed = 1u;
          break;
        }
      }
    }
    s_suppressed[i] = suppressed;
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Race-free in-place compaction in thread 0 (dst <= i always holds).
  if (lid == 0u) {
    uint dst = 0u;
    for (uint i = 0u; i < n; ++i) {
      if (s_suppressed[i] == 0u) {
        if (dst != i) {
          detections[dst] = detections[i];
        }
        detections[dst].valid = 1u;
        dst++;
      }
    }
    for (uint i = dst; i < n; ++i) {
      detections[i].valid = 0u;
    }
    counters->final_detection_count = dst;
    indirect_args->photometric_tg.threadgroups_x =
        (params.refine_photometric_interior != 0u) ? dst : 0u;
    indirect_args->photometric_tg.threadgroups_y = 1u;
    indirect_args->photometric_tg.threadgroups_z = 1u;
  }
}
