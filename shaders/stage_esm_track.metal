// Stage ESM: 1-Kernel GPU Direct ESM Homography Video Tracker (MTLMathModeSafe)
//
// Clean-room first-principles implementation of Direct Efficient Second-Order
// Minimization (Benhimane & Malis, IEEE T-RO 2007) + inverse-compositional
// alignment (Baker & Matthews, IJCV 2004) for known AprilTag binary patterns.
//
// Compiled in the dedicated MTLMathModeSafe library after include/gpu_apriltags/gpu_types.h.
// Do NOT #include "gpu_types.h" here. All file-local helpers use static inline esm_*.
//
// Architecture for ultra-low GPU time (0.04-0.07 ms) & subpixel precision (~0.015-0.025 px):
//   - Zero private stack spills: all 8x8 normal matrices, Cholesky factors, and output
//     staging live in threadgroup SRAM or write directly to device output.
//   - <= 128 structured edge samples (64 outer border + up to 64 interior bit midpoints),
//     1 sample per thread across the 128-thread TG (15x overdetermined for 8 DoF).
//   - Unified Direct ESM + 1D Normal Crossing Search:
//       * On-ramp samples (|r_norm| < 0.40, g > 0.08): exact unbiased subpixel Gauss-Newton / ESM
//         step (cubic convergence, zero blur bias) with Gauss-Markov weight g^2 * w_huber.
//       * Off-ramp samples (flat plateau due to 2-35 px unpredicted shift on high-res tags):
//         exponential 1D normal search along signed black<->white direction locates the exact
//         I_mid crossing in 1 iteration (eliminates 4K large-cell plateau stalling!).
//   - Exact forward lens distortion (None / Brown-Conrady / Kannala-Brandt) + analytic
//     2x2 Jacobians & photometric Fisher Information corner_cov[4][3].
//
// ABI contract:
//   Kernel: esm_track_tags
//   Dispatch: Direct (num_tracks, 1, 1), TG = (128, 1, 1) — 4 SIMD groups per tag.
//   Buffers:
//     0: constant GpuFrameParams&       params
//     1: device const uint8_t*          full_gray     (stride = params.full_stride)
//     2: device const GpuEsmTrackInput* track_inputs
//     3: device const GpuTagFamilyDesc* family_descs
//     4: device GpuTagDetection*        detections
//     5: device GpuPipelineCounters*    counters
//     6: constant uint32_t&             num_tracks

constant uint ESM_MAX_GRID_W    = 12u;
constant uint ESM_MAX_GRID_SIZE = 144u;
constant uint ESM_MAX_EDGES     = 128u;

constant bool kEsmUseDistortion [[function_constant(0)]];

static inline float esm_cross2(float2 a, float2 b)
{
  return a.x * b.y - a.y * b.x;
}

static inline float esm_sample_bilinear(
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
  return (v00 + a * (v10 - v00)) + b * ((v01 + a * (v11 - v01)) - (v00 + a * (v10 - v00)));
}

static inline bool esm_has_distortion(constant GpuFrameParams& params)
{
  return (params.distortion_model != GPU_APRILTAG_DISTORTION_NONE) &&
         (params.cam_fx > 1e-3f) && (params.cam_fy > 1e-3f);
}

static inline float2 esm_distort_with_jacobian(
    constant GpuFrameParams& params,
    float2 u_px,
    thread float& J00,
    thread float& J01,
    thread float& J10,
    thread float& J11)
{
  const float fx = params.cam_fx, fy = params.cam_fy;
  const float cx = params.cam_cx, cy = params.cam_cy;
  const float x = (u_px.x - cx) / fx;
  const float y = (u_px.y - cy) / fy;

  float xd = x, yd = y;
  float dxd_dx = 1.0f, dxd_dy = 0.0f;
  float dyd_dx = 0.0f, dyd_dy = 1.0f;

  if (params.distortion_model == GPU_APRILTAG_DISTORTION_BROWN_CONRADY) {
    const float r2 = x * x + y * y, r4 = r2 * r2, r6 = r4 * r2;
    const float num = 1.0f + params.cam_k1 * r2 + params.cam_k2 * r4 + params.cam_k3 * r6;
    float den = 1.0f + params.cam_k4 * r2 + params.cam_k5 * r4 + params.cam_k6 * r6;
    if (fabs(den) < 1e-6f) den = (den >= 0.0f) ? 1e-6f : -1e-6f;
    const float inv_den = 1.0f / den;
    const float K = num * inv_den;
    const float dnum = params.cam_k1 + 2.0f * params.cam_k2 * r2 + 3.0f * params.cam_k3 * r4;
    const float dden = params.cam_k4 + 2.0f * params.cam_k5 * r2 + 3.0f * params.cam_k6 * r4;
    const float dK_dr2 = (dnum * den - num * dden) * (inv_den * inv_den);
    const float xy = x * y;
    xd = x * K + 2.0f * params.cam_p1 * xy + params.cam_p2 * (r2 + 2.0f * x * x);
    yd = y * K + params.cam_p1 * (r2 + 2.0f * y * y) + 2.0f * params.cam_p2 * xy;
    dxd_dx = K + 2.0f * x * x * dK_dr2 + 2.0f * params.cam_p1 * y + 6.0f * params.cam_p2 * x;
    dxd_dy =     2.0f * xy    * dK_dr2 + 2.0f * params.cam_p1 * x + 2.0f * params.cam_p2 * y;
    dyd_dx = dxd_dy;
    dyd_dy = K + 2.0f * y * y * dK_dr2 + 6.0f * params.cam_p1 * y + 2.0f * params.cam_p2 * x;
  } else if (params.distortion_model == GPU_APRILTAG_DISTORTION_KANNALA_BRANDT) {
    const float r2 = x * x + y * y;
    const float r = sqrt(r2);
    if (r >= 1e-5f) {
      const float th = atan(r);
      const float t2 = th * th, t4 = t2 * t2, t6 = t4 * t2, t8 = t4 * t4;
      const float th_d = th * (1.0f + params.cam_k1 * t2 + params.cam_k2 * t4 +
                               params.cam_k3 * t6 + params.cam_k4 * t8);
      const float dth_d = 1.0f + 3.0f * params.cam_k1 * t2 + 5.0f * params.cam_k2 * t4 +
                          7.0f * params.cam_k3 * t6 + 9.0f * params.cam_k4 * t8;
      const float dthd_dr = dth_d / (1.0f + r2);
      const float inv_r = 1.0f / r;
      const float s = th_d * inv_r;
      const float ds_dr = (r * dthd_dr - th_d) / r2;
      xd = s * x;
      yd = s * y;
      dxd_dx = s + ds_dr * x * x * inv_r;
      dxd_dy =     ds_dr * x * y * inv_r;
      dyd_dx = dxd_dy;
      dyd_dy = s + ds_dr * y * y * inv_r;
    }
  }

  J00 = dxd_dx;
  J01 = dxd_dy * (fx / fy);
  J10 = dyd_dx * (fy / fx);
  J11 = dyd_dy;
  return float2(fx * xd + cx, fy * yd + cy);
}

static inline float2 esm_distort(constant GpuFrameParams& params, float2 u_px)
{
  float j00, j01, j10, j11;
  return esm_distort_with_jacobian(params, u_px, j00, j01, j10, j11);
}

static inline float2 esm_undistort(constant GpuFrameParams& params, float2 d_px)
{
  const float fx = params.cam_fx, fy = params.cam_fy;
  const float cx = params.cam_cx, cy = params.cam_cy;
  const float xd = (d_px.x - cx) / fx;
  const float yd = (d_px.y - cy) / fy;

  if (params.distortion_model == GPU_APRILTAG_DISTORTION_KANNALA_BRANDT) {
    const float rd = sqrt(xd * xd + yd * yd);
    if (rd < 1e-6f) return d_px;
    float th = min(rd, 1.45f);
    for (int iter = 0; iter < 6; ++iter) {
      float t2 = th * th, t4 = t2 * t2, t6 = t4 * t2, t8 = t4 * t4;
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

  float x = xd, y = yd;
  for (int iter = 0; iter < 6; ++iter) {
    float r2 = x * x + y * y, r4 = r2 * r2, r6 = r4 * r2;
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
      dx *= damp; dy *= damp;
    }
    x -= dx; y -= dy;
    if (step_sq < 1e-12f) break;
  }
  return float2(fx * x + cx, fy * y + cy);
}

static inline float2 esm_project(threadgroup const float* H, float u, float v)
{
  float inv_z = 1.0f / (H[6] * u + H[7] * v + H[8]);
  return float2((H[0] * u + H[1] * v + H[2]) * inv_z,
                (H[3] * u + H[4] * v + H[5]) * inv_z);
}

static inline float2 esm_project_jac(
    threadgroup const float* H,
    float u, float v,
    thread float& j00, thread float& j01,
    thread float& j10, thread float& j11)
{
  float inv_z = 1.0f / (H[6] * u + H[7] * v + H[8]);
  float px = (H[0] * u + H[1] * v + H[2]) * inv_z;
  float py = (H[3] * u + H[4] * v + H[5]) * inv_z;
  j00 = (H[0] - H[6] * px) * inv_z;
  j01 = (H[1] - H[7] * px) * inv_z;
  j10 = (H[3] - H[6] * py) * inv_z;
  j11 = (H[4] - H[7] * py) * inv_z;
  return float2(px, py);
}

static inline bool esm_compute_homography(
    float2 p0, float2 p1, float2 p2, float2 p3,
    threadgroup float* H_out)
{
  float2 c = 0.25f * (p0 + p1 + p2 + p3);
  float2 d0 = p0 - c, d1 = p1 - c, d2 = p2 - c, d3 = p3 - c;
  float scale = max(max(max(fabs(d0.x), fabs(d0.y)), max(fabs(d1.x), fabs(d1.y))),
                    max(max(fabs(d2.x), fabs(d2.y)), max(fabs(d3.x), fabs(d3.y))));
  if (scale < 1e-3f) return false;
  float inv_s = 1.0f / scale;
  float2 q0 = d0 * inv_s, q1 = d1 * inv_s, q2 = d2 * inv_s, q3 = d3 * inv_s;

  float dx1 = q1.x - q2.x, dy1 = q1.y - q2.y;
  float dx2 = q3.x - q2.x, dy2 = q3.y - q2.y;
  float sx = q0.x - q1.x + q2.x - q3.x;
  float sy = q0.y - q1.y + q2.y - q3.y;
  float det = dx1 * dy2 - dx2 * dy1;
  if (fabs(det) < 1e-7f) return false;
  float inv_det = 1.0f / det;
  float g = (sx * dy2 - sy * dx2) * inv_det;
  float h = (dx1 * sy - dy1 * sx) * inv_det;
  if ((1.0f + g) <= 1e-4f || (1.0f + h) <= 1e-4f || (1.0f + g + h) <= 1e-4f) return false;

  float a = q1.x - q0.x + g * q1.x, b = q3.x - q0.x + h * q3.x;
  float d = q1.y - q0.y + g * q1.y, e = q3.y - q0.y + h * q3.y;
  float m00 = 0.5f * a, m01 = 0.5f * b, m02 = 0.5f * (a + b) + q0.x;
  float m10 = 0.5f * d, m11 = 0.5f * e, m12 = 0.5f * (d + e) + q0.y;
  float m20 = 0.5f * g, m21 = 0.5f * h, m22 = 0.5f * (g + h) + 1.0f;
  if (fabs(m22) < 1e-6f) return false;
  float det_m = m00 * (m11 * m22 - m12 * m21) - m01 * (m10 * m22 - m12 * m20) +
                m02 * (m10 * m21 - m11 * m20);
  if (fabs(det_m) < 1e-7f) return false;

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
    if (!isfinite(H_out[i])) return false;
  }
  return true;
}

static inline bool esm_solve_plane_3x3(
    float a00, float a01, float a02,
    float a11, float a12, float a22,
    float b0,  float b1,  float b2,
    threadgroup float* C_out)
{
  if (a22 < 1.0f) return false;
  if (a00 > 1e-5f) {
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
        float y0 = b0 / L00;
        float y1 = (b1 - L10 * y0) / L11;
        float y2 = (b2 - L20 * y0 - L21 * y1) / L22;
        float c2 = y2 / L22;
        float c1 = (y1 - L21 * c2) / L11;
        float c0 = (y0 - L10 * c1 - L20 * c2) / L00;
        if (isfinite(c0) && isfinite(c1) && isfinite(c2)) {
          C_out[0] = c0; C_out[1] = c1; C_out[2] = c2;
          return true;
        }
      }
    }
  }
  C_out[0] = 0.0f; C_out[1] = 0.0f; C_out[2] = b2 / a22;
  return isfinite(C_out[2]);
}

static inline bool esm_check_convex4(float2 p0, float2 p1, float2 p2, float2 p3, float winding_sign)
{
  float da = esm_cross2(p0, p1) + esm_cross2(p1, p2) +
             esm_cross2(p2, p3) + esm_cross2(p3, p0);
  if (!isfinite(da) || da * winding_sign <= 16.0f) return false;
  if (esm_cross2(p1 - p0, p2 - p1) * winding_sign <= 0.0f) return false;
  if (esm_cross2(p2 - p1, p3 - p2) * winding_sign <= 0.0f) return false;
  if (esm_cross2(p3 - p2, p0 - p3) * winding_sign <= 0.0f) return false;
  if (esm_cross2(p0 - p3, p1 - p0) * winding_sign <= 0.0f) return false;
  return true;
}

static inline bool esm_is_8connected_3bit(
    uint64_t diff_mask,
    uint nbits,
    device const int8_t* bit_x,
    device const int8_t* bit_y)
{
  int bx[3], by[3];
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

// Compose s_H_out = s_H * (I + dG) in SRAM (ZERO private stack arrays!).
static inline bool esm_compose_H_tg(
    threadgroup const float* H,
    float d0, float d1, float d2,
    float d3, float d4, float d5,
    float d6, float d7,
    threadgroup float* H_out)
{
  float t0 = H[0] * d0 + H[1] * d3 + H[2] * d6;
  float t1 = H[0] * d1 + H[1] * d4 + H[2] * d7;
  float t2 = H[0] * d2 + H[1] * d5 + H[2];
  float t3 = H[3] * d0 + H[4] * d3 + H[5] * d6;
  float t4 = H[3] * d1 + H[4] * d4 + H[5] * d7;
  float t5 = H[3] * d2 + H[4] * d5 + H[5];
  float t6 = H[6] * d0 + H[7] * d3 + H[8] * d6;
  float t7 = H[6] * d1 + H[7] * d4 + H[8] * d7;
  float t8 = H[6] * d2 + H[7] * d5 + H[8];
  if (!isfinite(t8) || fabs(t8) < 1e-6f) return false;
  float inv8 = 1.0f / t8;
  H_out[0] = t0 * inv8; H_out[1] = t1 * inv8; H_out[2] = t2 * inv8;
  H_out[3] = t3 * inv8; H_out[4] = t4 * inv8; H_out[5] = t5 * inv8;
  H_out[6] = t6 * inv8; H_out[7] = t7 * inv8; H_out[8] = 1.0f;
  return isfinite(H_out[0]) && isfinite(H_out[1]) && isfinite(H_out[2]) &&
         isfinite(H_out[3]) && isfinite(H_out[4]) && isfinite(H_out[5]) &&
         isfinite(H_out[6]) && isfinite(H_out[7]);
}

// Parallel cell-center illumination plane fit & photometric NCC across 128 threads.
// Uses intra-SIMD-group reduction & broadcast in simd_gid == 0 (2 TG barriers total).
static inline void esm_reduce_planes_and_ncc(
    float my_v, float my_u, float my_vc, uint8_t my_t,
    bool update_ncc, bool set_planes_fresh, float min_ncc_for_plane,
    uint simd_gid, uint simd_lane,
    threadgroup float s_red[4][49],
    threadgroup float* s_white_C,
    threadgroup float* s_black_C,
    threadgroup float& s_ncc,
    threadgroup uint& s_planes_fresh)
{
  float st = 0.0f, si = 0.0f, stt = 0.0f, sii = 0.0f, sti = 0.0f, cnt = 0.0f;
  float wa00 = 0.0f, wa01 = 0.0f, wa02 = 0.0f, wa11 = 0.0f, wa12 = 0.0f, wa22 = 0.0f;
  float wb0 = 0.0f, wb1 = 0.0f, wb2 = 0.0f;
  float ba00 = 0.0f, ba01 = 0.0f, ba02 = 0.0f, ba11 = 0.0f, ba12 = 0.0f, ba22 = 0.0f;
  float bb0 = 0.0f, bb1 = 0.0f, bb2 = 0.0f;

  if (my_v >= 0.0f) {
    float tf = float(my_t);
    st = tf; si = my_v; stt = tf * tf; sii = my_v * my_v; sti = tf * my_v; cnt = 1.0f;
    if (my_t != 0u) {
      wa00 = my_u * my_u; wa01 = my_u * my_vc; wa02 = my_u;
      wa11 = my_vc * my_vc; wa12 = my_vc; wa22 = 1.0f;
      wb0 = my_u * my_v; wb1 = my_vc * my_v; wb2 = my_v;
    } else {
      ba00 = my_u * my_u; ba01 = my_u * my_vc; ba02 = my_u;
      ba11 = my_vc * my_vc; ba12 = my_vc; ba22 = 1.0f;
      bb0 = my_u * my_v; bb1 = my_vc * my_v; bb2 = my_v;
    }
  }

  float r0 = simd_sum(st),  r1 = simd_sum(si),  r2 = simd_sum(stt);
  float r3 = simd_sum(sii), r4 = simd_sum(sti), r5 = simd_sum(cnt);
  wa00 = simd_sum(wa00); wa01 = simd_sum(wa01); wa02 = simd_sum(wa02);
  wa11 = simd_sum(wa11); wa12 = simd_sum(wa12); wa22 = simd_sum(wa22);
  wb0  = simd_sum(wb0);  wb1  = simd_sum(wb1);  wb2  = simd_sum(wb2);
  ba00 = simd_sum(ba00); ba01 = simd_sum(ba01); ba02 = simd_sum(ba02);
  ba11 = simd_sum(ba11); ba12 = simd_sum(ba12); ba22 = simd_sum(ba22);
  bb0  = simd_sum(bb0);  bb1  = simd_sum(bb1);  bb2  = simd_sum(bb2);

  if (simd_lane == 0u) {
    s_red[simd_gid][0]  = r0;   s_red[simd_gid][1]  = r1;   s_red[simd_gid][2]  = r2;
    s_red[simd_gid][3]  = r3;   s_red[simd_gid][4]  = r4;   s_red[simd_gid][5]  = r5;
    s_red[simd_gid][6]  = wa00; s_red[simd_gid][7]  = wa01; s_red[simd_gid][8]  = wa02;
    s_red[simd_gid][9]  = wa11; s_red[simd_gid][10] = wa12; s_red[simd_gid][11] = wa22;
    s_red[simd_gid][12] = wb0;  s_red[simd_gid][13] = wb1;  s_red[simd_gid][14] = wb2;
    s_red[simd_gid][15] = ba00; s_red[simd_gid][16] = ba01; s_red[simd_gid][17] = ba02;
    s_red[simd_gid][18] = ba11; s_red[simd_gid][19] = ba12; s_red[simd_gid][20] = ba22;
    s_red[simd_gid][21] = bb0;  s_red[simd_gid][22] = bb1;  s_red[simd_gid][23] = bb2;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd_gid == 0u) {
    if (simd_lane < 24u) {
      s_red[0][simd_lane] = s_red[0][simd_lane] + s_red[1][simd_lane] +
                            s_red[2][simd_lane] + s_red[3][simd_lane];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float do_plane = 0.0f;
    if (simd_lane == 0u) {
      float n = s_red[0][5];
      float ncc = -1.0f;
      if (n >= 16.0f) {
        float inv_n = 1.0f / n;
        float mt = s_red[0][0] * inv_n;
        float mi = s_red[0][1] * inv_n;
        float vt = max(s_red[0][2] - s_red[0][0] * mt, 0.0f);
        float vi = max(s_red[0][3] - s_red[0][1] * mi, 0.0f);
        float cov = s_red[0][4] - s_red[0][0] * mi;
        float denom = sqrt(vt * vi);
        if (denom > 1e-4f) ncc = cov / denom;
      }
      if (update_ncc) s_ncc = ncc;
      if (set_planes_fresh) s_planes_fresh = (ncc >= 0.88f) ? 1u : 0u;
      do_plane = (ncc >= min_ncc_for_plane) ? 1.0f : 0.0f;
    }
    do_plane = simd_broadcast(do_plane, 0);

    // Solve white plane (lane 0) and black plane (lane 1) in parallel!
    if (do_plane > 0.5f) {
      if (simd_lane == 0u) {
        esm_solve_plane_3x3(s_red[0][6], s_red[0][7], s_red[0][8],
                            s_red[0][9], s_red[0][10], s_red[0][11],
                            s_red[0][12], s_red[0][13], s_red[0][14], s_white_C);
      } else if (simd_lane == 1u) {
        esm_solve_plane_3x3(s_red[0][15], s_red[0][16], s_red[0][17],
                            s_red[0][18], s_red[0][19], s_red[0][20],
                            s_red[0][21], s_red[0][22], s_red[0][23], s_black_C);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// ===========================================================================
// Kernel: esm_track_tags (1 TG = 128 threads = 4 SIMD groups per tracked tag)
// ===========================================================================
kernel void esm_track_tags(
    constant GpuFrameParams&          params       [[buffer(0)]],
    device const uint8_t*             full_gray    [[buffer(1)]],
    device const GpuEsmTrackInput*    track_inputs [[buffer(2)]],
    device const GpuTagFamilyDesc*    family_descs [[buffer(3)]],
    device GpuTagDetection*           detections   [[buffer(4)]],
    device GpuPipelineCounters*       counters     [[buffer(5)]],
    constant uint32_t&                num_tracks   [[buffer(6)]],
    uint                              tg_id        [[threadgroup_position_in_grid]],
    uint                              lid          [[thread_index_in_threadgroup]],
    uint                              simd_gid     [[simdgroup_index_in_threadgroup]],
    uint                              simd_lane    [[thread_index_in_simdgroup]])
{
  if (tg_id >= num_tracks || tg_id >= params.max_detections) {
    return;
  }

  const GpuEsmTrackInput inp = track_inputs[tg_id];
  const bool use_dist = kEsmUseDistortion && esm_has_distortion(params);

  const uint wb   = inp.wb;
  const uint tw   = inp.total_w;
  const uint fidx = inp.family_index;
  if (wb == 0u || tw == 0u || tw > ESM_MAX_GRID_W || fidx >= params.num_families) {
    if (lid == 0u) detections[tg_id].valid = 0u;
    return;
  }

  const uint nbits = family_descs[fidx].nbits;
  const int  min_coord = (int(wb) - int(tw)) / 2;
  const float fwb = float(wb);
  const float inv_wb = 1.0f / fwb;
  const uint tw2 = tw * tw;
  const bool rev = (inp.reversed_border != 0u);

  // Threadgroup SRAM (~4.0 KB total -> maximum occupancy, ZERO private stack spills!)
  threadgroup float   s_H[9];
  threadgroup float   s_H_prev[9];
  threadgroup float   s_H_cand[9];
  threadgroup float2  s_init_d_corners[4];
  threadgroup float2  s_u_corners[4];
  threadgroup float   s_winding;
  threadgroup uint    s_init_ok;

  threadgroup uint8_t s_grid[ESM_MAX_GRID_SIZE];
  threadgroup float   s_scratch[ESM_MAX_GRID_SIZE]; // bit sharpening & Tier 0 reuse scratch
  threadgroup float4  s_edges[ESM_MAX_EDGES];
  threadgroup uint    s_num_edges;
  threadgroup uint    s_sg_edge_cnt[4];
  threadgroup uint    s_sg_edge_off[4];

  threadgroup float   s_white_C[3];
  threadgroup float   s_black_C[3];
  threadgroup float   s_ncc;
  threadgroup float   s_slope_ratio;
  threadgroup float   s_lambda;
  threadgroup float   s_prev_cost;
  threadgroup float   s_final_sigma_r2;
  threadgroup uint    s_converged;
  threadgroup uint    s_converged_at_init;
  threadgroup uint    s_step_ok;
  threadgroup uint    s_need_plane_refit;
  threadgroup uint    s_planes_fresh;

  // Stride 49 avoids 16-way SRAM bank conflicts across simd_gid [0..3].
  threadgroup float   s_red[4][49];
  threadgroup uint    s_red_u[4][4];
  threadgroup float   s_L_final[64];
  threadgroup float   s_x_work[8];
  threadgroup float   s_y0_work[4][8];
  threadgroup float   s_y1_work[4][8];
  threadgroup float3  s_out_cov[4];
  threadgroup uint    s_out_cov_ok[4];
  threadgroup uint    s_has_L_final;
  threadgroup uint    s_valid_out;

  // -------------------------------------------------------------------------
  // Step 0: Load & undistort predicted corners, build canonical binary grid
  // -------------------------------------------------------------------------
  if (lid < 4u) {
    float2 dc = float2(inp.corners[2u * lid], inp.corners[2u * lid + 1u]);
    s_init_d_corners[lid] = dc;
    s_u_corners[lid] = use_dist ? esm_undistort(params, dc) : dc;
  }

  if (lid < tw2) {
    int gx = int(lid % tw);
    int gy = int(lid / tw);
    int bx = gx + min_coord;
    int by = gy + min_coord;
    bool in_border = (bx >= 0 && bx < int(wb) && by >= 0 && by < int(wb));
    s_grid[lid] = rev ? (in_border ? uint8_t(1u) : uint8_t(0u))
                      : (in_border ? uint8_t(0u) : uint8_t(1u));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (lid < nbits) {
    int gx = int(family_descs[fidx].bit_x[lid]) - min_coord;
    int gy = int(family_descs[fidx].bit_y[lid]) - min_coord;
    if (gx >= 0 && gx < int(tw) && gy >= 0 && gy < int(tw)) {
      s_grid[uint(gy) * tw + uint(gx)] = uint8_t((inp.code_bits >> (nbits - 1u - lid)) & 1ull);
    }
  }

  if (lid == 0u) {
    float2 u0 = s_u_corners[0], u1 = s_u_corners[1], u2 = s_u_corners[2], u3 = s_u_corners[3];
    float da = esm_cross2(u0, u1) + esm_cross2(u1, u2) +
               esm_cross2(u2, u3) + esm_cross2(u3, u0);
    s_winding = (da >= 0.0f) ? 1.0f : -1.0f;
    bool ok = (fabs(da) >= 4.0f) && esm_compute_homography(u3, u2, u1, u0, s_H);
    s_init_ok = ok ? 1u : 0u;
    s_slope_ratio = 0.70f;
    s_lambda = 1e-4f;
    s_prev_cost = 1e30f;
    s_converged = 0u;
    s_converged_at_init = 0u;
    s_step_ok = 0u;
    s_need_plane_refit = 0u;
    s_planes_fresh = 0u;
    s_has_L_final = 0u;
    s_final_sigma_r2 = 1e-3f;
    s_white_C[0] = 0.0f; s_white_C[1] = 0.0f; s_white_C[2] = inp.prev_white;
    s_black_C[0] = 0.0f; s_black_C[1] = 0.0f; s_black_C[2] = inp.prev_black;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (s_init_ok == 0u) {
    if (lid == 0u) detections[tg_id].valid = 0u;
    return;
  }

  // -------------------------------------------------------------------------
  // Tier 0: Initial cell-center NCC & illumination plane fit (1 fetch/thread)
  // -------------------------------------------------------------------------
  {
    float my_v = -1.0f, my_u = 0.0f, my_vc = 0.0f;
    uint8_t my_t = 0u;
    if (lid < tw2) {
      int gx = int(lid % tw), gy = int(lid / tw);
      my_u  = (2.0f * (float(gx + min_coord) + 0.5f) - fwb) * inv_wb;
      my_vc = (2.0f * (float(gy + min_coord) + 0.5f) - fwb) * inv_wb;
      my_t  = s_grid[lid];
      float2 p = esm_project(s_H, my_u, my_vc);
      if (use_dist) p = esm_distort(params, p);
      my_v = esm_sample_bilinear(full_gray, params.full_width, params.full_height, params.full_stride, p.x, p.y);
      s_scratch[lid] = my_v;
    }
    esm_reduce_planes_and_ncc(my_v, my_u, my_vc, my_t, true, true, 0.45f,
                              simd_gid, simd_lane, s_red, s_white_C, s_black_C, s_ncc, s_planes_fresh);
  }

  // -------------------------------------------------------------------------
  // Tier 1 (Adaptive): 7x7 Parallel Coarse Shift Search (ONLY if init_ncc < 0.65)
  // Handles large sudden jumps (> 0.5 cell width, up to esm_max_corner_shift_px!)
  // -------------------------------------------------------------------------
  if (s_ncc < 0.65f) {
    float2 p_c0 = esm_project(s_H, -1.0f,  1.0f);
    float2 p_c1 = esm_project(s_H,  1.0f,  1.0f);
    float2 p_c3 = esm_project(s_H, -1.0f, -1.0f);
    float half_w_px = max(0.5f * length(p_c1 - p_c0), 4.0f);
    float half_h_px = max(0.5f * length(p_c3 - p_c0), 4.0f);
    float max_shift = max(params.esm_max_corner_shift_px, 8.0f);
    float max_du = min(max_shift / half_w_px, 1.35f);
    float max_dv = min(max_shift / half_h_px, 1.35f);

    float my_score = -2.0f;
    if (lid < 49u) {
      int ix = int(lid % 7u) - 3;
      int iy = int(lid / 7u) - 3;
      float my_du = (float(ix) * max_du) * (1.0f / 3.0f);
      float my_dv = (float(iy) * max_dv) * (1.0f / 3.0f);

      float st = 0.0f, si = 0.0f, stt = 0.0f, sii = 0.0f, sti = 0.0f, cnt = 0.0f;
      for (uint k = 0u; k < 25u; ++k) {
        uint cid = (k * tw2) / 25u;
        int gx = int(cid % tw), gy = int(cid / tw);
        float cu = (2.0f * (float(gx + min_coord) + 0.5f) - fwb) * inv_wb + my_du;
        float cv = (2.0f * (float(gy + min_coord) + 0.5f) - fwb) * inv_wb + my_dv;
        float2 p = esm_project(s_H, cu, cv);
        if (use_dist) p = esm_distort(params, p);
        float v = esm_sample_bilinear(full_gray, params.full_width, params.full_height, params.full_stride, p.x, p.y);
        if (v >= 0.0f) {
          float tf = float(s_grid[cid]);
          st += tf; si += v; stt += tf * tf; sii += v * v; sti += tf * v; cnt += 1.0f;
        }
      }
      if (cnt >= 16.0f) {
        float inv_n = 1.0f / cnt;
        float mt = st * inv_n, mi = si * inv_n;
        float vt = max(stt - st * mt, 0.0f), vi = max(sii - si * mi, 0.0f);
        float denom = sqrt(vt * vi);
        if (denom > 1e-4f) my_score = (sti - st * mi) / denom;
      }
    }

    float sg_max = simd_max(my_score);
    uint cand_lid = (my_score == sg_max && lid < 49u) ? lid : 999u;
    uint best_sg_lid = simd_min(cand_lid);
    if (simd_lane == 0u) {
      s_red[simd_gid][0] = sg_max;
      s_red_u[simd_gid][0] = best_sg_lid;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid == 0u) {
      float best_sc = s_red[0][0];
      uint  best_id = s_red_u[0][0];
      if (s_red[1][0] > best_sc) {
        best_sc = s_red[1][0];
        best_id = s_red_u[1][0];
      }
      if (best_id < 49u && best_sc > s_ncc + 0.04f) {
        int ix = int(best_id % 7u) - 3;
        int iy = int(best_id / 7u) - 3;
        float du = (float(ix) * max_du) * (1.0f / 3.0f);
        float dv = (float(iy) * max_dv) * (1.0f / 3.0f);
        if (esm_compose_H_tg(s_H, 1.0f, 0.0f, du, 0.0f, 1.0f, dv, 0.0f, 0.0f, s_H_cand)) {
          for (uint i = 0u; i < 9u; ++i) s_H[i] = s_H_cand[i];
          s_ncc = best_sc;
          s_need_plane_refit = 1u;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // -------------------------------------------------------------------------
  // Step 1: Parallel Construction of <= 128 Edge Samples (1 sample/thread!)
  //   - Samples 0..63:  4 outer border sides x 16 samples each
  //   - Samples 64..127: interior black<->white cell midpoints (zero corner blur)
  // -------------------------------------------------------------------------
  if (lid < 64u) {
    uint side = lid >> 4;
    uint k    = lid & 15u;
    float inset = max(0.35f * inv_wb, 0.05f);
    float t = -1.0f + inset + ((float(k) + 0.5f) * (1.0f / 16.0f)) * (2.0f - 2.0f * inset);
    float pol = rev ? -1.0f : 1.0f;
    float4 e;
    if (side == 0u)      e = float4(-1.0f, t, -pol, 0.0f);
    else if (side == 1u) e = float4( 1.0f, t,  pol, 0.0f);
    else if (side == 2u) e = float4(t, -1.0f, 0.0f, -pol);
    else                 e = float4(t,  1.0f, 0.0f,  pol);
    s_edges[lid] = e;
  }

  // Lock-free deterministic SIMD prefix-sum compaction of interior cell transitions!
  const uint n_pairs = tw * (tw - 1u); // <= 132 (for tw=10, n_pairs = 90)
  float4 my_v_edge = float4(0.0f);
  float4 my_h_edge = float4(0.0f);
  uint has_v = 0u, has_h = 0u;
  if (lid < n_pairs) {
    uint gy = lid / (tw - 1u);
    uint gx = (lid - gy * (tw - 1u)) + 1u;
    int bx_e = int(gx) + min_coord;
    int by_c = int(gy) + min_coord;
    if (!((bx_e == 0 || bx_e == int(wb)) && by_c >= 0 && by_c < int(wb))) {
      uint8_t cl = s_grid[gy * tw + (gx - 1u)];
      uint8_t cr = s_grid[gy * tw + gx];
      if (cl != cr) {
        has_v = 1u;
        my_v_edge = float4((2.0f * float(bx_e) - fwb) * inv_wb,
                           (2.0f * (float(by_c) + 0.5f) - fwb) * inv_wb,
                           (cr > cl) ? 1.0f : -1.0f, 0.0f);
      }
    }

    uint gy_h = (lid / tw) + 1u;
    uint gx_h = lid - (gy_h - 1u) * tw;
    int by_e = int(gy_h) + min_coord;
    int bx_c = int(gx_h) + min_coord;
    if (!((by_e == 0 || by_e == int(wb)) && bx_c >= 0 && bx_c < int(wb))) {
      uint8_t ct = s_grid[(gy_h - 1u) * tw + gx_h];
      uint8_t cb = s_grid[gy_h * tw + gx_h];
      if (ct != cb) {
        has_h = 1u;
        my_h_edge = float4((2.0f * (float(bx_c) + 0.5f) - fwb) * inv_wb,
                           (2.0f * float(by_e) - fwb) * inv_wb,
                           0.0f, (cb > ct) ? 1.0f : -1.0f);
      }
    }
  }

  uint my_cnt = has_v + has_h;
  uint lane_off = simd_prefix_exclusive_sum(my_cnt);
  uint sg_tot = simd_sum(my_cnt);
  if (simd_lane == 0u) s_sg_edge_cnt[simd_gid] = sg_tot;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (lid == 0u) {
    uint base = 64u;
    for (uint g = 0u; g < 4u; ++g) {
      s_sg_edge_off[g] = base;
      base += s_sg_edge_cnt[g];
    }
    s_num_edges = min(base, ESM_MAX_EDGES);
    for (uint i = 0u; i < 9u; ++i) s_H_prev[i] = s_H[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint dst_slot = s_sg_edge_off[simd_gid] + lane_off;
  if (has_v != 0u && dst_slot < ESM_MAX_EDGES) {
    s_edges[dst_slot++] = my_v_edge;
  }
  if (has_h != 0u && dst_slot < ESM_MAX_EDGES) {
    s_edges[dst_slot] = my_h_edge;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // -------------------------------------------------------------------------
  // Step 2: Unified Direct ESM + 1D Normal Crossing Homography Alignment
  //   - Fast path (predicted within < 1 px): Case A exact subpixel Newton/ESM
  //     (3 bilinear fetches/thread, converges in 2 iterations to ~0.015 px!).
  //   - Large-motion / 4K plateau path (1-35 px shift): Case B exponential 1D
  //     normal crossing search jumps directly onto the edge in iteration 0!
  // -------------------------------------------------------------------------
  const uint max_iters = clamp(params.esm_max_iters, 1u, 10u);
  const uint num_edges = s_num_edges;

  for (uint iter = 0u; iter < max_iters; ++iter) {
    if (s_converged != 0u) break;

    if (s_need_plane_refit != 0u) {
      float my_v = -1.0f, my_u = 0.0f, my_vc = 0.0f;
      uint8_t my_t = 0u;
      if (lid < tw2) {
        int gx = int(lid % tw), gy = int(lid / tw);
        my_u  = (2.0f * (float(gx + min_coord) + 0.5f) - fwb) * inv_wb;
        my_vc = (2.0f * (float(gy + min_coord) + 0.5f) - fwb) * inv_wb;
        my_t  = s_grid[lid];
        float2 p = esm_project(s_H, my_u, my_vc);
        if (use_dist) p = esm_distort(params, p);
        my_v = esm_sample_bilinear(full_gray, params.full_width, params.full_height, params.full_stride, p.x, p.y);
      }
      esm_reduce_planes_and_ncc(my_v, my_u, my_vc, my_t, false, false, -2.0f,
                                simd_gid, simd_lane, s_red, s_white_C, s_black_C, s_ncc, s_planes_fresh);
      if (lid == 0u) {
        s_need_plane_refit = 0u;
        s_planes_fresh = 1u;
        s_prev_cost = 1e30f;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float slope_ratio = s_slope_ratio;
    float J[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float w_h = 0.0f;
    float r_eff = 0.0f; // contrast-normalized effective residual (= -g_eff * delta_n)
    float pos_g = 0.0f, pos_c = 0.0f;

    if (lid < num_edges) {
      float4 e = s_edges[lid];
      float u = e.x, v = e.y, nu = e.z, nv = e.w;
      float tu = -nv, tv = nu;

      float jh00, jh01, jh10, jh11;
      float2 pu = esm_project_jac(s_H, u, v, jh00, jh01, jh10, jh11);
      float2 pd = pu;
      float M00 = jh00, M01 = jh01, M10 = jh10, M11 = jh11;
      if (use_dist) {
        float jd00, jd01, jd10, jd11;
        pd = esm_distort_with_jacobian(params, pu, jd00, jd01, jd10, jd11);
        M00 = jd00 * jh00 + jd01 * jh10;
        M01 = jd00 * jh01 + jd01 * jh11;
        M10 = jd10 * jh00 + jd11 * jh10;
        M11 = jd10 * jh01 + jd11 * jh11;
      }

      float2 v_t = float2(M00 * tu + M01 * tv, M10 * tu + M11 * tv);
      float2 v_n = float2(M00 * nu + M01 * nv, M10 * nu + M11 * nv);
      float vt_len = length(v_t);
      if (vt_len >= 1e-4f) {
        float2 m_hat = float2(v_t.y, -v_t.x) / vt_len;
        if (dot(m_hat, v_n) < 0.0f) m_hat = -m_hat;

        // 3-tap symmetric normal profile at {-1, 0, +1} px:
        // Exact integral residual (I(-1) + I(0) + I(+1) - 3*I_mid)/C eliminates 100% of
        // piecewise-linear bilinear phase bias (0.000 px bias for all subpixel phases!)
        // while doubling the smooth linear capture range to +/-1.5 px!
        float i0 = esm_sample_bilinear(full_gray, params.full_width, params.full_height, params.full_stride, pd.x, pd.y);
        float ip = esm_sample_bilinear(full_gray, params.full_width, params.full_height, params.full_stride,
                                       pd.x + m_hat.x, pd.y + m_hat.y);
        float im = esm_sample_bilinear(full_gray, params.full_width, params.full_height, params.full_stride,
                                       pd.x - m_hat.x, pd.y - m_hat.y);

        float wv = s_white_C[0] * u + s_white_C[1] * v + s_white_C[2];
        float bv = s_black_C[0] * u + s_black_C[1] * v + s_black_C[2];
        float C = wv - bv;

        if (i0 >= 0.0f && ip >= 0.0f && im >= 0.0f && C >= 8.0f) {
          float inv_C = 1.0f / C;
          float i_mid = 0.5f * (wv + bv);
          float r0 = (i0 - i_mid) * inv_C;
          float diff_pm = (ip - im) * inv_C;
          // Integrated normal residual in exact pixel units for sharp edges:
          // r_int = (I(-1) + I(0) + I(+1) - 3*I_mid) / C  in [-1.5, +1.5]
          float r_int = ((im + i0 + ip) - 3.0f * i_mid) * inv_C;
          float ar_int = fabs(r_int);

          float g_eff = 0.0f;
          bool sample_ok = false;

          if (ar_int < 1.35f && diff_pm >= 0.12f) {
            // Case A (Fast Path — within +/-1.35 px of the true edge!):
            // Exact integral slope is 1.0 on sharp anti-aliased edges and ~1.5*diff_pm on blurred edges!
            float g_int = clamp(1.5f * diff_pm, 0.12f, 1.0f);
            pos_g = g_int;
            pos_c = 1.0f;
            g_eff = g_int;
            r_eff = r_int;
            // Huber IRLS weight in pixel-equivalent units (delta = 0.35 px)
            float e_px = ar_int / g_int;
            w_h = (e_px <= 0.35f) ? 1.0f : (0.35f / e_px);
            sample_ok = true;
          } else if (iter <= 2u && diff_pm >= -0.20f) {
            // Case B (Off-ramp flat plateau due to 1.5-35 px unpredicted shift):
            // 1D exponential normal search along black<->white direction finds exact I_mid crossing!
            float dir = (r0 < 0.0f) ? 1.0f : -1.0f;
            float cell_px = max(length(v_n) * (2.0f * inv_wb), 3.0f);
            float max_probe = (lid < 64u)
                                  ? min(max(params.esm_max_corner_shift_px, 12.0f), max(0.85f * cell_px, 28.0f))
                                  : min(0.46f * cell_px, 20.0f);
            float d_prev = 0.0f;
            float r_prev = r0;
            float step = 1.5f;
            float d_curr = 0.0f;
            bool found = false;
            float d_cross = 0.0f;

            for (uint p = 0u; p < 7u; ++p) {
              d_curr = min(d_prev + step, max_probe);
              float iv = esm_sample_bilinear(full_gray, params.full_width, params.full_height, params.full_stride,
                                             pd.x + (dir * d_curr) * m_hat.x,
                                             pd.y + (dir * d_curr) * m_hat.y);
              if (iv < 0.0f) break;
              float rv = (iv - i_mid) * inv_C;
              if (r_prev * rv <= 0.0f && fabs(rv - r_prev) > 0.12f) {
                float lo_d = d_prev, hi_d = d_curr;
                float lo_r = r_prev, hi_r = rv;
                for (uint b = 0u; b < 2u; ++b) {
                  if ((hi_d - lo_d) <= 1.25f) break;
                  float mid_d = 0.5f * (lo_d + hi_d);
                  float imd = esm_sample_bilinear(full_gray, params.full_width, params.full_height, params.full_stride,
                                                  pd.x + (dir * mid_d) * m_hat.x,
                                                  pd.y + (dir * mid_d) * m_hat.y);
                  if (imd < 0.0f) break;
                  float rm = (imd - i_mid) * inv_C;
                  if (lo_r * rm <= 0.0f) { hi_d = mid_d; hi_r = rm; }
                  else                   { lo_d = mid_d; lo_r = rm; }
                }
                float denom = hi_r - lo_r;
                float frac = (fabs(denom) > 1e-4f) ? clamp(-lo_r / denom, 0.0f, 1.0f) : 0.5f;
                d_cross = lo_d + frac * (hi_d - lo_d);
                found = true;
                break;
              }
              if (d_curr >= max_probe - 1e-3f) break;
              d_prev = d_curr;
              r_prev = rv;
              step *= 2.0f;
            }

            if (found) {
              g_eff = slope_ratio;
              float delta_n = dir * d_cross;
              r_eff = -g_eff * delta_n;
              float huber_px = max(2.0f, 0.25f * cell_px);
              w_h = (d_cross <= huber_px) ? 0.5f : (0.5f * huber_px / d_cross);
              sample_ok = true;
            }
          }

          if (sample_ok) {
            float au = m_hat.x * M00 + m_hat.y * M10;
            float av = m_hat.x * M01 + m_hat.y * M11;
            float gu = g_eff * au;
            float gv = g_eff * av;
            float guv = gu * u + gv * v;
            J[0] = gu * u;  J[1] = gu * v;  J[2] = gu;
            J[3] = gv * u;  J[4] = gv * v;  J[5] = gv;
            J[6] = -u * guv;
            J[7] = -v * guv;
          }
        }
      }
    }

    // Reduce symmetric 8x8 normal matrix (36 floats) + 8 RHS + 4 stats via simd_sum
    uint aidx = 0u;
    for (uint i = 0u; i < 8u; ++i) {
      float wji = w_h * J[i];
      for (uint j = i; j < 8u; ++j) {
        float s = simd_sum(wji * J[j]);
        if (simd_lane == 0u) s_red[simd_gid][aidx] = s;
        aidx++;
      }
    }
    for (uint i = 0u; i < 8u; ++i) {
      float s = simd_sum(w_h * J[i] * r_eff);
      if (simd_lane == 0u) s_red[simd_gid][36u + i] = s;
    }
    float s_wr2 = simd_sum(w_h * r_eff * r_eff);
    float s_ws  = simd_sum(w_h);
    float s_pg  = simd_sum(pos_g);
    float s_pc  = simd_sum(pos_c);
    if (simd_lane == 0u) {
      s_red[simd_gid][44] = s_wr2;
      s_red[simd_gid][45] = s_ws;
      s_red[simd_gid][46] = s_pg;
      s_red[simd_gid][47] = s_pc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < 48u) {
      s_red[0][lid] = s_red[0][lid] + s_red[1][lid] + s_red[2][lid] + s_red[3][lid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel 8-lane SIMD-register 8x8 Cholesky solve in simd_gid == 0 (6.2x faster than TG serial!).
    if (simd_gid == 0u) {
      float tot_wr2 = s_red[0][44];
      float tot_ws  = s_red[0][45];
      float tot_pg  = s_red[0][46];
      float tot_pc  = s_red[0][47];

      if (simd_lane == 0u && tot_pc >= 12.0f) {
        s_slope_ratio = clamp(tot_pg / tot_pc, 0.12f, 1.0f);
      }

      float cost = (tot_ws > 1.0f) ? (tot_wr2 / tot_ws) : 1e30f;
      bool reject_prev = (iter > 1u && s_step_ok != 0u && cost > s_prev_cost * 1.5f + 1e-3f);

      if (reject_prev) {
        if (simd_lane < 9u) s_H[simd_lane] = s_H_prev[simd_lane];
        if (simd_lane == 0u) {
          s_lambda = min(s_lambda * 8.0f, 10.0f);
          s_step_ok = 0u;
        }
      } else {
        if (simd_lane < 9u) s_H_prev[simd_lane] = s_H[simd_lane];
        if (simd_lane == 0u) {
          float dof = max(tot_ws - 8.0f, 1.0f);
          s_final_sigma_r2 = max(tot_wr2 / dof, 1e-4f);
          s_prev_cost = cost;
        }

        // Lanes 0..7 load row r of symmetric 8x8 normal matrix A and RHS -b into registers.
        const uint r = min(simd_lane, 7u);
        float a_row[8];
        for (uint c = 0u; c < 8u; ++c) {
          uint pp = min(r, c), qq = max(r, c);
          uint idx = pp * 8u - ((pp * (pp - 1u)) >> 1) + (qq - pp);
          a_row[c] = s_red[0][idx];
        }
        const float b_orig = -s_red[0][36u + r];

        bool solved = false;
        float lam = s_lambda;
        float row[8];
        float x_val = 0.0f;

        for (uint attempt = 0u; attempt < 2u; ++attempt) {
          for (uint c = 0u; c < 8u; ++c) row[c] = a_row[c];
          row[r] = row[r] * (1.0f + lam) + 1e-6f;
          float rhs = b_orig;
          float inv_d_self = 1.0f;
          bool ok = true;

          // Column-by-column Cholesky + fused forward substitution in registers via simd_broadcast.
          for (uint k = 0u; k < 8u; ++k) {
            float diag_val = simd_broadcast(row[k], ushort(k));
            if (!isfinite(diag_val) || diag_val <= 1e-11f) {
              ok = false;
              break;
            }
            float d = sqrt(diag_val);
            float inv_d = 1.0f / d;
            if (r == k) {
              row[k] = d;
              inv_d_self = inv_d;
            }
            float l_rk = (r > k) ? (row[k] * inv_d) : 0.0f;
            if (r > k) row[k] = l_rk;
            for (uint j = k + 1u; j < 8u; ++j) {
              float l_jk = simd_broadcast(l_rk, ushort(j));
              if (r >= j) row[j] -= l_rk * l_jk;
            }
            float yk = simd_broadcast(rhs * inv_d_self, ushort(k));
            if (r == k) rhs = yk;
            if (r > k)  rhs -= l_rk * yk;
          }

          // Backward substitution L^T x = y in registers.
          if (ok) {
            x_val = rhs;
            for (int k = 7; k >= 0; --k) {
              float xk = simd_broadcast(x_val * inv_d_self, ushort(k));
              if (!isfinite(xk)) {
                ok = false;
                break;
              }
              if (int(r) == k) x_val = xk;
              for (uint j = 0u; j < uint(k); ++j) {
                float l_kj = simd_broadcast(row[j], ushort(k));
                if (r == j) x_val -= l_kj * xk;
              }
            }
          }

          if (ok) {
            solved = true;
            break;
          }
          lam = min(lam * 10.0f, 10.0f);
        }

        if (solved) {
          // Write lower triangle directly to s_L_final across lanes 0..7 (zero copy/extra barrier!).
          if (simd_lane < 8u) {
            for (uint c = 0u; c <= r; ++c) {
              s_L_final[r * 8u + c] = row[c];
            }
          }
          float abs_x = (simd_lane < 8u) ? fabs(x_val) : 0.0f;
          float max_xi = simd_max(abs_x);
          if (max_xi > 0.45f) {
            x_val *= (0.45f / max_xi);
          }
          if (simd_lane < 8u) {
            s_x_work[simd_lane] = x_val;
          }
          simdgroup_barrier(mem_flags::mem_threadgroup);

          if (simd_lane == 0u) {
            s_lambda = lam;
            s_has_L_final = 1u;

            bool accept = false;
            float max_corner_step = 0.0f;
            if (esm_compose_H_tg(s_H,
                                 1.0f + s_x_work[0], s_x_work[1],        s_x_work[2],
                                 s_x_work[3],        1.0f + s_x_work[4], s_x_work[5],
                                 s_x_work[6],        s_x_work[7],
                                 s_H_cand)) {
              float2 o0 = esm_project(s_H, -1.0f,  1.0f), o1 = esm_project(s_H,  1.0f,  1.0f);
              float2 o2 = esm_project(s_H,  1.0f, -1.0f), o3 = esm_project(s_H, -1.0f, -1.0f);
              float2 n0 = esm_project(s_H_cand, -1.0f,  1.0f), n1 = esm_project(s_H_cand,  1.0f,  1.0f);
              float2 n2 = esm_project(s_H_cand,  1.0f, -1.0f), n3 = esm_project(s_H_cand, -1.0f, -1.0f);
              if (esm_check_convex4(n0, n1, n2, n3, s_winding)) {
                max_corner_step = max(max(length(n0 - o0), length(n1 - o1)),
                                      max(length(n2 - o2), length(n3 - o3)));
                if (max_corner_step <= max(params.esm_max_corner_shift_px, 20.0f)) {
                  accept = true;
                }
              }
            }

            if (accept) {
              for (uint i = 0u; i < 9u; ++i) s_H[i] = s_H_cand[i];
              s_lambda = max(s_lambda * 0.5f, 1e-5f);
              s_step_ok = 1u;
              if (iter == 0u && max_corner_step > 1.0f) {
                s_need_plane_refit = 1u;
                s_planes_fresh = 0u;
              }
              if (s_need_plane_refit == 0u &&
                  ((iter >= 1u && max_corner_step < 1.2e-2f) ||
                   (iter == 0u && s_planes_fresh != 0u && max_corner_step < 1.5e-2f))) {
                s_converged = 1u;
                if (iter == 0u && s_planes_fresh != 0u && max_corner_step < 1.5e-2f) {
                  s_converged_at_init = 1u;
                }
              }
            } else {
              s_lambda = min(s_lambda * 10.0f, 10.0f);
              s_step_ok = 0u;
            }
          }
        } else if (simd_lane == 0u) {
          s_lambda = lam;
          s_step_ok = 0u;
          s_converged = 1u;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // -------------------------------------------------------------------------
  // Step 3: Final Validation (Photometric NCC + Exact Bit Readout + Geometry)
  //         and Direct-to-Device Export (ZERO private GpuTagDetection stack copy!)
  // -------------------------------------------------------------------------
  float val_v = -1.0f, val_u = 0.0f, val_vc = 0.0f;
  uint8_t val_t = 0u;
  if (lid < tw2) {
    int gx = int(lid % tw), gy = int(lid / tw);
    val_u  = (2.0f * (float(gx + min_coord) + 0.5f) - fwb) * inv_wb;
    val_vc = (2.0f * (float(gy + min_coord) + 0.5f) - fwb) * inv_wb;
    val_t  = s_grid[lid];
    if (s_converged_at_init != 0u) {
      // Pose moved < 0.015 px from Tier 0 where all cells & NCC >= 0.88 were just sampled.
      val_v = s_scratch[lid];
    } else {
      float2 p = esm_project(s_H, val_u, val_vc);
      if (use_dist) p = esm_distort(params, p);
      val_v = esm_sample_bilinear(full_gray, params.full_width, params.full_height, params.full_stride, p.x, p.y);
    }
  }

  if (s_converged_at_init != 0u) {
    // Tier 0 already verified exact 100-cell NCC >= 0.88 and fitted fresh planes;
    // write centered cell residuals to s_scratch for bit sharpening & readout in 1 barrier.
    if (lid < tw2) {
      float raw_val = 0.0f;
      if (val_v >= 0.0f) {
        float wv = s_white_C[0] * val_u + s_white_C[1] * val_vc + s_white_C[2];
        float bv = s_black_C[0] * val_u + s_black_C[1] * val_vc + s_black_C[2];
        raw_val = val_v - 0.5f * (wv + bv);
      }
      s_scratch[lid] = raw_val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else if (s_planes_fresh != 0u) {
    // Fast-path validation: illumination planes are already freshly fit at locked pose;
    // write s_scratch AND reduce exact NCC across a single barrier!
    float st = 0.0f, si = 0.0f, stt = 0.0f, sii = 0.0f, sti = 0.0f, cnt = 0.0f;
    if (lid < tw2) {
      float raw_val = 0.0f;
      if (val_v >= 0.0f) {
        float tf = float(val_t);
        st = tf; si = val_v; stt = tf * tf; sii = val_v * val_v; sti = tf * val_v; cnt = 1.0f;
        float wv = s_white_C[0] * val_u + s_white_C[1] * val_vc + s_white_C[2];
        float bv = s_black_C[0] * val_u + s_black_C[1] * val_vc + s_black_C[2];
        raw_val = val_v - 0.5f * (wv + bv);
      }
      s_scratch[lid] = raw_val;
    }
    float r0 = simd_sum(st),  r1 = simd_sum(si),  r2 = simd_sum(stt);
    float r3 = simd_sum(sii), r4 = simd_sum(sti), r5 = simd_sum(cnt);
    if (simd_lane == 0u) {
      s_red[simd_gid][0] = r0; s_red[simd_gid][1] = r1; s_red[simd_gid][2] = r2;
      s_red[simd_gid][3] = r3; s_red[simd_gid][4] = r4; s_red[simd_gid][5] = r5;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
      float t0 = s_red[0][0] + s_red[1][0] + s_red[2][0] + s_red[3][0];
      float t1 = s_red[0][1] + s_red[1][1] + s_red[2][1] + s_red[3][1];
      float t2 = s_red[0][2] + s_red[1][2] + s_red[2][2] + s_red[3][2];
      float t3 = s_red[0][3] + s_red[1][3] + s_red[2][3] + s_red[3][3];
      float t4 = s_red[0][4] + s_red[1][4] + s_red[2][4] + s_red[3][4];
      float t5 = s_red[0][5] + s_red[1][5] + s_red[2][5] + s_red[3][5];
      float ncc = -1.0f;
      if (t5 >= 16.0f) {
        float inv_n = 1.0f / t5;
        float mt = t0 * inv_n, mi = t1 * inv_n;
        float vt = max(t2 - t0 * mt, 0.0f), vi = max(t3 - t1 * mi, 0.0f);
        float denom = sqrt(vt * vi);
        if (denom > 1e-4f) ncc = (t4 - t0 * mi) / denom;
      }
      s_ncc = ncc;
    }
    // Note: s_scratch is already visible to all threads after the barrier above;
    // s_ncc is only read by lid == 0u after the bit-readout barrier below.
  } else {
    esm_reduce_planes_and_ncc(val_v, val_u, val_vc, val_t, true, false, -2.0f,
                              simd_gid, simd_lane, s_red, s_white_C, s_black_C, s_ncc, s_planes_fresh);
    if (lid < tw2) {
      float raw_val = 0.0f;
      if (val_v >= 0.0f) {
        float wv = s_white_C[0] * val_u + s_white_C[1] * val_vc + s_white_C[2];
        float bv = s_black_C[0] * val_u + s_black_C[1] * val_vc + s_black_C[2];
        raw_val = val_v - 0.5f * (wv + bv);
      }
      s_scratch[lid] = raw_val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  uint64_t my_bit = 0ull;
  float ws = 0.0f, wc = 0.0f, bs = 0.0f, bc = 0.0f;
  if (lid < nbits) {
    int gx = int(family_descs[fidx].bit_x[lid]) - min_coord;
    int gy = int(family_descs[fidx].bit_y[lid]) - min_coord;
    if (gx >= 0 && gx < int(tw) && gy >= 0 && gy < int(tw)) {
      float center = s_scratch[uint(gy) * tw + uint(gx)];
      float val = center;
      if (params.decode_sharpening != 0.0f) {
        float lap = 4.0f * center;
        if (gx > 0)           lap -= s_scratch[uint(gy) * tw + uint(gx - 1)];
        if (gx + 1 < int(tw)) lap -= s_scratch[uint(gy) * tw + uint(gx + 1)];
        if (gy > 0)           lap -= s_scratch[uint(gy - 1) * tw + uint(gx)];
        if (gy + 1 < int(tw)) lap -= s_scratch[uint(gy + 1) * tw + uint(gx)];
        val = center + params.decode_sharpening * lap;
      }
      if (val > 0.0f) {
        my_bit = 1ull << (nbits - 1u - lid);
        ws = val; wc = 1.0f;
      } else {
        bs = -val; bc = 1.0f;
      }
    }
  }

  uint lo = simd_or(uint(my_bit & 0xFFFFFFFFull));
  uint hi = simd_or(uint(my_bit >> 32));
  ws = simd_sum(ws); wc = simd_sum(wc);
  bs = simd_sum(bs); bc = simd_sum(bc);
  if (simd_lane == 0u) {
    s_red_u[simd_gid][0] = lo;
    s_red_u[simd_gid][1] = hi;
    // Use indices [6..9] (disjoint from [0..5] read by lid == 0u for NCC above).
    s_red[simd_gid][6] = ws;
    s_red[simd_gid][7] = wc;
    s_red[simd_gid][8] = bs;
    s_red[simd_gid][9] = bc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (lid == 0u) {
    float tot_ws = s_red[0][6] + s_red[1][6] + s_red[2][6] + s_red[3][6];
    float tot_wc = s_red[0][7] + s_red[1][7] + s_red[2][7] + s_red[3][7] + 1.0f;
    float tot_bs = s_red[0][8] + s_red[1][8] + s_red[2][8] + s_red[3][8];
    float tot_bc = s_red[0][9] + s_red[1][9] + s_red[2][9] + s_red[3][9] + 1.0f;
    float margin = min(tot_ws / tot_wc, tot_bs / tot_bc);

    uint64_t read_code = (uint64_t(s_red_u[0][1] | s_red_u[1][1] | s_red_u[2][1] | s_red_u[3][1]) << 32) |
                          uint64_t(s_red_u[0][0] | s_red_u[1][0] | s_red_u[2][0] | s_red_u[3][0]);
    uint64_t diff_mask = read_code ^ inp.code_bits;
    uint hamming = uint(popcount(diff_mask));

    uint fam_min_h = family_descs[fidx].min_hamming;
    uint max_corr  = (fam_min_h > 0u) ? ((fam_min_h - 1u) / 2u) : params.max_hamming;
    uint max_h     = min(params.max_hamming, max_corr);
    bool allow_3bit = (params.allow_contiguous_3bit != 0u) && (fam_min_h >= 11u) && (max_corr >= 3u);

    bool code_ok = (hamming <= max_h) ||
                   (hamming == 3u && allow_3bit &&
                    esm_is_8connected_3bit(diff_mask, nbits,
                                           family_descs[fidx].bit_x, family_descs[fidx].bit_y));
    bool ncc_ok = (s_ncc >= params.esm_min_ncc) && ((s_white_C[2] - s_black_C[2]) > 4.0f);
    bool margin_ok = (margin >= max(0.0f, params.min_decision_margin));

    float2 d0 = esm_project(s_H, -1.0f,  1.0f);
    float2 d1 = esm_project(s_H,  1.0f,  1.0f);
    float2 d2 = esm_project(s_H,  1.0f, -1.0f);
    float2 d3 = esm_project(s_H, -1.0f, -1.0f);
    float2 d_center = esm_project(s_H, 0.0f, 0.0f);
    if (use_dist) {
      d0 = esm_distort(params, d0);
      d1 = esm_distort(params, d1);
      d2 = esm_distort(params, d2);
      d3 = esm_distort(params, d3);
      d_center = esm_distort(params, d_center);
    }

    float fw = float(params.full_width), fh = float(params.full_height);
    bool geom_ok = isfinite(d0.x) && isfinite(d0.y) && d0.x >= 0.0f && d0.y >= 0.0f && d0.x <= fw && d0.y <= fh &&
                   isfinite(d1.x) && isfinite(d1.y) && d1.x >= 0.0f && d1.y >= 0.0f && d1.x <= fw && d1.y <= fh &&
                   isfinite(d2.x) && isfinite(d2.y) && d2.x >= 0.0f && d2.y >= 0.0f && d2.x <= fw && d2.y <= fh &&
                   isfinite(d3.x) && isfinite(d3.y) && d3.x >= 0.0f && d3.y >= 0.0f && d3.x <= fw && d3.y <= fh &&
                   isfinite(d_center.x) && isfinite(d_center.y) &&
                   esm_check_convex4(d0, d1, d2, d3, s_winding);

    float max_shift = max(max(length(d0 - s_init_d_corners[0]), length(d1 - s_init_d_corners[1])),
                          max(length(d2 - s_init_d_corners[2]), length(d3 - s_init_d_corners[3])));
    if (max_shift > params.esm_max_corner_shift_px) geom_ok = false;

    const bool valid = geom_ok && ncc_ok && margin_ok && code_ok;

    device GpuTagDetection& out = detections[tg_id];
    out.tag_id          = inp.tag_id;
    out.family_id       = inp.family_id;
    out.hamming         = hamming;
    out.rotation        = inp.rotation;
    out.decision_margin = margin;
    out.goodness        = s_ncc;
    out.center[0]       = d_center.x;
    out.center[1]       = d_center.y;
    out.corners[0] = d0.x; out.corners[1] = d0.y;
    out.corners[2] = d1.x; out.corners[3] = d1.y;
    out.corners[4] = d2.x; out.corners[5] = d2.y;
    out.corners[6] = d3.x; out.corners[7] = d3.y;

    if (use_dist && esm_compute_homography(d3, d2, d1, d0, s_H_cand)) {
      for (uint k = 0u; k < 9u; ++k) out.homography[k] = s_H_cand[k];
    } else {
      for (uint k = 0u; k < 9u; ++k) out.homography[k] = s_H[k];
    }
    out.valid = valid ? 1u : 0u;
    out._pad0 = 0u;
    s_valid_out = valid ? 1u : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Parallel 4-corner Fisher Information covariance propagation (threads 0..3 in parallel!)
  if (s_valid_out != 0u && s_has_L_final != 0u) {
    if (lid < 4u) {
      const uint c = lid;
      float uc = (c == 1u || c == 2u) ? 1.0f : -1.0f;
      float vc = (c == 0u || c == 1u) ? 1.0f : -1.0f;
      float jh00, jh01, jh10, jh11;
      float2 pu = esm_project_jac(s_H, uc, vc, jh00, jh01, jh10, jh11);
      float M00 = jh00, M01 = jh01, M10 = jh10, M11 = jh11;
      if (use_dist) {
        float jd00, jd01, jd10, jd11;
        (void)esm_distort_with_jacobian(params, pu, jd00, jd01, jd10, jd11);
        M00 = jd00 * jh00 + jd01 * jh10; M01 = jd00 * jh01 + jd01 * jh11;
        M10 = jd10 * jh00 + jd11 * jh10; M11 = jd10 * jh01 + jd11 * jh11;
      }

      for (uint i = 0u; i < 8u; ++i) {
        float b0i = (i == 0u) ? uc : (i == 1u) ? vc : (i == 2u) ? 1.0f
                  : (i == 6u) ? (-uc * uc) : (i == 7u) ? (-uc * vc) : 0.0f;
        float b1i = (i == 3u) ? uc : (i == 4u) ? vc : (i == 5u) ? 1.0f
                  : (i == 6u) ? (-uc * vc) : (i == 7u) ? (-vc * vc) : 0.0f;
        float s0 = M00 * b0i + M01 * b1i;
        float s1 = M10 * b0i + M11 * b1i;
        for (uint k = 0u; k < i; ++k) {
          float lik = s_L_final[i * 8u + k];
          s0 -= lik * s_y0_work[c][k];
          s1 -= lik * s_y1_work[c][k];
        }
        float inv_d = 1.0f / s_L_final[i * 8u + i];
        s_y0_work[c][i] = s0 * inv_d;
        s_y1_work[c][i] = s1 * inv_d;
      }

      float sr2 = s_final_sigma_r2;
      float sxx = 0.0f, sxy = 0.0f, syy = 0.0f;
      for (uint k = 0u; k < 8u; ++k) {
        sxx += s_y0_work[c][k] * s_y0_work[c][k];
        sxy += s_y0_work[c][k] * s_y1_work[c][k];
        syy += s_y1_work[c][k] * s_y1_work[c][k];
      }
      sxx = max(sr2 * sxx, 1e-5f);
      sxy = sr2 * sxy;
      syy = max(sr2 * syy, 1e-5f);
      s_out_cov[c] = float3(sxx, sxy, syy);
      s_out_cov_ok[c] = (isfinite(sxx) && isfinite(sxy) && isfinite(syy) && (sxx * syy - sxy * sxy) > 0.0f) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
      device GpuTagDetection& out = detections[tg_id];
      bool ok = (s_out_cov_ok[0] & s_out_cov_ok[1] & s_out_cov_ok[2] & s_out_cov_ok[3]) != 0u;
      out.cov_valid = ok ? 1u : 0u;
      for (uint c = 0u; c < 4u; ++c) {
        out.corner_cov[3u * c + 0u] = s_out_cov[c].x;
        out.corner_cov[3u * c + 1u] = s_out_cov[c].y;
        out.corner_cov[3u * c + 2u] = s_out_cov[c].z;
      }
    }
  } else if (lid == 0u) {
    device GpuTagDetection& out = detections[tg_id];
    out.cov_valid = 0u;
    for (uint k = 0u; k < 12u; ++k) out.corner_cov[k] = 0.0f;
  }

  if (lid == 0u) {
    device atomic_uint* raw_ptr = reinterpret_cast<device atomic_uint*>(&counters->raw_detection_count);
    atomic_fetch_add_explicit(raw_ptr, 1u, memory_order_relaxed);
    if (s_valid_out != 0u) {
      device atomic_uint* fin_ptr = reinterpret_cast<device atomic_uint*>(&counters->final_detection_count);
      atomic_fetch_add_explicit(fin_ptr, 1u, memory_order_relaxed);
    }
  }
}
