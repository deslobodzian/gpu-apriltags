// Stage 6.5: Single-CB Direct Interior-Edge Photometric Refinement (MTLMathModeSafe)
//
// Compiled in the dedicated MTLMathModeSafe library after stage6_decode_nms.metal.
// Do NOT #include "gpu_types.h" here. All file-local helpers use static inline s6b_*.
//
// Algorithm (clean-room first-principles Baker & Matthews IJCV 2004,
// Benhimane & Malis IEEE T-RO 2007, Kallwies et al. ICRA 2020):
//   - Launches 1 TG (128 threads = 4 SIMD groups) per surviving post-NMS detection
//     via indirect buffer (indirect_args->photometric_tg), inside the SAME command
//     buffer as Stages 0-7 (zero extra Metal sync overhead).
//   - Fully parallelized TG setup & covariance export, register-native float4
//     Jacobians (zero thread-local array spills, 1 sample/thread up to 128 samples).
//   - Reconstructs the tag's exact canonical (total_width x total_width) binary grid
//     from family_descs + family_codes (supports all built-in + custom families,
//     normal & reversed borders).
//   - Enumerates structured edge samples across ALL outer border AND interior
//     black<->white bit-cell transitions (skipping ambiguous corner junctions).
//   - Estimates robust 2-pass Huber-IRLS white & black linear illumination planes
//     and exact pixel-space edge PSF width sigma_px from aligned edges.
//   - Adaptive coarse-to-fine Huber/Cauchy-weighted Levenberg-Marquardt / ESM over
//     the 8-DoF compositional homography H_u <- H_u * (I + dM) projected through the
//     EXACT forward CameraIntrinsics distortion model (None, BrownConrady,
//     KannalaBrandt) with analytic distortion Jacobian directly onto raw full_gray.
//   - Uniform mid-grey occluder rejection gate eliminates flat occluders near midpoint
//     intensity that would otherwise anchor occluded corners.
//   - Strict acceptance guard: commits refined corners only if convex, shift-bounded,
//     and fine photometric cost strictly decreases.
//   - Exports exact photometric Fisher Information corner_cov[4][3] transformed by
//     the forward lens distortion Jacobian at each corner.
//
// ABI contract:
//   Kernel: photometric_refine_detections
//   Dispatch: Indirect (indirect_args offset photometric_tg), TG = (128, 1, 1)
//   Buffers:
//     0: constant GpuFrameParams&          params
//     1: device const uint8_t*             full_gray
//     2: device const GpuTagFamilyDesc*    family_descs
//     3: device const uint64_t*            family_codes
//     4: device GpuTagDetection*           detections (updated in-place)
//     5: device const GpuPipelineCounters* counters

constant uint S6B_MAX_GRID_W   = 12u;
constant uint S6B_MAX_GRID_SZ  = 144u;
constant uint S6B_MAX_SEGS     = 192u;
constant uint S6B_MAX_SAMPLES  = 256u;

struct S6bSeg {
  float u0;     // edge center u (vertical) or segment start u (horizontal)
  float v0;     // segment start v (vertical) or edge center v (horizontal)
  float du;     // 0 (vertical) or cell_uv_step (horizontal)
  float dv;     // cell_uv_step (vertical) or 0 (horizontal)
  float nu;     // canonical unit normal u pointing black -> white
  float nv;     // canonical unit normal v pointing black -> white
  float asym;   // (c_back_w + c_back_b - 1.0f) in {-1, 0, +1}
};

struct S6bSample {
  float u;
  float v;
  float nu;
  float nv;
  float asym;
};

static inline float s6b_cross2(float2 a, float2 b)
{
  return a.x * b.y - a.y * b.x;
}

static inline float s6b_sample_bilinear(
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

static inline bool s6b_has_distortion(constant GpuFrameParams& params)
{
  return (params.distortion_model != GPU_APRILTAG_DISTORTION_NONE) &&
         (params.cam_fx > 1e-3f) && (params.cam_fy > 1e-3f);
}

static inline float2 s6b_distort_with_jacobian(
    constant GpuFrameParams& params,
    float2 u_px,
    thread float4& out_J)
{
  if (!s6b_has_distortion(params)) {
    out_J = float4(1.0f, 0.0f, 0.0f, 1.0f);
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
  float dxd_dx = 1.0f, dxd_dy = 0.0f;
  float dyd_dx = 0.0f, dyd_dy = 1.0f;

  if (params.distortion_model == GPU_APRILTAG_DISTORTION_BROWN_CONRADY) {
    const float r2 = x * x + y * y;
    const float r4 = r2 * r2;
    const float r6 = r4 * r2;
    const float k1 = params.cam_k1;
    const float k2 = params.cam_k2;
    const float k3 = params.cam_k3;
    const float k4 = params.cam_k4;
    const float k5 = params.cam_k5;
    const float k6 = params.cam_k6;
    const float p1 = params.cam_p1;
    const float p2 = params.cam_p2;

    const float num = 1.0f + k1 * r2 + k2 * r4 + k3 * r6;
    float den = 1.0f + k4 * r2 + k5 * r4 + k6 * r6;
    if (fabs(den) < 1e-6f) den = (den >= 0.0f) ? 1e-6f : -1e-6f;
    const float inv_den = 1.0f / den;
    const float K = num * inv_den;
    const float dnum = k1 + 2.0f * k2 * r2 + 3.0f * k3 * r4;
    const float dden = k4 + 2.0f * k5 * r2 + 3.0f * k6 * r4;
    const float dK_dr2 = (dnum * den - num * dden) * (inv_den * inv_den);

    const float xy = x * y;
    xd = x * K + 2.0f * p1 * xy + p2 * (r2 + 2.0f * x * x);
    yd = y * K + p1 * (r2 + 2.0f * y * y) + 2.0f * p2 * xy;

    dxd_dx = K + 2.0f * x * x * dK_dr2 + 2.0f * p1 * y + 6.0f * p2 * x;
    dxd_dy =     2.0f * xy    * dK_dr2 + 2.0f * p1 * x + 2.0f * p2 * y;
    dyd_dx = dxd_dy;
    dyd_dy = K + 2.0f * y * y * dK_dr2 + 6.0f * p1 * y + 2.0f * p2 * x;
  } else if (params.distortion_model == GPU_APRILTAG_DISTORTION_KANNALA_BRANDT) {
    const float r2 = x * x + y * y;
    const float r = sqrt(r2);
    if (r >= 1e-5f) {
      const float th = atan(r);
      const float t2 = th * th;
      const float t4 = t2 * t2;
      const float t6 = t4 * t2;
      const float t8 = t4 * t4;
      const float k1 = params.cam_k1;
      const float k2 = params.cam_k2;
      const float k3 = params.cam_k3;
      const float k4 = params.cam_k4;

      const float th_d = th * (1.0f + k1 * t2 + k2 * t4 + k3 * t6 + k4 * t8);
      const float dth_d = 1.0f + 3.0f * k1 * t2 + 5.0f * k2 * t4 + 7.0f * k3 * t6 + 9.0f * k4 * t8;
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

  out_J = float4(dxd_dx, dxd_dy * (fx / fy), dyd_dx * (fy / fx), dyd_dy);
  return float2(fx * xd + cx, fy * yd + cy);
}

static inline float2 s6b_distort(constant GpuFrameParams& params, float2 u_px)
{
  float4 dummy_J;
  return s6b_distort_with_jacobian(params, u_px, dummy_J);
}

static inline bool s6b_coarse_5tap(
    constant GpuFrameParams& params,
    device const uint8_t*    full_gray,
    float2                   pd,
    float2                   n_d,
    float                    st,
    thread float&            out_val,
    thread float&            out_g)
{
  uint w = params.full_width, h = params.full_height, s = params.full_stride;
  float vm2 = s6b_sample_bilinear(full_gray, w, h, s, pd.x - 2.0f * st * n_d.x, pd.y - 2.0f * st * n_d.y);
  float vm1 = s6b_sample_bilinear(full_gray, w, h, s, pd.x -        st * n_d.x, pd.y -        st * n_d.y);
  float v0  = s6b_sample_bilinear(full_gray, w, h, s, pd.x, pd.y);
  float vp1 = s6b_sample_bilinear(full_gray, w, h, s, pd.x +        st * n_d.x, pd.y +        st * n_d.y);
  float vp2 = s6b_sample_bilinear(full_gray, w, h, s, pd.x + 2.0f * st * n_d.x, pd.y + 2.0f * st * n_d.y);
  if (vm2 < 0.0f || vm1 < 0.0f || v0 < 0.0f || vp1 < 0.0f || vp2 < 0.0f) return false;
  out_val = 0.06f * vm2 + 0.24f * vm1 + 0.40f * v0 + 0.24f * vp1 + 0.06f * vp2;
  out_g = (0.24f * (vp1 - vm1) + 0.12f * (vp2 - vm2)) / max(0.96f * st, 1e-4f);
  return true;
}

static inline float2 s6b_undistort(constant GpuFrameParams& params, float2 d_px)
{
  if (!s6b_has_distortion(params)) return d_px;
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
    for (int iter = 0; iter < 8; ++iter) {
      float t2 = th * th;
      float t4 = t2 * t2;
      float t6 = t4 * t2;
      float t8 = t4 * t4;
      float f  = th * (1.0f + params.cam_k1 * t2 + params.cam_k2 * t4 +
                       params.cam_k3 * t6 + params.cam_k4 * t8) - rd;
      float df = 1.0f + 3.0f * params.cam_k1 * t2 + 5.0f * params.cam_k2 * t4 +
                 7.0f * params.cam_k3 * t6 + 9.0f * params.cam_k4 * t8;
      float dt = f / max(fabs(df), 1e-5f);
      th = clamp(th - dt, 0.0f, 1.54f);
      if (fabs(dt) < 1e-7f) break;
    }
    float scale = tan(th) / rd;
    return float2(fx * (xd * scale) + cx, fy * (yd * scale) + cy);
  }

  float x = xd;
  float y = yd;
  for (int iter = 0; iter < 8; ++iter) {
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
    if (step_sq < 1e-13f) break;
  }
  return float2(fx * x + cx, fy * y + cy);
}

static inline bool s6b_compute_homography_tg(
    float2 p_tl, float2 p_tr, float2 p_br, float2 p_bl,
    threadgroup float* H_out)
{
  float2 c = 0.25f * (p_tl + p_tr + p_br + p_bl);
  float2 d0 = p_tl - c;
  float2 d1 = p_tr - c;
  float2 d2 = p_br - c;
  float2 d3 = p_bl - c;

  float scale = max(max(max(fabs(d0.x), fabs(d0.y)),
                        max(fabs(d1.x), fabs(d1.y))),
                    max(max(fabs(d2.x), fabs(d2.y)),
                        max(fabs(d3.x), fabs(d3.y))));
  if (scale < 1e-3f) return false;
  float inv_s = 1.0f / scale;
  float2 q0 = d0 * inv_s;
  float2 q1 = d1 * inv_s;
  float2 q2 = d2 * inv_s;
  float2 q3 = d3 * inv_s;

  float dx1 = q1.x - q2.x;
  float dy1 = q1.y - q2.y;
  float dx2 = q3.x - q2.x;
  float dy2 = q3.y - q2.y;
  float sx  = q0.x - q1.x + q2.x - q3.x;
  float sy  = q0.y - q1.y + q2.y - q3.y;

  float det = dx1 * dy2 - dx2 * dy1;
  if (fabs(det) < 1e-7f) return false;
  float inv_det = 1.0f / det;
  float g = (sx * dy2 - sy * dx2) * inv_det;
  float h = (dx1 * sy - dy1 * sx) * inv_det;
  if ((1.0f + g) <= 1e-4f || (1.0f + h) <= 1e-4f || (1.0f + g + h) <= 1e-4f) return false;

  float a = q1.x - q0.x + g * q1.x;
  float b = q3.x - q0.x + h * q3.x;
  float cx0 = q0.x;
  float d = q1.y - q0.y + g * q1.y;
  float e = q3.y - q0.y + h * q3.y;
  float cy0 = q0.y;

  float m00 = 0.5f * a;
  float m01 = 0.5f * b;
  float m02 = 0.5f * (a + b) + cx0;
  float m10 = 0.5f * d;
  float m11 = 0.5f * e;
  float m12 = 0.5f * (d + e) + cy0;
  float m20 = 0.5f * g;
  float m21 = 0.5f * h;
  float m22 = 0.5f * (g + h) + 1.0f;
  if (fabs(m22) < 1e-6f) return false;

  float det_m = m00 * (m11 * m22 - m12 * m21)
              - m01 * (m10 * m22 - m12 * m20)
              + m02 * (m10 * m21 - m11 * m20);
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

static inline float2 s6b_project_tg(threadgroup const float* H, float u, float v)
{
  float x = H[0] * u + H[1] * v + H[2];
  float y = H[3] * u + H[4] * v + H[5];
  float w = H[6] * u + H[7] * v + H[8];
  float inv_w = 1.0f / w;
  return float2(x * inv_w, y * inv_w);
}

static inline float2 s6b_project_with_jac_tg(
    threadgroup const float* H,
    float u,
    float v,
    thread float4& out_Jproj)
{
  float x = H[0] * u + H[1] * v + H[2];
  float y = H[3] * u + H[4] * v + H[5];
  float w = H[6] * u + H[7] * v + H[8];
  float inv_w = 1.0f / w;
  float px = x * inv_w;
  float py = y * inv_w;
  out_Jproj = float4((H[0] - px * H[6]) * inv_w,
                     (H[1] - px * H[7]) * inv_w,
                     (H[3] - py * H[6]) * inv_w,
                     (H[4] - py * H[7]) * inv_w);
  return float2(px, py);
}

static inline float4 s6b_mul2x2(float4 A, float4 B)
{
  return float4(A.x * B.x + A.y * B.z,
                A.x * B.y + A.y * B.w,
                A.z * B.x + A.w * B.z,
                A.z * B.y + A.w * B.w);
}

static inline float s6b_phi_neg(float x)
{
  if (x <= 0.0f) return 0.5f;
  float z = x * 0.70710678f;
  if (z > 5.5f) return 0.0f;
  float t = 1.0f / (1.0f + 0.3275911f * z);
  float poly = t * (0.254829592f +
               t * (-0.284496736f +
               t * (1.421413741f +
               t * (-1.453152027f +
               t *  1.061405429f))));
  return 0.5f * poly * exp(-z * z);
}

static inline float s6b_huber_rho(float r, float delta)
{
  float ar = fabs(r);
  return (ar <= delta) ? (0.5f * r * r) : (delta * (ar - 0.5f * delta));
}

static inline float s6b_huber_weight(float r, float delta)
{
  float ar = fabs(r);
  return (ar <= delta) ? 1.0f : (delta / ar);
}

static inline float s6b_cauchy_rho(float r, float c)
{
  float u = r / c;
  return 0.5f * c * c * log(1.0f + u * u);
}

static inline float s6b_cauchy_weight(float r, float c)
{
  float u = r / c;
  return 1.0f / (1.0f + u * u);
}

static inline bool s6b_solve_plane(
    float a00, float a01, float a02,
    float a11, float a12, float a22,
    float b0,  float b1,  float b2,
    threadgroup float* C_out)
{
  if (a22 < 1e-3f) return false;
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
          C_out[0] = c0;
          C_out[1] = c1;
          C_out[2] = c2;
          return true;
        }
      }
    }
  }
  C_out[0] = 0.0f;
  C_out[1] = 0.0f;
  C_out[2] = b2 / a22;
  return isfinite(C_out[2]);
}

static inline uint s6b_sym_idx(uint i, uint j)
{
  uint a = min(i, j);
  uint b = max(i, j);
  return ((a * (15u - a)) >> 1) + b;
}

// 8-lane SIMD-register 8x8 Cholesky factorization (must be called uniformly by all 32
// lanes of one SIMD group). Lane i (0..7) inputs row i of symmetric SPD matrix A in
// (r0..r7) and outputs row i of lower-triangular Cholesky factor L in (l0..l7).
// Zero threadgroup barriers and zero SRAM accesses during factorization!
static inline bool s6b_cholesky_8x8_simd(
    uint lane,
    float r0, float r1, float r2, float r3,
    float r4, float r5, float r6, float r7,
    thread float& l0, thread float& l1, thread float& l2, thread float& l3,
    thread float& l4, thread float& l5, thread float& l6, thread float& l7)
{
  float d, lkk, inv_lkk;

  // k = 0
  d = simd_shuffle(r0, 0u);
  if (!(d > 1e-12f) || !isfinite(d)) return false;
  lkk = sqrt(d); inv_lkk = 1.0f / lkk;
  l0 = (lane == 0u) ? lkk : (r0 * inv_lkk);
  r1 -= l0 * simd_shuffle(l0, 1u);
  r2 -= l0 * simd_shuffle(l0, 2u);
  r3 -= l0 * simd_shuffle(l0, 3u);
  r4 -= l0 * simd_shuffle(l0, 4u);
  r5 -= l0 * simd_shuffle(l0, 5u);
  r6 -= l0 * simd_shuffle(l0, 6u);
  r7 -= l0 * simd_shuffle(l0, 7u);

  // k = 1
  d = simd_shuffle(r1, 1u);
  if (!(d > 1e-12f) || !isfinite(d)) return false;
  lkk = sqrt(d); inv_lkk = 1.0f / lkk;
  l1 = (lane < 1u) ? 0.0f : ((lane == 1u) ? lkk : (r1 * inv_lkk));
  r2 -= l1 * simd_shuffle(l1, 2u);
  r3 -= l1 * simd_shuffle(l1, 3u);
  r4 -= l1 * simd_shuffle(l1, 4u);
  r5 -= l1 * simd_shuffle(l1, 5u);
  r6 -= l1 * simd_shuffle(l1, 6u);
  r7 -= l1 * simd_shuffle(l1, 7u);

  // k = 2
  d = simd_shuffle(r2, 2u);
  if (!(d > 1e-12f) || !isfinite(d)) return false;
  lkk = sqrt(d); inv_lkk = 1.0f / lkk;
  l2 = (lane < 2u) ? 0.0f : ((lane == 2u) ? lkk : (r2 * inv_lkk));
  r3 -= l2 * simd_shuffle(l2, 3u);
  r4 -= l2 * simd_shuffle(l2, 4u);
  r5 -= l2 * simd_shuffle(l2, 5u);
  r6 -= l2 * simd_shuffle(l2, 6u);
  r7 -= l2 * simd_shuffle(l2, 7u);

  // k = 3
  d = simd_shuffle(r3, 3u);
  if (!(d > 1e-12f) || !isfinite(d)) return false;
  lkk = sqrt(d); inv_lkk = 1.0f / lkk;
  l3 = (lane < 3u) ? 0.0f : ((lane == 3u) ? lkk : (r3 * inv_lkk));
  r4 -= l3 * simd_shuffle(l3, 4u);
  r5 -= l3 * simd_shuffle(l3, 5u);
  r6 -= l3 * simd_shuffle(l3, 6u);
  r7 -= l3 * simd_shuffle(l3, 7u);

  // k = 4
  d = simd_shuffle(r4, 4u);
  if (!(d > 1e-12f) || !isfinite(d)) return false;
  lkk = sqrt(d); inv_lkk = 1.0f / lkk;
  l4 = (lane < 4u) ? 0.0f : ((lane == 4u) ? lkk : (r4 * inv_lkk));
  r5 -= l4 * simd_shuffle(l4, 5u);
  r6 -= l4 * simd_shuffle(l4, 6u);
  r7 -= l4 * simd_shuffle(l4, 7u);

  // k = 5
  d = simd_shuffle(r5, 5u);
  if (!(d > 1e-12f) || !isfinite(d)) return false;
  lkk = sqrt(d); inv_lkk = 1.0f / lkk;
  l5 = (lane < 5u) ? 0.0f : ((lane == 5u) ? lkk : (r5 * inv_lkk));
  r6 -= l5 * simd_shuffle(l5, 6u);
  r7 -= l5 * simd_shuffle(l5, 7u);

  // k = 6
  d = simd_shuffle(r6, 6u);
  if (!(d > 1e-12f) || !isfinite(d)) return false;
  lkk = sqrt(d); inv_lkk = 1.0f / lkk;
  l6 = (lane < 6u) ? 0.0f : ((lane == 6u) ? lkk : (r6 * inv_lkk));
  r7 -= l6 * simd_shuffle(l6, 7u);

  // k = 7
  d = simd_shuffle(r7, 7u);
  if (!(d > 1e-12f) || !isfinite(d)) return false;
  l7 = (lane == 7u) ? sqrt(d) : 0.0f;
  return true;
}

// 8-lane SIMD-register forward + backward Cholesky solve L * L^T * x = rhs.
// Returns broadcast solution (x0, x1) in all lanes of the SIMD group.
static inline void s6b_cholesky_solve_8x8_simd(
    uint lane,
    float l0, float l1, float l2, float l3,
    float l4, float l5, float l6, float l7,
    float rhs_i,
    thread float4& x0,
    thread float4& x1)
{
  // Forward substitution: L * y = rhs
  float y = rhs_i;
  float y_out = 0.0f;
  float yk;

  yk = simd_shuffle((lane == 0u) ? (y / l0) : 0.0f, 0u);
  if (lane == 0u) y_out = yk; else y -= l0 * yk;

  yk = simd_shuffle((lane == 1u) ? (y / l1) : 0.0f, 1u);
  if (lane == 1u) y_out = yk; else if (lane > 1u) y -= l1 * yk;

  yk = simd_shuffle((lane == 2u) ? (y / l2) : 0.0f, 2u);
  if (lane == 2u) y_out = yk; else if (lane > 2u) y -= l2 * yk;

  yk = simd_shuffle((lane == 3u) ? (y / l3) : 0.0f, 3u);
  if (lane == 3u) y_out = yk; else if (lane > 3u) y -= l3 * yk;

  yk = simd_shuffle((lane == 4u) ? (y / l4) : 0.0f, 4u);
  if (lane == 4u) y_out = yk; else if (lane > 4u) y -= l4 * yk;

  yk = simd_shuffle((lane == 5u) ? (y / l5) : 0.0f, 5u);
  if (lane == 5u) y_out = yk; else if (lane > 5u) y -= l5 * yk;

  yk = simd_shuffle((lane == 6u) ? (y / l6) : 0.0f, 6u);
  if (lane == 6u) y_out = yk; else if (lane > 6u) y -= l6 * yk;

  yk = simd_shuffle((lane == 7u) ? (y / l7) : 0.0f, 7u);
  if (lane == 7u) y_out = yk;

  // Backward substitution: L^T * x = y (3-step 8-lane xor butterfly per row)
  float x = 0.0f;
  float s;

  if (lane == 7u) x = y_out / l7;

  s = simd_shuffle(l6 * x, 7u);
  if (lane == 6u) x = (y_out - s) / l6;

  s = (lane > 5u && lane < 8u) ? (l5 * x) : 0.0f;
  s += simd_shuffle_xor(s, 1u); s += simd_shuffle_xor(s, 2u); s += simd_shuffle_xor(s, 4u);
  if (lane == 5u) x = (y_out - s) / l5;

  s = (lane > 4u && lane < 8u) ? (l4 * x) : 0.0f;
  s += simd_shuffle_xor(s, 1u); s += simd_shuffle_xor(s, 2u); s += simd_shuffle_xor(s, 4u);
  if (lane == 4u) x = (y_out - s) / l4;

  s = (lane > 3u && lane < 8u) ? (l3 * x) : 0.0f;
  s += simd_shuffle_xor(s, 1u); s += simd_shuffle_xor(s, 2u); s += simd_shuffle_xor(s, 4u);
  if (lane == 3u) x = (y_out - s) / l3;

  s = (lane > 2u && lane < 8u) ? (l2 * x) : 0.0f;
  s += simd_shuffle_xor(s, 1u); s += simd_shuffle_xor(s, 2u); s += simd_shuffle_xor(s, 4u);
  if (lane == 2u) x = (y_out - s) / l2;

  s = (lane > 1u && lane < 8u) ? (l1 * x) : 0.0f;
  s += simd_shuffle_xor(s, 1u); s += simd_shuffle_xor(s, 2u); s += simd_shuffle_xor(s, 4u);
  if (lane == 1u) x = (y_out - s) / l1;

  s = (lane > 0u && lane < 8u) ? (l0 * x) : 0.0f;
  s += simd_shuffle_xor(s, 1u); s += simd_shuffle_xor(s, 2u); s += simd_shuffle_xor(s, 4u);
  if (lane == 0u) x = (y_out - s) / l0;

  x0 = float4(simd_shuffle(x, 0u), simd_shuffle(x, 1u),
              simd_shuffle(x, 2u), simd_shuffle(x, 3u));
  x1 = float4(simd_shuffle(x, 4u), simd_shuffle(x, 5u),
              simd_shuffle(x, 6u), simd_shuffle(x, 7u));
}

// Solve L * L^T * x = b using register-only float4 pairs (used for 8-lane matrix inverse).
static inline void s6b_cholesky_solve_8x8_reg(
    threadgroup const float* L,
    float4 b0,
    float4 b1,
    thread float4& x0,
    thread float4& x1)
{
  float y0 = b0.x / L[0];
  float y1 = (b0.y - L[8] * y0) / L[9];
  float y2 = (b0.z - L[16] * y0 - L[17] * y1) / L[18];
  float y3 = (b0.w - L[24] * y0 - L[25] * y1 - L[26] * y2) / L[27];
  float y4 = (b1.x - L[32] * y0 - L[33] * y1 - L[34] * y2 - L[35] * y3) / L[36];
  float y5 = (b1.y - L[40] * y0 - L[41] * y1 - L[42] * y2 - L[43] * y3 - L[44] * y4) / L[45];
  float y6 = (b1.z - L[48] * y0 - L[49] * y1 - L[50] * y2 - L[51] * y3 - L[52] * y4 - L[53] * y5) / L[54];
  float y7 = (b1.w - L[56] * y0 - L[57] * y1 - L[58] * y2 - L[59] * y3 - L[60] * y4 - L[61] * y5 - L[62] * y6) / L[63];

  float r7 = y7 / L[63];
  float r6 = (y6 - L[62] * r7) / L[54];
  float r5 = (y5 - L[53] * r6 - L[61] * r7) / L[45];
  float r4 = (y4 - L[44] * r5 - L[52] * r6 - L[60] * r7) / L[36];
  float r3 = (y3 - L[35] * r4 - L[43] * r5 - L[51] * r6 - L[59] * r7) / L[27];
  float r2 = (y2 - L[26] * r3 - L[34] * r4 - L[42] * r5 - L[50] * r6 - L[58] * r7) / L[18];
  float r1 = (y1 - L[17] * r2 - L[25] * r3 - L[33] * r4 - L[41] * r5 - L[49] * r6 - L[57] * r7) / L[9];
  float r0 = (y0 - L[8]  * r1 - L[16] * r2 - L[24] * r3 - L[32] * r4 - L[40] * r5 - L[48] * r6 - L[56] * r7) / L[0];

  x0 = float4(r0, r1, r2, r3);
  x1 = float4(r4, r5, r6, r7);
}

static inline bool s6b_check_quad_valid(
    float2 d0, float2 d1, float2 d2, float2 d3,
    threadgroup const float2* init_d,
    float winding_sign,
    float max_shift_sq,
    uint img_w,
    uint img_h)
{
  const float margin = 4.0f;
  float2 pts[4] = {d0, d1, d2, d3};
  for (uint k = 0u; k < 4u; ++k) {
    if (!isfinite(pts[k].x) || !isfinite(pts[k].y)) return false;
    if (pts[k].x < -margin || pts[k].y < -margin ||
        pts[k].x > float(img_w) + margin || pts[k].y > float(img_h) + margin) {
      return false;
    }
    float2 delta = pts[k] - init_d[k];
    if (dot(delta, delta) > max_shift_sq) return false;
  }
  float double_area = s6b_cross2(d0, d1) + s6b_cross2(d1, d2) +
                      s6b_cross2(d2, d3) + s6b_cross2(d3, d0);
  if (!isfinite(double_area) || double_area * winding_sign <= 1.0f) return false;
  if (s6b_cross2(d1 - d0, d2 - d1) * winding_sign <= 0.0f) return false;
  if (s6b_cross2(d2 - d1, d3 - d2) * winding_sign <= 0.0f) return false;
  if (s6b_cross2(d3 - d2, d0 - d3) * winding_sign <= 0.0f) return false;
  if (s6b_cross2(d0 - d3, d1 - d0) * winding_sign <= 0.0f) return false;
  return true;
}

static inline bool s6b_compose_homography_reg(
    threadgroup const float* H_cur,
    float4 dm0,
    float4 dm1,
    thread float4& h0,
    thread float4& h1)
{
  float m0 = 1.0f + dm0.x, m1 = dm0.y,        m2 = dm0.z;
  float m3 = dm0.w,        m4 = 1.0f + dm1.x, m5 = dm1.y;
  float m6 = dm1.z,        m7 = dm1.w,        m8 = 1.0f;

  float t0 = H_cur[0] * m0 + H_cur[1] * m3 + H_cur[2] * m6;
  float t1 = H_cur[0] * m1 + H_cur[1] * m4 + H_cur[2] * m7;
  float t2 = H_cur[0] * m2 + H_cur[1] * m5 + H_cur[2] * m8;
  float t3 = H_cur[3] * m0 + H_cur[4] * m3 + H_cur[5] * m6;
  float t4 = H_cur[3] * m1 + H_cur[4] * m4 + H_cur[5] * m7;
  float t5 = H_cur[3] * m2 + H_cur[4] * m5 + H_cur[5] * m8;
  float t6 = H_cur[6] * m0 + H_cur[7] * m3 + H_cur[8] * m6;
  float t7 = H_cur[6] * m1 + H_cur[7] * m4 + H_cur[8] * m7;
  float t8 = H_cur[6] * m2 + H_cur[7] * m5 + H_cur[8] * m8;

  if (fabs(t8) < 1e-6f || !isfinite(t8)) return false;
  float iz = 1.0f / t8;
  t0 *= iz; t1 *= iz; t2 *= iz;
  t3 *= iz; t4 *= iz; t5 *= iz;
  t6 *= iz; t7 *= iz;
  if (!isfinite(t0) || !isfinite(t1) || !isfinite(t2) || !isfinite(t3) ||
      !isfinite(t4) || !isfinite(t5) || !isfinite(t6) || !isfinite(t7)) {
    return false;
  }
  if ((-t6 + t7 + 1.0f) <= 1e-4f || (t6 + t7 + 1.0f) <= 1e-4f ||
      ( t6 - t7 + 1.0f) <= 1e-4f || (-t6 - t7 + 1.0f) <= 1e-4f) {
    return false;
  }
  h0 = float4(t0, t1, t2, t3);
  h1 = float4(t4, t5, t6, t7);
  return true;
}

static inline float2 s6b_project_reg(float4 h0, float4 h1, float u, float v)
{
  float inv_d = 1.0f / (h1.z * u + h1.w * v + 1.0f);
  return float2((h0.x * u + h0.y * v + h0.z) * inv_d,
                (h0.w * u + h1.x * v + h1.y) * inv_d);
}

// ===========================================================================
// Stage 6.5 Kernel: Direct Interior-Edge Photometric Refinement (128 threads/tag)
// ===========================================================================
kernel void photometric_refine_detections(
    constant GpuFrameParams&          params       [[buffer(0)]],
    device const uint8_t*             full_gray    [[buffer(1)]],
    device const GpuTagFamilyDesc*    family_descs [[buffer(2)]],
    device const uint64_t*            family_codes [[buffer(3)]],
    device GpuTagDetection*           detections   [[buffer(4)]],
    device const GpuPipelineCounters* counters     [[buffer(5)]],
    uint                              tg_id        [[threadgroup_position_in_grid]],
    uint                              lid          [[thread_index_in_threadgroup]],
    uint                              simd_gid     [[simdgroup_index_in_threadgroup]],
    uint                              simd_lane    [[thread_index_in_simdgroup]])
{
  if (params.refine_photometric_interior == 0u) return;
  uint det_count = min(counters->final_detection_count, params.max_detections);
  if (tg_id >= det_count) return;

  threadgroup uint      s_ok;
  threadgroup uint      s_fidx;
  threadgroup uint      s_wb;
  threadgroup uint      s_tw;
  threadgroup uint      s_rev;
  threadgroup uint      s_nbits;
  threadgroup uint      s_tag_id;
  threadgroup int       s_border_start;
  threadgroup uint      s_nsegs;
  threadgroup uint      s_nsamples;
  threadgroup float     s_winding_sign;
  threadgroup float     s_avg_cell_px;
  threadgroup float     s_max_shift_sq;
  threadgroup float2    s_init_d[4];
  threadgroup float2    s_cur_d[4];
  threadgroup float2    s_cand_d[4];
  threadgroup float2    s_init_u[4];
  threadgroup float     s_H_init[9];
  threadgroup float     s_H_cur[9];
  threadgroup float     s_H_cand[9];
  threadgroup uint8_t   s_grid[S6B_MAX_GRID_SZ];
  threadgroup S6bSeg    s_segs[S6B_MAX_SEGS];
  threadgroup S6bSample s_samples[S6B_MAX_SAMPLES];
  threadgroup uint      s_sg_cnt[4];
  threadgroup uint      s_sg_off[4];

  threadgroup float     s_white_C[3];
  threadgroup float     s_black_C[3];
  threadgroup float     s_gm_red[4][18];
  threadgroup float     s_sigma_px;
  threadgroup uint      s_use_coarse;

  threadgroup float     s_H_red[4][36];
  threadgroup float     s_g_red[4][8];
  threadgroup float     s_stat_red[4][4];
  threadgroup float     s_A_mat[36];
  threadgroup float     s_b_vec[8];
  threadgroup float     s_L8[64];
  threadgroup float     s_invA[64];
  threadgroup float     s_fim_stats[3];
  threadgroup float     s_cur_cost;
  threadgroup float     s_init_fine_cost;
  threadgroup float     s_init_fine_cnt;
  threadgroup float     s_lambda;
  threadgroup uint      s_cand_valid;
  threadgroup uint      s_stop_early;
  threadgroup uint      s_did_accept;
  threadgroup uint      s_commit_ok;
  threadgroup float4    s_J_corner_A[4];
  threadgroup float3    s_cov_out[4];
  threadgroup uint      s_cov_ok[4];

  const bool use_dist = s6b_has_distortion(params);

  // -------------------------------------------------------------------------
  // Step 1a: Load metadata (Thread 0) + undistort 4 corners in parallel (lid 0..3)
  // -------------------------------------------------------------------------
  if (lid == 0u) {
    s_ok = 0u;
    GpuTagDetection det = detections[tg_id];
    if (det.valid != 0u && det.tag_id >= 0) {
      uint num_fams = min(params.num_families, GPU_APRILTAG_MAX_FAMILIES);
      uint found_f = num_fams;
      for (uint f = 0u; f < num_fams; ++f) {
        if (family_descs[f].family_id == det.family_id) { found_f = f; break; }
      }
      if (found_f < num_fams && uint(det.tag_id) < family_descs[found_f].ncodes) {
        uint wb = family_descs[found_f].width_at_border;
        uint tw = family_descs[found_f].total_width;
        uint nbits = family_descs[found_f].nbits;
        if (wb > 0u && tw > 0u && tw <= S6B_MAX_GRID_W && nbits <= GPU_APRILTAG_MAX_TAG_BITS) {
          float2 d0 = float2(det.corners[0], det.corners[1]);
          float2 d1 = float2(det.corners[2], det.corners[3]);
          float2 d2 = float2(det.corners[4], det.corners[5]);
          float2 d3 = float2(det.corners[6], det.corners[7]);
          float darea = s6b_cross2(d0, d1) + s6b_cross2(d1, d2) +
                        s6b_cross2(d2, d3) + s6b_cross2(d3, d0);
          if (isfinite(darea) && fabs(darea) >= 16.0f) {
            s_fidx = found_f;
            s_wb = wb;
            s_tw = tw;
            s_nbits = nbits;
            s_tag_id = uint(det.tag_id);
            s_rev = (family_descs[found_f].reversed_border != 0u) ? 1u : 0u;
            s_border_start = (int(tw) - int(wb)) / 2;
            s_winding_sign = (darea >= 0.0f) ? 1.0f : -1.0f;
            s_init_d[0] = d0; s_init_d[1] = d1; s_init_d[2] = d2; s_init_d[3] = d3;
            s_cur_d[0]  = d0; s_cur_d[1]  = d1; s_cur_d[2]  = d2; s_cur_d[3]  = d3;
            float min_e = min(min(length(d1 - d0), length(d2 - d1)),
                              min(length(d3 - d2), length(d0 - d3)));
            s_avg_cell_px = min_e / float(wb);
            float max_shift = max(4.0f, 0.25f * min_e);
            s_max_shift_sq = max_shift * max_shift;
            s_sigma_px = 0.65f;
            s_lambda = 5e-3f;
            s_init_fine_cost = 0.0f;
            s_init_fine_cnt = 0.0f;
            s_stop_early = 0u;
            s_use_coarse = 0u;
            s_did_accept = 0u;
            s_nsegs = 0u;
            s_ok = 1u;
          }
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (s_ok == 0u) return;

  const uint fidx = s_fidx;
  const uint tw = s_tw;
  const uint wb = s_wb;
  const bool rev = (s_rev != 0u);
  const int bs = s_border_start;
  const float inv_wb = 1.0f / float(wb);
  const float cell_uv_step = 2.0f * inv_wb;
  const uint total_cells = tw * tw;

  // Step 1b: Parallel corner undistortion (4 lanes) + parallel grid build (all lanes)!
  if (lid < 4u) {
    s_init_u[lid] = use_dist ? s6b_undistort(params, s_init_d[lid]) : s_init_d[lid];
  }
  if (lid < total_cells) {
    uint gy = lid / tw;
    uint gx = lid - gy * tw;
    int wb_white = int(wb) + (rev ? 0 : 2);
    int wbs = (int(tw) - wb_white) / 2;
    int wbe = wbs + wb_white - 1;
    bool on_white_ring = (wbs >= 0 && wb_white >= 1 && (wbs + wb_white) <= int(tw)) &&
                         (((int(gy) == wbs || int(gy) == wbe) && int(gx) >= wbs && int(gx) <= wbe) ||
                          ((int(gx) == wbs || int(gx) == wbe) && int(gy) >= wbs && int(gy) <= wbe));
    s_grid[lid] = on_white_ring ? 1u : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Stamp payload bits + compute initial homography in parallel.
  if (lid < s_nbits) {
    uint64_t code = family_codes[family_descs[fidx].code_offset + s_tag_id];
    int gx = int(family_descs[fidx].bit_x[lid]) + bs;
    int gy = int(family_descs[fidx].bit_y[lid]) + bs;
    if (gx >= 0 && gx < int(tw) && gy >= 0 && gy < int(tw)) {
      s_grid[uint(gy) * tw + uint(gx)] = uint8_t((code >> (s_nbits - 1u - lid)) & 1ull);
    }
  }
  if (lid == 127u) {
    if (s6b_compute_homography_tg(s_init_u[3], s_init_u[2], s_init_u[1], s_init_u[0], s_H_init)) {
      for (uint k = 0u; k < 9u; ++k) s_H_cur[k] = s_H_init[k];
    } else {
      s_ok = 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (s_ok == 0u) return;

  // Step 1c: Parallel cell-edge segment compaction using SIMD prefix sums!
  // Pass 0: vertical edges (tw * (tw-1) <= 132), Pass 1: horizontal edges ((tw-1) * tw <= 132).
  const uint n_pairs = tw * (tw - 1u);
  for (uint orient = 0u; orient < 2u; ++orient) {
    for (uint base = 0u; base < n_pairs; base += 128u) {
      uint pidx = base + lid;
      bool is_edge = false;
      S6bSeg seg{};
      if (pidx < n_pairs) {
        if (orient == 0u) {
          uint gy = pidx / (tw - 1u);
          uint gx = pidx - gy * (tw - 1u);
          uint8_t vl = s_grid[gy * tw + gx];
          uint8_t vr = s_grid[gy * tw + gx + 1u];
          if (vl != vr) {
            is_edge = true;
            float nu = (vr > vl) ? 1.0f : -1.0f;
            uint8_t cb_w = (vr > vl) ? ((gx + 2u < tw) ? s_grid[gy * tw + gx + 2u] : 1u)
                                     : ((gx >= 1u)     ? s_grid[gy * tw + gx - 1u] : 1u);
            uint8_t cb_b = (vr > vl) ? ((gx >= 1u)     ? s_grid[gy * tw + gx - 1u] : 0u)
                                     : ((gx + 2u < tw) ? s_grid[gy * tw + gx + 2u] : 0u);
            seg.u0 = -1.0f + 2.0f * float(int(gx) + 1 - bs) * inv_wb;
            seg.v0 = -1.0f + 2.0f * float(int(gy) - bs) * inv_wb;
            seg.du = 0.0f;
            seg.dv = cell_uv_step;
            seg.nu = nu;
            seg.nv = 0.0f;
            seg.asym = float(int(cb_w) + int(cb_b) - 1);
          }
        } else {
          uint gy = pidx / tw;
          uint gx = pidx - gy * tw;
          uint8_t vt = s_grid[gy * tw + gx];
          uint8_t vb = s_grid[(gy + 1u) * tw + gx];
          if (vt != vb) {
            is_edge = true;
            float nv = (vb > vt) ? 1.0f : -1.0f;
            uint8_t cb_w = (vb > vt) ? ((gy + 2u < tw) ? s_grid[(gy + 2u) * tw + gx] : 1u)
                                     : ((gy >= 1u)     ? s_grid[(gy - 1u) * tw + gx] : 1u);
            uint8_t cb_b = (vb > vt) ? ((gy >= 1u)     ? s_grid[(gy - 1u) * tw + gx] : 0u)
                                     : ((gy + 2u < tw) ? s_grid[(gy + 2u) * tw + gx] : 0u);
            seg.u0 = -1.0f + 2.0f * float(int(gx) - bs) * inv_wb;
            seg.v0 = -1.0f + 2.0f * float(int(gy) + 1 - bs) * inv_wb;
            seg.du = cell_uv_step;
            seg.dv = 0.0f;
            seg.nu = 0.0f;
            seg.nv = nv;
            seg.asym = float(int(cb_w) + int(cb_b) - 1);
          }
        }
      }
      uint flag = is_edge ? 1u : 0u;
      uint lane_off = simd_prefix_exclusive_sum(flag);
      uint sg_tot = simd_sum(flag);
      if (simd_lane == 0u) s_sg_cnt[simd_gid] = sg_tot;
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (lid == 0u) {
        uint run = s_nsegs;
        for (uint g = 0u; g < 4u; ++g) {
          s_sg_off[g] = run;
          run += s_sg_cnt[g];
        }
        s_nsegs = run;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (is_edge) {
        uint dst = s_sg_off[simd_gid] + lane_off;
        if (dst < S6B_MAX_SEGS) s_segs[dst] = seg;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  // Parallel expansion of up to 256 structured edge samples (<= 2 samples per thread!).
  uint nsegs = min(s_nsegs, S6B_MAX_SEGS);
  if (nsegs < 12u) return;

  uint pts_per_seg = 1u;
  if (s_avg_cell_px >= 3.0f) {
    if (nsegs * 3u <= S6B_MAX_SAMPLES) pts_per_seg = 3u;
    else if (nsegs * 2u <= S6B_MAX_SAMPLES) pts_per_seg = 2u;
  }
  uint raw_samples = nsegs * pts_per_seg;
  uint nsamples = min(raw_samples, S6B_MAX_SAMPLES);
  for (uint slot = 0u; slot < 2u; ++slot) {
    uint si = lid + slot * 128u;
    if (si < nsamples) {
      uint idx_map = (raw_samples <= S6B_MAX_SAMPLES) ? si : ((si * raw_samples) / S6B_MAX_SAMPLES);
      uint seg_i = idx_map / pts_per_seg;
      uint sub_i = idx_map - seg_i * pts_per_seg;
      float frac = (pts_per_seg == 3u)
                       ? ((sub_i == 0u) ? 0.30f : ((sub_i == 1u) ? 0.50f : 0.70f))
                       : ((pts_per_seg == 2u) ? ((sub_i == 0u) ? 0.34f : 0.66f) : 0.50f);
      S6bSeg sg = s_segs[seg_i];
      s_samples[si] = S6bSample{sg.u0 + frac * sg.du, sg.v0 + frac * sg.dv, sg.nu, sg.nv, sg.asym};
    }
  }
  if (lid == 0u) s_nsamples = nsamples;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Each thread keeps its <= 2 assigned samples in registers for the entire solve!
  const bool has_s0 = (lid < nsamples);
  const bool has_s1 = (lid + 128u < nsamples);
  const S6bSample sp0 = has_s0 ? s_samples[lid] : S6bSample{0, 0, 1, 0, 0};
  const S6bSample sp1 = has_s1 ? s_samples[lid + 128u] : S6bSample{0, 0, 1, 0, 0};
  const uint max_iters = clamp(params.photometric_max_iters, 1u, 12u);

  // Per-slot cached geometry/samples shared between sigma_px fit, LM Jacobian, and trial check.
  float4 c_A0 = float4(0.0f), c_A1 = float4(0.0f);
  float2 c_nd0 = float2(1.0f, 0.0f), c_nd1 = float2(1.0f, 0.0f);
  float  c_Lpx0 = 0.0f, c_Lpx1 = 0.0f;
  float  c_v0_0 = -1.0f, c_v0_1 = -1.0f;
  float  c_g0 = 0.0f, c_g1 = 0.0f;

  // -------------------------------------------------------------------------
  // Step 2: Adaptive Coarse-to-Fine Huber/Cauchy LM-ESM Loop
  // -------------------------------------------------------------------------
  for (uint iter = 0u; iter < max_iters; ++iter) {
    const bool do_illum_fit = (iter == 0u) || ((s_use_coarse != 0u) && iter == 2u);
    if (do_illum_fit) {
      // Cache each cell's intensity & geometry once across ipass = 0, 1 (2x fewer fetches!).
      uint8_t cell_cv = 0u;
      float cell_w0 = 0.0f, cell_tu = 0.0f, cell_tv = 0.0f, cell_val = -1.0f;
      if (lid < total_cells) {
        uint gy = lid / tw;
        uint gx = lid - gy * tw;
        cell_cv = s_grid[lid];
        bool is_outer_ring = (gx == 0u || gx + 1u == tw || gy == 0u || gy + 1u == tw);
        uint same_n = 0u;
        if (gx > 0u && s_grid[lid - 1u] == cell_cv) same_n++;
        if (gx + 1u < tw && s_grid[lid + 1u] == cell_cv) same_n++;
        if (gy > 0u && s_grid[lid - tw] == cell_cv) same_n++;
        if (gy + 1u < tw && s_grid[lid + tw] == cell_cv) same_n++;
        cell_w0 = (is_outer_ring && !rev) ? 0.35f : (1.2f + 1.5f * float(same_n));

        cell_tu = -1.0f + 2.0f * (float(int(gx) - bs) + 0.5f) * inv_wb;
        cell_tv = -1.0f + 2.0f * (float(int(gy) - bs) + 0.5f) * inv_wb;
        float2 pu = s6b_project_tg(s_H_cur, cell_tu, cell_tv);
        float2 pd = use_dist ? s6b_distort(params, pu) : pu;
        cell_val = s6b_sample_bilinear(
            full_gray, params.full_width, params.full_height, params.full_stride, pd.x, pd.y);
      }

      for (uint ipass = 0u; ipass < 2u; ++ipass) {
        float wa00 = 0.0f, wa01 = 0.0f, wa02 = 0.0f, wa11 = 0.0f, wa12 = 0.0f, wa22 = 0.0f;
        float wb0 = 0.0f, wb1 = 0.0f, wb2 = 0.0f;
        float ba00 = 0.0f, ba01 = 0.0f, ba02 = 0.0f, ba11 = 0.0f, ba12 = 0.0f, ba22 = 0.0f;
        float bb0 = 0.0f, bb1 = 0.0f, bb2 = 0.0f;

        if (lid < total_cells && cell_val >= 0.0f) {
          float w = cell_w0;
          if (ipass > 0u) {
            float pred = (cell_cv != 0u)
                ? (s_white_C[0] * cell_tu + s_white_C[1] * cell_tv + s_white_C[2])
                : (s_black_C[0] * cell_tu + s_black_C[1] * cell_tv + s_black_C[2]);
            w *= s6b_huber_weight(cell_val - pred, 14.0f);
          }
          if (cell_cv != 0u) {
            wa00 = w * cell_tu * cell_tu; wa01 = w * cell_tu * cell_tv; wa02 = w * cell_tu;
            wa11 = w * cell_tv * cell_tv; wa12 = w * cell_tv;           wa22 = w;
            wb0  = w * cell_tu * cell_val; wb1 = w * cell_tv * cell_val; wb2 = w * cell_val;
          } else {
            ba00 = w * cell_tu * cell_tu; ba01 = w * cell_tu * cell_tv; ba02 = w * cell_tu;
            ba11 = w * cell_tv * cell_tv; ba12 = w * cell_tv;           ba22 = w;
            bb0  = w * cell_tu * cell_val; bb1 = w * cell_tv * cell_val; bb2 = w * cell_val;
          }
        }

        wa00 = simd_sum(wa00); wa01 = simd_sum(wa01); wa02 = simd_sum(wa02);
        wa11 = simd_sum(wa11); wa12 = simd_sum(wa12); wa22 = simd_sum(wa22);
        wb0  = simd_sum(wb0);  wb1  = simd_sum(wb1);  wb2  = simd_sum(wb2);
        ba00 = simd_sum(ba00); ba01 = simd_sum(ba01); ba02 = simd_sum(ba02);
        ba11 = simd_sum(ba11); ba12 = simd_sum(ba12); ba22 = simd_sum(ba22);
        bb0  = simd_sum(bb0);  bb1  = simd_sum(bb1);  bb2  = simd_sum(bb2);

        if (simd_lane == 0u) {
          s_gm_red[simd_gid][0]  = wa00; s_gm_red[simd_gid][1]  = wa01; s_gm_red[simd_gid][2]  = wa02;
          s_gm_red[simd_gid][3]  = wa11; s_gm_red[simd_gid][4]  = wa12; s_gm_red[simd_gid][5]  = wa22;
          s_gm_red[simd_gid][6]  = wb0;  s_gm_red[simd_gid][7]  = wb1;  s_gm_red[simd_gid][8]  = wb2;
          s_gm_red[simd_gid][9]  = ba00; s_gm_red[simd_gid][10] = ba01; s_gm_red[simd_gid][11] = ba02;
          s_gm_red[simd_gid][12] = ba11; s_gm_red[simd_gid][13] = ba12; s_gm_red[simd_gid][14] = ba22;
          s_gm_red[simd_gid][15] = bb0;  s_gm_red[simd_gid][16] = bb1;  s_gm_red[simd_gid][17] = bb2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lid == 0u) {
          float g[18];
          for (uint k = 0u; k < 18u; ++k) {
            g[k] = s_gm_red[0][k] + s_gm_red[1][k] + s_gm_red[2][k] + s_gm_red[3][k];
          }
          bool w_ok = s6b_solve_plane(g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7], g[8], s_white_C);
          bool b_ok = s6b_solve_plane(g[9], g[10], g[11], g[12], g[13], g[14], g[15], g[16], g[17], s_black_C);
          if (!w_ok || !b_ok || (s_white_C[2] - s_black_C[2]) < 10.0f) {
            if (iter == 0u) s_ok = 0u;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s_ok == 0u) return;
      }

      // Estimate pixel-space PSF width sigma_px & initial misalignment (<= 2 samples/thread),
      // and cache (A, n_d, L_px, v0, g_n) so fine LM evaluation at this iter reuses them!
      c_v0_0 = -1.0f; c_v0_1 = -1.0f;
      c_Lpx0 = 0.0f;  c_Lpx1 = 0.0f;
      float l_spx_sum = 0.0f, l_spx_cnt = 0.0f;
      float l_mis_sum = 0.0f, l_mis_cnt = 0.0f;
      for (uint slot = 0u; slot < 2u; ++slot) {
        if ((slot == 0u && !has_s0) || (slot == 1u && !has_s1)) continue;
        S6bSample sp = (slot == 0u) ? sp0 : sp1;
        float iw = s_white_C[0] * sp.u + s_white_C[1] * sp.v + s_white_C[2];
        float ib = s_black_C[0] * sp.u + s_black_C[1] * sp.v + s_black_C[2];
        float contrast = iw - ib;
        if (contrast < 12.0f) continue;
        float4 Jproj, Jdist;
        float2 pu = s6b_project_with_jac_tg(s_H_cur, sp.u, sp.v, Jproj);
        float2 pd = s6b_distort_with_jacobian(params, pu, Jdist);
        float4 A = s6b_mul2x2(Jdist, Jproj);
        float2 v_cell = float2(A.x * sp.nu + A.y * sp.nv,
                               A.z * sp.nu + A.w * sp.nv) * cell_uv_step;
        float L_px = length(v_cell);
        if (L_px < 0.6f || !isfinite(L_px)) continue;
        float2 n_d = v_cell / L_px;
        float h = clamp(0.16f * L_px, 0.40f, 0.65f);
        float v0 = s6b_sample_bilinear(full_gray, params.full_width, params.full_height, params.full_stride,
                                       pd.x, pd.y);
        float vp = s6b_sample_bilinear(full_gray, params.full_width, params.full_height, params.full_stride,
                                       pd.x + h * n_d.x, pd.y + h * n_d.y);
        float vm = s6b_sample_bilinear(full_gray, params.full_width, params.full_height, params.full_stride,
                                       pd.x - h * n_d.x, pd.y - h * n_d.y);
        if (v0 < 0.0f || vp < 0.0f || vm < 0.0f) continue;
        float g_n = (vp - vm) / (2.0f * h);
        if (slot == 0u) {
          c_A0 = A; c_nd0 = n_d; c_Lpx0 = L_px; c_v0_0 = v0; c_g0 = g_n;
        } else {
          c_A1 = A; c_nd1 = n_d; c_Lpx1 = L_px; c_v0_1 = v0; c_g1 = g_n;
        }
        if (L_px >= 0.75f) {
          float r0 = (v0 - 0.5f * (iw + ib)) / contrast;
          l_mis_sum += s6b_huber_rho(r0, 0.20f);
          l_mis_cnt += 1.0f;
          if (fabs(r0) < 0.25f && g_n > 0.05f * contrast / max(L_px, 2.0f)) {
            float s_px = g_n / contrast;
            if (s_px > 0.05f && s_px < 2.0f) {
              l_spx_sum += s_px;
              l_spx_cnt += 1.0f;
            }
          }
        }
      }
      l_spx_sum = simd_sum(l_spx_sum);
      l_spx_cnt = simd_sum(l_spx_cnt);
      l_mis_sum = simd_sum(l_mis_sum);
      l_mis_cnt = simd_sum(l_mis_cnt);
      if (simd_lane == 0u) {
        s_stat_red[simd_gid][0] = l_spx_sum;
        s_stat_red[simd_gid][1] = l_spx_cnt;
        s_stat_red[simd_gid][2] = l_mis_sum;
        s_stat_red[simd_gid][3] = l_mis_cnt;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (lid == 0u) {
        float ss = s_stat_red[0][0] + s_stat_red[1][0] + s_stat_red[2][0] + s_stat_red[3][0];
        float sc = s_stat_red[0][1] + s_stat_red[1][1] + s_stat_red[2][1] + s_stat_red[3][1];
        float ms = s_stat_red[0][2] + s_stat_red[1][2] + s_stat_red[2][2] + s_stat_red[3][2];
        float mc = s_stat_red[0][3] + s_stat_red[1][3] + s_stat_red[2][3] + s_stat_red[3][3];
        float sig_px = 0.60f;
        if (sc >= 4.0f && ss > 1e-3f) {
          sig_px = clamp(0.39894228f / (ss / sc), 0.45f, 3.50f);
        }
        s_sigma_px = sig_px;
        if (iter == 0u) {
          float mean_mis = (mc >= 8.0f) ? (ms / mc) : 0.0f;
          s_use_coarse = (s_avg_cell_px >= 3.5f && max_iters >= 4u && mean_mis > 0.012f) ? 1u : 0u;
        }
        s_lambda = 5e-3f;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (s_stop_early != 0u) break;

    const bool is_coarse = (s_use_coarse != 0u) && (iter < 2u);
    const bool reuse_illum_samples = do_illum_fit && !is_coarse;
    const float coarse_step_cap = (iter == 0u) ? 2.50f : 1.00f;
    const float coarse_cell_frac = (iter == 0u) ? 0.28f : 0.16f;
    const float delta_rob = is_coarse ? ((iter == 0u) ? 0.28f : 0.22f) : 0.14f;
    const float sigma_px = s_sigma_px;

    // Register-native float4 evaluation (<= 2 samples per thread, zero local array spills!).
    float4 j0_lo = float4(0.0f), j0_hi = float4(0.0f);
    float4 j1_lo = float4(0.0f), j1_hi = float4(0.0f);
    float r0_v = 0.0f, w0_v = 0.0f, rho0_v = 0.0f, ok0_v = 0.0f;
    float r1_v = 0.0f, w1_v = 0.0f, rho1_v = 0.0f, ok1_v = 0.0f;

    for (uint slot = 0u; slot < 2u; ++slot) {
      if ((slot == 0u && !has_s0) || (slot == 1u && !has_s1)) continue;
      S6bSample sp = (slot == 0u) ? sp0 : sp1;
      float iw = s_white_C[0] * sp.u + s_white_C[1] * sp.v + s_white_C[2];
      float ib = s_black_C[0] * sp.u + s_black_C[1] * sp.v + s_black_C[2];
      float contrast = iw - ib;
      if (contrast < 12.0f) continue;

      float4 A;
      float2 n_d;
      float L_px = 0.0f;
      float val_obs = -1.0f;
      float g_img = 0.0f;
      float sigma_filter_px = 0.0f;

      if (reuse_illum_samples) {
        A = (slot == 0u) ? c_A0 : c_A1;
        n_d = (slot == 0u) ? c_nd0 : c_nd1;
        L_px = (slot == 0u) ? c_Lpx0 : c_Lpx1;
        val_obs = (slot == 0u) ? c_v0_0 : c_v0_1;
        g_img = (slot == 0u) ? c_g0 : c_g1;
      } else {
        float4 Jproj, Jdist;
        float2 pu = s6b_project_with_jac_tg(s_H_cur, sp.u, sp.v, Jproj);
        float2 pd = s6b_distort_with_jacobian(params, pu, Jdist);
        A = s6b_mul2x2(Jdist, Jproj);
        float2 v_cell = float2(A.x * sp.nu + A.y * sp.nv,
                               A.z * sp.nu + A.w * sp.nv) * cell_uv_step;
        L_px = length(v_cell);
        if (slot == 0u) c_Lpx0 = L_px; else c_Lpx1 = L_px;
        if (L_px < 0.6f || !isfinite(L_px)) continue;
        n_d = v_cell / L_px;

        if (is_coarse) {
          float st = min(coarse_step_cap, coarse_cell_frac * L_px);
          if (s6b_coarse_5tap(params, full_gray, pd, n_d, st, val_obs, g_img)) {
            sigma_filter_px = st;
          }
        } else {
          float h = clamp(0.16f * L_px, 0.40f, 0.65f);
          float v_0 = s6b_sample_bilinear(full_gray, params.full_width, params.full_height, params.full_stride,
                                          pd.x, pd.y);
          float v_p = s6b_sample_bilinear(full_gray, params.full_width, params.full_height, params.full_stride,
                                          pd.x + h * n_d.x, pd.y + h * n_d.y);
          float v_m = s6b_sample_bilinear(full_gray, params.full_width, params.full_height, params.full_stride,
                                          pd.x - h * n_d.x, pd.y - h * n_d.y);
          if (v_0 >= 0.0f && v_p >= 0.0f && v_m >= 0.0f) {
            val_obs = v_0;
            g_img = (v_p - v_m) / (2.0f * h);
          }
        }
      }
      if (val_obs < 0.0f || L_px < 0.6f) continue;

      float phi_bleed = 0.0f;
      if (!is_coarse && sp.asym != 0.0f) {
        float inv_sig_cell = L_px / max(sigma_px, 0.45f);
        if (inv_sig_cell < 5.5f) phi_bleed = s6b_phi_neg(inv_sig_cell);
      }
      float target = ib + contrast * (0.5f + sp.asym * phi_bleed);
      float r = (val_obs - target) / contrast;
      if (!isfinite(r)) continue;

      // Accumulate objective cost consistently across all valid samples (matching trial & Step 3).
      float rv = is_coarse ? s6b_huber_rho(r, delta_rob) : s6b_cauchy_rho(r, delta_rob);
      if (slot == 0u) {
        rho0_v = rv; ok0_v = 1.0f;
      } else {
        rho1_v = rv; ok1_v = 1.0f;
      }

      float sig_eff = sqrt(sigma_px * sigma_px + sigma_filter_px * sigma_filter_px);
      float g_tmpl_norm = 0.39894228f / sig_eff;
      float g_img_norm = max(g_img / contrast, 0.0f);
      if (fabs(r) < 0.20f && g_img_norm < 0.08f * g_tmpl_norm) continue;

      float g_esm = 0.5f * (g_img_norm + g_tmpl_norm);
      float gx_d = g_esm * n_d.x;
      float gy_d = g_esm * n_d.y;
      float gu = gx_d * A.x + gy_d * A.z;
      float gv = gx_d * A.y + gy_d * A.w;
      float gdot = gu * sp.u + gv * sp.v;

      float4 jl = float4(gu * sp.u, gu * sp.v, gu, gv * sp.u);
      float4 jh = float4(gv * sp.v, gv, -gdot * sp.u, -gdot * sp.v);
      float wv = is_coarse ? s6b_huber_weight(r, delta_rob) : s6b_cauchy_weight(r, delta_rob);
      // When white is saturated in lifted-black overexposed frames, downweight outer
      // border edges (which clip asymmetrically inward) so symmetric interior edges govern scale.
      if (iw >= 250.0f && ib >= 35.0f && (fabs(sp.u) > 0.99f || fabs(sp.v) > 0.99f)) {
        wv *= 0.25f;
      }
      if (slot == 0u) {
        j0_lo = jl; j0_hi = jh; r0_v = r; w0_v = wv;
      } else {
        j1_lo = jl; j1_hi = jh; r1_v = r; w1_v = wv;
      }
    }

    // Unrolled register-native SIMD reduction of 8x8 symmetric JtWJ (36) + JtWr (8).
    float4 w0j_lo = w0_v * j0_lo, w0j_hi = w0_v * j0_hi;
    float4 w1j_lo = w1_v * j1_lo, w1j_hi = w1_v * j1_hi;

    float g0 = simd_sum(w0j_lo.x * r0_v + w1j_lo.x * r1_v);
    float g1 = simd_sum(w0j_lo.y * r0_v + w1j_lo.y * r1_v);
    float g2 = simd_sum(w0j_lo.z * r0_v + w1j_lo.z * r1_v);
    float g3 = simd_sum(w0j_lo.w * r0_v + w1j_lo.w * r1_v);
    float g4 = simd_sum(w0j_hi.x * r0_v + w1j_hi.x * r1_v);
    float g5 = simd_sum(w0j_hi.y * r0_v + w1j_hi.y * r1_v);
    float g6 = simd_sum(w0j_hi.z * r0_v + w1j_hi.z * r1_v);
    float g7 = simd_sum(w0j_hi.w * r0_v + w1j_hi.w * r1_v);

    float h00 = simd_sum(w0j_lo.x * j0_lo.x + w1j_lo.x * j1_lo.x);
    float h01 = simd_sum(w0j_lo.x * j0_lo.y + w1j_lo.x * j1_lo.y);
    float h02 = simd_sum(w0j_lo.x * j0_lo.z + w1j_lo.x * j1_lo.z);
    float h03 = simd_sum(w0j_lo.x * j0_lo.w + w1j_lo.x * j1_lo.w);
    float h04 = simd_sum(w0j_lo.x * j0_hi.x + w1j_lo.x * j1_hi.x);
    float h05 = simd_sum(w0j_lo.x * j0_hi.y + w1j_lo.x * j1_hi.y);
    float h06 = simd_sum(w0j_lo.x * j0_hi.z + w1j_lo.x * j1_hi.z);
    float h07 = simd_sum(w0j_lo.x * j0_hi.w + w1j_lo.x * j1_hi.w);

    float h11 = simd_sum(w0j_lo.y * j0_lo.y + w1j_lo.y * j1_lo.y);
    float h12 = simd_sum(w0j_lo.y * j0_lo.z + w1j_lo.y * j1_lo.z);
    float h13 = simd_sum(w0j_lo.y * j0_lo.w + w1j_lo.y * j1_lo.w);
    float h14 = simd_sum(w0j_lo.y * j0_hi.x + w1j_lo.y * j1_hi.x);
    float h15 = simd_sum(w0j_lo.y * j0_hi.y + w1j_lo.y * j1_hi.y);
    float h16 = simd_sum(w0j_lo.y * j0_hi.z + w1j_lo.y * j1_hi.z);
    float h17 = simd_sum(w0j_lo.y * j0_hi.w + w1j_lo.y * j1_hi.w);

    float h22 = simd_sum(w0j_lo.z * j0_lo.z + w1j_lo.z * j1_lo.z);
    float h23 = simd_sum(w0j_lo.z * j0_lo.w + w1j_lo.z * j1_lo.w);
    float h24 = simd_sum(w0j_lo.z * j0_hi.x + w1j_lo.z * j1_hi.x);
    float h25 = simd_sum(w0j_lo.z * j0_hi.y + w1j_lo.z * j1_hi.y);
    float h26 = simd_sum(w0j_lo.z * j0_hi.z + w1j_lo.z * j1_hi.z);
    float h27 = simd_sum(w0j_lo.z * j0_hi.w + w1j_lo.z * j1_hi.w);

    float h33 = simd_sum(w0j_lo.w * j0_lo.w + w1j_lo.w * j1_lo.w);
    float h34 = simd_sum(w0j_lo.w * j0_hi.x + w1j_lo.w * j1_hi.x);
    float h35 = simd_sum(w0j_lo.w * j0_hi.y + w1j_lo.w * j1_hi.y);
    float h36 = simd_sum(w0j_lo.w * j0_hi.z + w1j_lo.w * j1_hi.z);
    float h37 = simd_sum(w0j_lo.w * j0_hi.w + w1j_lo.w * j1_hi.w);

    float h44 = simd_sum(w0j_hi.x * j0_hi.x + w1j_hi.x * j1_hi.x);
    float h45 = simd_sum(w0j_hi.x * j0_hi.y + w1j_hi.x * j1_hi.y);
    float h46 = simd_sum(w0j_hi.x * j0_hi.z + w1j_hi.x * j1_hi.z);
    float h47 = simd_sum(w0j_hi.x * j0_hi.w + w1j_hi.x * j1_hi.w);

    float h55 = simd_sum(w0j_hi.y * j0_hi.y + w1j_hi.y * j1_hi.y);
    float h56 = simd_sum(w0j_hi.y * j0_hi.z + w1j_hi.y * j1_hi.z);
    float h57 = simd_sum(w0j_hi.y * j0_hi.w + w1j_hi.y * j1_hi.w);

    float h66 = simd_sum(w0j_hi.z * j0_hi.z + w1j_hi.z * j1_hi.z);
    float h67 = simd_sum(w0j_hi.z * j0_hi.w + w1j_hi.z * j1_hi.w);
    float h77 = simd_sum(w0j_hi.w * j0_hi.w + w1j_hi.w * j1_hi.w);

    float scost = simd_sum(rho0_v + rho1_v);
    float scnt  = simd_sum(ok0_v + ok1_v);
    float swr2  = simd_sum(w0_v * r0_v * r0_v + w1_v * r1_v * r1_v);
    float sw    = simd_sum(w0_v + w1_v);
    float sw2   = simd_sum(w0_v * w0_v + w1_v * w1_v);

    if (simd_lane == 0u) {
      s_g_red[simd_gid][0] = g0; s_g_red[simd_gid][1] = g1; s_g_red[simd_gid][2] = g2; s_g_red[simd_gid][3] = g3;
      s_g_red[simd_gid][4] = g4; s_g_red[simd_gid][5] = g5; s_g_red[simd_gid][6] = g6; s_g_red[simd_gid][7] = g7;

      s_H_red[simd_gid][0]  = h00; s_H_red[simd_gid][1]  = h01; s_H_red[simd_gid][2]  = h02; s_H_red[simd_gid][3]  = h03;
      s_H_red[simd_gid][4]  = h04; s_H_red[simd_gid][5]  = h05; s_H_red[simd_gid][6]  = h06; s_H_red[simd_gid][7]  = h07;
      s_H_red[simd_gid][8]  = h11; s_H_red[simd_gid][9]  = h12; s_H_red[simd_gid][10] = h13; s_H_red[simd_gid][11] = h14;
      s_H_red[simd_gid][12] = h15; s_H_red[simd_gid][13] = h16; s_H_red[simd_gid][14] = h17;
      s_H_red[simd_gid][15] = h22; s_H_red[simd_gid][16] = h23; s_H_red[simd_gid][17] = h24; s_H_red[simd_gid][18] = h25;
      s_H_red[simd_gid][19] = h26; s_H_red[simd_gid][20] = h27;
      s_H_red[simd_gid][21] = h33; s_H_red[simd_gid][22] = h34; s_H_red[simd_gid][23] = h35; s_H_red[simd_gid][24] = h36;
      s_H_red[simd_gid][25] = h37;
      s_H_red[simd_gid][26] = h44; s_H_red[simd_gid][27] = h45; s_H_red[simd_gid][28] = h46; s_H_red[simd_gid][29] = h47;
      s_H_red[simd_gid][30] = h55; s_H_red[simd_gid][31] = h56; s_H_red[simd_gid][32] = h57;
      s_H_red[simd_gid][33] = h66; s_H_red[simd_gid][34] = h67; s_H_red[simd_gid][35] = h77;

      s_stat_red[simd_gid][0] = scost;
      s_stat_red[simd_gid][1] = scnt;
      s_stat_red[simd_gid][2] = swr2;
      s_stat_red[simd_gid][3] = sw;
      s_gm_red[simd_gid][0]   = sw2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel sum of 4 SIMD groups across threads 0..35 (and 0..7 for b).
    if (lid < 36u) {
      s_A_mat[lid] = s_H_red[0][lid] + s_H_red[1][lid] + s_H_red[2][lid] + s_H_red[3][lid];
    }
    if (lid < 8u) {
      s_b_vec[lid] = s_g_red[0][lid] + s_g_red[1][lid] + s_g_red[2][lid] + s_g_red[3][lid];
    }
    if (lid == 0u) {
      float tot_cnt = s_stat_red[0][1] + s_stat_red[1][1] + s_stat_red[2][1] + s_stat_red[3][1];
      float tot_cost = s_stat_red[0][0] + s_stat_red[1][0] + s_stat_red[2][0] + s_stat_red[3][0];
      if (tot_cnt < 12.0f) {
        s_stop_early = 1u;
      } else {
        s_cur_cost = tot_cost / tot_cnt;
        if (iter == 0u && !is_coarse) {
          s_init_fine_cost = s_cur_cost;
          s_init_fine_cnt = tot_cnt;
        }
        if (!is_coarse) {
          s_fim_stats[0] = s_stat_red[0][2] + s_stat_red[1][2] + s_stat_red[2][2] + s_stat_red[3][2];
          s_fim_stats[1] = s_stat_red[0][3] + s_stat_red[1][3] + s_stat_red[2][3] + s_stat_red[3][3];
          s_fim_stats[2] = s_gm_red[0][0]   + s_gm_red[1][0]   + s_gm_red[2][0]   + s_gm_red[3][0];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s_stop_early != 0u) break;

    for (uint trial = 0u; trial < 2u; ++trial) {
      // 8-lane SIMD-register Cholesky factorization + solve + parallel 4-lane corner check!
      if (simd_gid == 0u) {
        if (simd_lane == 0u) s_cand_valid = 0u;
        const float lam = s_lambda;
        const uint row = min(simd_lane, 7u);
        float r0 = s_A_mat[s6b_sym_idx(row, 0u)];
        float r1 = s_A_mat[s6b_sym_idx(row, 1u)];
        float r2 = s_A_mat[s6b_sym_idx(row, 2u)];
        float r3 = s_A_mat[s6b_sym_idx(row, 3u)];
        float r4 = s_A_mat[s6b_sym_idx(row, 4u)];
        float r5 = s_A_mat[s6b_sym_idx(row, 5u)];
        float r6 = s_A_mat[s6b_sym_idx(row, 6u)];
        float r7 = s_A_mat[s6b_sym_idx(row, 7u)];
        if (row == 0u) r0 += lam * max(r0, 1e-3f) + 1e-5f;
        if (row == 1u) r1 += lam * max(r1, 1e-3f) + 1e-5f;
        if (row == 2u) r2 += lam * max(r2, 1e-3f) + 1e-5f;
        if (row == 3u) r3 += lam * max(r3, 1e-3f) + 1e-5f;
        if (row == 4u) r4 += lam * max(r4, 1e-3f) + 1e-5f;
        if (row == 5u) r5 += lam * max(r5, 1e-3f) + 1e-5f;
        if (row == 6u) r6 += lam * max(r6, 1e-3f) + 1e-5f;
        if (row == 7u) r7 += lam * max(r7, 1e-3f) + 1e-5f;

        float l0, l1, l2, l3, l4, l5, l6, l7;
        bool chol_ok = s6b_cholesky_8x8_simd(
            simd_lane, r0, r1, r2, r3, r4, r5, r6, r7,
            l0, l1, l2, l3, l4, l5, l6, l7);
        if (chol_ok) {
          float rhs_i = (simd_lane < 8u) ? -s_b_vec[simd_lane] : 0.0f;
          float4 dm0, dm1;
          s6b_cholesky_solve_8x8_simd(simd_lane, l0, l1, l2, l3, l4, l5, l6, l7, rhs_i, dm0, dm1);
          float max_dm = max(max(max(fabs(dm0.x), fabs(dm0.y)), max(fabs(dm0.z), fabs(dm0.w))),
                             max(max(fabs(dm1.x), fabs(dm1.y)), max(fabs(dm1.z), fabs(dm1.w))));
          float4 h0, h1;
          if (isfinite(max_dm) && max_dm <= 0.35f &&
              s6b_compose_homography_reg(s_H_cur, dm0, dm1, h0, h1)) {
            const float cu[4] = {-1.0f,  1.0f,  1.0f, -1.0f};
            const float cv[4] = { 1.0f,  1.0f, -1.0f, -1.0f};
            uint ck_idx = min(simd_lane, 3u);
            float2 pu_k = s6b_project_reg(h0, h1, cu[ck_idx], cv[ck_idx]);
            float2 cd_k = use_dist ? s6b_distort(params, pu_k) : pu_k;
            float2 c0 = float2(simd_shuffle(cd_k.x, 0u), simd_shuffle(cd_k.y, 0u));
            float2 c1 = float2(simd_shuffle(cd_k.x, 1u), simd_shuffle(cd_k.y, 1u));
            float2 c2 = float2(simd_shuffle(cd_k.x, 2u), simd_shuffle(cd_k.y, 2u));
            float2 c3 = float2(simd_shuffle(cd_k.x, 3u), simd_shuffle(cd_k.y, 3u));
            if (simd_lane == 0u &&
                s6b_check_quad_valid(c0, c1, c2, c3, s_init_d, s_winding_sign, s_max_shift_sq,
                                     params.full_width, params.full_height)) {
              s_H_cand[0] = h0.x; s_H_cand[1] = h0.y; s_H_cand[2] = h0.z; s_H_cand[3] = h0.w;
              s_H_cand[4] = h1.x; s_H_cand[5] = h1.y; s_H_cand[6] = h1.z; s_H_cand[7] = h1.w;
              s_H_cand[8] = 1.0f;
              s_cand_d[0] = c0; s_cand_d[1] = c1; s_cand_d[2] = c2; s_cand_d[3] = c3;
              float2 d0 = c0 - s_cur_d[0], d1 = c1 - s_cur_d[1];
              float2 d2 = c2 - s_cur_d[2], d3 = c3 - s_cur_d[3];
              float max_step_sq = max(max(dot(d0, d0), dot(d1, d1)), max(dot(d2, d2), dot(d3, d3)));
              s_cand_valid = (!is_coarse && max_step_sq < 2.5e-5f) ? 3u : 1u; // < 0.005 px
            }
          }
        }
        if (simd_lane == 0u && s_cand_valid == 0u) s_lambda = min(s_lambda * 8.0f, 1e2f);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint cand_ok = s_cand_valid;
      if (cand_ok == 0u) {
        if (trial == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        continue;
      }

      // Fast <= 2-sample/thread trial cost check using consistent per-sample L_px.
      float t_cost = 0.0f, t_cnt = 0.0f;
      for (uint slot = 0u; slot < 2u; ++slot) {
        if ((slot == 0u && !has_s0) || (slot == 1u && !has_s1)) continue;
        S6bSample sp = (slot == 0u) ? sp0 : sp1;
        float iw = s_white_C[0] * sp.u + s_white_C[1] * sp.v + s_white_C[2];
        float ib = s_black_C[0] * sp.u + s_black_C[1] * sp.v + s_black_C[2];
        float contrast = iw - ib;
        if (contrast < 12.0f) continue;

        float val_obs = -1.0f;
        float phi_bleed = 0.0f;
        if (is_coarse) {
          float4 Jproj, Jdist;
          float2 pu = s6b_project_with_jac_tg(s_H_cand, sp.u, sp.v, Jproj);
          float2 pd = s6b_distort_with_jacobian(params, pu, Jdist);
          float4 A = s6b_mul2x2(Jdist, Jproj);
          float2 v_cell = float2(A.x * sp.nu + A.y * sp.nv,
                                 A.z * sp.nu + A.w * sp.nv) * cell_uv_step;
          float L_px = length(v_cell);
          if (L_px >= 0.6f && isfinite(L_px)) {
            float2 n_d = v_cell / L_px;
            float st = min(coarse_step_cap, coarse_cell_frac * L_px);
            float dummy_g = 0.0f;
            s6b_coarse_5tap(params, full_gray, pd, n_d, st, val_obs, dummy_g);
          }
        } else {
          float L_px = (slot == 0u) ? c_Lpx0 : c_Lpx1;
          if (L_px < 0.6f) continue;
          float2 pu = s6b_project_tg(s_H_cand, sp.u, sp.v);
          float2 pd = use_dist ? s6b_distort(params, pu) : pu;
          val_obs = s6b_sample_bilinear(full_gray, params.full_width, params.full_height, params.full_stride,
                                        pd.x, pd.y);
          if (sp.asym != 0.0f) {
            float inv_sig_cell = L_px / max(sigma_px, 0.45f);
            if (inv_sig_cell < 5.5f) phi_bleed = s6b_phi_neg(inv_sig_cell);
          }
        }
        if (val_obs >= 0.0f) {
          float target = ib + contrast * (0.5f + sp.asym * phi_bleed);
          float r = (val_obs - target) / contrast;
          if (isfinite(r)) {
            t_cost += is_coarse ? s6b_huber_rho(r, delta_rob) : s6b_cauchy_rho(r, delta_rob);
            t_cnt += 1.0f;
          }
        }
      }
      t_cost = simd_sum(t_cost);
      t_cnt  = simd_sum(t_cnt);
      if (simd_lane == 0u) {
        s_stat_red[simd_gid][0] = t_cost;
        s_stat_red[simd_gid][1] = t_cnt;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (lid == 0u) {
        float tc = s_stat_red[0][0] + s_stat_red[1][0] + s_stat_red[2][0] + s_stat_red[3][0];
        float tn = s_stat_red[0][1] + s_stat_red[1][1] + s_stat_red[2][1] + s_stat_red[3][1];
        if (tn >= 12.0f && (tc / tn) <= s_cur_cost * 1.0005f) {
          bool converged = (s_cand_valid == 3u);
          for (uint k = 0u; k < 9u; ++k) s_H_cur[k] = s_H_cand[k];
          for (uint k = 0u; k < 4u; ++k) s_cur_d[k] = s_cand_d[k];
          s_cur_cost = tc / tn;
          s_lambda = max(s_lambda * 0.30f, 1e-5f);
          s_cand_valid = 2u;
          s_did_accept = 1u;
          if (converged) s_stop_early = 1u;
        } else {
          s_lambda = min(s_lambda * 6.0f, 1e2f);
          s_cand_valid = 0u;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint trial_res = s_cand_valid;
      if (trial_res == 2u) break;
      if (trial == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (s_did_accept == 0u) return;

  // -------------------------------------------------------------------------
  // Step 3: Acceptance check (0 fetches when !s_use_coarse!) + Parallel 4-lane
  //         corner commit + 8-lane SIMD Cholesky & Fisher covariance export!
  // -------------------------------------------------------------------------
  if (s_use_coarse == 0u) {
    // Illumination model & sigma_px were fixed at iter 0, so s_init_fine_cost and
    // s_cur_cost are exact apples-to-apples Cauchy costs — skip 512 redundant fetches!
    if (lid == 0u) {
      s_commit_ok = (s_init_fine_cnt >= 12.0f &&
                     s_cur_cost <= s_init_fine_cost * 0.995f) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    const float fine_c = 0.14f;
    const float sigma_px = s_sigma_px;
    float fin_cost = 0.0f, fin_cnt = 0.0f;
    float init_cost = 0.0f, init_cnt = 0.0f;

    for (uint slot = 0u; slot < 2u; ++slot) {
      if ((slot == 0u && !has_s0) || (slot == 1u && !has_s1)) continue;
      S6bSample sp = (slot == 0u) ? sp0 : sp1;
      float iw = s_white_C[0] * sp.u + s_white_C[1] * sp.v + s_white_C[2];
      float ib = s_black_C[0] * sp.u + s_black_C[1] * sp.v + s_black_C[2];
      float contrast = iw - ib;
      if (contrast < 12.0f) continue;

      float L_px = (slot == 0u) ? c_Lpx0 : c_Lpx1;
      float phi_bleed = 0.0f;
      if (sp.asym != 0.0f && L_px >= 0.6f) {
        float inv_sig_cell = L_px / max(sigma_px, 0.45f);
        if (inv_sig_cell < 5.5f) phi_bleed = s6b_phi_neg(inv_sig_cell);
      }
      float target = ib + contrast * (0.5f + sp.asym * phi_bleed);

      float2 pu0 = s6b_project_tg(s_H_init, sp.u, sp.v);
      float2 pd0 = use_dist ? s6b_distort(params, pu0) : pu0;
      float v0 = s6b_sample_bilinear(full_gray, params.full_width, params.full_height, params.full_stride,
                                     pd0.x, pd0.y);
      if (v0 >= 0.0f) {
        float r0 = (v0 - target) / contrast;
        if (isfinite(r0)) { init_cost += s6b_cauchy_rho(r0, fine_c); init_cnt += 1.0f; }
      }

      float2 pu1 = s6b_project_tg(s_H_cur, sp.u, sp.v);
      float2 pd1 = use_dist ? s6b_distort(params, pu1) : pu1;
      float v1 = s6b_sample_bilinear(full_gray, params.full_width, params.full_height, params.full_stride,
                                     pd1.x, pd1.y);
      if (v1 >= 0.0f) {
        float r1 = (v1 - target) / contrast;
        if (isfinite(r1)) { fin_cost += s6b_cauchy_rho(r1, fine_c); fin_cnt += 1.0f; }
      }
    }

    fin_cost  = simd_sum(fin_cost);
    fin_cnt   = simd_sum(fin_cnt);
    init_cost = simd_sum(init_cost);
    init_cnt  = simd_sum(init_cnt);
    if (simd_lane == 0u) {
      s_stat_red[simd_gid][0] = fin_cost;
      s_stat_red[simd_gid][1] = fin_cnt;
      s_stat_red[simd_gid][2] = init_cost;
      s_stat_red[simd_gid][3] = init_cnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid == 0u) {
      float f_cost = s_stat_red[0][0] + s_stat_red[1][0] + s_stat_red[2][0] + s_stat_red[3][0];
      float f_cnt  = s_stat_red[0][1] + s_stat_red[1][1] + s_stat_red[2][1] + s_stat_red[3][1];
      float i_cost = s_stat_red[0][2] + s_stat_red[1][2] + s_stat_red[2][2] + s_stat_red[3][2];
      float i_cnt  = s_stat_red[0][3] + s_stat_red[1][3] + s_stat_red[2][3] + s_stat_red[3][3];
      s_commit_ok = (f_cnt >= 12.0f && i_cnt >= 12.0f &&
                     (f_cost / f_cnt) <= (i_cost / i_cnt) * 0.995f) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (s_commit_ok == 0u) return;

  // Parallel 4-lane final corner projection + distortion Jacobians.
  if (lid < 4u) {
    const float cu[4] = {-1.0f,  1.0f,  1.0f, -1.0f};
    const float cv[4] = { 1.0f,  1.0f, -1.0f, -1.0f};
    float4 Jproj, Jdist;
    float2 pu = s6b_project_with_jac_tg(s_H_cur, cu[lid], cv[lid], Jproj);
    s_cand_d[lid] = s6b_distort_with_jacobian(params, pu, Jdist);
    s_J_corner_A[lid] = s6b_mul2x2(Jdist, Jproj);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (lid == 0u) {
    s_commit_ok = 0u;
    if (s6b_check_quad_valid(s_cand_d[0], s_cand_d[1], s_cand_d[2], s_cand_d[3], s_init_d,
                             s_winding_sign, s_max_shift_sq, params.full_width, params.full_height) &&
        s6b_compute_homography_tg(s_cand_d[3], s_cand_d[2], s_cand_d[1], s_cand_d[0], s_H_cand)) {
      float2 new_center = use_dist ? s6b_distort(params, s6b_project_tg(s_H_cur, 0.0f, 0.0f))
                                   : float2(s_H_cand[2], s_H_cand[5]);
      if (isfinite(new_center.x) && isfinite(new_center.y)) {
        device GpuTagDetection& det = detections[tg_id];
        det.center[0] = new_center.x;
        det.center[1] = new_center.y;
        for (uint k = 0u; k < 4u; ++k) {
          det.corners[2u * k + 0u] = s_cand_d[k].x;
          det.corners[2u * k + 1u] = s_cand_d[k].y;
        }
        for (uint k = 0u; k < 9u; ++k) det.homography[k] = s_H_cand[k];
        s_commit_ok = 1u;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (s_commit_ok == 0u) return;

  // 8-lane SIMD-register Cholesky factorization of undamped Fisher matrix s_A_mat!
  if (simd_gid == 0u) {
    const uint row = min(simd_lane, 7u);
    float r0 = s_A_mat[s6b_sym_idx(row, 0u)];
    float r1 = s_A_mat[s6b_sym_idx(row, 1u)];
    float r2 = s_A_mat[s6b_sym_idx(row, 2u)];
    float r3 = s_A_mat[s6b_sym_idx(row, 3u)];
    float r4 = s_A_mat[s6b_sym_idx(row, 4u)];
    float r5 = s_A_mat[s6b_sym_idx(row, 5u)];
    float r6 = s_A_mat[s6b_sym_idx(row, 6u)];
    float r7 = s_A_mat[s6b_sym_idx(row, 7u)];
    if (row == 0u) r0 += 1e-6f;
    if (row == 1u) r1 += 1e-6f;
    if (row == 2u) r2 += 1e-6f;
    if (row == 3u) r3 += 1e-6f;
    if (row == 4u) r4 += 1e-6f;
    if (row == 5u) r5 += 1e-6f;
    if (row == 6u) r6 += 1e-6f;
    if (row == 7u) r7 += 1e-6f;

    float l0, l1, l2, l3, l4, l5, l6, l7;
    bool chol_ok = s6b_cholesky_8x8_simd(
        simd_lane, r0, r1, r2, r3, r4, r5, r6, r7,
        l0, l1, l2, l3, l4, l5, l6, l7);
    if (chol_ok && simd_lane < 8u) {
      uint base = simd_lane * 8u;
      s_L8[base + 0u] = l0; s_L8[base + 1u] = l1; s_L8[base + 2u] = l2; s_L8[base + 3u] = l3;
      s_L8[base + 4u] = l4; s_L8[base + 5u] = l5; s_L8[base + 6u] = l6; s_L8[base + 7u] = l7;
    }
    if (simd_lane == 0u) s_commit_ok = chol_ok ? 1u : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (s_commit_ok == 0u) return;

  // Parallel 8-lane Cholesky inverse: lane `lid` solves L * L^T * col = e_lid!
  if (lid < 8u) {
    float4 e0 = float4(lid == 0u ? 1.0f : 0.0f, lid == 1u ? 1.0f : 0.0f,
                       lid == 2u ? 1.0f : 0.0f, lid == 3u ? 1.0f : 0.0f);
    float4 e1 = float4(lid == 4u ? 1.0f : 0.0f, lid == 5u ? 1.0f : 0.0f,
                       lid == 6u ? 1.0f : 0.0f, lid == 7u ? 1.0f : 0.0f);
    float4 x0, x1;
    s6b_cholesky_solve_8x8_reg(s_L8, e0, e1, x0, x1);
    s_invA[0u * 8u + lid] = x0.x; s_invA[1u * 8u + lid] = x0.y;
    s_invA[2u * 8u + lid] = x0.z; s_invA[3u * 8u + lid] = x0.w;
    s_invA[4u * 8u + lid] = x1.x; s_invA[5u * 8u + lid] = x1.y;
    s_invA[6u * 8u + lid] = x1.z; s_invA[7u * 8u + lid] = x1.w;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Parallel 4-lane corner covariance propagation: lane k computes G_k * invA * G_k^T!
  if (lid < 4u) {
    const float cu[4] = {-1.0f,  1.0f,  1.0f, -1.0f};
    const float cv[4] = { 1.0f,  1.0f, -1.0f, -1.0f};
    float uk = cu[lid];
    float vk = cv[lid];
    float4 Ak = s_J_corner_A[lid];

    float G0[8] = {
      Ak.x * uk, Ak.x * vk, Ak.x, Ak.y * uk, Ak.y * vk, Ak.y,
      -(Ak.x * uk + Ak.y * vk) * uk, -(Ak.x * uk + Ak.y * vk) * vk
    };
    float G1[8] = {
      Ak.z * uk, Ak.z * vk, Ak.z, Ak.w * uk, Ak.w * vk, Ak.w,
      -(Ak.z * uk + Ak.w * vk) * uk, -(Ak.z * uk + Ak.w * vk) * vk
    };

    float tot_wr2 = s_fim_stats[0];
    float tot_w   = s_fim_stats[1];
    float tot_w2  = s_fim_stats[2];
    float n_eff = (tot_w * tot_w) / max(tot_w2, 1e-6f);
    float dof = max(n_eff - 8.0f, 1.0f);
    float sig_r2 = max((n_eff / dof) * (tot_wr2 / max(tot_w, 1e-6f)), 1e-4f);

    float sxx = 0.0f, sxy = 0.0f, syy = 0.0f;
    for (uint a = 0u; a < 8u; ++a) {
      float t0 = 0.0f, t1 = 0.0f;
      for (uint b = 0u; b < 8u; ++b) {
        float inv_ab = s_invA[a * 8u + b];
        t0 += inv_ab * G0[b];
        t1 += inv_ab * G1[b];
      }
      sxx += G0[a] * t0;
      sxy += G0[a] * t1;
      syy += G1[a] * t1;
    }
    const float kVarFloor = 0.0016f;
    sxx = sxx * sig_r2 + kVarFloor;
    sxy = sxy * sig_r2;
    syy = syy * sig_r2 + kVarFloor;
    float det_c = sxx * syy - sxy * sxy;
    s_cov_out[lid] = float3(sxx, sxy, syy);
    s_cov_ok[lid] = (isfinite(sxx) && isfinite(sxy) && isfinite(syy) &&
                     sxx > 0.0f && syy > 0.0f && det_c > 0.0f) ? 1u : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (lid == 0u && s_cov_ok[0] != 0u && s_cov_ok[1] != 0u &&
      s_cov_ok[2] != 0u && s_cov_ok[3] != 0u) {
    device GpuTagDetection& det = detections[tg_id];
    for (uint k = 0u; k < 4u; ++k) {
      det.corner_cov[3u * k + 0u] = s_cov_out[k].x;
      det.corner_cov[3u * k + 1u] = s_cov_out[k].y;
      det.corner_cov[3u * k + 2u] = s_cov_out[k].z;
    }
    det.cov_valid = 1u;
  }
}
