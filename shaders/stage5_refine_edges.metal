// Stage 5: Full-Resolution Subpixel Gradient Edge Refinement (MTLMathModeSafe)
//
// Compiled in a dedicated MTLMathModeSafe library after include/gpu_apriltags/gpu_types.h.
// Do NOT #include "gpu_types.h" here. All file-local helpers use static inline s5_*.
//
// Features:
//   - Edge-local (s, n) orthonormal coordinates (zero image-space variance cancellation)
//   - Gradient-strength weighted samples + 3-iteration Huber IRLS in SIMD registers
//   - Blur-adaptive subpixel locator (gradient centroid on sharp edges, smooth transition
//     to local black/white midpoint intensity crossing on wide defocused/motion-blurred lobes)
//   - Optional per-sample inverse lens undistortion (Brown-Conrady / Kannala-Brandt fisheye)
//     with analytic forward distortion Jacobians (zero full-frame rectification)
//   - Gauss-Markov edge variance propagation through 2x2 line-intersection & distortion
//     Jacobians into per-corner 2x2 covariance [sxx, sxy, syy]
//   - Safe per-edge fallback when a single edge/corner is severely occluded
//
// ABI contract:
//   Kernel: refine_quad_edges
//   Dispatch: Indirect (indirect_args offset quads_tg), TG = (128, 1, 1)
//             4 SIMD groups of 32 threads — 1 SIMD group per quad edge.
//   Buffers:
//     0: constant GpuFrameParams& params
//     1: device const uint8_t* full_gray (stride = params.full_stride)
//     2: device GpuCandidateQuad* candidate_quads (updated in-place)
//     3: device const GpuPipelineCounters* counters

static inline float s5_sample_bilinear(
    device const uint8_t* img,
    uint width,
    uint height,
    uint stride,
    float px,
    float py)
{
  float fx = px - 0.5f;
  float fy = py - 0.5f;
  int x0 = int(floor(fx));
  int y0 = int(floor(fy));
  if (x0 < 0 || y0 < 0 || x0 + 1 >= int(width) || y0 + 1 >= int(height)) {
    return -1.0f;
  }
  float a = fx - float(x0);
  float b = fy - float(y0);
  uint row0 = uint(y0) * stride + uint(x0);
  uint row1 = row0 + stride;
  float v00 = float(img[row0]);
  float v10 = float(img[row0 + 1u]);
  float v01 = float(img[row1]);
  float v11 = float(img[row1 + 1u]);
  float top = v00 + a * (v10 - v00);
  float bot = v01 + a * (v11 - v01);
  return top + b * (bot - top);
}

static inline float s5_cross2(float2 a, float2 b)
{
  return a.x * b.y - a.y * b.x;
}

static inline bool s5_has_distortion(constant GpuFrameParams& params)
{
  return (params.distortion_model != GPU_APRILTAG_DISTORTION_NONE) &&
         (params.cam_fx > 1e-3f) && (params.cam_fy > 1e-3f);
}

// Forward lens distortion: undistorted pixel u_px -> distorted pixel + 2x2 pixel Jacobian J.
static inline float2 s5_distort_with_jacobian(
    constant GpuFrameParams& params,
    float2 u_px,
    thread float& J00,
    thread float& J01,
    thread float& J10,
    thread float& J11)
{
  if (!s5_has_distortion(params)) {
    J00 = 1.0f; J01 = 0.0f;
    J10 = 0.0f; J11 = 1.0f;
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
    if (fabs(den) < 1e-6f) {
      den = (den >= 0.0f) ? 1e-6f : -1e-6f;
    }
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

  J00 = dxd_dx;
  J01 = dxd_dy * (fx / fy);
  J10 = dyd_dx * (fy / fx);
  J11 = dyd_dy;
  return float2(fx * xd + cx, fy * yd + cy);
}

// Inverse lens undistortion: distorted pixel d_px -> undistorted pixel u_px.
static inline float2 s5_undistort(
    constant GpuFrameParams& params,
    float2 d_px)
{
  if (!s5_has_distortion(params)) {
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
    if (rd < 1e-6f) {
      return d_px;
    }
    const float k1 = params.cam_k1;
    const float k2 = params.cam_k2;
    const float k3 = params.cam_k3;
    const float k4 = params.cam_k4;

    float th = min(rd, 1.45f);
    for (int iter = 0; iter < 6; ++iter) {
      float t2 = th * th;
      float t4 = t2 * t2;
      float t6 = t4 * t2;
      float t8 = t4 * t4;
      float f  = th * (1.0f + k1 * t2 + k2 * t4 + k3 * t6 + k4 * t8) - rd;
      float df = 1.0f + 3.0f * k1 * t2 + 5.0f * k2 * t4 + 7.0f * k3 * t6 + 9.0f * k4 * t8;
      float dt = f / max(fabs(df), 1e-5f);
      th = clamp(th - dt, 0.0f, 1.52f);
      if (fabs(dt) < 1e-6f) {
        break;
      }
    }
    float scale = tan(th) / rd;
    return float2(fx * (xd * scale) + cx, fy * (yd * scale) + cy);
  }

  // Brown-Conrady 2D Newton-Raphson with analytic Jacobian
  float x = xd;
  float y = yd;
  const float k1 = params.cam_k1;
  const float k2 = params.cam_k2;
  const float k3 = params.cam_k3;
  const float k4 = params.cam_k4;
  const float k5 = params.cam_k5;
  const float k6 = params.cam_k6;
  const float p1 = params.cam_p1;
  const float p2 = params.cam_p2;

  for (int iter = 0; iter < 6; ++iter) {
    float r2 = x * x + y * y;
    float r4 = r2 * r2;
    float r6 = r4 * r2;
    float num = 1.0f + k1 * r2 + k2 * r4 + k3 * r6;
    float den = 1.0f + k4 * r2 + k5 * r4 + k6 * r6;
    if (fabs(den) < 1e-6f) {
      break;
    }
    float inv_den = 1.0f / den;
    float K = num * inv_den;
    float dnum = k1 + 2.0f * k2 * r2 + 3.0f * k3 * r4;
    float dden = k4 + 2.0f * k5 * r2 + 3.0f * k6 * r4;
    float dK_dr2 = (dnum * den - num * dden) * (inv_den * inv_den);

    float xy = x * y;
    float fx_v = x * K + 2.0f * p1 * xy + p2 * (r2 + 2.0f * x * x) - xd;
    float fy_v = y * K + p1 * (r2 + 2.0f * y * y) + 2.0f * p2 * xy - yd;

    float j00 = K + 2.0f * x * x * dK_dr2 + 2.0f * p1 * y + 6.0f * p2 * x;
    float j01 =     2.0f * xy    * dK_dr2 + 2.0f * p1 * x + 2.0f * p2 * y;
    float j11 = K + 2.0f * y * y * dK_dr2 + 6.0f * p1 * y + 2.0f * p2 * x;
    float det = j00 * j11 - j01 * j01;
    if (fabs(det) < 1e-7f) {
      break;
    }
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
    if (step_sq < 1e-12f) {
      break;
    }
  }
  return float2(fx * x + cx, fy * y + cy);
}

// Intersect two lines L_i = (Px, Py, nx, ny) and L_j = (Px, Py, nx, ny).
static inline bool s5_intersect_lines(
    float4 li,
    float4 lj,
    thread float2& out_pt,
    thread float& out_det)
{
  float det = li.z * lj.w - li.w * lj.z;
  out_det = det;
  if (fabs(det) <= 0.05f) {
    return false;
  }
  float di = li.z * li.x + li.w * li.y;
  float dj = lj.z * lj.x + lj.w * lj.y;
  float inv_det = 1.0f / det;
  out_pt = float2(( lj.w * di - li.w * dj) * inv_det,
                  (-lj.z * di + li.z * dj) * inv_det);
  return isfinite(out_pt.x) && isfinite(out_pt.y);
}

static inline bool s5_check_convex(thread const float2* p, float winding_sign)
{
  float new_double_area = s5_cross2(p[0], p[1]) +
                          s5_cross2(p[1], p[2]) +
                          s5_cross2(p[2], p[3]) +
                          s5_cross2(p[3], p[0]);
  if (!isfinite(new_double_area) || new_double_area * winding_sign <= 1.0f) {
    return false;
  }
  for (uint k = 0u; k < 4u; ++k) {
    float2 e1 = p[(k + 1u) & 3u] - p[k];
    float2 e2 = p[(k + 2u) & 3u] - p[(k + 1u) & 3u];
    if (s5_cross2(e1, e2) * winding_sign <= 0.0f) {
      return false;
    }
  }
  return true;
}

kernel void refine_quad_edges(
    constant GpuFrameParams&          params          [[buffer(0)]],
    device const uint8_t*             full_gray       [[buffer(1)]],
    device GpuCandidateQuad*          candidate_quads [[buffer(2)]],
    device const GpuPipelineCounters* counters        [[buffer(3)]],
    uint                              tg_id           [[threadgroup_position_in_grid]],
    uint                              lid             [[thread_index_in_threadgroup]],
    uint                              simd_gid        [[simdgroup_index_in_threadgroup]],
    uint                              simd_lane       [[thread_index_in_simdgroup]])
{
  uint quad_count = min(counters->candidate_quad_count, params.max_quads);
  if (tg_id >= quad_count) {
    return;
  }

  GpuCandidateQuad q = candidate_quads[tg_id];
  float2 pts[4];
  pts[0] = float2(q.corners[0], q.corners[1]);
  pts[1] = float2(q.corners[2], q.corners[3]);
  pts[2] = float2(q.corners[4], q.corners[5]);
  pts[3] = float2(q.corners[6], q.corners[7]);

  float double_area = s5_cross2(pts[0], pts[1]) +
                      s5_cross2(pts[1], pts[2]) +
                      s5_cross2(pts[2], pts[3]) +
                      s5_cross2(pts[3], pts[0]);
  if (!isfinite(double_area) || fabs(double_area) < 1e-2f) {
    return;
  }
  float winding_sign = (double_area >= 0.0f) ? 1.0f : -1.0f;
  const bool use_dist = s5_has_distortion(params);

  // Undistorted initial corners (computed once by lanes 0..3 and shared via SRAM).
  threadgroup float2 s_u_pts[4];
  threadgroup float4 s_lines[4];      // (Px, Py, nx, ny) in undistorted space
  threadgroup float2 s_tangents[4];   // unit tangent along fitted line
  threadgroup float2 s_var_bs[4];     // (var_b, var_s) for Gauss-Markov corner variance
  threadgroup uint   s_line_ok[4];

  if (lid < 4u) {
    s_u_pts[lid] = use_dist ? s5_undistort(params, pts[lid]) : pts[lid];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Each of the 4 SIMD groups refines one edge e in {0, 1, 2, 3}.
  if (simd_gid < 4u) {
    const uint e = simd_gid;
    const float2 u_pa = s_u_pts[e];
    const float2 u_pb = s_u_pts[(e + 1u) & 3u];
    const float2 u_edge_vec = u_pb - u_pa;
    const float  u_edge_len = length(u_edge_vec);

    const float inv_len = (u_edge_len > 1e-5f) ? (1.0f / u_edge_len) : 0.0f;
    const float2 t_hat = u_edge_vec * inv_len;
    const float2 n_hat = float2(t_hat.y, -t_hat.x) * winding_sign;
    const float pol = ((q.flags & GPU_APRILTAG_FLAG_REVERSED_BORDER) != 0u) ? -1.0f : 1.0f;
    const float2 grad_n = pol * n_hat;
    const float2 u_mid = 0.5f * (u_pa + u_pb);

    // Per-lane register arrays (max 64 samples / 32 lanes = 2 samples per lane).
    float reg_s[2];
    float reg_n[2];
    float reg_w[2];
    float reg_ew[2];
    uint  reg_cnt = 0u;

    if (u_edge_len >= 4.0f && isfinite(u_edge_len)) {
      const uint nsamples = clamp(uint(u_edge_len * 0.25f), 32u, 64u);
      const float corner_inset = clamp(2.0f * inv_len, 1.0f / float(nsamples + 1u), 0.14f);
      const float span = 1.0f - 2.0f * corner_inset;

      const int base_range = int(ceil(max(1.0f, params.quad_decimate))) + 1;
      int max_range;
      if (use_dist) {
        max_range = (u_edge_len >= 24.0f) ? min(base_range + 2, 7) : min(base_range + 1, 5);
      } else {
        max_range = (u_edge_len >= 28.0f) ? min(base_range + 1, 6) : min(base_range, 4);
      }
      // Restrict narrow +/-0.5 px centered diff (at 0.25 px step) strictly to genuine
      // tiny tags (10..18 px edges, where a 1.25-2.25 px black border would otherwise let
      // +/-1.0 px probes encroach on interior payload bits). All >= 18 px edges use smooth
      // +/-1.0 px diff at 0.50 px Nyquist step — both share the exact same 5-register window!
      const bool narrow_diff = (u_edge_len >= 10.0f && u_edge_len < 18.0f);
      const float step_len = narrow_diff ? 0.25f : 0.50f;
      const int dh_half_steps = 2;                   // +/-0.5 px (narrow) or +/-1.0 px (normal)
      const int dh_steps = 4;
      const int max_steps = (narrow_diff ? 8 : 4) * max_range + 1;
      const int total_prof = max_steps + dh_steps;

      for (uint s = simd_lane; s < nsamples; s += 32u) {
        const float t = (float(s) + 0.5f) / float(nsamples);
        const float alpha = corner_inset + t * span;
        const float2 u_p0 = u_pa + alpha * u_edge_vec;

        float2 p0_d = u_p0;
        float2 n_d  = grad_n;
        if (use_dist) {
          float J00, J01, J10, J11;
          p0_d = s5_distort_with_jacobian(params, u_p0, J00, J01, J10, J11);
          float2 nd_raw = float2(J00 * grad_n.x + J01 * grad_n.y,
                                 J10 * grad_n.x + J11 * grad_n.y);
          float nd_len = length(nd_raw);
          if (nd_len > 1e-5f) {
            n_d = nd_raw / nd_len;
          }
        }

        // Single-pass 5-register shift buffer (eliminates 288B private stack array spill).
        // On genuine tiny tags (narrow_diff: 10..18 px edges, where 2*cell_px <= 4.5 px can
        // overlap [-max_range, +max_range]), split into contiguous positive-gradient lobes so
        // interior payload bit edges cannot contaminate the outer border centroid.
        // On >= 18 px edges, 2*cell_px >= 4.5 px sits outside max_range, so whole-window
        // integration preserves true blur width (lobe_std) and suppresses random noise spikes.
        const float n_start = -float(max_range) - step_len * float(dh_half_steps);
        float w0 = -1.0f, w1 = -1.0f, w2 = -1.0f, w3 = -1.0f, w4 = -1.0f;

        float cur_Mn = 0.0f, cur_Mnn = 0.0f, cur_Mw = 0.0f, cur_peak = 0.0f;
        float best_Mn = 0.0f, best_Mnn = 0.0f, best_Mw = 0.0f, best_peak = 0.0f;
        float best_score = 0.0f;

        for (int k = 0; k < total_prof; ++k) {
          float nk = n_start + step_len * float(k);
          float v = s5_sample_bilinear(
              full_gray, params.full_width, params.full_height, params.full_stride,
              p0_d.x + nk * n_d.x, p0_d.y + nk * n_d.y);
          w0 = w1; w1 = w2; w2 = w3; w3 = w4; w4 = v;

          if (k < dh_steps) {
            continue;
          }
          float g1 = w4;
          float g2 = w0;
          float diff = (g1 >= 0.0f && g2 >= 0.0f) ? (g1 - g2) : -1.0f;

          if (diff > 0.0f) {
            float n = -float(max_range) + step_len * float(k - dh_steps);
            float w = diff * diff;
            cur_Mn  += w * n;
            cur_Mnn += w * n * n;
            cur_Mw  += w;
            if (diff > cur_peak) {
              cur_peak = diff;
            }
          } else if (narrow_diff && cur_Mw > 0.0f) {
            float lobe_n = cur_Mn / cur_Mw;
            float score = cur_peak / (1.0f + 0.12f * fabs(lobe_n));
            if (score > best_score) {
              best_score = score;
              best_Mn   = cur_Mn;
              best_Mnn  = cur_Mnn;
              best_Mw   = cur_Mw;
              best_peak = cur_peak;
            }
            cur_Mn = 0.0f; cur_Mnn = 0.0f; cur_Mw = 0.0f; cur_peak = 0.0f;
          }
        }
        if (cur_Mw > 0.0f) {
          float lobe_n = cur_Mn / cur_Mw;
          float score = cur_peak / (1.0f + 0.12f * fabs(lobe_n));
          if (score > best_score) {
            best_score = score;
            best_Mn   = cur_Mn;
            best_Mnn  = cur_Mnn;
            best_Mw   = cur_Mw;
            best_peak = cur_peak;
          }
        }

        if (best_Mw > 0.0f && best_peak >= 3.0f) {
          float n_grad = best_Mn / best_Mw;
          float lobe_var = max(0.0f, best_Mnn / best_Mw - n_grad * n_grad);
          float lobe_std = sqrt(lobe_var);
          float n0 = n_grad;

          // Blur-adaptive subpixel locator: switch smoothly from gradient centroid
          // to local black/white midpoint intensity crossing when gradient lobe is wide.
          // Rescans outward on-demand (zero prof[72] spill) with an extended plateau
          // bound so wide defocus / motion-blur ramps locate their true midpoint.
          if (lobe_std > 1.15f) {
            float v_c = s5_sample_bilinear(
                full_gray, params.full_width, params.full_height, params.full_stride,
                p0_d.x + n_grad * n_d.x, p0_d.y + n_grad * n_d.y);
            if (v_c >= 0.0f) {
              float cell_px_est = u_edge_len * 0.125f;
              float ext = clamp(0.85f * cell_px_est, float(max_range + 1), 10.0f);
              int max_ext_steps = int(ext * 2.0f); // 0.5 px steps

              float i_black = v_c;
              int stall = 0;
              for (int d = 1; d <= max_ext_steps; ++d) {
                float nd = n_grad - 0.5f * float(d);
                float vb = s5_sample_bilinear(
                    full_gray, params.full_width, params.full_height, params.full_stride,
                    p0_d.x + nd * n_d.x, p0_d.y + nd * n_d.y);
                if (vb < 0.0f) break;
                if (vb < i_black - 0.25f) {
                  i_black = vb;
                  stall = 0;
                } else {
                  i_black = min(i_black, vb);
                  if (vb > i_black + 10.0f) break;
                  if (++stall >= 3 && d >= 4) break;
                }
              }

              float i_white = v_c;
              stall = 0;
              for (int d = 1; d <= max_ext_steps; ++d) {
                float nd = n_grad + 0.5f * float(d);
                float vw = s5_sample_bilinear(
                    full_gray, params.full_width, params.full_height, params.full_stride,
                    p0_d.x + nd * n_d.x, p0_d.y + nd * n_d.y);
                if (vw < 0.0f) break;
                if (vw > i_white + 0.25f) {
                  i_white = vw;
                  stall = 0;
                } else {
                  i_white = max(i_white, vw);
                  if (vw < i_white - 10.0f) break;
                  if (++stall >= 3 && d >= 4) break;
                }
              }

              if ((i_white - i_black) >= 12.0f) {
                float i_mid = 0.5f * (i_black + i_white);
                float dir = (v_c < i_mid) ? 1.0f : -1.0f;
                float n_prev = n_grad;
                float v_prev = v_c;
                float n_mid = n_grad;
                bool found_mid = false;
                int max_mid_steps = int(min(ext, 4.5f) * 4.0f); // 0.25 px steps
                for (int d = 1; d <= max_mid_steps; ++d) {
                  float n_cur = n_grad + dir * (0.25f * float(d));
                  float v_cur = s5_sample_bilinear(
                      full_gray, params.full_width, params.full_height, params.full_stride,
                      p0_d.x + n_cur * n_d.x, p0_d.y + n_cur * n_d.y);
                  if (v_cur < 0.0f) break;
                  if ((dir > 0.0f && v_cur >= i_mid) || (dir < 0.0f && v_cur <= i_mid)) {
                    float denom = v_cur - v_prev;
                    if (fabs(denom) > 1e-3f) {
                      float frac = clamp((i_mid - v_prev) / denom, 0.0f, 1.0f);
                      n_mid = n_prev + frac * (n_cur - n_prev);
                      found_mid = true;
                    }
                    break;
                  }
                  n_prev = n_cur;
                  v_prev = v_cur;
                }
                if (found_mid) {
                  float blend = clamp((lobe_std - 1.15f) / 0.85f, 0.0f, 1.0f);
                  n0 = mix(n_grad, n_mid, blend);
                }
              }
            }
          }

          float2 best_d = p0_d + n0 * n_d;
          float2 best_u = use_dist ? s5_undistort(params, best_d) : best_d;
          if (isfinite(best_u.x) && isfinite(best_u.y) && reg_cnt < 2u) {
            float2 rel = best_u - u_mid;
            reg_s[reg_cnt] = dot(rel, t_hat);
            reg_n[reg_cnt] = dot(rel, n_hat);
            // Gradient-strength weighting (bounded linear contrast weight)
            reg_w[reg_cnt] = min(best_peak, 160.0f);
            reg_cnt++;
          }
        }
      }
    }

    // 3-iteration Huber IRLS in edge-local (s, n) coordinates using SIMD reductions.
    const uint total_valid = simd_sum(reg_cnt);
    bool fit_ok = false;
    float a = 0.0f;
    float b = 0.0f;
    float s_bar = 0.0f;
    float n_bar = 0.0f;
    float var_b = 0.25f;
    float var_s = max(u_edge_len * u_edge_len / 12.0f, 1.0f);

    if (total_valid >= 4u) {
      float cur_rms = 0.5f;
      fit_ok = true;

      for (int irls = 0; irls < 3; ++irls) {
        const float delta = (irls == 1) ? 0.50f : max(0.30f, 1.345f * cur_rms);
        const float inv_norm = rsqrt(1.0f + a * a);

        float lw = 0.0f, ls = 0.0f, ln = 0.0f;
        for (uint k = 0u; k < reg_cnt; ++k) {
          float hw = 1.0f;
          if (irls > 0) {
            float ar = fabs((reg_n[k] - (a * reg_s[k] + b)) * inv_norm);
            hw = (ar <= delta) ? 1.0f : (delta / ar);
          }
          float ew = reg_w[k] * hw;
          reg_ew[k] = ew;
          lw += ew;
          ls += ew * reg_s[k];
          ln += ew * reg_n[k];
        }

        float sum_w = simd_sum(lw);
        if (sum_w <= 1e-5f || !isfinite(sum_w)) {
          fit_ok = false;
          break;
        }
        float inv_sw = 1.0f / sum_w;
        s_bar = simd_sum(ls) * inv_sw;
        n_bar = simd_sum(ln) * inv_sw;

        // Centered second moments reusing cached reg_ew[k]: zero catastrophic cancellation!
        float lss = 0.0f, lsn = 0.0f, lwr2 = 0.0f;
        for (uint k = 0u; k < reg_cnt; ++k) {
          float ew = reg_ew[k];
          float ds = reg_s[k] - s_bar;
          float dn = reg_n[k] - n_bar;
          lss += ew * ds * ds;
          lsn += ew * ds * dn;
        }

        float sum_ss = simd_sum(lss);
        float sum_sn = simd_sum(lsn);
        if (sum_ss <= 1e-4f || !isfinite(sum_ss) || !isfinite(sum_sn)) {
          fit_ok = false;
          break;
        }
        a = sum_sn / sum_ss;
        b = n_bar - a * s_bar;
        if (!isfinite(a) || !isfinite(b) || fabs(a) > 1.0f) {
          fit_ok = false;
          break;
        }

        // Compute IRLS residual RMS for next iteration / final covariance.
        float new_inv_norm = rsqrt(1.0f + a * a);
        float lw2 = 0.0f;
        for (uint k = 0u; k < reg_cnt; ++k) {
          float hw = 1.0f;
          if (irls > 0) {
            float ar = fabs((reg_n[k] - (a * reg_s[k] + b)) * new_inv_norm);
            hw = (ar <= delta) ? 1.0f : (delta / ar);
          }
          float ew = reg_w[k] * hw;
          float r = (reg_n[k] - (a * reg_s[k] + b)) * new_inv_norm;
          lwr2 += ew * r * r;
          lw2  += ew * ew;
        }
        float sum_wr2 = simd_sum(lwr2);
        cur_rms = sqrt(max(0.0f, sum_wr2 * inv_sw));

        if (irls == 2) {
          float sum_w2 = simd_sum(lw2);
          float n_eff = (sum_w * sum_w) / max(sum_w2, 1e-8f);
          float dof = max(n_eff - 2.0f, 1.0f);
          float sample_var = (n_eff / dof) * (sum_wr2 * inv_sw);
          // Sensible subpixel floor: (0.15 px)^2 per effective sample
          sample_var = max(sample_var, 0.0225f);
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
        s_lines[e]    = float4(P.x, P.y, l_n.x, l_n.y);
        s_tangents[e] = l_t;
        s_var_bs[e]   = float2(var_b, var_s);
        s_line_ok[e]  = 1u;
      } else {
        s_lines[e]    = float4(u_mid.x, u_mid.y, n_hat.x, n_hat.y);
        s_tangents[e] = t_hat;
        float fb_vb = max(0.25f, 0.25f * params.quad_decimate * params.quad_decimate);
        s_var_bs[e]   = float2(fb_vb, max(u_edge_len * u_edge_len / 12.0f, 1.0f));
        s_line_ok[e]  = 0u;
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Thread 0 intersects lines (with safe per-edge fallback), re-projects through
  // distortion model, and propagates edge variances into per-corner 2x2 covariances.
  if (lid == 0u) {
    uint valid_edges = s_line_ok[0] + s_line_ok[1] + s_line_ok[2] + s_line_ok[3];
    if (valid_edges == 0u) {
      return;
    }

    float4 orig_lines[4];
    float2 orig_tangents[4];
    float2 orig_var_bs[4];
    float4 active_lines[4];
    float2 active_tangents[4];
    float2 active_var_bs[4];
    bool   is_refined[4];

    const float fb_vb = max(0.25f, 0.25f * params.quad_decimate * params.quad_decimate);
    for (uint e = 0u; e < 4u; ++e) {
      float2 u_pa = s_u_pts[e];
      float2 u_pb = s_u_pts[(e + 1u) & 3u];
      float2 ev = u_pb - u_pa;
      float  el = max(length(ev), 1e-4f);
      float2 th = ev / el;
      float2 nh = float2(th.y, -th.x) * winding_sign;
      float2 um = 0.5f * (u_pa + u_pb);
      orig_lines[e]    = float4(um.x, um.y, nh.x, nh.y);
      orig_tangents[e] = th;
      orig_var_bs[e]   = float2(fb_vb, max(el * el / 12.0f, 1.0f));

      active_lines[e]    = s_lines[e];
      active_tangents[e] = s_tangents[e];
      active_var_bs[e]   = s_var_bs[e];
      is_refined[e]      = (s_line_ok[e] != 0u);
    }

    const float max_shift = use_dist ? max(8.0f, 5.0f * params.quad_decimate)
                                     : max(4.0f, 4.0f * params.quad_decimate);
    const float max_shift_sq = max_shift * max_shift;

    float2 new_u_pts[4];
    float2 new_d_pts[4];
    float  dets[4];
    float4 J_dist[4];  // (J00, J01, J10, J11) per corner
    bool   solved = false;

    for (uint attempt = 0u; attempt < 3u; ++attempt) {
      bool corner_ok[4] = { true, true, true, true };
      bool all_corners = true;

      for (uint i = 0u; i < 4u; ++i) {
        uint j = (i + 1u) & 3u;
        float2 cand_u;
        float det = 0.0f;
        if (!s5_intersect_lines(active_lines[i], active_lines[j], cand_u, det)) {
          corner_ok[j] = false;
          all_corners = false;
          continue;
        }
        float J00, J01, J10, J11;
        float2 cand_d = s5_distort_with_jacobian(params, cand_u, J00, J01, J10, J11);
        float2 delta = cand_d - pts[j];
        const float min_x = min(0.0f, pts[j].x) - 2.0f;
        const float min_y = min(0.0f, pts[j].y) - 2.0f;
        const float max_x = max(float(params.full_width), pts[j].x) + 2.0f;
        const float max_y = max(float(params.full_height), pts[j].y) + 2.0f;
        if (!isfinite(cand_d.x) || !isfinite(cand_d.y) || dot(delta, delta) > max_shift_sq ||
            cand_d.x < min_x || cand_d.y < min_y || cand_d.x > max_x || cand_d.y > max_y) {
          corner_ok[j] = false;
          all_corners = false;
          continue;
        }
        new_u_pts[j] = cand_u;
        new_d_pts[j] = cand_d;
        dets[j]      = det;
        J_dist[j]    = float4(J00, J01, J10, J11);
      }

      if (all_corners && s5_check_convex(new_d_pts, winding_sign)) {
        solved = true;
        break;
      }

      // Per-edge fallback: revert only the offending refined edge(s), preserving clean edges!
      bool any_reverted = false;
      if (!all_corners) {
        for (uint j = 0u; j < 4u; ++j) {
          if (corner_ok[j]) continue;
          uint i = (j + 3u) & 3u;
          float di = fabs(dot(s_u_pts[j] - active_lines[i].xy, active_lines[i].zw));
          float dj = fabs(dot(s_u_pts[j] - active_lines[j].xy, active_lines[j].zw));
          if (attempt == 0u) {
            if (is_refined[i] && (!is_refined[j] || di >= dj)) {
              active_lines[i] = orig_lines[i];
              active_tangents[i] = orig_tangents[i];
              active_var_bs[i] = orig_var_bs[i];
              is_refined[i] = false;
              any_reverted = true;
            }
            if (is_refined[j] && (!is_refined[i] || dj > di || dj > 0.5f * max_shift)) {
              active_lines[j] = orig_lines[j];
              active_tangents[j] = orig_tangents[j];
              active_var_bs[j] = orig_var_bs[j];
              is_refined[j] = false;
              any_reverted = true;
            }
          } else {
            if (is_refined[i]) {
              active_lines[i] = orig_lines[i];
              active_tangents[i] = orig_tangents[i];
              active_var_bs[i] = orig_var_bs[i];
              is_refined[i] = false;
              any_reverted = true;
            }
            if (is_refined[j]) {
              active_lines[j] = orig_lines[j];
              active_tangents[j] = orig_tangents[j];
              active_var_bs[j] = orig_var_bs[j];
              is_refined[j] = false;
              any_reverted = true;
            }
          }
        }
      } else {
        // All 4 intersections were within shift range but convexity failed: revert edge with largest rotation.
        uint worst_e = 4u;
        float worst_cos = 2.0f;
        for (uint e = 0u; e < 4u; ++e) {
          if (!is_refined[e]) continue;
          float c = fabs(dot(active_lines[e].zw, orig_lines[e].zw));
          if (c < worst_cos) {
            worst_cos = c;
            worst_e = e;
          }
        }
        if (worst_e < 4u) {
          active_lines[worst_e] = orig_lines[worst_e];
          active_tangents[worst_e] = orig_tangents[worst_e];
          active_var_bs[worst_e] = orig_var_bs[worst_e];
          is_refined[worst_e] = false;
          any_reverted = true;
        }
      }

      if (!any_reverted) {
        break;
      }
    }

    if (solved) {
      // Propagate per-edge normal variances through 2x2 intersection & distortion Jacobians.
      float cov_out[12];
      bool cov_ok = true;
      for (uint j = 0u; j < 4u; ++j) {
        uint i = (j + 3u) & 3u;
        float4 li = active_lines[i];
        float4 lj = active_lines[j];
        float inv_det = 1.0f / dets[j];

        // Gauss-Markov normal variance evaluated at corner j along each incident line
        float sci = dot(new_u_pts[j] - li.xy, active_tangents[i]);
        float scj = dot(new_u_pts[j] - lj.xy, active_tangents[j]);
        float sig_i2 = active_var_bs[i].x * (1.0f + (sci * sci) / active_var_bs[i].y);
        float sig_j2 = active_var_bs[j].x * (1.0f + (scj * scj) / active_var_bs[j].y);

        // Columns of M^-1 = [g_i, g_j]
        float2 gi = float2( lj.w, -lj.z) * inv_det;
        float2 gj = float2(-li.w,  li.z) * inv_det;

        // Undistorted 2x2 corner covariance Sigma_u = sig_i2 * gi*gi^T + sig_j2 * gj*gj^T
        float u_xx = sig_i2 * gi.x * gi.x + sig_j2 * gj.x * gj.x;
        float u_xy = sig_i2 * gi.x * gi.y + sig_j2 * gj.x * gj.y;
        float u_yy = sig_i2 * gi.y * gi.y + sig_j2 * gj.y * gj.y;

        // Apply distortion Jacobian: Sigma_d = J * Sigma_u * J^T
        float J00 = J_dist[j].x;
        float J01 = J_dist[j].y;
        float J10 = J_dist[j].z;
        float J11 = J_dist[j].w;
        float t00 = J00 * u_xx + J01 * u_xy;
        float t01 = J00 * u_xy + J01 * u_yy;
        float t10 = J10 * u_xx + J11 * u_xy;
        float t11 = J10 * u_xy + J11 * u_yy;

        float sxx = t00 * J00 + t01 * J01;
        float sxy = t00 * J10 + t01 * J11;
        float syy = t10 * J10 + t11 * J11;

        float cdet = sxx * syy - sxy * sxy;
        if (!isfinite(sxx) || !isfinite(sxy) || !isfinite(syy) ||
            sxx <= 0.0f || syy <= 0.0f || cdet <= 0.0f) {
          cov_ok = false;
        }
        cov_out[3u * j + 0u] = sxx;
        cov_out[3u * j + 1u] = sxy;
        cov_out[3u * j + 2u] = syy;
      }

      candidate_quads[tg_id].corners[0] = new_d_pts[0].x;
      candidate_quads[tg_id].corners[1] = new_d_pts[0].y;
      candidate_quads[tg_id].corners[2] = new_d_pts[1].x;
      candidate_quads[tg_id].corners[3] = new_d_pts[1].y;
      candidate_quads[tg_id].corners[4] = new_d_pts[2].x;
      candidate_quads[tg_id].corners[5] = new_d_pts[2].y;
      candidate_quads[tg_id].corners[6] = new_d_pts[3].x;
      candidate_quads[tg_id].corners[7] = new_d_pts[3].y;
      float new_area = 0.5f * fabs(s5_cross2(new_d_pts[0], new_d_pts[1]) +
                                   s5_cross2(new_d_pts[1], new_d_pts[2]) +
                                   s5_cross2(new_d_pts[2], new_d_pts[3]) +
                                   s5_cross2(new_d_pts[3], new_d_pts[0]));
      candidate_quads[tg_id].area = new_area;
      uint flags = candidate_quads[tg_id].flags | GPU_APRILTAG_FLAG_REFINED;
      if (cov_ok) {
        for (uint c = 0u; c < 12u; ++c) {
          candidate_quads[tg_id].corner_cov[c] = cov_out[c];
        }
        flags |= GPU_APRILTAG_FLAG_HAS_CORNER_COV;
      }
      candidate_quads[tg_id].flags = flags;
    }
  }
}
