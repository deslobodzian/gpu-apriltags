// Stage 5: Full-Resolution Subpixel Gradient Edge Refinement
//
// Concatenated after include/gpu_apriltags/gpu_types.h into a single MSL 3.2 library.
// Do NOT #include "gpu_types.h" here. All file-local helpers use static inline s5_*.
//
// ABI contract (docs/kernel_abi.md):
//   Kernel: refine_quad_edges
//   Dispatch: Indirect (indirect_args offset 48 = quads_tg), TG = (128, 1, 1)
//             4 SIMD groups of 32 threads — 1 SIMD group per quad edge.
//   Buffers:
//     0: constant GpuFrameParams& params
//     1: device const uint8_t* full_gray (stride = params.full_stride)
//     2: device GpuCandidateQuad* candidate_quads (updated in-place)
//     3: device const GpuPipelineCounters* counters

// Bilinear sample from full-resolution 8-bit grayscale image.
// Coordinates (px, py) use AprilTag continuous pixel-corner convention where
// pixel (ix, iy) has its center at (ix + 0.5, iy + 0.5).
// Returns -1.0f if out of bounds.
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

  // Twice signed area in image coords (+x right, +y down).
  // Official fit_quad winding (TL->TR->BR->BL) has double_area > 0.
  float double_area = s5_cross2(pts[0], pts[1]) +
                      s5_cross2(pts[1], pts[2]) +
                      s5_cross2(pts[2], pts[3]) +
                      s5_cross2(pts[3], pts[0]);
  if (fabs(double_area) < 1e-2f) {
    return;
  }
  float winding_sign = (double_area >= 0.0f) ? 1.0f : -1.0f;

  // Shared refined lines: (Ex, Ey, nx, ny) for each of the 4 edges.
  threadgroup float4 s_lines[4];
  threadgroup uint   s_line_ok[4];

  // Each of the 4 SIMD groups refines one edge e in {0, 1, 2, 3}.
  if (simd_gid < 4u) {
    uint e = simd_gid;
    float2 pa = pts[e];
    float2 pb = pts[(e + 1u) & 3u];
    float2 edge_vec = pb - pa;
    float edge_len = length(edge_vec);

    // Outward normal pointing from black interior toward white exterior
    // for normal border; negated for reversed_border (white interior -> black exterior).
    float inv_len = (edge_len > 1e-5f) ? (1.0f / edge_len) : 0.0f;
    float2 n_hat = float2(edge_vec.y, -edge_vec.x) * (winding_sign * inv_len);
    if ((q.flags & GPU_APRILTAG_FLAG_REVERSED_BORDER) != 0u) {
      n_hat = -n_hat;
    }

    // Center moments around the original edge midpoint for full FP32 precision.
    float2 mid = 0.5f * (pa + pb);

    float loc_w  = 0.0f;
    float loc_x  = 0.0f;
    float loc_y  = 0.0f;
    float loc_xx = 0.0f;
    float loc_xy = 0.0f;
    float loc_yy = 0.0f;

    if (edge_len >= 4.0f) {
      // Sample density: at least 32 samples (1 full SIMD wave), up to 128 for large tags.
      uint nsamples = clamp(uint(edge_len * 0.25f), 32u, 128u);

      // Keep sample points inset from corners so perpendicular edges do not corrupt gradients.
      float corner_inset = clamp(2.0f * inv_len, 1.0f / float(nsamples + 1u), 0.14f);
      float span = 1.0f - 2.0f * corner_inset;

      // Search range along edge normal: match AprilTag 3 (quad_decimate + 1), expanded by +1
      // when edge is long enough so +/-1.5 px perturbations have symmetric gradient support.
      int base_range = int(ceil(max(1.0f, params.quad_decimate))) + 1;
      int max_range = (edge_len >= 28.0f) ? min(base_range + 1, 6) : min(base_range, 4);
      const int steps_per_unit = 4;
      const float step_len = 0.25f;
      int max_steps = 2 * steps_per_unit * max_range + 1;
      const float grange = 1.0f;

      for (uint s = simd_lane; s < nsamples; s += 32u) {
        float t = (float(s) + 0.5f) / float(nsamples);
        float alpha = corner_inset + t * span;
        float2 p0 = pa + alpha * edge_vec;

        float Mn = 0.0f;
        float Mcount = 0.0f;

        for (int step = 0; step < max_steps; ++step) {
          float n = -float(max_range) + step_len * float(step);
          float2 p1 = p0 + (n + grange) * n_hat;
          float2 p2 = p0 + (n - grange) * n_hat;

          float g1 = s5_sample_bilinear(
              full_gray, params.full_width, params.full_height, params.full_stride, p1.x, p1.y);
          float g2 = s5_sample_bilinear(
              full_gray, params.full_width, params.full_height, params.full_stride, p2.x, p2.y);

          if (g1 < 0.0f || g2 < 0.0f) {
            continue;
          }
          // Reject backwards gradients (opposite to expected border polarity).
          float diff = g1 - g2;
          if (diff <= 0.0f) {
            continue;
          }

          float weight = diff * diff;
          Mn += weight * n;
          Mcount += weight;
        }

        if (Mcount > 0.0f) {
          float n0 = Mn / Mcount;
          float2 best = p0 + n0 * n_hat;
          float dx = best.x - mid.x;
          float dy = best.y - mid.y;
          loc_w  += 1.0f;
          loc_x  += dx;
          loc_y  += dy;
          loc_xx += dx * dx;
          loc_xy += dx * dy;
          loc_yy += dy * dy;
        }
      }
    }

    // SIMD-group reduction across all 32 lanes (zero threadgroup barriers).
    float sum_w  = simd_sum(loc_w);
    float sum_x  = simd_sum(loc_x);
    float sum_y  = simd_sum(loc_y);
    float sum_xx = simd_sum(loc_xx);
    float sum_xy = simd_sum(loc_xy);
    float sum_yy = simd_sum(loc_yy);

    if (simd_lane == 0u) {
      if (sum_w >= 4.0f) {
        float inv_w = 1.0f / sum_w;
        float ex = sum_x * inv_w;
        float ey = sum_y * inv_w;
        float cxx = sum_xx * inv_w - ex * ex;
        float cxy = sum_xy * inv_w - ex * ey;
        float cyy = sum_yy * inv_w - ey * ey;

        // Eigenvector corresponding to smallest eigenvalue of 2x2 covariance matrix.
        float normal_theta = 0.5f * atan2(-2.0f * cxy, cyy - cxx);
        float lnx = cos(normal_theta);
        float lny = sin(normal_theta);
        s_lines[e] = float4(mid.x + ex, mid.y + ey, lnx, lny);
        s_line_ok[e] = 1u;
      } else {
        // Fallback to original edge line if too few samples had valid gradients.
        s_lines[e] = float4(mid.x, mid.y, n_hat.x, n_hat.y);
        s_line_ok[e] = 0u;
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Thread 0 re-intersects the 4 refined lines, validates geometry, and writes back.
  if (lid == 0u) {
    uint valid_edges = s_line_ok[0] + s_line_ok[1] + s_line_ok[2] + s_line_ok[3];
    if (valid_edges == 0u) {
      return;
    }

    float2 new_pts[4];
    bool all_ok = true;
    float max_shift = max(4.0f, 4.0f * params.quad_decimate);
    float max_shift_sq = max_shift * max_shift;

    for (uint i = 0u; i < 4u; ++i) {
      uint j = (i + 1u) & 3u;
      // Line i: point s_lines[i].xy, normal s_lines[i].zw, direction u_i = (ny, -nx).
      // Intersection of line i (edge i -> j) and line j (edge j -> (j+1)&3) is corner j.
      float A00 =  s_lines[i].w;
      float A01 = -s_lines[j].w;
      float A10 = -s_lines[i].z;
      float A11 =  s_lines[j].z;
      float B0  =  s_lines[j].x - s_lines[i].x;
      float B1  =  s_lines[j].y - s_lines[i].y;

      float det = A00 * A11 - A10 * A01;
      if (fabs(det) > 0.05f) {
        float L0 = (A11 * B0 - A01 * B1) / det;
        float2 cand = float2(s_lines[i].x + L0 * A00, s_lines[i].y + L0 * A10);
        float2 delta = cand - pts[j];
        if (dot(delta, delta) <= max_shift_sq && isfinite(cand.x) && isfinite(cand.y)) {
          new_pts[j] = cand;
        } else {
          // Corner shifted abnormally far — reject refinement for this quad.
          all_ok = false;
          break;
        }
      } else {
        all_ok = false;
        break;
      }
    }

    if (all_ok) {
      // Verify convexity and preserved winding orientation.
      float new_double_area = s5_cross2(new_pts[0], new_pts[1]) +
                              s5_cross2(new_pts[1], new_pts[2]) +
                              s5_cross2(new_pts[2], new_pts[3]) +
                              s5_cross2(new_pts[3], new_pts[0]);
      if (new_double_area * winding_sign <= 1.0f) {
        all_ok = false;
      } else {
        for (uint k = 0u; k < 4u; ++k) {
          float2 e1 = new_pts[(k + 1u) & 3u] - new_pts[k];
          float2 e2 = new_pts[(k + 2u) & 3u] - new_pts[(k + 1u) & 3u];
          if (s5_cross2(e1, e2) * winding_sign <= 0.0f) {
            all_ok = false;
            break;
          }
        }
      }
    }

    if (all_ok) {
      candidate_quads[tg_id].corners[0] = new_pts[0].x;
      candidate_quads[tg_id].corners[1] = new_pts[0].y;
      candidate_quads[tg_id].corners[2] = new_pts[1].x;
      candidate_quads[tg_id].corners[3] = new_pts[1].y;
      candidate_quads[tg_id].corners[4] = new_pts[2].x;
      candidate_quads[tg_id].corners[5] = new_pts[2].y;
      candidate_quads[tg_id].corners[6] = new_pts[3].x;
      candidate_quads[tg_id].corners[7] = new_pts[3].y;
      float new_area = 0.5f * fabs(s5_cross2(new_pts[0], new_pts[1]) +
                                   s5_cross2(new_pts[1], new_pts[2]) +
                                   s5_cross2(new_pts[2], new_pts[3]) +
                                   s5_cross2(new_pts[3], new_pts[0]));
      candidate_quads[tg_id].area = new_area;
      candidate_quads[tg_id].flags |= GPU_APRILTAG_FLAG_REFINED;
    }
  }
}
