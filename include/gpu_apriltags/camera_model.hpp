#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

#include "gpu_apriltags/types.hpp"

namespace gpu_apriltags {

// Rolling-shutter readout direction across the sensor.
enum class ReadoutAxis : uint32_t {
  Rows = 0,     // Standard top-to-bottom scanline readout (function of pixel v)
  Columns = 1,  // Left-to-right column readout (function of pixel u)
};

// Result of projecting a 3D camera-frame point to distorted pixels.
struct ProjectionResult {
  double u = 0.0;
  double v = 0.0;
  bool valid = false;
};

// Result of projecting a 3D camera-frame point with its exact analytic
// 2x3 Jacobian d(u, v) / d(X, Y, Z) stored row-major.
struct ProjectionWithJacobian {
  double u = 0.0;
  double v = 0.0;
  // Row 0: [du/dX, du/dY, du/dZ]
  // Row 1: [dv/dX, dv/dY, dv/dZ]
  std::array<double, 6> jacobian{};
  bool valid = false;
};

// Backend-agnostic FP64 pinhole + distortion + rolling-shutter camera model.
//
// Camera coordinate convention:
//   +X right, +Y down, +Z forward (optical axis).
//   Pixel coordinates (u, v) have origin at top-left, u right, v down.
struct CameraModel {
  double fx = 800.0;
  double fy = 800.0;
  double cx = 640.0;
  double cy = 360.0;
  int width = 1280;
  int height = 720;

  DistortionModel distortion_model = DistortionModel::None;

  // Brown-Conrady radial & tangential coefficients (k1, k2, p1, p2, k3, k4, k5, k6).
  // When distortion_model == KannalaBrandt, fisheye_k[0..3] are used instead
  // (or if fisheye_k are all zero, k1..k4 are NOT silently aliased—use fisheye_k
  // or the factory helpers below).
  double k1 = 0.0;
  double k2 = 0.0;
  double p1 = 0.0;
  double p2 = 0.0;
  double k3 = 0.0;
  double k4 = 0.0;
  double k5 = 0.0;
  double k6 = 0.0;

  // Kannala-Brandt equidistant fisheye coefficients (k1, k2, k3, k4).
  std::array<double, 4> fisheye_k{0.0, 0.0, 0.0, 0.0};

  // Optional rolling-shutter sensor parameters.
  // readout_time_s == 0.0 indicates global shutter.
  double readout_time_s = 0.0;
  ReadoutAxis readout_axis = ReadoutAxis::Rows;

  // Convenience factory methods.
  static CameraModel make_pinhole(double fx_, double fy_, double cx_, double cy_,
                                  int w, int h) noexcept {
    CameraModel c;
    c.fx = fx_;
    c.fy = fy_;
    c.cx = cx_;
    c.cy = cy_;
    c.width = w;
    c.height = h;
    c.distortion_model = DistortionModel::None;
    return c;
  }

  static CameraModel make_brown_conrady(double fx_, double fy_, double cx_, double cy_,
                                        int w, int h,
                                        double k1_, double k2_, double p1_, double p2_,
                                        double k3_ = 0.0, double k4_ = 0.0,
                                        double k5_ = 0.0, double k6_ = 0.0) noexcept {
    CameraModel c = make_pinhole(fx_, fy_, cx_, cy_, w, h);
    c.distortion_model = DistortionModel::BrownConrady;
    c.k1 = k1_;
    c.k2 = k2_;
    c.p1 = p1_;
    c.p2 = p2_;
    c.k3 = k3_;
    c.k4 = k4_;
    c.k5 = k5_;
    c.k6 = k6_;
    return c;
  }

  static CameraModel make_kannala_brandt(double fx_, double fy_, double cx_, double cy_,
                                         int w, int h,
                                         double fk1, double fk2,
                                         double fk3, double fk4) noexcept {
    CameraModel c = make_pinhole(fx_, fy_, cx_, cy_, w, h);
    c.distortion_model = DistortionModel::KannalaBrandt;
    c.fisheye_k = {fk1, fk2, fk3, fk4};
    return c;
  }

  // Construct FP64 CameraModel from detector CameraIntrinsics.
  static CameraModel from_intrinsics(const CameraIntrinsics& intr,
                                     int w, int h) noexcept {
    if (intr.model == DistortionModel::BrownConrady) {
      return make_brown_conrady(intr.fx, intr.fy, intr.cx, intr.cy, w, h,
                                intr.k1, intr.k2, intr.p1, intr.p2,
                                intr.k3, intr.k4, intr.k5, intr.k6);
    }
    if (intr.model == DistortionModel::KannalaBrandt) {
      return make_kannala_brandt(intr.fx, intr.fy, intr.cx, intr.cy, w, h,
                                 intr.k1, intr.k2, intr.k3, intr.k4);
    }
    return make_pinhole(intr.fx, intr.fy, intr.cx, intr.cy, w, h);
  }

  // Rolling-shutter time offset (seconds) of pixel (u, v) relative to mid-frame.
  // Returns 0.0 for global-shutter cameras.
  double pixel_time_offset_s(double u, double v) const noexcept {
    if (readout_time_s == 0.0) return 0.0;
    if (readout_axis == ReadoutAxis::Rows) {
      if (height <= 0) return 0.0;
      return ((v - 0.5 * static_cast<double>(height)) / static_cast<double>(height)) *
             readout_time_s;
    } else {
      if (width <= 0) return 0.0;
      return ((u - 0.5 * static_cast<double>(width)) / static_cast<double>(width)) *
             readout_time_s;
    }
  }

  // Apply lens distortion to normalized coordinates (x, y) -> (xd, yd)
  // and optionally compute the exact 2x2 Jacobian d(xd, yd)/d(x, y) row-major.
  inline void distort_normalized(double x, double y, double& xd, double& yd,
                                 std::array<double, 4>* J_dist = nullptr) const noexcept {
    if (distortion_model == DistortionModel::None) {
      xd = x;
      yd = y;
      if (J_dist) {
        (*J_dist) = {1.0, 0.0, 0.0, 1.0};
      }
      return;
    }

    if (distortion_model == DistortionModel::BrownConrady) {
      const double x2 = x * x;
      const double y2 = y * y;
      const double xy = x * y;
      const double r2 = x2 + y2;
      const double r4 = r2 * r2;
      const double r6 = r4 * r2;

      const double num = 1.0 + k1 * r2 + k2 * r4 + k3 * r6;
      const double den = 1.0 + k4 * r2 + k5 * r4 + k6 * r6;
      const double inv_den = (std::abs(den) > 1e-12) ? (1.0 / den) : 1.0;
      const double c = num * inv_den;

      xd = x * c + 2.0 * p1 * xy + p2 * (r2 + 2.0 * x2);
      yd = y * c + p1 * (r2 + 2.0 * y2) + 2.0 * p2 * xy;

      if (J_dist) {
        const double dnum = k1 + 2.0 * k2 * r2 + 3.0 * k3 * r4;
        const double dden = k4 + 2.0 * k5 * r2 + 3.0 * k6 * r4;
        const double dc_dr2 = (dnum * den - num * dden) * (inv_den * inv_den);

        const double dxd_dx = c + 2.0 * x2 * dc_dr2 + 2.0 * p1 * y + 6.0 * p2 * x;
        const double dxd_dy = 2.0 * xy * dc_dr2 + 2.0 * p1 * x + 2.0 * p2 * y;
        const double dyd_dx = dxd_dy;
        const double dyd_dy = c + 2.0 * y2 * dc_dr2 + 6.0 * p1 * y + 2.0 * p2 * x;
        (*J_dist) = {dxd_dx, dxd_dy, dyd_dx, dyd_dy};
      }
      return;
    }

    // DistortionModel::KannalaBrandt
    const double r2 = x * x + y * y;
    const double fk1 = fisheye_k[0];
    const double fk2 = fisheye_k[1];
    const double fk3 = fisheye_k[2];
    const double fk4 = fisheye_k[3];

    if (r2 < 1e-16) {
      // Smooth Taylor expansion around the optical axis (r -> 0).
      const double s = 1.0 + (fk1 - 1.0 / 3.0) * r2;
      xd = s * x;
      yd = s * y;
      if (J_dist) {
        const double alpha = 2.0 * (fk1 - 1.0 / 3.0);
        (*J_dist) = {s + alpha * x * x, alpha * x * y,
                     alpha * x * y, s + alpha * y * y};
      }
      return;
    }

    const double r = std::sqrt(r2);
    const double theta = std::atan(r);
    const double t2 = theta * theta;
    const double t4 = t2 * t2;
    const double t6 = t4 * t2;
    const double t8 = t4 * t4;

    const double theta_d = theta * (1.0 + fk1 * t2 + fk2 * t4 + fk3 * t6 + fk4 * t8);
    const double s = theta_d / r;
    xd = s * x;
    yd = s * y;

    if (J_dist) {
      const double dtheta_d_dtheta =
          1.0 + 3.0 * fk1 * t2 + 5.0 * fk2 * t4 + 7.0 * fk3 * t6 + 9.0 * fk4 * t8;
      const double dtheta_dr = 1.0 / (1.0 + r2);
      const double alpha = (dtheta_d_dtheta * dtheta_dr - s) / r2;
      (*J_dist) = {s + alpha * x * x, alpha * x * y,
                   alpha * x * y, s + alpha * y * y};
    }
  }

  // Project a 3D point X_cam = (X, Y, Z) in camera coordinates to distorted pixel (u, v).
  inline ProjectionResult project(const std::array<double, 3>& X_cam) const noexcept {
    ProjectionResult res;
    const double Z = X_cam[2];
    if (!(Z > 1e-9)) {
      res.valid = false;
      return res;
    }
    const double inv_z = 1.0 / Z;
    const double x = X_cam[0] * inv_z;
    const double y = X_cam[1] * inv_z;
    double xd = 0.0, yd = 0.0;
    distort_normalized(x, y, xd, yd, nullptr);
    res.u = fx * xd + cx;
    res.v = fy * yd + cy;
    res.valid = std::isfinite(res.u) && std::isfinite(res.v);
    return res;
  }

  // Project a 3D point X_cam = (X, Y, Z) and compute the exact analytic 2x3 Jacobian
  // d(u, v) / d(X, Y, Z) including full lens distortion chain rule.
  inline ProjectionWithJacobian project_with_jacobian(
      const std::array<double, 3>& X_cam) const noexcept {
    ProjectionWithJacobian res;
    const double Z = X_cam[2];
    if (!(Z > 1e-9)) {
      res.valid = false;
      return res;
    }
    const double inv_z = 1.0 / Z;
    const double x = X_cam[0] * inv_z;
    const double y = X_cam[1] * inv_z;

    double xd = 0.0, yd = 0.0;
    std::array<double, 4> Jd{};
    distort_normalized(x, y, xd, yd, &Jd);

    res.u = fx * xd + cx;
    res.v = fy * yd + cy;

    // d(u, v)/d(x, y) = diag(fx, fy) * Jd
    const double du_dx = fx * Jd[0];
    const double du_dy = fx * Jd[1];
    const double dv_dx = fy * Jd[2];
    const double dv_dy = fy * Jd[3];

    // d(x, y)/d(X, Y, Z) = [[1/Z, 0, -x/Z], [0, 1/Z, -y/Z]]
    res.jacobian[0] = du_dx * inv_z;
    res.jacobian[1] = du_dy * inv_z;
    res.jacobian[2] = -(du_dx * x + du_dy * y) * inv_z;
    res.jacobian[3] = dv_dx * inv_z;
    res.jacobian[4] = dv_dy * inv_z;
    res.jacobian[5] = -(dv_dx * x + dv_dy * y) * inv_z;

    res.valid = std::isfinite(res.u) && std::isfinite(res.v);
    return res;
  }

  // Unproject a distorted pixel (u, v) to a normalized camera ray (x_n, y_n, 1.0)
  // via exact inversion / damped Newton-Raphson iterations (< 1e-12 round-trip error).
  inline std::array<double, 3> unproject(double u, double v,
                                         int max_iters = 30,
                                         double tol = 1e-13) const noexcept {
    const double xd_target = (u - cx) / fx;
    const double yd_target = (v - cy) / fy;

    if (distortion_model == DistortionModel::None) {
      return {xd_target, yd_target, 1.0};
    }

    if (distortion_model == DistortionModel::KannalaBrandt) {
      const double rd = std::hypot(xd_target, yd_target);
      if (rd < 1e-14) {
        return {xd_target, yd_target, 1.0};
      }
      const double fk1 = fisheye_k[0];
      const double fk2 = fisheye_k[1];
      const double fk3 = fisheye_k[2];
      const double fk4 = fisheye_k[3];

      // Solve theta * (1 + fk1*t^2 + fk2*t^4 + fk3*t^6 + fk4*t^8) = rd via damped Newton.
      // Clamp theta < pi/2 - eps so tan(theta) stays finite for z=1 ray representation.
      constexpr double kMaxTheta = 1.565;  // ~89.67 deg half-FOV (179.3 deg full FOV)
      double theta = std::clamp(rd, 0.0, 1.45);
      for (int iter = 0; iter < max_iters; ++iter) {
        const double t2 = theta * theta;
        const double t4 = t2 * t2;
        const double t6 = t4 * t2;
        const double t8 = t4 * t4;
        const double f = theta * (1.0 + fk1 * t2 + fk2 * t4 + fk3 * t6 + fk4 * t8) - rd;
        if (std::abs(f) < tol) break;
        const double df = 1.0 + 3.0 * fk1 * t2 + 5.0 * fk2 * t4 + 7.0 * fk3 * t6 +
                          9.0 * fk4 * t8;
        if (std::abs(df) < 1e-12) break;
        double step = f / df;
        // Backtracking line search to guarantee monotone decrease of |f|
        double alpha = 1.0;
        const double abs_f = std::abs(f);
        for (int ls = 0; ls < 12; ++ls) {
          const double cand = std::clamp(theta - alpha * step, 0.0, kMaxTheta);
          const double ct2 = cand * cand;
          const double ct4 = ct2 * ct2;
          const double ct6 = ct4 * ct2;
          const double ct8 = ct4 * ct4;
          const double cf = cand * (1.0 + fk1 * ct2 + fk2 * ct4 + fk3 * ct6 + fk4 * ct8) - rd;
          if (std::abs(cf) < abs_f || alpha < 1e-4) {
            theta = cand;
            break;
          }
          alpha *= 0.5;
        }
      }
      const double r = std::tan(theta);
      const double scale = r / rd;
      return {xd_target * scale, yd_target * scale, 1.0};
    }

    // DistortionModel::BrownConrady: damped 2D Newton-Raphson with backtracking line search.
    double x = xd_target;
    double y = yd_target;

    // Gentle radial warm-start when initial residual is large (strong wide-angle barrel/pincushion)
    {
      double xd0 = 0.0, yd0 = 0.0;
      distort_normalized(x, y, xd0, yd0, nullptr);
      const double err0 = std::hypot(xd0 - xd_target, yd0 - yd_target);
      if (err0 > 0.25) {
        const double r2 = x * x + y * y;
        const double r4 = r2 * r2;
        const double r6 = r4 * r2;
        const double num = 1.0 + k1 * r2 + k2 * r4 + k3 * r6;
        const double den = 1.0 + k4 * r2 + k5 * r4 + k6 * r6;
        if (std::abs(num) > 0.1 && std::abs(den) > 0.1) {
          const double inv_c = std::clamp(den / num, 0.25, 4.0);
          const double xc = xd_target * inv_c;
          const double yc = yd_target * inv_c;
          double xdc = 0.0, ydc = 0.0;
          distort_normalized(xc, yc, xdc, ydc, nullptr);
          if (std::hypot(xdc - xd_target, ydc - yd_target) < err0) {
            x = xc;
            y = yc;
          }
        }
      }
    }

    double damping = 1e-12;
    for (int iter = 0; iter < max_iters; ++iter) {
      double xd = 0.0, yd = 0.0;
      std::array<double, 4> J{};
      distort_normalized(x, y, xd, yd, &J);
      const double rx = xd - xd_target;
      const double ry = yd - yd_target;
      const double err2 = rx * rx + ry * ry;
      if (err2 < tol * tol) break;

      // Damped Gauss-Newton / Newton step: (J^T J + lambda I) dx = -J^T r
      const double h00 = J[0] * J[0] + J[2] * J[2] + damping;
      const double h01 = J[0] * J[1] + J[2] * J[3];
      const double h11 = J[1] * J[1] + J[3] * J[3] + damping;
      const double g0 = J[0] * rx + J[2] * ry;
      const double g1 = J[1] * rx + J[3] * ry;
      const double det = h00 * h11 - h01 * h01;
      if (std::abs(det) < 1e-24) {
        damping = std::max(damping * 10.0, 1e-6);
        continue;
      }
      const double dx = -(h11 * g0 - h01 * g1) / det;
      const double dy = -(-h01 * g0 + h00 * g1) / det;

      bool accepted = false;
      double alpha = 1.0;
      for (int ls = 0; ls < 12; ++ls) {
        const double xn = x + alpha * dx;
        const double yn = y + alpha * dy;
        double xdn = 0.0, ydn = 0.0;
        distort_normalized(xn, yn, xdn, ydn, nullptr);
        const double nrx = xdn - xd_target;
        const double nry = ydn - yd_target;
        if (nrx * nrx + nry * nry < err2) {
          x = xn;
          y = yn;
          damping = std::max(damping * 0.2, 1e-12);
          accepted = true;
          break;
        }
        alpha *= 0.5;
      }
      if (!accepted) {
        damping = std::min(std::max(damping * 10.0, 1e-6), 1e6);
      }
      if (std::hypot(alpha * dx, alpha * dy) < tol) break;
    }

    return {x, y, 1.0};
  }
};

}  // namespace gpu_apriltags
