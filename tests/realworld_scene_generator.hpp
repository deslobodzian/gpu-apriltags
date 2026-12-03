#pragma once

// ============================================================================
// realworld_scene_generator.hpp
// Clean-room, header-only, supersampled (5x5 AA) 3D AprilTag camera simulator
// and real-world stress-scene ground-truth generator.
//
// Features:
//   - Exact FP64 SE(3)/SO(3) kinematics and 3D ray-plane supersampled rendering
//   - Built-in tag36h11, tag25h9, tag16h5, and tagStandard41h12 bitmap renderer
//   - Exact lens models: Pinhole, Brown-Conrady (120 deg FOV), Kannala-Brandt
//     fisheye (150 deg FOV) with damped Newton unprojection (< 1e-11 px)
//   - Exact continuous row-dependent rolling-shutter skew T(t(y))
//   - Realistic partial occluders (rectangles, polygons, cables, glare spots;
//     corner, edge, and exact 2-bit / 3-bit 8-connected payload cell occlusions)
//   - Linear motion blur (arbitrary angle/length), separable Gaussian defocus,
//     combined Poisson shot + Gaussian read noise, clipped exposure gamma curves
//   - Cluttered FRC/robotics backgrounds (truss lines, checkerboards, lighting
//     gradients, lens vignetting, multi-octave textures)
//   - Multi-tag coplanar wall & non-coplanar 3D field layouts + synchronous
//     2-to-4 camera rig generator with exact T_field_robot & T_robot_cam chain
//
// Coordinate conventions (matching official AprilTag 3 / OpenCV / FRC camera):
//   - Camera frame: +X right, +Y down, +Z forward (optical axis).
//   - Pixel (ix, iy) spans [ix, ix + 1] x [iy, iy + 1], center (ix + 0.5, iy + 0.5).
//   - Tag frame: origin at tag center, tag in Z = 0 plane, side length s = tag_size_m
//     at the black/white border (width_at_border cells).
//   - Official AprilTag CCW corners in tag frame:
//       p[0] = (-s/2, +s/2, 0) [BL],  p[1] = (+s/2, +s/2, 0) [BR],
//       p[2] = (+s/2, -s/2, 0) [TR],  p[3] = (-s/2, -s/2, 0) [TL].
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifndef REALWORLD_STANDALONE
#include "gpu_apriltags/tag_families.hpp"
#endif

namespace realworld {

constexpr double kPi = 3.1415926535897932384626433832795;
constexpr double kDegToRad = kPi / 180.0;
constexpr double kRadToDeg = 180.0 / kPi;

// ============================================================================
// 1. Minimal Clean-Room FP64 Linear Algebra & SE(3)
// ============================================================================

struct Vec2 {
  double x = 0.0;
  double y = 0.0;

  Vec2 operator+(const Vec2& o) const { return {x + o.x, y + o.y}; }
  Vec2 operator-(const Vec2& o) const { return {x - o.x, y - o.y}; }
  Vec2 operator*(double s) const { return {x * s, y * s}; }
  double norm() const { return std::hypot(x, y); }
};

struct Vec3 {
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;

  Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
  Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
  Vec3 operator-() const { return {-x, -y, -z}; }
  Vec3 operator*(double s) const { return {x * s, y * s, z * s}; }
  double norm() const { return std::sqrt(x * x + y * y + z * z); }
  Vec3 normalized() const {
    const double n = norm();
    return (n > 1e-15) ? Vec3{x / n, y / n, z / n} : Vec3{0.0, 0.0, 0.0};
  }
};

inline double dot(const Vec3& a, const Vec3& b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline Vec3 cross(const Vec3& a, const Vec3& b) {
  return {
      a.y * b.z - a.z * b.y,
      a.z * b.x - a.x * b.z,
      a.x * b.y - a.y * b.x,
  };
}

struct Mat3 {
  double m[3][3] = {
      {1.0, 0.0, 0.0},
      {0.0, 1.0, 0.0},
      {0.0, 0.0, 1.0},
  };

  static Mat3 identity() { return Mat3{}; }

  Mat3 transpose() const {
    Mat3 out;
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        out.m[i][j] = m[j][i];
      }
    }
    return out;
  }

  Vec3 col(int j) const { return {m[0][j], m[1][j], m[2][j]}; }

  Vec3 operator*(const Vec3& v) const {
    return {
        m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z,
        m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
        m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z,
    };
  }

  Mat3 operator*(const Mat3& o) const {
    Mat3 out{};
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        out.m[i][j] = m[i][0] * o.m[0][j] + m[i][1] * o.m[1][j] + m[i][2] * o.m[2][j];
      }
    }
    return out;
  }
};

inline Mat3 exp_so3(const Vec3& w) {
  const double theta = w.norm();
  if (theta < 1e-12) {
    Mat3 R = Mat3::identity();
    R.m[0][1] = -w.z; R.m[0][2] =  w.y;
    R.m[1][0] =  w.z; R.m[1][2] = -w.x;
    R.m[2][0] = -w.y; R.m[2][1] =  w.x;
    return R;
  }
  const double inv_t = 1.0 / theta;
  const double kx = w.x * inv_t;
  const double ky = w.y * inv_t;
  const double kz = w.z * inv_t;
  const double c = std::cos(theta);
  const double s = std::sin(theta);
  const double v = 1.0 - c;

  Mat3 R;
  R.m[0][0] = c + kx * kx * v;
  R.m[0][1] = kx * ky * v - kz * s;
  R.m[0][2] = kx * kz * v + ky * s;
  R.m[1][0] = ky * kx * v + kz * s;
  R.m[1][1] = c + ky * ky * v;
  R.m[1][2] = ky * kz * v - kx * s;
  R.m[2][0] = kz * kx * v - ky * s;
  R.m[2][1] = kz * ky * v + kx * s;
  R.m[2][2] = c + kz * kz * v;
  return R;
}

inline Mat3 rotation_from_rpy_deg(double roll_deg, double pitch_deg, double yaw_deg) {
  const double r = roll_deg * kDegToRad;
  const double p = pitch_deg * kDegToRad;
  const double y = yaw_deg * kDegToRad;
  const double cr = std::cos(r), sr = std::sin(r);
  const double cp = std::cos(p), sp = std::sin(p);
  const double cy = std::cos(y), sy = std::sin(y);

  Mat3 Rz{};
  Rz.m[0][0] = cr; Rz.m[0][1] = -sr; Rz.m[0][2] = 0.0;
  Rz.m[1][0] = sr; Rz.m[1][1] =  cr; Rz.m[1][2] = 0.0;
  Rz.m[2][0] = 0.0; Rz.m[2][1] = 0.0; Rz.m[2][2] = 1.0;

  Mat3 Ry{};
  Ry.m[0][0] =  cy; Ry.m[0][1] = 0.0; Ry.m[0][2] = sy;
  Ry.m[1][0] = 0.0; Ry.m[1][1] = 1.0; Ry.m[1][2] = 0.0;
  Ry.m[2][0] = -sy; Ry.m[2][1] = 0.0; Ry.m[2][2] = cy;

  Mat3 Rx{};
  Rx.m[0][0] = 1.0; Rx.m[0][1] = 0.0; Rx.m[0][2] = 0.0;
  Rx.m[1][0] = 0.0; Rx.m[1][1] =  cp; Rx.m[1][2] = -sp;
  Rx.m[2][0] = 0.0; Rx.m[2][1] =  sp; Rx.m[2][2] =  cp;

  return Rz * (Ry * Rx);
}

inline double rotation_error_deg(const Mat3& R1, const Mat3& R2) {
  const Mat3 dR = R1.transpose() * R2;
  // Numerically exact angle near 0 via atan2(||skew(dR - dR^T)|| / 2, (tr - 1) / 2)
  const double wx = 0.5 * (dR.m[2][1] - dR.m[1][2]);
  const double wy = 0.5 * (dR.m[0][2] - dR.m[2][0]);
  const double wz = 0.5 * (dR.m[1][0] - dR.m[0][1]);
  const double sin_t = std::sqrt(wx * wx + wy * wy + wz * wz);
  const double cos_t = 0.5 * (dR.m[0][0] + dR.m[1][1] + dR.m[2][2] - 1.0);
  return std::atan2(sin_t, cos_t) * kRadToDeg;
}

struct SE3 {
  Mat3 R = Mat3::identity();
  Vec3 t{0.0, 0.0, 0.0};

  static SE3 identity() { return SE3{}; }

  Vec3 transform(const Vec3& p) const { return R * p + t; }

  SE3 inverse() const {
    SE3 out;
    out.R = R.transpose();
    out.t = -(out.R * t);
    return out;
  }

  SE3 operator*(const SE3& o) const {
    SE3 out;
    out.R = R * o.R;
    out.t = R * o.t + t;
    return out;
  }
};

// ============================================================================
// 2. Camera Intrinsics & Exact Lens Distortion Models (FP64)
// ============================================================================

enum class DistortionKind : uint32_t {
  None = 0,
  BrownConrady = 1,
  KannalaBrandt = 2,
};

inline const char* distortion_kind_name(DistortionKind k) {
  switch (k) {
    case DistortionKind::None:          return "pinhole";
    case DistortionKind::BrownConrady:  return "brown_conrady";
    case DistortionKind::KannalaBrandt: return "kannala_brandt";
  }
  return "unknown";
}

struct CameraIntrinsics {
  int width = 1280;
  int height = 720;
  double fx = 900.0;
  double fy = 900.0;
  double cx = 640.0;
  double cy = 360.0;
  DistortionKind distortion = DistortionKind::None;
  // Brown-Conrady: k1, k2, p1, p2, k3, k4, k5, k6
  // Kannala-Brandt fisheye: k1, k2, k3, k4 (p1=p2=k5=k6=0)
  double k1 = 0.0;
  double k2 = 0.0;
  double p1 = 0.0;
  double p2 = 0.0;
  double k3 = 0.0;
  double k4 = 0.0;
  double k5 = 0.0;
  double k6 = 0.0;

  // Rolling shutter parameters (readout_time_s == 0 means global shutter).
  // Row timestamp: dt(y) = ((y - 0.5 * height) / height) * readout_time_s.
  double readout_time_s = 0.0;

  static CameraIntrinsics make_pinhole(int w, int h, double hfov_deg = 70.0) {
    CameraIntrinsics c;
    c.width = w;
    c.height = h;
    const double f = (0.5 * w) / std::tan(0.5 * hfov_deg * kDegToRad);
    c.fx = f;
    c.fy = f;
    c.cx = 0.5 * w;
    c.cy = 0.5 * h;
    c.distortion = DistortionKind::None;
    return c;
  }

  // Strictly monotonic 120 deg HFOV Brown-Conrady wide-angle lens (barrel distortion).
  static CameraIntrinsics make_brown_conrady_120(int w = 1280, int h = 720) {
    CameraIntrinsics c;
    c.width = w;
    c.height = h;
    c.distortion = DistortionKind::BrownConrady;
    c.k1 = -0.25;
    c.k2 = 0.062;
    c.k3 = -0.0048;
    c.p1 = 0.0006;
    c.p2 = -0.0005;
    c.k4 = 0.0;
    c.k5 = 0.0;
    c.k6 = 0.0;
    // Calibrate focal length so exact 120 deg HFOV maps to image edge x = w.
    const double r_edge = std::tan(60.0 * kDegToRad);
    const double r2 = r_edge * r_edge;
    const double rad = 1.0 + c.k1 * r2 + c.k2 * r2 * r2 + c.k3 * r2 * r2 * r2;
    const double rd_edge = r_edge * rad;
    const double f = (0.5 * w) / rd_edge;
    c.fx = f;
    c.fy = f;
    c.cx = 0.5 * w;
    c.cy = 0.5 * h;
    return c;
  }

  // Strictly monotonic 150 deg HFOV Kannala-Brandt equidistant fisheye lens.
  static CameraIntrinsics make_kannala_brandt_150(int w = 1280, int h = 800) {
    CameraIntrinsics c;
    c.width = w;
    c.height = h;
    c.distortion = DistortionKind::KannalaBrandt;
    c.k1 = -0.020;
    c.k2 = 0.0050;
    c.k3 = -0.0010;
    c.k4 = 0.0001;
    const double th_edge = 75.0 * kDegToRad;
    const double t2 = th_edge * th_edge;
    const double thd_edge = th_edge * (1.0 + t2 * (c.k1 + t2 * (c.k2 + t2 * (c.k3 + t2 * c.k4))));
    const double f = (0.5 * w) / thd_edge;
    c.fx = f;
    c.fy = f;
    c.cx = 0.5 * w;
    c.cy = 0.5 * h;
    return c;
  }

  // Forward distortion: normalized undistorted (x, y) -> distorted (xd, yd)
  void distort_normalized(double x, double y, double& xd, double& yd) const {
    if (distortion == DistortionKind::None) {
      xd = x;
      yd = y;
      return;
    }
    if (distortion == DistortionKind::BrownConrady) {
      const double r2 = x * x + y * y;
      const double r4 = r2 * r2;
      const double r6 = r4 * r2;
      const double num = 1.0 + k1 * r2 + k2 * r4 + k3 * r6;
      const double den = 1.0 + k4 * r2 + k5 * r4 + k6 * r6;
      const double rad = num / std::max(den, 1e-6);
      xd = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
      yd = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
      return;
    }
    // Kannala-Brandt fisheye
    const double r = std::hypot(x, y);
    if (r < 1e-12) {
      xd = x;
      yd = y;
      return;
    }
    const double th = std::atan(r);
    const double t2 = th * th;
    const double thd = th * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))));
    const double scale = thd / r;
    xd = x * scale;
    yd = y * scale;
  }

  bool project(const Vec3& X_cam, double& u_px, double& v_px) const {
    if (X_cam.z <= 1e-6) return false;
    const double x = X_cam.x / X_cam.z;
    const double y = X_cam.y / X_cam.z;
    if (distortion == DistortionKind::BrownConrady) {
      const double r2 = x * x + y * y;
      if (r2 > 9.0) return false;  // beyond ~71 deg off-axis for BC polynomial
    }
    double xd = 0.0, yd = 0.0;
    distort_normalized(x, y, xd, yd);
    u_px = fx * xd + cx;
    v_px = fy * yd + cy;
    return std::isfinite(u_px) && std::isfinite(v_px);
  }

  // Exact damped Newton-Raphson unprojection: pixel (u_px, v_px) -> unit-Z ray (x, y, 1).
  bool unproject(double u_px, double v_px, Vec3& ray_out) const {
    const double xd_tgt = (u_px - cx) / fx;
    const double yd_tgt = (v_px - cy) / fy;

    if (distortion == DistortionKind::None) {
      ray_out = {xd_tgt, yd_tgt, 1.0};
      return true;
    }

    if (distortion == DistortionKind::KannalaBrandt) {
      const double thd_tgt = std::hypot(xd_tgt, yd_tgt);
      if (thd_tgt < 1e-12) {
        ray_out = {0.0, 0.0, 1.0};
        return true;
      }
      double th = std::clamp(thd_tgt, 0.0, 1.48);
      for (int iter = 0; iter < 16; ++iter) {
        const double t2 = th * th;
        const double f_val = th * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)))) - thd_tgt;
        const double df = 1.0 + t2 * (3.0 * k1 + t2 * (5.0 * k2 + t2 * (7.0 * k3 + t2 * 9.0 * k4)));
        if (std::fabs(df) < 1e-12) return false;
        const double step = f_val / df;
        th = std::clamp(th - step, 0.0, 1.54);
        if (std::fabs(step) < 1e-13) break;
      }
      if (th >= 0.5 * kPi - 1e-4) return false;
      const double r = std::tan(th);
      const double scale = r / thd_tgt;
      ray_out = {xd_tgt * scale, yd_tgt * scale, 1.0};
      return true;
    }

    // Brown-Conrady 2D damped Newton with analytic Jacobian.
    double x = xd_tgt;
    double y = yd_tgt;
    for (int iter = 0; iter < 20; ++iter) {
      const double r2 = x * x + y * y;
      const double r4 = r2 * r2;
      const double r6 = r4 * r2;
      const double num = 1.0 + k1 * r2 + k2 * r4 + k3 * r6;
      const double den = 1.0 + k4 * r2 + k5 * r4 + k6 * r6;
      if (den <= 1e-6) return false;
      const double inv_den = 1.0 / den;
      const double rad = num * inv_den;

      const double dnum_dr2 = k1 + 2.0 * k2 * r2 + 3.0 * k3 * r4;
      const double dden_dr2 = k4 + 2.0 * k5 * r2 + 3.0 * k6 * r4;
      const double drad_dr2 = (dnum_dr2 * den - num * dden_dr2) * inv_den * inv_den;

      const double fx_val = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x) - xd_tgt;
      const double fy_val = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y - yd_tgt;
      if (fx_val * fx_val + fy_val * fy_val < 1e-26) break;

      const double j00 = rad + 2.0 * x * x * drad_dr2 + 2.0 * p1 * y + 6.0 * p2 * x;
      const double j01 = 2.0 * x * y * drad_dr2 + 2.0 * p1 * x + 2.0 * p2 * y;
      const double j10 = 2.0 * x * y * drad_dr2 + 2.0 * p1 * x + 2.0 * p2 * y;
      const double j11 = rad + 2.0 * y * y * drad_dr2 + 6.0 * p1 * y + 2.0 * p2 * x;

      const double det = j00 * j11 - j01 * j10;
      if (std::fabs(det) < 1e-12) return false;
      const double dx = (j11 * fx_val - j01 * fy_val) / det;
      const double dy = (-j10 * fx_val + j00 * fy_val) / det;
      // Gentle step clamp to guarantee convergence even near extreme barrel corners
      const double step_norm = std::hypot(dx, dy);
      const double damp = (step_norm > 0.35) ? (0.35 / step_norm) : 1.0;
      x -= damp * dx;
      y -= damp * dy;
    }
    ray_out = {x, y, 1.0};
    return std::isfinite(x) && std::isfinite(y);
  }
};

// ============================================================================
// 3. Tag Family Bitmap Engine (tag36h11, tag25h9, tag16h5, tagStandard41h12)
// ============================================================================

enum class TagFamilyKind : uint32_t {
  Tag36h11 = 0,
  Tag25h9 = 1,
  Tag16h5 = 2,
  TagStandard41h12 = 3,
};

inline const char* tag_family_name(TagFamilyKind fam) {
  switch (fam) {
    case TagFamilyKind::Tag36h11:         return "tag36h11";
    case TagFamilyKind::Tag25h9:          return "tag25h9";
    case TagFamilyKind::Tag16h5:          return "tag16h5";
    case TagFamilyKind::TagStandard41h12: return "tagStandard41h12";
  }
  return "unknown";
}

struct TagFamilyMeta {
  TagFamilyKind kind = TagFamilyKind::Tag36h11;
  uint32_t nbits = 0;
  uint32_t width_at_border = 0;
  uint32_t total_width = 0;
  bool reversed_border = false;
  std::vector<int8_t> bit_x;
  std::vector<int8_t> bit_y;
  std::vector<uint64_t> codes;
};

inline const TagFamilyMeta& get_tag_family_meta(TagFamilyKind kind) {
#ifndef REALWORLD_STANDALONE
  auto build_from_repo = [](gpu_apriltags::TagFamilyId id, TagFamilyKind k) {
    const auto& spec = gpu_apriltags::get_builtin_family(id);
    TagFamilyMeta m;
    m.kind = k;
    m.nbits = spec.nbits;
    m.width_at_border = spec.width_at_border;
    m.total_width = spec.total_width;
    m.reversed_border = spec.reversed_border;
    m.bit_x = spec.bit_x;
    m.bit_y = spec.bit_y;
    m.codes = spec.codes;
    return m;
  };
  static const TagFamilyMeta m36 = build_from_repo(gpu_apriltags::TagFamilyId::Tag36h11, TagFamilyKind::Tag36h11);
  static const TagFamilyMeta m25 = build_from_repo(gpu_apriltags::TagFamilyId::Tag25h9, TagFamilyKind::Tag25h9);
  static const TagFamilyMeta m16 = build_from_repo(gpu_apriltags::TagFamilyId::Tag16h5, TagFamilyKind::Tag16h5);
  static const TagFamilyMeta m41 = build_from_repo(gpu_apriltags::TagFamilyId::TagStandard41h12, TagFamilyKind::TagStandard41h12);
#else
  // Self-contained first-32 codewords from this repository's BSD AprilTag tables
  // so standalone tests compile with zero link dependencies.
  static const TagFamilyMeta m36 = []() {
    TagFamilyMeta m;
    m.kind = TagFamilyKind::Tag36h11;
    m.nbits = 36;
    m.width_at_border = 8;
    m.total_width = 10;
    m.reversed_border = false;
    m.bit_x = {1, 2, 3, 4, 5, 2, 3, 4, 3, 6, 6, 6, 6, 6, 5, 5, 5, 4,
               6, 5, 4, 3, 2, 5, 4, 3, 4, 1, 1, 1, 1, 1, 2, 2, 2, 3};
    m.bit_y = {1, 1, 1, 1, 1, 2, 2, 2, 3, 1, 2, 3, 4, 5, 2, 3, 4, 3,
               6, 6, 6, 6, 6, 5, 5, 5, 4, 6, 5, 4, 3, 2, 5, 4, 3, 4};
    m.codes = {
      0x0000000d7e00984bULL, 0x0000000dda664ca7ULL, 0x0000000dc4a1c821ULL, 0x0000000e17b470e9ULL,
      0x0000000ef91d01b1ULL, 0x0000000f429cdd73ULL, 0x000000005da29225ULL, 0x00000001106cba43ULL,
      0x0000000223bed79dULL, 0x000000021f51213cULL, 0x000000033eb19ca6ULL, 0x00000003f76eb0f8ULL,
      0x0000000469a97414ULL, 0x000000045dcfe0b0ULL, 0x00000004a6465f72ULL, 0x000000051801db96ULL,
      0x00000005eb946b4eULL, 0x000000068a7cc2ecULL, 0x00000006f0ba2652ULL, 0x000000078765559dULL,
      0x000000087b83d129ULL, 0x000000086cc4a5c5ULL, 0x00000008b64df90fULL, 0x00000009c577b611ULL,
      0x0000000a3810f2f5ULL, 0x0000000af4d75b83ULL, 0x0000000b59a03fefULL, 0x0000000bb1096f85ULL,
      0x0000000d1b92fc76ULL, 0x0000000d0dd509d2ULL, 0x0000000e2cfda160ULL, 0x00000002ff497c63ULL,
    };
    return m;
  }();

  static const TagFamilyMeta m25 = []() {
    TagFamilyMeta m;
    m.kind = TagFamilyKind::Tag25h9;
    m.nbits = 25;
    m.width_at_border = 7;
    m.total_width = 9;
    m.reversed_border = false;
    m.bit_x = {1, 2, 3, 4, 2, 3, 5, 5, 5, 5, 4, 4, 5, 4, 3, 2, 4, 3, 1, 1, 1, 1, 2, 2, 3};
    m.bit_y = {1, 1, 1, 1, 2, 2, 1, 2, 3, 4, 2, 3, 5, 5, 5, 5, 4, 4, 5, 4, 3, 2, 4, 3, 3};
    m.codes = {
      0x000000000156f1f4ULL, 0x0000000001f28cd5ULL, 0x00000000016ce32cULL, 0x0000000001ea379cULL,
      0x0000000001390f89ULL, 0x000000000034fad0ULL, 0x00000000007dcdb5ULL, 0x000000000119ba95ULL,
      0x0000000001ae9daaULL, 0x0000000000df02aaULL, 0x000000000082fc15ULL, 0x0000000000465123ULL,
      0x0000000000ceee98ULL, 0x0000000001f17260ULL, 0x00000000014429cdULL, 0x00000000017248a8ULL,
      0x00000000016ad452ULL, 0x00000000009670adULL, 0x00000000016f65b2ULL, 0x0000000000b8322bULL,
      0x00000000005d715bULL, 0x0000000001a1c7e7ULL, 0x0000000000d7890dULL, 0x0000000001813522ULL,
      0x0000000001c9c611ULL, 0x000000000099e4a4ULL, 0x0000000000855234ULL, 0x00000000017b81c0ULL,
      0x0000000000c294bbULL, 0x000000000089fae3ULL, 0x000000000044df5fULL, 0x0000000001360159ULL,
    };
    return m;
  }();

  static const TagFamilyMeta m16 = []() {
    TagFamilyMeta m;
    m.kind = TagFamilyKind::Tag16h5;
    m.nbits = 16;
    m.width_at_border = 6;
    m.total_width = 8;
    m.reversed_border = false;
    m.bit_x = {1, 2, 3, 2, 4, 4, 4, 3, 4, 3, 2, 3, 1, 1, 1, 2};
    m.bit_y = {1, 1, 1, 2, 1, 2, 3, 2, 4, 4, 4, 3, 4, 3, 2, 3};
    m.codes = {
      0x00000000000027c8ULL, 0x00000000000031b6ULL, 0x0000000000003859ULL, 0x000000000000569cULL,
      0x0000000000006c76ULL, 0x0000000000007ddbULL, 0x000000000000af09ULL, 0x000000000000f5a1ULL,
      0x000000000000fb8bULL, 0x0000000000001cb9ULL, 0x00000000000028caULL, 0x000000000000e8dcULL,
      0x0000000000001426ULL, 0x0000000000005770ULL, 0x0000000000009253ULL, 0x000000000000b702ULL,
      0x000000000000063aULL, 0x0000000000008f34ULL, 0x000000000000b4c0ULL, 0x00000000000051ecULL,
      0x000000000000e6f0ULL, 0x0000000000005fa4ULL, 0x000000000000dd43ULL, 0x0000000000001aaaULL,
      0x000000000000e62fULL, 0x0000000000006dbcULL, 0x000000000000b6ebULL, 0x000000000000de10ULL,
      0x000000000000154dULL, 0x000000000000b57aULL,
    };
    return m;
  }();

  static const TagFamilyMeta m41 = []() {
    TagFamilyMeta m;
    m.kind = TagFamilyKind::TagStandard41h12;
    m.nbits = 41;
    m.width_at_border = 5;
    m.total_width = 9;
    m.reversed_border = true;
    m.bit_x = {-2, -1, 0, 1, 2, 3, 4, 5, 1, 2, 6, 6, 6, 6, 6, 6, 6, 6, 3, 3,
                6,  5, 4, 3, 2, 1, 0, -1, 3, 2, -2, -2, -2, -2, -2, -2, -2, -2, 1, 1, 2};
    m.bit_y = {-2, -2, -2, -2, -2, -2, -2, -2, 1, 1, -2, -1, 0, 1, 2, 3, 4, 5, 1, 2,
                6,  6,  6,  6,  6,  6,  6,  6, 3, 3,  6,  5, 4, 3, 2, 1, 0, -1, 3, 2, 2};
    m.codes = {
      0x000001bd8a64ad10ULL, 0x000001bdc4f3b2d5ULL, 0x000001bdff82b89aULL, 0x000001be3a11be5fULL,
      0x000001be74a0c424ULL, 0x000001beaf2fc9e9ULL, 0x000001bee9becfaeULL, 0x000001bf244dd573ULL,
      0x000001bf5edcdb38ULL, 0x000001bf996be0fdULL, 0x000001bfd3fae6c2ULL, 0x000001c00e89ec87ULL,
      0x000001c04918f24cULL, 0x000001c0be36fdd6ULL, 0x000001c0f8c6039bULL, 0x000001c133550960ULL,
      0x000001c16de40f25ULL, 0x000001c21d912074ULL, 0x000001c258202639ULL, 0x000001c292af2bfeULL,
      0x000001c307cd3788ULL, 0x000001c37ceb4312ULL, 0x000001c3b77a48d7ULL, 0x000001c3f2094e9cULL,
      0x000001c42c985461ULL, 0x000001c4a1b65febULL, 0x000001c4dc4565b0ULL, 0x000001c516d46b75ULL,
      0x000001c55163713aULL, 0x000001c63b9f884eULL, 0x000001c6762e8e13ULL, 0x000001c6eb4c999dULL,
    };
    return m;
  }();
#endif
  switch (kind) {
    case TagFamilyKind::Tag36h11:         return m36;
    case TagFamilyKind::Tag25h9:          return m25;
    case TagFamilyKind::Tag16h5:          return m16;
    case TagFamilyKind::TagStandard41h12: return m41;
  }
  return m36;
}

// Build exact total_width x total_width AprilTag cell bitmap (0 = black, 255 = white).
inline std::vector<uint8_t> build_tag_bitmap(const TagFamilyMeta& meta, int tag_id) {
  const int tw = static_cast<int>(meta.total_width);
  const int wb = static_cast<int>(meta.width_at_border);
  const uint32_t idx = static_cast<uint32_t>(tag_id) % static_cast<uint32_t>(meta.codes.size());
  const uint64_t code = meta.codes[idx];

  std::vector<uint8_t> bmp(static_cast<size_t>(tw * tw), 0u);
  const int white_border_width = wb + (meta.reversed_border ? 0 : 2);
  const int wbs = (tw - white_border_width) / 2;
  for (int i = 0; i < white_border_width - 1; ++i) {
    bmp[static_cast<size_t>(wbs * tw + (wbs + i))] = 255u;
    bmp[static_cast<size_t>((wbs + i) * tw + (tw - 1 - wbs))] = 255u;
    bmp[static_cast<size_t>((tw - 1 - wbs) * tw + (wbs + i + 1))] = 255u;
    bmp[static_cast<size_t>((wbs + 1 + i) * tw + wbs)] = 255u;
  }

  const int border_start = (tw - wb) / 2;
  for (uint32_t b = 0; b < meta.nbits; ++b) {
    if ((code >> (meta.nbits - 1u - b)) & 1ULL) {
      const int gx = static_cast<int>(meta.bit_x[b]) + border_start;
      const int gy = static_cast<int>(meta.bit_y[b]) + border_start;
      if (gx >= 0 && gx < tw && gy >= 0 && gy < tw) {
        bmp[static_cast<size_t>(gy * tw + gx)] = 255u;
      }
    }
  }
  return bmp;
}

// Canonical (u, v) in [-1, 1]^2 (or wider for tagStandard41h12) center of payload bit `bit_idx`.
inline Vec2 bit_center_uv(const TagFamilyMeta& meta, uint32_t bit_idx) {
  const double wb = static_cast<double>(meta.width_at_border);
  const double bx = static_cast<double>(meta.bit_x[bit_idx]) + 0.5;
  const double by = static_cast<double>(meta.bit_y[bit_idx]) + 0.5;
  return {(2.0 * bx - wb) / wb, (2.0 * by - wb) / wb};
}

// ============================================================================
// 4. Occluder, Degradation, Rolling-Shutter & Scene Descriptions
// ============================================================================

enum class OccluderShape : uint32_t {
  PolygonUV = 0,       // Convex polygon in tag-canonical (u, v) coordinates
  GlareCircleUV = 1,   // Soft-edged circular specular glare spot in (u, v)
  ImagePolygonPx = 2,  // Convex polygon in image pixel coordinates
};

struct TagOccluder {
  OccluderShape shape = OccluderShape::PolygonUV;
  int target_tag_index = 0;             // Which tag in scene.tags this UV occluder attaches to
  std::vector<Vec2> vertices;           // CCW/CW convex polygon vertices (UV or px)
  Vec2 center_uv{0.0, 0.0};             // For GlareCircleUV
  double radius_uv = 0.25;              // For GlareCircleUV
  double intensity = 240.0;             // Grayscale level [0..255]: white (~245), grey (~128), dark (~18)
  double opacity = 1.0;                 // 1.0 = solid occluder, <1 = translucent glare
  double edge_softness = 0.0;           // For GlareCircleUV soft falloff fraction [0..1]
  std::string label;                    // e.g. "corner_dark_20pct", "payload_3bit_white"
};

struct RollingShutterMotion {
  bool enabled = false;
  // Camera angular velocity (rad/s) in camera frame during frame readout
  Vec3 omega_cam_rad_s{0.0, 0.0, 0.0};
  // Camera linear velocity (m/s) in camera frame during frame readout
  Vec3 vel_cam_m_s{0.0, 0.0, 0.0};
};

struct DegradationConfig {
  double motion_blur_len_px = 0.0;      // Linear motion blur kernel length (e.g. 2..14 px)
  double motion_blur_angle_deg = 0.0;   // Motion blur direction in image plane (deg)
  double defocus_sigma_px = 0.0;        // Gaussian defocus sigma (e.g. 0.5..3.0 px)
  double read_noise_sigma = 0.0;        // Additive Gaussian read noise (DN)
  double shot_noise_gain = 0.0;         // Poisson shot noise scale: std = shot_noise_gain * sqrt(I)
  double exposure_gain = 1.0;           // Pre-gamma exposure gain (>1 overexposed, <1 underexposed)
  double exposure_offset = 0.0;         // Normalized [-1, 1] black-level offset before gamma
  double exposure_gamma = 1.0;          // Tone-curve gamma (<1 bright/clipped, >1 dark/crushed)
  bool uneven_illumination = false;     // Arena lighting gradient + lens vignetting
};

enum class BackgroundKind : uint32_t {
  Uniform = 0,
  Gradient = 1,
  FrcCluttered = 2,   // Aluminum truss lines, checkerboards, lighting gradients, textures
  HighDistractor = 3, // Dense checkerboards, nested squares, wires (empty-frame FP stress)
};

struct TagSpec3D {
  TagFamilyKind family = TagFamilyKind::Tag36h11;
  int id = 0;
  double tag_size_m = 0.1651;           // Default FRC 6.5 in = 16.51 cm
  SE3 T_cam_tag = SE3::identity();      // True mid-frame pose of tag in camera frame
  double black_level = 22.0;
  double white_level = 235.0;
};

struct RealWorldGroundTruthTag {
  TagFamilyKind family = TagFamilyKind::Tag36h11;
  int id = 0;
  double tag_size_m = 0.1651;
  SE3 T_cam_tag = SE3::identity();      // Exact mid-frame 6-DoF pose (tag -> camera)

  // Exact subpixel corners in official AprilTag CCW order:
  // [0]=(-1,+1) BL, [1]=(+1,+1) BR, [2]=(+1,-1) TR, [3]=(-1,-1) TL.
  // Includes BOTH lens distortion AND rolling-shutter skew!
  std::array<std::array<double, 2>, 4> distorted_corners{};
  std::array<double, 2> distorted_center{};

  // Exact global-shutter (t = 0) lens-distorted corners (equals distorted_corners when RS off).
  std::array<std::array<double, 2>, 4> global_shutter_corners{};

  // Diagnostics verified by self-tests & benchmark analysis:
  double apparent_size_px = 0.0;        // Mean side length in pixels
  double distance_m = 0.0;              // ||T_cam_tag.t||
  double tilt_deg = 0.0;                // Angle between tag normal and camera optical axis
  double max_edge_bow_px = 0.0;         // Max perpendicular bow of curved edge midpoint vs chord
  double max_rs_shear_px = 0.0;         // Max corner shift (distorted vs global_shutter)
  double occluded_area_fraction = 0.0;  // Measured fraction of [-1, 1]^2 tag pixels occluded
  int occluded_payload_bits = 0;        // Count of payload bit centers hit by occluders
  bool occluded_bits_8connected = false;// Whether occluded payload bits form one 8-connected cluster
  bool fully_in_frame = false;          // All 4 corners strictly inside [1, W-2] x [1, H-2]
};

enum class ScenarioCategory : uint32_t {
  WideAngleDistortion = 0,
  PartialOcclusion = 1,
  BlurNoiseExposure = 2,
  RollingShutter = 3,
  SmallDistantAmbiguity = 4,
  MultiTagMultiCam = 5,
  EmptyDistractor = 6,
};

inline const char* scenario_category_name(ScenarioCategory cat) {
  switch (cat) {
    case ScenarioCategory::WideAngleDistortion:   return "wide_angle_distortion";
    case ScenarioCategory::PartialOcclusion:      return "partial_occlusion";
    case ScenarioCategory::BlurNoiseExposure:     return "blur_noise_exposure";
    case ScenarioCategory::RollingShutter:        return "rolling_shutter";
    case ScenarioCategory::SmallDistantAmbiguity: return "small_distant_ambiguity";
    case ScenarioCategory::MultiTagMultiCam:      return "multi_tag_multi_cam";
    case ScenarioCategory::EmptyDistractor:       return "empty_distractor";
  }
  return "unknown";
}

struct RealWorldScene {
  std::string name;
  std::string description;
  ScenarioCategory category = ScenarioCategory::SmallDistantAmbiguity;
  CameraIntrinsics camera{};
  RollingShutterMotion rolling_shutter{};
  DegradationConfig degradation{};
  uint32_t seed = 0;

  // Contiguous 8-bit grayscale image (width * height, stride == width)
  std::vector<uint8_t> image;
  std::vector<RealWorldGroundTruthTag> ground_truth;
};

// ============================================================================
// 5. Internal Rendering Helpers (Ray-Plane 5x5 AA + Occluders + Post-FX)
// ============================================================================

namespace detail {

inline double hash2d(int x, int y, uint32_t seed) {
  uint32_t h = static_cast<uint32_t>(x) * 374761393u +
               static_cast<uint32_t>(y) * 668265263u +
               seed * 1442695041u;
  h = (h ^ (h >> 13)) * 1274126177u;
  h ^= (h >> 16);
  return static_cast<double>(h & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

inline double value_noise_2d(double x, double y, uint32_t seed) {
  const int ix = static_cast<int>(std::floor(x));
  const int iy = static_cast<int>(std::floor(y));
  const double fx = x - static_cast<double>(ix);
  const double fy = y - static_cast<double>(iy);
  const double ux = fx * fx * (3.0 - 2.0 * fx);
  const double uy = fy * fy * (3.0 - 2.0 * fy);
  const double v00 = hash2d(ix, iy, seed);
  const double v10 = hash2d(ix + 1, iy, seed);
  const double v01 = hash2d(ix, iy + 1, seed);
  const double v11 = hash2d(ix + 1, iy + 1, seed);
  const double vx0 = v00 + (v10 - v00) * ux;
  const double vx1 = v01 + (v11 - v01) * ux;
  return vx0 + (vx1 - vx0) * uy;
}

inline bool point_in_convex_polygon(const Vec2& p, const std::vector<Vec2>& poly) {
  const size_t n = poly.size();
  if (n < 3) return false;
  int sign = 0;
  for (size_t i = 0; i < n; ++i) {
    const Vec2& a = poly[i];
    const Vec2& b = poly[(i + 1) % n];
    const double cross_z = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
    if (std::fabs(cross_z) < 1e-12) continue;
    const int s = (cross_z > 0.0) ? 1 : -1;
    if (sign == 0) {
      sign = s;
    } else if (sign != s) {
      return false;
    }
  }
  return sign != 0;
}

// Compute instantaneous T_cam_tag(dt) when camera moves with (omega_cam, vel_cam)
// relative to a static world tag. At dt = 0, pose is T0.
// Camera pose at dt relative to cam(0): R_c0_ct = exp(omega * dt), t_c0_ct = vel * dt.
// Hence X_ct = R_c0_ct^T * (X_c0 - vel * dt) = exp(-omega * dt) * (R0 * X_tag + t0 - vel * dt).
inline SE3 rolling_shutter_pose_at(
    const SE3& T0,
    const RollingShutterMotion& rs,
    double dt_s) {
  if (!rs.enabled || std::fabs(dt_s) < 1e-12) return T0;
  const Mat3 dR_inv = exp_so3(-(rs.omega_cam_rad_s * dt_s));
  SE3 out;
  out.R = dR_inv * T0.R;
  out.t = dR_inv * (T0.t - rs.vel_cam_m_s * dt_s);
  return out;
}

inline double row_timestamp_s(const CameraIntrinsics& cam, double y_px) {
  if (cam.readout_time_s == 0.0 || cam.height <= 0) return 0.0;
  return ((y_px - 0.5 * static_cast<double>(cam.height)) / static_cast<double>(cam.height)) *
         cam.readout_time_s;
}

// Project a 3D tag-frame point under lens distortion AND rolling shutter via fixed-point iteration.
inline bool project_tag_point_rs(
    const CameraIntrinsics& cam,
    const SE3& T0,
    const RollingShutterMotion& rs,
    const Vec3& P_tag,
    double& u_out,
    double& v_out) {
  double u = 0.0, v = 0.0;
  if (!cam.project(T0.transform(P_tag), u, v)) return false;
  if (!rs.enabled || cam.readout_time_s == 0.0) {
    u_out = u;
    v_out = v;
    return true;
  }
  // Fixed-point iteration converges to < 1e-12 px in 4-8 steps for realistic spin rates.
  for (int iter = 0; iter < 16; ++iter) {
    const double dt = row_timestamp_s(cam, v);
    const SE3 T_dt = rolling_shutter_pose_at(T0, rs, dt);
    double u_new = 0.0, v_new = 0.0;
    if (!cam.project(T_dt.transform(P_tag), u_new, v_new)) return false;
    const double err = std::hypot(u_new - u, v_new - v);
    u = u_new;
    v = v_new;
    if (err < 1e-12) break;
  }
  u_out = u;
  v_out = v;
  return true;
}

inline double point_to_segment_perp_dist(const Vec2& p, const Vec2& a, const Vec2& b) {
  const Vec2 ab = b - a;
  const double len = ab.norm();
  if (len < 1e-12) return (p - a).norm();
  return std::fabs((p.x - a.x) * ab.y - (p.y - a.y) * ab.x) / len;
}

inline bool are_bits_8connected(const TagFamilyMeta& meta, const std::vector<uint32_t>& bit_indices) {
  if (bit_indices.empty()) return false;
  if (bit_indices.size() == 1) return true;
  std::vector<bool> visited(bit_indices.size(), false);
  std::vector<size_t> q;
  q.push_back(0);
  visited[0] = true;
  size_t head = 0;
  while (head < q.size()) {
    const size_t cur = q[head++];
    const int cx = static_cast<int>(meta.bit_x[bit_indices[cur]]);
    const int cy = static_cast<int>(meta.bit_y[bit_indices[cur]]);
    for (size_t j = 0; j < bit_indices.size(); ++j) {
      if (visited[j]) continue;
      const int nx = static_cast<int>(meta.bit_x[bit_indices[j]]);
      const int ny = static_cast<int>(meta.bit_y[bit_indices[j]]);
      if (std::abs(cx - nx) <= 1 && std::abs(cy - ny) <= 1) {
        visited[j] = true;
        q.push_back(j);
      }
    }
  }
  return q.size() == bit_indices.size();
}

inline void fill_background(
    std::vector<float>& buf,
    int width,
    int height,
    BackgroundKind kind,
    double uniform_level,
    uint32_t seed) {
  buf.assign(static_cast<size_t>(width) * static_cast<size_t>(height),
             static_cast<float>(uniform_level));
  if (kind == BackgroundKind::Uniform) return;

  const double inv_w = 1.0 / static_cast<double>(std::max(1, width));
  const double inv_h = 1.0 / static_cast<double>(std::max(1, height));
  if (kind == BackgroundKind::Gradient) {
    for (int y = 0; y < height; ++y) {
      const double ny = y * inv_h;
      float* row = buf.data() + static_cast<size_t>(y) * width;
      for (int x = 0; x < width; ++x) {
        const double nx = x * inv_w;
        row[x] = static_cast<float>(std::clamp(70.0 + 95.0 * nx + 45.0 * (1.0 - ny), 10.0, 245.0));
      }
    }
    return;
  }

  // FRC Cluttered or HighDistractor background:
  // Multi-octave wall/carpet texture + directional gradient + aluminum truss bars + checkerboards
  const bool high = (kind == BackgroundKind::HighDistractor);
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  const double scale = static_cast<double>(std::min(width, height)) / 720.0;
  const double inv_c = 1.0 / (64.0 * scale);
  const double inv_m = 1.0 / (16.0 * scale);
  const double inv_f = 1.0 / (4.0 * scale);

  for (int y = 0; y < height; ++y) {
    const double ny = y * inv_h;
    float* row = buf.data() + static_cast<size_t>(y) * width;
    for (int x = 0; x < width; ++x) {
      const double nx = x * inv_w;
      double base = 92.0 + 58.0 * nx + 34.0 * (1.0 - ny);
      if (ny > 0.64) base -= 24.0 * (ny - 0.64) / 0.36;  // arena carpet horizon
      const double n1 = value_noise_2d(x * inv_c, y * inv_c, seed + 13) - 0.5;
      const double n2 = value_noise_2d(x * inv_m, y * inv_m, seed + 37) - 0.5;
      const double n3 = value_noise_2d(x * inv_f, y * inv_f, seed + 71) - 0.5;
      const double amp = high ? 56.0 : 34.0;
      double v = base + amp * (0.55 * n1 + 0.30 * n2 + 0.15 * n3);
      if (high) {
        v += 20.0 * std::sin(0.24 * x + 0.15 * y) * std::cos(0.13 * x - 0.21 * y);
      }
      row[x] = static_cast<float>(std::clamp(v, 10.0, 245.0));
    }
  }

  // Aluminum truss lines (horizontal, vertical, diagonal steel beams)
  auto draw_thick_line = [&](double x0, double y0, double x1, double y1, double half_w, float val, float alpha) {
    const double dx = x1 - x0;
    const double dy = y1 - y0;
    const double len2 = dx * dx + dy * dy;
    if (len2 < 1e-6) return;
    const int minx = std::max(0, static_cast<int>(std::floor(std::min(x0, x1) - half_w - 1.0)));
    const int maxx = std::min(width - 1, static_cast<int>(std::ceil(std::max(x0, x1) + half_w + 1.0)));
    const int miny = std::max(0, static_cast<int>(std::floor(std::min(y0, y1) - half_w - 1.0)));
    const int maxy = std::min(height - 1, static_cast<int>(std::ceil(std::max(y0, y1) + half_w + 1.0)));
    for (int y = miny; y <= maxy; ++y) {
      float* row = buf.data() + static_cast<size_t>(y) * width;
      for (int x = minx; x <= maxx; ++x) {
        const double t = std::clamp(((x - x0) * dx + (y - y0) * dy) / len2, 0.0, 1.0);
        const double px = x0 + t * dx;
        const double py = y0 + t * dy;
        const double d = std::hypot(x - px, y - py);
        if (d <= half_w) {
          const float a = alpha * static_cast<float>(std::clamp(half_w + 0.5 - d, 0.0, 1.0));
          row[x] = row[x] * (1.0f - a) + val * a;
        }
      }
    }
  };

  // Horizontal & vertical truss chords + diagonal bracing
  const int n_trusses = high ? 16 : 8;
  for (int i = 0; i < n_trusses; ++i) {
    const double y_bar = (0.06 + 0.88 * u01(rng)) * height;
    const float val = (i % 2 == 0) ? 215.0f : 32.0f;
    draw_thick_line(0.0, y_bar, static_cast<double>(width), y_bar + (u01(rng) - 0.5) * 35.0,
                    2.5 * scale, val, 0.70f);
  }
  for (int i = 0; i < n_trusses; ++i) {
    const double x_bar = (0.05 + 0.90 * u01(rng)) * width;
    const double ang = (0.3 + 0.7 * u01(rng)) * kPi;
    const double len = (0.25 + 0.40 * u01(rng)) * height;
    draw_thick_line(x_bar, u01(rng) * height * 0.4,
                    x_bar + std::cos(ang) * len, u01(rng) * height * 0.4 + std::sin(ang) * len,
                    2.0 * scale, (i % 2 == 0) ? 230.0f : 22.0f, 0.75f);
  }

  // Checkerboard calibration / distractor patches (placed away from dead-center in FrcCluttered)
  const int n_checkers = high ? 14 : 4;
  for (int p = 0; p < n_checkers; ++p) {
    const int cell = std::max(4, static_cast<int>((6.0 + 10.0 * u01(rng)) * scale));
    const int cx_cells = 4 + (p % 4);
    const int cy_cells = 4 + ((p + 1) % 4);
    const int pw = cell * cx_cells;
    const int ph = cell * cy_cells;
    int px = static_cast<int>(u01(rng) * std::max(1, width - pw));
    int py = static_cast<int>(u01(rng) * std::max(1, height - ph));
    if (!high) {
      // Keep distractors along the outer perimeter so tags remain clearly visible
      px = (p % 2 == 0) ? static_cast<int>(0.03 * width) : std::max(0, width - pw - static_cast<int>(0.03 * width));
      py = (p < 2) ? static_cast<int>(0.05 * height) : std::max(0, height - ph - static_cast<int>(0.05 * height));
    }
    for (int y = py; y < std::min(height, py + ph); ++y) {
      float* row = buf.data() + static_cast<size_t>(y) * width;
      const int gy = (y - py) / cell;
      for (int x = px; x < std::min(width, px + pw); ++x) {
        const int gx = (x - px) / cell;
        row[x] = ((gx + gy) & 1) ? 232.0f : 24.0f;
      }
    }
  }
}

inline void apply_linear_motion_blur(
    std::vector<float>& buf,
    int width,
    int height,
    double len_px,
    double angle_deg) {
  if (len_px <= 0.25) return;
  const double rad = angle_deg * kDegToRad;
  const double dx = std::cos(rad);
  const double dy = std::sin(rad);
  // Sample along [-len/2, +len/2] at 0.5 px sub-steps with bilinear interpolation
  const int n_samples = std::max(3, static_cast<int>(std::ceil(len_px * 2.0)) | 1);
  const double inv_n = 1.0 / static_cast<double>(n_samples);
  std::vector<float> src = buf;

  auto sample_bilin = [&](double fx, double fy) -> float {
    fx = std::clamp(fx, 0.0, static_cast<double>(width - 1));
    fy = std::clamp(fy, 0.0, static_cast<double>(height - 1));
    const int x0 = static_cast<int>(std::floor(fx));
    const int y0 = static_cast<int>(std::floor(fy));
    const int x1 = std::min(width - 1, x0 + 1);
    const int y1 = std::min(height - 1, y0 + 1);
    const double wx = fx - x0;
    const double wy = fy - y0;
    const float v00 = src[static_cast<size_t>(y0) * width + x0];
    const float v10 = src[static_cast<size_t>(y0) * width + x1];
    const float v01 = src[static_cast<size_t>(y1) * width + x0];
    const float v11 = src[static_cast<size_t>(y1) * width + x1];
    const double top = v00 + (v10 - v00) * wx;
    const double bot = v01 + (v11 - v01) * wx;
    return static_cast<float>(top + (bot - top) * wy);
  };

  for (int y = 0; y < height; ++y) {
    float* dst = buf.data() + static_cast<size_t>(y) * width;
    for (int x = 0; x < width; ++x) {
      double acc = 0.0;
      for (int s = 0; s < n_samples; ++s) {
        const double t = ((static_cast<double>(s) + 0.5) * inv_n - 0.5) * len_px;
        acc += sample_bilin(x + t * dx, y + t * dy);
      }
      dst[x] = static_cast<float>(acc * inv_n);
    }
  }
}

inline void apply_gaussian_defocus(
    std::vector<float>& buf,
    int width,
    int height,
    double sigma) {
  if (sigma <= 1e-3) return;
  const int radius = std::max(1, static_cast<int>(std::ceil(3.0 * sigma)));
  std::vector<float> kernel(static_cast<size_t>(2 * radius + 1));
  double sum = 0.0;
  for (int i = -radius; i <= radius; ++i) {
    const double v = std::exp(-0.5 * (i * i) / (sigma * sigma));
    kernel[static_cast<size_t>(i + radius)] = static_cast<float>(v);
    sum += v;
  }
  for (float& k : kernel) k = static_cast<float>(k / sum);

  std::vector<float> tmp(buf.size(), 0.0f);
  for (int y = 0; y < height; ++y) {
    const float* src = buf.data() + static_cast<size_t>(y) * width;
    float* dst = tmp.data() + static_cast<size_t>(y) * width;
    for (int x = 0; x < width; ++x) {
      float acc = 0.0f;
      for (int k = -radius; k <= radius; ++k) {
        const int sx = std::clamp(x + k, 0, width - 1);
        acc += src[sx] * kernel[static_cast<size_t>(k + radius)];
      }
      dst[x] = acc;
    }
  }
  for (int y = 0; y < height; ++y) {
    float* dst = buf.data() + static_cast<size_t>(y) * width;
    for (int x = 0; x < width; ++x) {
      float acc = 0.0f;
      for (int k = -radius; k <= radius; ++k) {
        const int sy = std::clamp(y + k, 0, height - 1);
        acc += tmp[static_cast<size_t>(sy) * width + x] * kernel[static_cast<size_t>(k + radius)];
      }
      dst[x] = acc;
    }
  }
}

inline void apply_degradations(
    std::vector<float>& buf,
    int width,
    int height,
    const DegradationConfig& deg,
    uint32_t seed) {
  if (deg.uneven_illumination) {
    const double inv_w = 1.0 / static_cast<double>(std::max(1, width));
    const double inv_h = 1.0 / static_cast<double>(std::max(1, height));
    for (int y = 0; y < height; ++y) {
      const double ny = y * inv_h;
      const double dy = ny - 0.5;
      float* row = buf.data() + static_cast<size_t>(y) * width;
      for (int x = 0; x < width; ++x) {
        const double nx = x * inv_w;
        const double dx = nx - 0.5;
        const double grad = 0.72 + 0.44 * nx + 0.14 * (1.0 - ny);
        const double vig = 1.0 - 0.36 * (dx * dx + dy * dy);
        row[x] = static_cast<float>(std::clamp(row[x] * grad * vig, 0.0, 255.0));
      }
    }
  }

  if (deg.motion_blur_len_px > 0.25) {
    apply_linear_motion_blur(buf, width, height, deg.motion_blur_len_px, deg.motion_blur_angle_deg);
  }
  if (deg.defocus_sigma_px > 1e-3) {
    apply_gaussian_defocus(buf, width, height, deg.defocus_sigma_px);
  }

  if (deg.read_noise_sigma > 1e-3 || deg.shot_noise_gain > 1e-4) {
    std::mt19937 rng(seed + 7919u);
    std::normal_distribution<double> unit_norm(0.0, 1.0);
    for (float& px : buf) {
      const double signal = std::max(0.0, static_cast<double>(px));
      const double sigma = std::hypot(deg.read_noise_sigma, deg.shot_noise_gain * std::sqrt(signal));
      px = static_cast<float>(std::clamp(signal + sigma * unit_norm(rng), 0.0, 255.0));
    }
  }

  if (std::fabs(deg.exposure_gain - 1.0) > 1e-6 ||
      std::fabs(deg.exposure_offset) > 1e-6 ||
      std::fabs(deg.exposure_gamma - 1.0) > 1e-6) {
    for (float& px : buf) {
      const double norm = std::clamp(
          deg.exposure_gain * (static_cast<double>(px) / 255.0) + deg.exposure_offset,
          0.0, 1.0);
      px = static_cast<float>(255.0 * std::pow(norm, deg.exposure_gamma));
    }
  }
}

}  // namespace detail

// ============================================================================
// 6. Core Supersampled (5x5 AA) 3D Tag + Distortion + Rolling-Shutter Renderer
// ============================================================================

struct RenderSceneRequest {
  std::string name;
  std::string description;
  ScenarioCategory category = ScenarioCategory::SmallDistantAmbiguity;
  CameraIntrinsics camera{};
  RollingShutterMotion rolling_shutter{};
  DegradationConfig degradation{};
  BackgroundKind background = BackgroundKind::Gradient;
  double uniform_bg_level = 128.0;
  int supersample = 5;  // 5x5 stratified supersampling (25 samples/pixel)
  uint32_t seed = 42;
  std::vector<TagSpec3D> tags;
  std::vector<TagOccluder> occluders;
};

inline RealWorldScene render_realworld_scene(const RenderSceneRequest& req) {
  RealWorldScene scene;
  scene.name = req.name;
  scene.description = req.description;
  scene.category = req.category;
  scene.camera = req.camera;
  scene.rolling_shutter = req.rolling_shutter;
  scene.degradation = req.degradation;
  scene.seed = req.seed;

  const int W = req.camera.width;
  const int H = req.camera.height;
  const int ss = std::clamp(req.supersample, 1, 8);
  const double inv_ss = 1.0 / static_cast<double>(ss);
  const double inv_ss2 = 1.0 / static_cast<double>(ss * ss);

  std::vector<float> fbuf;
  detail::fill_background(fbuf, W, H, req.background, req.uniform_bg_level, req.seed);

  // Precompute per-tag bitmaps, geometry, and ground truth
  struct PreparedTag {
    const TagSpec3D* spec = nullptr;
    const TagFamilyMeta* meta = nullptr;
    std::vector<uint8_t> bmp;
    double half_size_m = 0.0;
    double half_total = 0.0;
    double half_border = 0.0;
    double tag_extent = 1.0;
    double quiet_extent = 1.0;
    int x0 = 0, y0 = 0, x1 = -1, y1 = -1;
    uint64_t total_border_subsamples = 0;
    uint64_t occluded_border_subsamples = 0;
  };

  std::vector<PreparedTag> ptags(req.tags.size());
  scene.ground_truth.resize(req.tags.size());

  for (size_t ti = 0; ti < req.tags.size(); ++ti) {
    const TagSpec3D& spec = req.tags[ti];
    PreparedTag& pt = ptags[ti];
    pt.spec = &spec;
    pt.meta = &get_tag_family_meta(spec.family);
    pt.bmp = build_tag_bitmap(*pt.meta, spec.id);
    pt.half_size_m = 0.5 * spec.tag_size_m;
    pt.half_total = 0.5 * static_cast<double>(pt.meta->total_width);
    pt.half_border = 0.5 * static_cast<double>(pt.meta->width_at_border);
    pt.tag_extent = static_cast<double>(pt.meta->total_width) /
                    static_cast<double>(pt.meta->width_at_border);
    pt.quiet_extent = pt.meta->reversed_border ? pt.tag_extent : (pt.tag_extent + 0.06);

    // Compute exact bounding box by projecting a 9x9 grid over [-quiet_extent, +quiet_extent]^2
    // across global shutter AND rolling-shutter extremes [-T/2, 0, +T/2].
    double min_x = 1e18, min_y = 1e18, max_x = -1e18, max_y = -1e18;
    const double dt_samples[3] = {
        req.rolling_shutter.enabled ? -0.5 * req.camera.readout_time_s : 0.0,
        0.0,
        req.rolling_shutter.enabled ? 0.5 * req.camera.readout_time_s : 0.0,
    };
    const int n_dt = req.rolling_shutter.enabled ? 3 : 1;
    for (int dti = 0; dti < n_dt; ++dti) {
      const SE3 T_dt = detail::rolling_shutter_pose_at(spec.T_cam_tag, req.rolling_shutter, dt_samples[dti]);
      for (int gy = 0; gy <= 8; ++gy) {
        const double v = (-1.0 + 0.25 * gy) * (pt.quiet_extent + 0.05);
        for (int gx = 0; gx <= 8; ++gx) {
          const double u = (-1.0 + 0.25 * gx) * (pt.quiet_extent + 0.05);
          double px = 0.0, py = 0.0;
          if (req.camera.project(T_dt.transform({u * pt.half_size_m, v * pt.half_size_m, 0.0}), px, py)) {
            min_x = std::min(min_x, px);
            min_y = std::min(min_y, py);
            max_x = std::max(max_x, px);
            max_y = std::max(max_y, py);
          }
        }
      }
    }
    if (min_x <= max_x && min_y <= max_y) {
      pt.x0 = std::max(0, static_cast<int>(std::floor(min_x)) - 2);
      pt.y0 = std::max(0, static_cast<int>(std::floor(min_y)) - 2);
      pt.x1 = std::min(W - 1, static_cast<int>(std::ceil(max_x)) + 2);
      pt.y1 = std::min(H - 1, static_cast<int>(std::ceil(max_y)) + 2);
    }

    // Record exact ground-truth corners, center, bow, rolling-shutter shear, and payload occlusion
    RealWorldGroundTruthTag& gt = scene.ground_truth[ti];
    gt.family = spec.family;
    gt.id = spec.id;
    gt.tag_size_m = spec.tag_size_m;
    gt.T_cam_tag = spec.T_cam_tag;
    gt.distance_m = spec.T_cam_tag.t.norm();

    // Tilt angle: angle between tag +Z normal and camera viewing ray toward tag center
    const Vec3 tag_z = spec.T_cam_tag.R.col(2).normalized();
    const Vec3 view_dir = spec.T_cam_tag.t.normalized();
    gt.tilt_deg = std::acos(std::clamp(std::fabs(dot(tag_z, view_dir)), 0.0, 1.0)) * kRadToDeg;

    const std::array<Vec2, 4> uv_corners = {
        Vec2{-1.0,  1.0},  // [0] BL
        Vec2{ 1.0,  1.0},  // [1] BR
        Vec2{ 1.0, -1.0},  // [2] TR
        Vec2{-1.0, -1.0},  // [3] TL
    };
    bool all_in = true;
    for (int c = 0; c < 4; ++c) {
      const Vec3 P_tag{uv_corners[c].x * pt.half_size_m, uv_corners[c].y * pt.half_size_m, 0.0};
      double gx = 0.0, gy = 0.0, rx = 0.0, ry = 0.0;
      const bool ok_gs = req.camera.project(spec.T_cam_tag.transform(P_tag), gx, gy);
      const bool ok_rs = detail::project_tag_point_rs(req.camera, spec.T_cam_tag, req.rolling_shutter, P_tag, rx, ry);
      gt.global_shutter_corners[c] = {gx, gy};
      gt.distorted_corners[c] = {rx, ry};
      if (!ok_gs || !ok_rs || rx < 1.0 || ry < 1.0 || rx > W - 2.0 || ry > H - 2.0) {
        all_in = false;
      }
      gt.max_rs_shear_px = std::max(gt.max_rs_shear_px, std::hypot(rx - gx, ry - gy));
    }
    gt.fully_in_frame = all_in;

    double cx_p = 0.0, cy_p = 0.0;
    detail::project_tag_point_rs(req.camera, spec.T_cam_tag, req.rolling_shutter, {0.0, 0.0, 0.0}, cx_p, cy_p);
    gt.distorted_center = {cx_p, cy_p};

    // Apparent size & exact curved-edge bow magnitude (sampled along each edge at t = 0.25, 0.5, 0.75)
    double perim = 0.0;
    for (int e = 0; e < 4; ++e) {
      const int en = (e + 1) & 3;
      const Vec2 ca{gt.distorted_corners[e][0], gt.distorted_corners[e][1]};
      const Vec2 cb{gt.distorted_corners[en][0], gt.distorted_corners[en][1]};
      perim += (cb - ca).norm();

      for (double t : {0.25, 0.5, 0.75}) {
        const Vec2 uvm = uv_corners[e] * (1.0 - t) + uv_corners[en] * t;
        const Vec3 Pm{uvm.x * pt.half_size_m, uvm.y * pt.half_size_m, 0.0};
        double mx = 0.0, my = 0.0;
        if (detail::project_tag_point_rs(req.camera, spec.T_cam_tag, req.rolling_shutter, Pm, mx, my)) {
          gt.max_edge_bow_px = std::max(
              gt.max_edge_bow_px,
              detail::point_to_segment_perp_dist({mx, my}, ca, cb));
        }
      }
    }
    gt.apparent_size_px = 0.25 * perim;

    // Evaluate payload bit occlusions for UV-space occluders targeting this tag
    std::vector<uint32_t> occ_bits;
    for (uint32_t b = 0; b < pt.meta->nbits; ++b) {
      const Vec2 uv = bit_center_uv(*pt.meta, b);
      bool hit = false;
      for (const auto& occ : req.occluders) {
        if (occ.shape == OccluderShape::PolygonUV && occ.target_tag_index == static_cast<int>(ti)) {
          if (detail::point_in_convex_polygon(uv, occ.vertices)) {
            hit = true;
            break;
          }
        } else if (occ.shape == OccluderShape::GlareCircleUV && occ.target_tag_index == static_cast<int>(ti)) {
          if ((uv - occ.center_uv).norm() <= occ.radius_uv) {
            hit = true;
            break;
          }
        } else if (occ.shape == OccluderShape::ImagePolygonPx) {
          double px = 0.0, py = 0.0;
          if (detail::project_tag_point_rs(req.camera, spec.T_cam_tag, req.rolling_shutter,
                                           {uv.x * pt.half_size_m, uv.y * pt.half_size_m, 0.0}, px, py)) {
            if (detail::point_in_convex_polygon({px, py}, occ.vertices)) {
              hit = true;
              break;
            }
          }
        }
      }
      if (hit) occ_bits.push_back(b);
    }
    gt.occluded_payload_bits = static_cast<int>(occ_bits.size());
    gt.occluded_bits_8connected = detail::are_bits_8connected(*pt.meta, occ_bits);
  }

  // Render tags in far-to-near painter's order (handles multi-tag depth cleanly)
  std::vector<size_t> order(req.tags.size());
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    return req.tags[a].T_cam_tag.t.z > req.tags[b].T_cam_tag.t.z;
  });

  // Render each tag via exact 5x5 supersampled ray-plane intersection
  for (size_t ti : order) {
    PreparedTag& pt = ptags[ti];
    if (pt.x0 > pt.x1 || pt.y0 > pt.y1) continue;
    const TagSpec3D& spec = *pt.spec;
    const int tw = static_cast<int>(pt.meta->total_width);
    const double inv_half_size = 1.0 / pt.half_size_m;

    // Collect occluders applicable to this tag
    std::vector<const TagOccluder*> tag_occs;
    for (const auto& occ : req.occluders) {
      if (occ.shape == OccluderShape::ImagePolygonPx ||
          occ.target_tag_index == static_cast<int>(ti)) {
        tag_occs.push_back(&occ);
      }
    }

    // Cache row-dependent poses per sub-row (huge speedup for rolling shutter!)
    const int n_subrows = (pt.y1 - pt.y0 + 1) * ss;
    std::vector<SE3> row_poses(static_cast<size_t>(n_subrows));
    for (int iy = pt.y0; iy <= pt.y1; ++iy) {
      for (int sy = 0; sy < ss; ++sy) {
        const double py = static_cast<double>(iy) + (static_cast<double>(sy) + 0.5) * inv_ss;
        const double dt = detail::row_timestamp_s(req.camera, py);
        row_poses[static_cast<size_t>((iy - pt.y0) * ss + sy)] =
            detail::rolling_shutter_pose_at(spec.T_cam_tag, req.rolling_shutter, dt);
      }
    }

    for (int iy = pt.y0; iy <= pt.y1; ++iy) {
      float* row = fbuf.data() + static_cast<size_t>(iy) * W;
      for (int ix = pt.x0; ix <= pt.x1; ++ix) {
        const float bg = row[ix];
        double acc = 0.0;
        bool touched = false;

        for (int sy = 0; sy < ss; ++sy) {
          const double py = static_cast<double>(iy) + (static_cast<double>(sy) + 0.5) * inv_ss;
          const SE3& T_row = row_poses[static_cast<size_t>((iy - pt.y0) * ss + sy)];
          const Vec3 ex = T_row.R.col(0);
          const Vec3 ey = T_row.R.col(1);
          const Vec3 normal = T_row.R.col(2);
          const double n_dot_t = dot(normal, T_row.t);

          for (int sx = 0; sx < ss; ++sx) {
            const double px = static_cast<double>(ix) + (static_cast<double>(sx) + 0.5) * inv_ss;
            Vec3 ray;
            if (!req.camera.unproject(px, py, ray)) {
              acc += bg;
              continue;
            }
            const double denom = dot(normal, ray);
            if (std::fabs(denom) < 1e-12) {
              acc += bg;
              continue;
            }
            const double lambda = n_dot_t / denom;
            if (lambda <= 1e-5) {
              acc += bg;
              continue;
            }
            const Vec3 p_rel = ray * lambda - T_row.t;
            const double u = dot(ex, p_rel) * inv_half_size;
            const double v = dot(ey, p_rel) * inv_half_size;

            if (std::fabs(u) <= pt.quiet_extent && std::fabs(v) <= pt.quiet_extent) {
              touched = true;
              double val = spec.white_level;
              if (std::fabs(u) <= pt.tag_extent && std::fabs(v) <= pt.tag_extent) {
                int gx = static_cast<int>(std::floor(pt.half_total + pt.half_border * u));
                int gy = static_cast<int>(std::floor(pt.half_total + pt.half_border * v));
                gx = std::clamp(gx, 0, tw - 1);
                gy = std::clamp(gy, 0, tw - 1);
                val = (pt.bmp[static_cast<size_t>(gy * tw + gx)] > 127u)
                          ? spec.white_level
                          : spec.black_level;
              }

              const bool inside_border = (std::fabs(u) <= 1.0 && std::fabs(v) <= 1.0);
              if (inside_border) pt.total_border_subsamples++;

              bool was_occluded = false;
              for (const TagOccluder* occ : tag_occs) {
                double alpha = 0.0;
                if (occ->shape == OccluderShape::PolygonUV) {
                  if (detail::point_in_convex_polygon({u, v}, occ->vertices)) {
                    alpha = occ->opacity;
                  }
                } else if (occ->shape == OccluderShape::GlareCircleUV) {
                  const double d = Vec2{u - occ->center_uv.x, v - occ->center_uv.y}.norm();
                  if (d <= occ->radius_uv) {
                    const double r_inner = occ->radius_uv * (1.0 - std::clamp(occ->edge_softness, 0.0, 0.99));
                    if (d <= r_inner || occ->edge_softness <= 1e-6) {
                      alpha = occ->opacity;
                    } else {
                      const double t = (occ->radius_uv - d) / std::max(1e-6, occ->radius_uv - r_inner);
                      alpha = occ->opacity * (t * t * (3.0 - 2.0 * t));
                    }
                  }
                } else if (occ->shape == OccluderShape::ImagePolygonPx) {
                  if (detail::point_in_convex_polygon({px, py}, occ->vertices)) {
                    alpha = occ->opacity;
                  }
                }
                if (alpha > 0.0) {
                  val = val * (1.0 - alpha) + occ->intensity * alpha;
                  if (alpha >= 0.25) was_occluded = true;
                }
              }
              if (inside_border && was_occluded) pt.occluded_border_subsamples++;
              acc += val;
            } else {
              // Still apply image-space occluders outside the tag if touched
              acc += bg;
            }
          }
        }

        if (touched) {
          row[ix] = static_cast<float>(acc * inv_ss2);
        }
      }
    }

    // Record measured occluded area fraction of [-1, 1]^2 black-border square
    if (pt.total_border_subsamples > 0) {
      scene.ground_truth[ti].occluded_area_fraction =
          static_cast<double>(pt.occluded_border_subsamples) /
          static_cast<double>(pt.total_border_subsamples);
    }
  }

  // Also paint any ImagePolygonPx occluders across the background outside tag bounding boxes
  for (const auto& occ : req.occluders) {
    if (occ.shape != OccluderShape::ImagePolygonPx || occ.vertices.size() < 3) continue;
    double min_x = 1e18, min_y = 1e18, max_x = -1e18, max_y = -1e18;
    for (const auto& v : occ.vertices) {
      min_x = std::min(min_x, v.x);
      min_y = std::min(min_y, v.y);
      max_x = std::max(max_x, v.x);
      max_y = std::max(max_y, v.y);
    }
    const int x0 = std::max(0, static_cast<int>(std::floor(min_x)));
    const int y0 = std::max(0, static_cast<int>(std::floor(min_y)));
    const int x1 = std::min(W - 1, static_cast<int>(std::ceil(max_x)));
    const int y1 = std::min(H - 1, static_cast<int>(std::ceil(max_y)));
    for (int iy = y0; iy <= y1; ++iy) {
      float* row = fbuf.data() + static_cast<size_t>(iy) * W;
      for (int ix = x0; ix <= x1; ++ix) {
        if (detail::point_in_convex_polygon({ix + 0.5, iy + 0.5}, occ.vertices)) {
          row[ix] = static_cast<float>(row[ix] * (1.0 - occ.opacity) + occ.intensity * occ.opacity);
        }
      }
    }
  }

  // Apply optical blur, motion blur, sensor noise, uneven illumination & exposure curve
  detail::apply_degradations(fbuf, W, H, req.degradation, req.seed);

  // Quantize to 8-bit grayscale
  scene.image.resize(fbuf.size());
  for (size_t i = 0; i < fbuf.size(); ++i) {
    scene.image[i] = static_cast<uint8_t>(std::lround(std::clamp(fbuf[i], 0.0f, 255.0f)));
  }

  return scene;
}

// ============================================================================
// 7. Scenario Generators (All 6 Real-World Stress Categories)
// ============================================================================

// Helper: construct a TagSpec3D centered at normalized camera ray (nx, ny, 1) at depth z_m.
inline TagSpec3D make_tag_at_ray(
    TagFamilyKind fam,
    int id,
    double tag_size_m,
    double nx,
    double ny,
    double z_m,
    double roll_deg = 0.0,
    double pitch_deg = 0.0,
    double yaw_deg = 0.0) {
  TagSpec3D s;
  s.family = fam;
  s.id = id;
  s.tag_size_m = tag_size_m;
  s.T_cam_tag.R = rotation_from_rpy_deg(roll_deg, pitch_deg, yaw_deg);
  s.T_cam_tag.t = {nx * z_m, ny * z_m, z_m};
  return s;
}

// Helper: create an axis-aligned rectangle polygon in tag UV space
inline TagOccluder make_rect_occluder_uv(
    int tag_idx,
    double u_min,
    double v_min,
    double u_max,
    double v_max,
    double intensity,
    const std::string& label) {
  TagOccluder o;
  o.shape = OccluderShape::PolygonUV;
  o.target_tag_index = tag_idx;
  o.vertices = {{u_min, v_min}, {u_max, v_min}, {u_max, v_max}, {u_min, v_max}};
  o.intensity = intensity;
  o.opacity = 1.0;
  o.label = label;
  return o;
}

// Helper: create a rotated cable/bar polygon in tag UV space
inline TagOccluder make_cable_occluder_uv(
    int tag_idx,
    Vec2 center_uv,
    double half_len_uv,
    double half_thick_uv,
    double angle_deg,
    double intensity,
    const std::string& label) {
  const double a = angle_deg * kDegToRad;
  const Vec2 t{std::cos(a) * half_len_uv, std::sin(a) * half_len_uv};
  const Vec2 n{-std::sin(a) * half_thick_uv, std::cos(a) * half_thick_uv};
  TagOccluder o;
  o.shape = OccluderShape::PolygonUV;
  o.target_tag_index = tag_idx;
  o.vertices = {
      center_uv - t - n,
      center_uv + t - n,
      center_uv + t + n,
      center_uv - t + n,
  };
  o.intensity = intensity;
  o.opacity = 1.0;
  o.label = label;
  return o;
}

// Helper: create an exact contiguous N-bit (2-bit or 3-bit) 8-connected payload occluder
// targeting adjacent interior payload cells of the tag family.
inline TagOccluder make_contiguous_payload_occluder_uv(
    int tag_idx,
    TagFamilyKind fam,
    int num_bits,
    double intensity,
    const std::string& label) {
  const auto& meta = get_tag_family_meta(fam);
  const double cell_uv = 2.0 / static_cast<double>(meta.width_at_border);
  // Pick horizontal contiguous strip of `num_bits` cells starting at interior (bit_x=2, bit_y=2)
  // for standard families (tag36h11 / tag25h9) or (bit_x=1, bit_y=2) for tagStandard41h12.
  const double bx0 = (fam == TagFamilyKind::TagStandard41h12) ? 1.0 : 2.0;
  const double by0 = 2.0;
  const double wb = static_cast<double>(meta.width_at_border);
  const double pad = 0.08 * cell_uv;
  const double u0 = (2.0 * bx0 - wb) / wb + pad;
  const double u1 = (2.0 * (bx0 + static_cast<double>(num_bits)) - wb) / wb - pad;
  const double v0 = (2.0 * by0 - wb) / wb + pad;
  const double v1 = (2.0 * (by0 + 1.0) - wb) / wb - pad;
  return make_rect_occluder_uv(tag_idx, u0, v0, u1, v1, intensity, label);
}

// ----------------------------------------------------------------------------
// Scenario 1: Wide-Angle Lens Distortion (Brown-Conrady 120 deg + KB 150 deg)
// ----------------------------------------------------------------------------
inline std::vector<RealWorldScene> generate_wide_angle_distortion_suite(uint32_t seed = 1000) {
  std::vector<RealWorldScene> out;

  // 1A: Brown-Conrady 120 deg HFOV — tags near edges & corners (bow ~3-11 px)
  {
    RenderSceneRequest req;
    req.name = "distort_bc120_corners_tag36h11";
    req.description = "Brown-Conrady 120 deg FOV with 4 tags near edges/corners (3-11 px edge bow)";
    req.category = ScenarioCategory::WideAngleDistortion;
    req.camera = CameraIntrinsics::make_brown_conrady_120(1280, 720);
    req.background = BackgroundKind::FrcCluttered;
    req.seed = seed + 1;
    // Place tags near top/bottom edges & corners so straight edges visibly bow 3-11 px while fully in-frame
    req.tags = {
        make_tag_at_ray(TagFamilyKind::Tag36h11, 1, 0.1651,  0.00, -0.44, 0.34,  2.0,  5.0, -4.0),
        make_tag_at_ray(TagFamilyKind::Tag36h11, 2, 0.1651,  0.00,  0.44, 0.34, -3.0, -4.0,  4.0),
        make_tag_at_ray(TagFamilyKind::Tag36h11, 3, 0.1651, -0.92, -0.34, 0.35,  4.0,  3.0,  6.0),
        make_tag_at_ray(TagFamilyKind::Tag36h11, 4, 0.1651,  0.92,  0.34, 0.35, -4.0, -5.0, -6.0),
    };
    out.push_back(render_realworld_scene(req));
  }

  // 1B: Brown-Conrady 120 deg HFOV — multi-family (tag25h9 & tagStandard41h12) at image corners
  {
    RenderSceneRequest req;
    req.name = "distort_bc120_multifamily";
    req.description = "Brown-Conrady 120 deg FOV with tag25h9 and tagStandard41h12 near corners";
    req.category = ScenarioCategory::WideAngleDistortion;
    req.camera = CameraIntrinsics::make_brown_conrady_120(1280, 720);
    req.background = BackgroundKind::Gradient;
    req.seed = seed + 2;
    req.tags = {
        make_tag_at_ray(TagFamilyKind::Tag25h9,          5, 0.1651, -0.88,  0.34, 0.34,  4.0, -4.0,  5.0),
        make_tag_at_ray(TagFamilyKind::TagStandard41h12, 7, 0.1651,  0.84, -0.32, 0.38, -4.0,  4.0, -4.0),
        make_tag_at_ray(TagFamilyKind::Tag36h11,         9, 0.1651,  0.00,  0.44, 0.34,  0.0,  0.0,  0.0),
    };
    out.push_back(render_realworld_scene(req));
  }

  // 1C: Kannala-Brandt 150 deg Fisheye — extreme corner/edge bow (4-14 px)
  {
    RenderSceneRequest req;
    req.name = "distort_kb150_fisheye_tag36h11";
    req.description = "Kannala-Brandt 150 deg fisheye with 4 tags near corners/edges (4-14 px bow)";
    req.category = ScenarioCategory::WideAngleDistortion;
    req.camera = CameraIntrinsics::make_kannala_brandt_150(1280, 800);
    req.background = BackgroundKind::FrcCluttered;
    req.seed = seed + 3;
    req.tags = {
        make_tag_at_ray(TagFamilyKind::Tag36h11, 10, 0.1651, -1.05, -0.60, 0.28,  3.0,  4.0,  8.0),
        make_tag_at_ray(TagFamilyKind::Tag36h11, 11, 0.1651,  1.05, -0.60, 0.28, -4.0,  4.0, -7.0),
        make_tag_at_ray(TagFamilyKind::Tag36h11, 12, 0.1651, -1.05,  0.60, 0.28,  5.0, -4.0,  7.0),
        make_tag_at_ray(TagFamilyKind::Tag36h11, 13, 0.1651,  1.05,  0.60, 0.28, -4.0, -4.0, -7.0),
    };
    out.push_back(render_realworld_scene(req));
  }

  // 1D: Kannala-Brandt 150 deg Fisheye — 1080p edge tags with heavy bow (~6-13 px)
  {
    RenderSceneRequest req;
    req.name = "distort_kb150_1080p_edges";
    req.description = "Kannala-Brandt 150 deg fisheye at 1080p with upper/lower edge tags";
    req.category = ScenarioCategory::WideAngleDistortion;
    req.camera = CameraIntrinsics::make_kannala_brandt_150(1920, 1080);
    req.background = BackgroundKind::FrcCluttered;
    req.seed = seed + 4;
    req.tags = {
        make_tag_at_ray(TagFamilyKind::Tag36h11, 14, 0.1651,  0.00, -0.54, 0.32,  0.0,  6.0,  0.0),
        make_tag_at_ray(TagFamilyKind::Tag36h11, 15, 0.1651,  0.00,  0.54, 0.32,  0.0, -6.0,  0.0),
        make_tag_at_ray(TagFamilyKind::Tag25h9,  16, 0.1651,  1.25,  0.00, 0.32,  4.0,  0.0, -8.0),
    };
    out.push_back(render_realworld_scene(req));
  }

  return out;
}

// ----------------------------------------------------------------------------
// Scenario 2: Partial Occlusion (10%, 20%, 30%, 40% + 2-bit/3-bit payload)
// ----------------------------------------------------------------------------
inline std::vector<RealWorldScene> generate_partial_occlusion_suite(uint32_t seed = 2000) {
  std::vector<RealWorldScene> out;
  const CameraIntrinsics cam = CameraIntrinsics::make_pinhole(1280, 720, 72.0);

  // 2A: Exact 10% occlusion — dark edge cable & 2-bit contiguous payload white spot
  {
    RenderSceneRequest req;
    req.name = "occlude_10pct_edge_and_2bit";
    req.description = "10% area occlusion: dark edge cable on tag 0 + 2-bit contiguous payload glare on tag 1";
    req.category = ScenarioCategory::PartialOcclusion;
    req.camera = cam;
    req.background = BackgroundKind::FrcCluttered;
    req.seed = seed + 1;
    req.tags = {
        make_tag_at_ray(TagFamilyKind::Tag36h11, 1, 0.1651, -0.25, 0.0, 1.35,  4.0,  6.0, -8.0),
        make_tag_at_ray(TagFamilyKind::Tag36h11, 2, 0.1651,  0.25, 0.0, 1.35, -3.0, -5.0,  7.0),
    };
    // Tag 0: strip covering 10% of [-1, 1]^2 (area = 4.0 -> 0.40 UV^2: u in [-1.0, -0.60], v in [-0.50, 0.50])
    req.occluders.push_back(make_rect_occluder_uv(0, -1.05, -0.50, -0.60, 0.50, 18.0, "edge_dark_10pct"));
    // Tag 1: exact 2-bit contiguous interior payload occlusion (white glare patch)
    req.occluders.push_back(make_contiguous_payload_occluder_uv(1, TagFamilyKind::Tag36h11, 2, 245.0, "payload_2bit_white"));
    out.push_back(render_realworld_scene(req));
  }

  // 2B: Exact 20% occlusion — grey corner polygon & 3-bit contiguous payload cable
  {
    RenderSceneRequest req;
    req.name = "occlude_20pct_corner_and_3bit";
    req.description = "20% corner occlusion (grey) on tag 0 + exact 3-bit contiguous payload occlusion (dark) on tag 1";
    req.category = ScenarioCategory::PartialOcclusion;
    req.camera = cam;
    req.background = BackgroundKind::FrcCluttered;
    req.seed = seed + 2;
    req.tags = {
        make_tag_at_ray(TagFamilyKind::Tag36h11, 3, 0.1651, -0.26, 0.0, 1.30,  7.0,  5.0, -6.0),
        make_tag_at_ray(TagFamilyKind::Tag36h11, 4, 0.1651,  0.26, 0.0, 1.30, -5.0,  4.0,  9.0),
    };
    // Tag 0: corner box covering 20% of [-1, 1]^2 (0.80 UV^2 = sqrt(0.80) x sqrt(0.80) = 0.8944 x 0.8944)
    const double s20 = std::sqrt(0.80);
    req.occluders.push_back(make_rect_occluder_uv(0, 1.0 - s20, 1.0 - s20, 1.08, 1.08, 128.0, "corner_grey_20pct"));
    // Tag 1: exact 3-bit contiguous payload occlusion (dark cable)
    req.occluders.push_back(make_contiguous_payload_occluder_uv(1, TagFamilyKind::Tag36h11, 3, 20.0, "payload_3bit_dark"));
    out.push_back(render_realworld_scene(req));
  }

  // 2C: Exact 30% occlusion — white glare + angled dark cable across edge/interior
  {
    RenderSceneRequest req;
    req.name = "occlude_30pct_glare_and_cable";
    req.description = "30% occlusion: bright white specular glare on tag 0 + diagonal grey bar on tag 1";
    req.category = ScenarioCategory::PartialOcclusion;
    req.camera = cam;
    req.background = BackgroundKind::FrcCluttered;
    req.seed = seed + 3;
    req.tags = {
        make_tag_at_ray(TagFamilyKind::Tag36h11, 5, 0.1651, -0.26, 0.0, 1.25, -4.0,  8.0,  5.0),
        make_tag_at_ray(TagFamilyKind::Tag36h11, 6, 0.1651,  0.26, 0.0, 1.25,  6.0, -6.0, -7.0),
    };
    // Tag 0: 30% of [-1, 1]^2 = 1.20 UV^2 -> compensate slightly for 18% soft-falloff rim
    TagOccluder glare;
    glare.shape = OccluderShape::GlareCircleUV;
    glare.target_tag_index = 0;
    glare.center_uv = {0.0, 0.0};
    glare.radius_uv = std::sqrt(1.20 / kPi) / 0.94;
    glare.intensity = 250.0;
    glare.opacity = 0.92;
    glare.edge_softness = 0.18;
    glare.label = "specular_glare_30pct";
    req.occluders.push_back(glare);
    // Tag 1: 30% top strip (u in [-1.05, 1.05], v in [-1.05, -0.40] -> 2.0 * 0.60 = 1.20 UV^2 = 30%)
    req.occluders.push_back(make_rect_occluder_uv(1, -1.08, -1.08, 1.08, -0.40, 130.0, "edge_grey_30pct"));
    out.push_back(render_realworld_scene(req));
  }

  // 2D: Exact 40% occlusion — severe corner/side occlusion (dark & white)
  {
    RenderSceneRequest req;
    req.name = "occlude_40pct_severe";
    req.description = "40% severe occlusion: dark structural beam on tag 0 + white panel on tag 1";
    req.category = ScenarioCategory::PartialOcclusion;
    req.camera = cam;
    req.background = BackgroundKind::FrcCluttered;
    req.seed = seed + 4;
    req.tags = {
        make_tag_at_ray(TagFamilyKind::Tag36h11, 7, 0.1651, -0.26, 0.0, 1.25,  2.0,  5.0, -5.0),
        make_tag_at_ray(TagFamilyKind::Tag36h11, 8, 0.1651,  0.26, 0.0, 1.25, -3.0, -4.0,  6.0),
    };
    // 40% of [-1, 1]^2 = 1.60 UV^2 -> side strip width 0.80 x height 2.0 (u in [0.20, 1.08])
    req.occluders.push_back(make_rect_occluder_uv(0, 0.20, -1.08, 1.08, 1.08, 16.0, "beam_dark_40pct"));
    // 40% corner square: side = sqrt(1.60) = 1.2649
    const double s40 = std::sqrt(1.60);
    req.occluders.push_back(make_rect_occluder_uv(1, -1.08, 1.0 - s40, -1.0 + s40, 1.08, 245.0, "panel_white_40pct"));
    out.push_back(render_realworld_scene(req));
  }

  return out;
}

// ----------------------------------------------------------------------------
// Scenario 3: Motion Blur, Defocus Blur, Shot+Read Noise & Clipped Exposure
// ----------------------------------------------------------------------------
inline std::vector<RealWorldScene> generate_blur_noise_exposure_suite(uint32_t seed = 3000) {
  std::vector<RealWorldScene> out;
  const CameraIntrinsics cam = CameraIntrinsics::make_pinhole(1280, 720, 72.0);

  auto base_tags = []() {
    return std::vector<TagSpec3D>{
        make_tag_at_ray(TagFamilyKind::Tag36h11, 1, 0.1651, -0.30, -0.10, 1.60,  5.0,  8.0, -10.0),
        make_tag_at_ray(TagFamilyKind::Tag36h11, 2, 0.1651,  0.02,  0.08, 2.20, -6.0, -7.0,  12.0),
        make_tag_at_ray(TagFamilyKind::Tag36h11, 3, 0.1651,  0.32, -0.06, 1.85, 12.0,  6.0,  -8.0),
    };
  };

  // 3A: Motion blur sweep (4 px @ 0 deg, 8 px @ 35 deg, 14 px @ -20 deg)
  const std::array<std::pair<double, double>, 3> mb_cases = {{{4.0, 0.0}, {8.0, 35.0}, {14.0, -20.0}}};
  for (size_t i = 0; i < mb_cases.size(); ++i) {
    RenderSceneRequest req;
    req.name = "motion_blur_" + std::to_string(static_cast<int>(mb_cases[i].first)) + "px";
    req.description = "Linear motion blur " + std::to_string(static_cast<int>(mb_cases[i].first)) +
                      " px at " + std::to_string(static_cast<int>(mb_cases[i].second)) + " deg";
    req.category = ScenarioCategory::BlurNoiseExposure;
    req.camera = cam;
    req.background = BackgroundKind::FrcCluttered;
    req.degradation.motion_blur_len_px = mb_cases[i].first;
    req.degradation.motion_blur_angle_deg = mb_cases[i].second;
    req.degradation.read_noise_sigma = 3.0;
    req.degradation.shot_noise_gain = 0.25;
    req.seed = seed + static_cast<uint32_t>(i + 1);
    req.tags = base_tags();
    out.push_back(render_realworld_scene(req));
  }

  // 3B: Gaussian defocus blur sweep (sigma = 1.0, 2.0, 3.0 px)
  const std::array<double, 3> sigmas = {1.0, 2.0, 3.0};
  for (size_t i = 0; i < sigmas.size(); ++i) {
    RenderSceneRequest req;
    req.name = "defocus_sigma_" + std::to_string(static_cast<int>(sigmas[i])) + "px";
    req.description = "Gaussian defocus blur sigma = " + std::to_string(sigmas[i]) + " px + sensor noise";
    req.category = ScenarioCategory::BlurNoiseExposure;
    req.camera = cam;
    req.background = BackgroundKind::FrcCluttered;
    req.degradation.defocus_sigma_px = sigmas[i];
    req.degradation.read_noise_sigma = 4.0;
    req.degradation.shot_noise_gain = 0.30;
    req.seed = seed + 10u + static_cast<uint32_t>(i);
    req.tags = base_tags();
    out.push_back(render_realworld_scene(req));
  }

  // 3C: Heavy sensor shot + Gaussian noise
  {
    RenderSceneRequest req;
    req.name = "sensor_noise_heavy";
    req.description = "High-ISO sensor read noise (sigma=14) + Poisson shot noise + uneven lighting";
    req.category = ScenarioCategory::BlurNoiseExposure;
    req.camera = cam;
    req.background = BackgroundKind::FrcCluttered;
    req.degradation.read_noise_sigma = 14.0;
    req.degradation.shot_noise_gain = 0.85;
    req.degradation.uneven_illumination = true;
    req.seed = seed + 20u;
    req.tags = base_tags();
    out.push_back(render_realworld_scene(req));
  }

  // 3D: Over-exposed clipped highlights
  {
    RenderSceneRequest req;
    req.name = "exposure_overexposed_clip";
    req.description = "Over-exposed clipped gamma curve (gain=1.65, gamma=0.55) with glare washout";
    req.category = ScenarioCategory::BlurNoiseExposure;
    req.camera = cam;
    req.background = BackgroundKind::FrcCluttered;
    req.degradation.exposure_gain = 1.65;
    req.degradation.exposure_offset = 0.08;
    req.degradation.exposure_gamma = 0.55;
    req.degradation.read_noise_sigma = 3.0;
    req.degradation.uneven_illumination = true;
    req.seed = seed + 21u;
    req.tags = base_tags();
    out.push_back(render_realworld_scene(req));
  }

  // 3E: Under-exposed dark/crushed shadows
  {
    RenderSceneRequest req;
    req.name = "exposure_underexposed_dark";
    req.description = "Under-exposed dark gamma curve (gain=0.48, gamma=1.65) + read noise";
    req.category = ScenarioCategory::BlurNoiseExposure;
    req.camera = cam;
    req.background = BackgroundKind::FrcCluttered;
    req.degradation.exposure_gain = 0.48;
    req.degradation.exposure_offset = -0.02;
    req.degradation.exposure_gamma = 1.65;
    req.degradation.read_noise_sigma = 4.0;
    req.degradation.shot_noise_gain = 0.35;
    req.seed = seed + 22u;
    req.tags = base_tags();
    out.push_back(render_realworld_scene(req));
  }

  return out;
}

// ----------------------------------------------------------------------------
// Scenario 4: Rolling-Shutter Skew (300-600 deg/s, 8-15 ms readout)
// ----------------------------------------------------------------------------
inline std::vector<RealWorldScene> generate_rolling_shutter_suite(uint32_t seed = 4000) {
  std::vector<RealWorldScene> out;

  struct RsCase {
    const char* name;
    double omega_y_deg_s;  // yaw rate (horizontal shear!)
    double omega_x_deg_s;  // pitch rate (vertical stretch/compression!)
    double readout_ms;
  };
  const std::array<RsCase, 3> cases = {{
      {"rs_300dps_8ms",  300.0,  0.0,  8.0},
      {"rs_450dps_12ms", 450.0, 40.0, 12.0},
      {"rs_600dps_15ms", 600.0, -60.0, 15.0},
  }};

  for (size_t i = 0; i < cases.size(); ++i) {
    RenderSceneRequest req;
    req.name = cases[i].name;
    req.description = "Rolling-shutter skew: omega_y=" + std::to_string(static_cast<int>(cases[i].omega_y_deg_s)) +
                      " deg/s, readout=" + std::to_string(static_cast<int>(cases[i].readout_ms)) + " ms";
    req.category = ScenarioCategory::RollingShutter;
    req.camera = CameraIntrinsics::make_pinhole(1280, 720, 75.0);
    req.camera.readout_time_s = cases[i].readout_ms * 1e-3;
    req.rolling_shutter.enabled = true;
    req.rolling_shutter.omega_cam_rad_s = {
        cases[i].omega_x_deg_s * kDegToRad,
        cases[i].omega_y_deg_s * kDegToRad,
        0.0,
    };
    req.background = BackgroundKind::FrcCluttered;
    req.seed = seed + static_cast<uint32_t>(i + 1);
    // Place tags at top, middle, and bottom rows so shear & row-offset displacement are pronounced
    req.tags = {
        make_tag_at_ray(TagFamilyKind::Tag36h11, 1, 0.1651, -0.22, -0.24, 1.35,  0.0,  5.0, -8.0),
        make_tag_at_ray(TagFamilyKind::Tag36h11, 2, 0.1651,  0.00,  0.00, 1.15,  3.0, -4.0,  6.0),
        make_tag_at_ray(TagFamilyKind::Tag36h11, 3, 0.1651,  0.22,  0.24, 1.35, -2.0,  4.0, -5.0),
    };
    out.push_back(render_realworld_scene(req));
  }

  return out;
}

// ----------------------------------------------------------------------------
// Scenario 5: Small / Distant Tag & Pose Ambiguity Sweep (1-8 m, 12-24 px, 0-65 deg)
// ----------------------------------------------------------------------------
inline std::vector<RealWorldScene> generate_small_distant_ambiguity_suite(uint32_t seed = 5000) {
  std::vector<RealWorldScene> out;

  // 5A: Distance sweep 1.0 m -> 8.0 m at 1080p (FRC 16.51 cm tag36h11, ~75 deg HFOV -> fx ~ 1251 px)
  // At 8.0 m: apparent size ~ 1251 * 0.1651 / 8.0 ~ 25.8 px (and tilted 45 deg -> ~18 px minor axis!)
  const CameraIntrinsics cam1080 = CameraIntrinsics::make_pinhole(1920, 1080, 75.0);
  const std::array<double, 5> dists_1080 = {1.0, 2.5, 4.5, 6.5, 8.0};
  for (size_t i = 0; i < dists_1080.size(); ++i) {
    const double d = dists_1080[i];
    RenderSceneRequest req;
    req.name = "frc_1080p_dist_" + std::to_string(static_cast<int>(d * 10)) + "dm";
    req.description = "FRC 16.51cm tag36h11 at 1080p, distance=" + std::to_string(d) + "m, tilt 0/25/50 deg";
    req.category = ScenarioCategory::SmallDistantAmbiguity;
    req.camera = cam1080;
    req.background = BackgroundKind::FrcCluttered;
    req.degradation.read_noise_sigma = 3.5;
    req.degradation.uneven_illumination = true;
    req.seed = seed + static_cast<uint32_t>(i + 1);
    req.tags = {
        make_tag_at_ray(TagFamilyKind::Tag36h11, 1, 0.1651, -0.22,  0.00, d,  0.0,  0.0,  0.0),
        make_tag_at_ray(TagFamilyKind::Tag36h11, 2, 0.1651,  0.00,  0.00, d,  3.0,  5.0, 25.0),
        make_tag_at_ray(TagFamilyKind::Tag36h11, 3, 0.1651,  0.22,  0.00, d, -4.0, 10.0, 50.0),
    };
    out.push_back(render_realworld_scene(req));
  }

  // 5B: Extreme small-tag sweep at 720p (12 px - 24 px apparent tag sizes, 5.5 m - 8.0 m)
  // 720p 75 deg HFOV -> fx ~ 834 px:
  //   5.8 m -> 23.7 px, 7.2 m -> 19.1 px, 8.0 m -> 17.2 px, and 10.5 m (or 90 deg FOV @ 7.5m) -> ~14 px!
  {
    const CameraIntrinsics cam720_wide = CameraIntrinsics::make_pinhole(1280, 720, 88.0);  // fx ~ 662 px
    RenderSceneRequest req;
    req.name = "frc_720p_small_12to24px";
    req.description = "720p small/distant FRC 16.51cm tags spanning 12 px to 24 px apparent size";
    req.category = ScenarioCategory::SmallDistantAmbiguity;
    req.camera = cam720_wide;
    req.background = BackgroundKind::FrcCluttered;
    req.degradation.read_noise_sigma = 2.5;
    req.seed = seed + 20u;
    // fx = 662.5: 4.6m->23.8px, 5.8m->18.9px, 7.2m->15.2px, 8.0m->13.7px
    req.tags = {
        make_tag_at_ray(TagFamilyKind::Tag36h11, 10, 0.1651, -0.32, -0.10, 4.6,  0.0, 0.0,  8.0),
        make_tag_at_ray(TagFamilyKind::Tag36h11, 11, 0.1651, -0.10,  0.08, 5.8,  2.0, 4.0, -10.0),
        make_tag_at_ray(TagFamilyKind::Tag36h11, 12, 0.1651,  0.12, -0.08, 7.2, -3.0, 5.0,  12.0),
        make_tag_at_ray(TagFamilyKind::Tag36h11, 13, 0.1651,  0.32,  0.10, 8.0,  0.0, 0.0,   0.0),
    };
    out.push_back(render_realworld_scene(req));
  }

  // 5C: Planar PnP ambiguity tilt sweep (0 deg to 65 deg at 3.5 m, 1080p)
  {
    RenderSceneRequest req;
    req.name = "frc_1080p_tilt_0to65deg";
    req.description = "Planar PnP ambiguity tilt sweep (0, 20, 45, 65 deg) at 3.5m on cluttered background";
    req.category = ScenarioCategory::SmallDistantAmbiguity;
    req.camera = cam1080;
    req.background = BackgroundKind::FrcCluttered;
    req.degradation.read_noise_sigma = 3.0;
    req.seed = seed + 30u;
    req.tags = {
        make_tag_at_ray(TagFamilyKind::Tag36h11, 20, 0.1651, -0.34, -0.10, 3.5, 0.0, 0.0,  18.8),  // ~0 deg to viewing ray
        make_tag_at_ray(TagFamilyKind::Tag36h11, 21, 0.1651, -0.10,  0.10, 3.5, 0.0, 0.0, -15.0),  // ~21 deg to viewing ray
        make_tag_at_ray(TagFamilyKind::Tag36h11, 22, 0.1651,  0.10, -0.10, 3.5, 0.0, 0.0, -40.0),  // ~46 deg to viewing ray
        make_tag_at_ray(TagFamilyKind::Tag36h11, 23, 0.1651,  0.34,  0.10, 3.5, 0.0, 0.0, -46.2),  // ~65 deg to viewing ray!
    };
    out.push_back(render_realworld_scene(req));
  }

  // 5D: High-distractor empty frame (0 tags — false-positive rejection stress test)
  {
    RenderSceneRequest req;
    req.name = "empty_cluttered_distractors_1080p";
    req.description = "0 tags, dense checkerboards, truss beams, high-frequency noise (FP stress)";
    req.category = ScenarioCategory::EmptyDistractor;
    req.camera = cam1080;
    req.background = BackgroundKind::HighDistractor;
    req.degradation.read_noise_sigma = 6.0;
    req.degradation.uneven_illumination = true;
    req.seed = seed + 40u;
    out.push_back(render_realworld_scene(req));
  }

  return out;
}

// ----------------------------------------------------------------------------
// Scenario 6: Multi-Tag & Multi-Camera Rig (2-4 Cameras, Coplanar & Non-Coplanar)
// ----------------------------------------------------------------------------

struct FieldTagEntry {
  TagFamilyKind family = TagFamilyKind::Tag36h11;
  int id = 0;
  double tag_size_m = 0.1651;
  SE3 T_field_tag = SE3::identity();
};

struct RigCameraMount {
  std::string camera_name;
  CameraIntrinsics intrinsics{};
  SE3 T_robot_cam = SE3::identity();  // Pose of camera in robot frame
};

struct MultiCameraRigFrame {
  std::string name;
  std::string description;
  bool is_coplanar_layout = false;
  SE3 T_field_robot = SE3::identity();              // Ground-truth robot pose in field frame
  std::vector<FieldTagEntry> field_layout;          // Full known field map
  std::vector<RigCameraMount> mounts;               // Per-camera intrinsics & extrinsics
  std::vector<RealWorldScene> camera_scenes;        // Synchronous rendered images & per-cam GT
};

// Build a standard camera rotation from robot frame (X-fwd, Y-left, Z-up) to optical camera frame
// (+X right, +Y down, +Z forward along viewing ray) rotated by yaw_deg (CCW from robot +X) and
// pitch_up_deg (positive pitches camera upward).
inline Mat3 make_robot_to_cam_rotation(double yaw_deg, double pitch_up_deg) {
  // Base optical frame looking along robot +X:
  //   cam +Z = robot +X = (1, 0, 0)
  //   cam +X = robot -Y = (0, -1, 0)
  //   cam +Y = robot -Z = (0, 0, -1)
  // So R_robot_cam0 has columns [cam_X_in_robot, cam_Y_in_robot, cam_Z_in_robot]:
  Mat3 R0{};
  R0.m[0][0] =  0.0; R0.m[0][1] =  0.0; R0.m[0][2] = 1.0;
  R0.m[1][0] = -1.0; R0.m[1][1] =  0.0; R0.m[1][2] = 0.0;
  R0.m[2][0] =  0.0; R0.m[2][1] = -1.0; R0.m[2][2] = 0.0;

  // Yaw around robot +Z, then pitch around camera's local +X (negative X-rot pitches optical +Z up).
  const Mat3 R_yaw = exp_so3({0.0, 0.0, yaw_deg * kDegToRad});
  const Mat3 R_pitch = exp_so3({pitch_up_deg * kDegToRad, 0.0, 0.0});
  return R_yaw * R0 * R_pitch;
}

// Build a vertical wall-mounted AprilTag pose T_field_tag in FRC field frame (X-fwd, Y-left, Z-up),
// where the tag's outward face points along `facing_yaw_deg` (angle from field +X around +Z).
// In tag frame: +X right (when facing tag), +Y down (field -Z), +Z into wall (-normal).
inline SE3 make_field_wall_tag(double x_m, double y_m, double z_m, double facing_yaw_deg) {
  // When facing_yaw_deg == 180 deg, tag faces -X (so a robot looking along +X sees it head-on!):
  //   tag +Z (into wall) = +X = (1, 0, 0)
  //   tag +X (right as viewed by camera looking along +X) = -Y = (0, -1, 0)
  //   tag +Y (down) = -Z = (0, 0, -1)
  const double a = (facing_yaw_deg - 180.0) * kDegToRad;
  const Mat3 R_yaw = exp_so3({0.0, 0.0, a});
  Mat3 R_base{};
  R_base.m[0][0] =  0.0; R_base.m[0][1] =  0.0; R_base.m[0][2] = 1.0;
  R_base.m[1][0] = -1.0; R_base.m[1][1] =  0.0; R_base.m[1][2] = 0.0;
  R_base.m[2][0] =  0.0; R_base.m[2][1] = -1.0; R_base.m[2][2] = 0.0;

  SE3 T;
  T.R = R_yaw * R_base;
  T.t = {x_m, y_m, z_m};
  return T;
}

inline MultiCameraRigFrame render_multi_camera_rig_frame(
    const std::string& name,
    const std::string& description,
    bool is_coplanar,
    const SE3& T_field_robot,
    const std::vector<FieldTagEntry>& field_layout,
    const std::vector<RigCameraMount>& mounts,
    BackgroundKind bg = BackgroundKind::FrcCluttered,
    const DegradationConfig& deg = {},
    uint32_t seed = 6000) {
  MultiCameraRigFrame rig;
  rig.name = name;
  rig.description = description;
  rig.is_coplanar_layout = is_coplanar;
  rig.T_field_robot = T_field_robot;
  rig.field_layout = field_layout;
  rig.mounts = mounts;

  const SE3 T_robot_field = T_field_robot.inverse();
  for (size_t c = 0; c < mounts.size(); ++c) {
    const RigCameraMount& m = mounts[c];
    const SE3 T_cam_field = m.T_robot_cam.inverse() * T_robot_field;

    RenderSceneRequest req;
    req.name = name + "_" + m.camera_name;
    req.description = description + " [" + m.camera_name + "]";
    req.category = ScenarioCategory::MultiTagMultiCam;
    req.camera = m.intrinsics;
    req.background = bg;
    req.degradation = deg;
    req.seed = seed + static_cast<uint32_t>(c * 97 + 1);

    for (const auto& entry : field_layout) {
      const SE3 T_cam_tag = T_cam_field * entry.T_field_tag;
      // Check tag is in front of camera and facing the camera (dot(tag_z, view_ray) > 0.15)
      if (T_cam_tag.t.z <= 0.25) continue;
      const Vec3 tag_z = T_cam_tag.R.col(2).normalized();
      const Vec3 view_ray = T_cam_tag.t.normalized();
      if (dot(tag_z, view_ray) < 0.20) continue;

      // Check all 4 corners project inside the image
      const double hs = 0.5 * entry.tag_size_m;
      const std::array<Vec3, 4> cpts = {
          Vec3{-hs,  hs, 0.0}, Vec3{ hs,  hs, 0.0},
          Vec3{ hs, -hs, 0.0}, Vec3{-hs, -hs, 0.0},
      };
      bool visible = true;
      for (const auto& p : cpts) {
        double ux = 0.0, vy = 0.0;
        if (!m.intrinsics.project(T_cam_tag.transform(p), ux, vy) ||
            ux < 8.0 || vy < 8.0 ||
            ux > m.intrinsics.width - 8.0 || vy > m.intrinsics.height - 8.0) {
          visible = false;
          break;
        }
      }
      if (!visible) continue;

      TagSpec3D ts;
      ts.family = entry.family;
      ts.id = entry.id;
      ts.tag_size_m = entry.tag_size_m;
      ts.T_cam_tag = T_cam_tag;
      req.tags.push_back(ts);
    }

    rig.camera_scenes.push_back(render_realworld_scene(req));
  }

  return rig;
}

inline std::vector<MultiCameraRigFrame> generate_multi_camera_rig_suite(uint32_t seed = 6000) {
  std::vector<MultiCameraRigFrame> rigs;

  // 6A: Classic FRC Coplanar Wall Ambiguity Trap (2-camera front stereo rig viewing 4 coplanar wall tags)
  {
    // All 4 tags lie strictly on the X = 5.0 m wall, facing -X (180 deg)
    std::vector<FieldTagEntry> layout = {
        {TagFamilyKind::Tag36h11, 1, 0.1651, make_field_wall_tag(5.0, -0.90, 1.10, 180.0)},
        {TagFamilyKind::Tag36h11, 2, 0.1651, make_field_wall_tag(5.0, -0.30, 1.45, 180.0)},
        {TagFamilyKind::Tag36h11, 3, 0.1651, make_field_wall_tag(5.0,  0.30, 1.10, 180.0)},
        {TagFamilyKind::Tag36h11, 4, 0.1651, make_field_wall_tag(5.0,  0.90, 1.45, 180.0)},
    };
    const CameraIntrinsics cam = CameraIntrinsics::make_pinhole(1280, 720, 75.0);
    std::vector<RigCameraMount> mounts = {
        {"cam0_front_left",  cam, {make_robot_to_cam_rotation(-8.0,  10.0), {0.30,  0.28, 0.50}}},
        {"cam1_front_right", cam, {make_robot_to_cam_rotation( 8.0,  10.0), {0.30, -0.28, 0.50}}},
    };
    SE3 T_field_robot;
    T_field_robot.R = exp_so3({0.0, 0.0, 6.0 * kDegToRad});
    T_field_robot.t = {1.20, 0.15, 0.0};

    DegradationConfig deg;
    deg.read_noise_sigma = 3.0;
    rigs.push_back(render_multi_camera_rig_frame(
        "rig_2cam_coplanar_wall",
        "2-camera rig observing 4 strictly coplanar wall tags (FRC coplanar ambiguity trap)",
        true, T_field_robot, layout, mounts, BackgroundKind::FrcCluttered, deg, seed + 1));
  }

  // 6B: 4-Camera Swerve Rig observing Non-Coplanar 3D FRC Field Layout (front/back/left/right)
  {
    std::vector<FieldTagEntry> layout = {
        // Front wall & angled reef faces (seen by front-left & front-right)
        {TagFamilyKind::Tag36h11,  1, 0.1651, make_field_wall_tag(6.20,  0.80, 1.05, 180.0)},
        {TagFamilyKind::Tag36h11,  2, 0.1651, make_field_wall_tag(5.50,  1.85, 1.30, 215.0)},
        {TagFamilyKind::Tag36h11,  3, 0.1651, make_field_wall_tag(6.20, -0.80, 1.05, 180.0)},
        {TagFamilyKind::Tag36h11,  4, 0.1651, make_field_wall_tag(5.50, -1.85, 1.30, 145.0)},
        // Rear & side arena walls (seen by rear-left & rear-right)
        {TagFamilyKind::Tag36h11,  5, 0.1651, make_field_wall_tag(-0.80,  1.20, 1.15, -25.0)},
        {TagFamilyKind::Tag36h11,  6, 0.1651, make_field_wall_tag(-0.40,  2.40, 1.40, -60.0)},
        {TagFamilyKind::Tag36h11,  7, 0.1651, make_field_wall_tag(-0.80, -1.20, 1.15,  25.0)},
        {TagFamilyKind::Tag36h11,  8, 0.1651, make_field_wall_tag(-0.40, -2.40, 1.40,  60.0)},
    };
    const CameraIntrinsics cam_wide = CameraIntrinsics::make_brown_conrady_120(1280, 800);
    std::vector<RigCameraMount> mounts = {
        {"cam0_front_left",  cam_wide, {make_robot_to_cam_rotation(  28.0, 10.0), { 0.30,  0.28, 0.55}}},
        {"cam1_front_right", cam_wide, {make_robot_to_cam_rotation( -28.0, 10.0), { 0.30, -0.28, 0.55}}},
        {"cam2_rear_left",   cam_wide, {make_robot_to_cam_rotation( 148.0, 10.0), {-0.30,  0.28, 0.55}}},
        {"cam3_rear_right",  cam_wide, {make_robot_to_cam_rotation(-148.0, 10.0), {-0.30, -0.28, 0.55}}},
    };
    SE3 T_field_robot;
    T_field_robot.R = exp_so3({0.0, 0.0, -5.0 * kDegToRad});
    T_field_robot.t = {2.60, 0.05, 0.0};

    DegradationConfig deg;
    deg.read_noise_sigma = 3.5;
    deg.uneven_illumination = true;
    rigs.push_back(render_multi_camera_rig_frame(
        "rig_4cam_noncoplanar_field",
        "4-camera wide-angle swerve rig observing non-coplanar 3D field layout",
        false, T_field_robot, layout, mounts, BackgroundKind::FrcCluttered, deg, seed + 50));
  }

  return rigs;
}

// Convenience: generate the complete single-frame real-world stress catalog across categories 1-5
inline std::vector<RealWorldScene> generate_full_realworld_suite(uint32_t base_seed = 20260101) {
  std::vector<RealWorldScene> all;
  auto append = [&](std::vector<RealWorldScene>&& s) {
    all.insert(all.end(), std::make_move_iterator(s.begin()), std::make_move_iterator(s.end()));
  };
  append(generate_wide_angle_distortion_suite(base_seed + 1000));
  append(generate_partial_occlusion_suite(base_seed + 2000));
  append(generate_blur_noise_exposure_suite(base_seed + 3000));
  append(generate_rolling_shutter_suite(base_seed + 4000));
  append(generate_small_distant_ambiguity_suite(base_seed + 5000));
  return all;
}

}  // namespace realworld
