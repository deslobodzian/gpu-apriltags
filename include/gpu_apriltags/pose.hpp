#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

#include "gpu_apriltags/camera_model.hpp"

namespace gpu_apriltags {

// ============================================================================
// Pure FP64 Linear Algebra & Lie Group Primitives (Zero External Dependencies)
// ============================================================================
//
// Coordinate & Perturbation Conventions:
//   - Camera frame: +X right, +Y down, +Z forward (right-handed).
//   - Tag frame: centered at tag center, +X right, +Y down, +Z into the tag
//     (away from camera when viewed head-on). Corners follow official
//     AprilTag 3 CCW ordering (matching stage6_decode_nms.metal:614-620):
//       c[0] = (-s/2, +s/2, 0)  [Bottom-Left in image]
//       c[1] = (+s/2, +s/2, 0)  [Bottom-Right in image]
//       c[2] = (+s/2, -s/2, 0)  [Top-Right in image]
//       c[3] = (-s/2, -s/2, 0)  [Top-Left in image]
//   - SE(3) tangent space vector ordering (Barfoot & Furgale 2014):
//       xi = [dt_x, dt_y, dt_z, dr_x, dr_y, dr_z]^T = [rho; phi]
//     with left perturbation: T' = exp(xi^) * T.
//     Under left perturbation, covariance transforms as:
//       T -> A * T  =>  Cov' = Ad(A) * Cov * Ad(A)^T
//       T -> T * B  =>  Cov' = Cov
//       T -> T^-1   =>  Cov' = Ad(T^-1) * Cov * Ad(T^-1)^T

using Vec2 = std::array<double, 2>;
using Vec3 = std::array<double, 3>;
using Vec6 = std::array<double, 6>;
using Mat3 = std::array<double, 9>;   // Row-major 3x3
using Mat6 = std::array<double, 36>;  // Row-major 6x6

inline constexpr Mat3 mat3_identity() noexcept {
  return {1.0, 0.0, 0.0,
          0.0, 1.0, 0.0,
          0.0, 0.0, 1.0};
}

inline constexpr Mat3 mat3_zero() noexcept {
  return {0.0, 0.0, 0.0,
          0.0, 0.0, 0.0,
          0.0, 0.0, 0.0};
}

inline constexpr Mat6 mat6_zero() noexcept {
  Mat6 m{};
  for (double& v : m) v = 0.0;
  return m;
}

inline constexpr Mat6 mat6_identity() noexcept {
  Mat6 m = mat6_zero();
  for (int i = 0; i < 6; ++i) m[i * 6 + i] = 1.0;
  return m;
}

inline Vec3 vec3_add(const Vec3& a, const Vec3& b) noexcept {
  return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}

inline Vec3 vec3_sub(const Vec3& a, const Vec3& b) noexcept {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

inline Vec3 vec3_scale(const Vec3& a, double s) noexcept {
  return {a[0] * s, a[1] * s, a[2] * s};
}

inline double vec3_dot(const Vec3& a, const Vec3& b) noexcept {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

inline Vec3 vec3_cross(const Vec3& a, const Vec3& b) noexcept {
  return {a[1] * b[2] - a[2] * b[1],
          a[2] * b[0] - a[0] * b[2],
          a[0] * b[1] - a[1] * b[0]};
}

inline double vec3_norm(const Vec3& a) noexcept {
  return std::sqrt(vec3_dot(a, a));
}

inline Mat3 skew(const Vec3& w) noexcept {
  return {0.0,   -w[2],  w[1],
          w[2],   0.0,  -w[0],
          -w[1],  w[0],  0.0};
}

inline Mat3 mat3_transpose(const Mat3& A) noexcept {
  return {A[0], A[3], A[6],
          A[1], A[4], A[7],
          A[2], A[5], A[8]};
}

inline Mat3 mat3_mul(const Mat3& A, const Mat3& B) noexcept {
  Mat3 C{};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      C[i * 3 + j] = A[i * 3 + 0] * B[0 * 3 + j] +
                     A[i * 3 + 1] * B[1 * 3 + j] +
                     A[i * 3 + 2] * B[2 * 3 + j];
    }
  }
  return C;
}

inline Vec3 mat3_vec(const Mat3& A, const Vec3& v) noexcept {
  return {A[0] * v[0] + A[1] * v[1] + A[2] * v[2],
          A[3] * v[0] + A[4] * v[1] + A[5] * v[2],
          A[6] * v[0] + A[7] * v[1] + A[8] * v[2]};
}

inline double mat3_det(const Mat3& A) noexcept {
  return A[0] * (A[4] * A[8] - A[5] * A[7]) -
         A[1] * (A[3] * A[8] - A[5] * A[6]) +
         A[2] * (A[3] * A[7] - A[4] * A[6]);
}

inline Mat6 mat6_mul(const Mat6& A, const Mat6& B) noexcept {
  Mat6 C{};
  for (int i = 0; i < 6; ++i) {
    for (int j = 0; j < 6; ++j) {
      double s = 0.0;
      for (int k = 0; k < 6; ++k) {
        s += A[i * 6 + k] * B[k * 6 + j];
      }
      C[i * 6 + j] = s;
    }
  }
  return C;
}

inline Mat6 mat6_transpose(const Mat6& A) noexcept {
  Mat6 T{};
  for (int i = 0; i < 6; ++i) {
    for (int j = 0; j < 6; ++j) {
      T[j * 6 + i] = A[i * 6 + j];
    }
  }
  return T;
}

inline Vec6 mat6_vec(const Mat6& A, const Vec6& v) noexcept {
  Vec6 r{};
  for (int i = 0; i < 6; ++i) {
    double s = 0.0;
    for (int j = 0; j < 6; ++j) s += A[i * 6 + j] * v[j];
    r[i] = s;
  }
  return r;
}

// Compute symmetric sandwich product A * S * A^T (enforces exact symmetry).
inline Mat6 mat6_sandwich(const Mat6& A, const Mat6& S) noexcept {
  const Mat6 AS = mat6_mul(A, S);
  Mat6 out{};
  for (int i = 0; i < 6; ++i) {
    for (int j = i; j < 6; ++j) {
      double s = 0.0;
      for (int k = 0; k < 6; ++k) s += AS[i * 6 + k] * A[j * 6 + k];
      out[i * 6 + j] = s;
      out[j * 6 + i] = s;
    }
  }
  return out;
}

// Rigid-body transformation in SE(3): p_dst = R * p_src + t.
struct SE3 {
  Mat3 R = mat3_identity();
  Vec3 t{0.0, 0.0, 0.0};

  static SE3 identity() noexcept { return SE3{}; }

  Vec3 transform_point(const Vec3& p) const noexcept {
    return vec3_add(mat3_vec(R, p), t);
  }

  SE3 compose(const SE3& other) const noexcept {
    SE3 out;
    out.R = mat3_mul(R, other.R);
    out.t = vec3_add(mat3_vec(R, other.t), t);
    return out;
  }

  SE3 inverse() const noexcept {
    SE3 out;
    out.R = mat3_transpose(R);
    const Vec3 rt = mat3_vec(out.R, t);
    out.t = {-rt[0], -rt[1], -rt[2]};
    return out;
  }

  SE3 operator*(const SE3& other) const noexcept { return compose(other); }
};

// ============================================================================
// SO(3) / SE(3) Lie Algebra & Dense Symmetric Linear Algebra
// ============================================================================

Mat3 exp_so3(const Vec3& phi) noexcept;
Vec3 log_so3(const Mat3& R) noexcept;
Mat3 left_jacobian_so3(const Vec3& phi) noexcept;
Mat3 left_jacobian_inv_so3(const Vec3& phi) noexcept;

SE3 exp_se3(const Vec6& xi) noexcept;
Vec6 log_se3(const SE3& T) noexcept;
Mat6 adjoint(const SE3& T) noexcept;
// Approximate/exact inverse left Jacobian of SE(3) for tangent-space covariance transport.
Mat6 left_jacobian_inv_se3(const Vec6& xi) noexcept;

// Nearest proper rotation matrix R in SO(3) minimizing ||R - M||_F via exact 3x3 SVD.
Mat3 project_to_so3(const Mat3& M) noexcept;

// Symmetric cyclic Jacobi eigensolver for NxN row-major matrix A.
// Outputs eigenvalues sorted ascending in evals[0..N-1], and corresponding unit
// eigenvectors as columns of evecs (evecs[row * N + col]).
bool jacobi_eigen_symmetric_3x3(const Mat3& A, Vec3& evals, Mat3& evecs) noexcept;
bool jacobi_eigen_symmetric_6x6(const Mat6& A, Vec6& evals, Mat6& evecs) noexcept;
bool jacobi_eigen_symmetric_9x9(const std::array<double, 81>& A,
                                std::array<double, 9>& evals,
                                std::array<double, 81>& evecs) noexcept;

// Cholesky (LL^T) solver for SPD 3x3 and 6x6 systems A * x = b.
bool cholesky_solve_3x3(const Mat3& A, const Vec3& b, Vec3& x) noexcept;
bool cholesky_solve_6x6(const Mat6& A, const Vec6& b, Vec6& x) noexcept;

// Invert a 3x3 SPD matrix via Cholesky/eigendecomposition.
bool invert_spd_3x3(const Mat3& A, Mat3& A_inv) noexcept;

// Invert a 6x6 symmetric Fisher Information Matrix with condition-number clamping
// and optional correlation regularization:
//   Sigma = (1 - slack) * Sigma_0 + slack * diag(Sigma_0)
// which preserves marginal variances while preventing overconfident off-diagonal
// correlations on curved far-range error surfaces.
Mat6 invert_fim_6x6(const Mat6& fim,
                    double max_condition_number = 1e10,
                    double min_eigenvalue = 1e-12,
                    double correlation_slack = 0.05) noexcept;

// Canonical 3D corners of an AprilTag of side length tag_size_m in tag frame.
// Order: [0]=(-h,+h,0) BL, [1]=(+h,+h,0) BR, [2]=(+h,-h,0) TR, [3]=(-h,-h,0) TL.
inline std::array<Vec3, 4> tag_object_corners(double tag_size_m) noexcept {
  const double h = 0.5 * tag_size_m;
  return {{
      {-h,  h, 0.0},
      { h,  h, 0.0},
      { h, -h, 0.0},
      {-h, -h, 0.0},
  }};
}

// ============================================================================
// Observations, Field Layout & Bimodal Pose Output
// ============================================================================

// Backend-agnostic AprilTag observation for pose estimation.
struct TagObservation {
  int32_t tag_id = -1;
  uint32_t family_id = 0;
  double tag_size_m = 0.1651;

  // Distorted pixel corners in official AprilTag 3 CCW order (BL, BR, TR, TL).
  std::array<std::array<double, 2>, 4> corners{};

  // Optional anisotropic 2x2 per-corner pixel covariance packed as [sxx, sxy, syy].
  // When has_corner_cov == false, isotropic default_corner_sigma_px^2 * I_2 is used.
  std::array<std::array<double, 3>, 4> corner_cov{};
  bool has_corner_cov = false;
  double default_corner_sigma_px = 0.5;

  double decision_margin = 0.0;
  int32_t hamming = 0;
  double timestamp_s = 0.0;
  int32_t camera_id = 0;

  // Helper returning [sxx, sxy, syy] for corner i (with SPD floor).
  std::array<double, 3> effective_corner_cov(int i) const noexcept {
    if (has_corner_cov) {
      return corner_cov[static_cast<size_t>(i)];
    }
    const double v = std::max(default_corner_sigma_px * default_corner_sigma_px, 1e-8);
    return {v, 0.0, v};
  }

  // Set isotropic per-corner standard deviation (pixels).
  void set_isotropic_sigma(double sigma_px) noexcept {
    default_corner_sigma_px = sigma_px;
    has_corner_cov = false;
  }

  // Set explicit anisotropic covariance [sxx, sxy, syy] for all 4 corners.
  void set_corner_covariances(const std::array<std::array<double, 3>, 4>& covs) noexcept {
    corner_cov = covs;
    has_corner_cov = true;
  }

  // Lightweight adapter from any TagDetection-like struct without requiring
  // backend headers or corner_cov to already exist on Det.
  template <typename Det>
  static TagObservation from_detection(const Det& det,
                                       double tag_size_m_,
                                       double default_sigma_px = 0.5,
                                       double timestamp_s_ = 0.0,
                                       int32_t camera_id_ = 0) noexcept {
    TagObservation obs;
    obs.tag_id = static_cast<int32_t>(det.id);
    if constexpr (requires { det.family; }) {
      obs.family_id = static_cast<uint32_t>(det.family);
    }
    obs.tag_size_m = tag_size_m_;
    obs.default_corner_sigma_px = default_sigma_px;
    obs.decision_margin = static_cast<double>(det.decision_margin);
    obs.hamming = static_cast<int32_t>(det.hamming);
    obs.timestamp_s = timestamp_s_;
    obs.camera_id = camera_id_;
    for (size_t i = 0; i < 4; ++i) {
      obs.corners[i][0] = static_cast<double>(det.corners[i][0]);
      obs.corners[i][1] = static_cast<double>(det.corners[i][1]);
    }
    if constexpr (requires { det.corner_cov[0][0]; det.corner_cov[0][1]; det.corner_cov[0][2]; }) {
      bool use_cov = true;
      if constexpr (requires { det.has_corner_cov; }) {
        use_cov = det.has_corner_cov;
      }
      if (use_cov) {
        bool any_pos = false;
        for (size_t i = 0; i < 4; ++i) {
          obs.corner_cov[i][0] = static_cast<double>(det.corner_cov[i][0]);
          obs.corner_cov[i][1] = static_cast<double>(det.corner_cov[i][1]);
          obs.corner_cov[i][2] = static_cast<double>(det.corner_cov[i][2]);
          if (obs.corner_cov[i][0] > 0.0 && obs.corner_cov[i][2] > 0.0) {
            any_pos = true;
          }
        }
        obs.has_corner_cov = any_pos;
      }
    }
    return obs;
  }
};

// Single hypothesis mode in a potentially bimodal / multimodal pose posterior.
struct PoseHypothesis {
  double weight = 1.0;
  SE3 pose;
  Mat6 cov = mat6_zero();
  double reproj_rms_px = 0.0;
  double weighted_chi2 = 0.0;
};

// Pose estimate with full 6x6 tangent-space covariance and explicit multimodal
// hypotheses (e.g., dual IPPE planar poses or coplanar multi-tag mirror modes).
struct PoseWithCovariance {
  bool valid = false;

  // Primary (MAP / highest-weight) pose hypothesis.
  SE3 pose;

  // Moment-matched Fréchet (Karcher) mixture mean over modes on SE(3).
  // Equal to `pose` when unimodal or when one mode dominates.
  SE3 mixture_pose;

  // Moment-matched 6x6 covariance in left-tangent space [dt_x, dt_y, dt_z, dr_x, dr_y, dr_z].
  // Captures both within-mode FIM uncertainty and between-mode spread when bimodal.
  Mat6 cov = mat6_zero();

  double reproj_rms_px = 0.0;
  double weighted_chi2 = 0.0;

  // Weighted log-likelihood gap: 0.5 * (chi2_second - chi2_primary).
  // +infinity when only a single distinct mode exists.
  double log_likelihood_gap = std::numeric_limits<double>::infinity();

  // Ratio of primary to secondary reprojection RMS (e1 / e2 in [0, 1]).
  // 0.0 when only a single distinct mode exists.
  double ambiguity_ratio = 0.0;

  // All surviving pose hypotheses sorted by descending weight (modes[0] is primary).
  std::vector<PoseHypothesis> modes;

  int inlier_tags = 0;
  int rejected_tags = 0;

  // Recompute mixture_pose, moment-matched cov, primary pose, and ambiguity stats
  // from `modes`.
  void recompute_mixture(double temperature = 1.0) noexcept;

  // Transform every mode nonlinearly on the left: T_k -> T_left * T_k,
  // Sigma_k -> Ad(T_left) * Sigma_k * Ad(T_left)^T, then re-moment-match.
  PoseWithCovariance transform_by(const SE3& T_left) const noexcept;

  // Transform every mode nonlinearly on the right: T_k -> T_k * T_right,
  // then re-moment-match.
  PoseWithCovariance compose(const SE3& T_right) const noexcept;

  // Invert every mode nonlinearly: T_k -> T_k^-1,
  // Sigma_k -> Ad(T_k^-1) * Sigma_k * Ad(T_k^-1)^T, then re-moment-match.
  PoseWithCovariance inverse() const noexcept;

  // Project 6x6 left-tangent covariance [dt_x, dt_y, dt_z, dr_x, dr_y, dr_z]
  // to field-frame (x, y, yaw) 3x3 covariance J * cov * J^T where J extracts
  // rows (0, 1, 5) of [I_3, -[t]_x; 0, I_3] (invariant to field translation).
  Mat3 position_yaw_covariance() const noexcept;
};

// Known 3D layout of AprilTags in a fixed field / world coordinate frame.
struct TagFieldEntry {
  int32_t tag_id = -1;
  SE3 T_field_tag;
  double tag_size_m = 0.1651;
};

class TagFieldLayout {
 public:
  void add_tag(int32_t tag_id, const SE3& T_field_tag, double tag_size_m) {
    auto it = std::lower_bound(
        entries_.begin(), entries_.end(), tag_id,
        [](const TagFieldEntry& e, int32_t id) { return e.tag_id < id; });
    if (it != entries_.end() && it->tag_id == tag_id) {
      *it = TagFieldEntry{tag_id, T_field_tag, tag_size_m};
    } else {
      entries_.insert(it, TagFieldEntry{tag_id, T_field_tag, tag_size_m});
    }
  }

  const TagFieldEntry* find(int32_t tag_id) const noexcept {
    auto it = std::lower_bound(
        entries_.begin(), entries_.end(), tag_id,
        [](const TagFieldEntry& e, int32_t id) { return e.tag_id < id; });
    return (it != entries_.end() && it->tag_id == tag_id) ? &(*it) : nullptr;
  }

  bool empty() const noexcept { return entries_.empty(); }
  size_t size() const noexcept { return entries_.size(); }
  void clear() { entries_.clear(); }

 private:
  std::vector<TagFieldEntry> entries_;  // Sorted by tag_id for cache-local lookup
};

// ============================================================================
// Rolling Shutter Compensation (Dual-Mode: Gyro-Driven & Gyro-Free Fallback)
// ============================================================================

// Instantaneous camera velocity at mid-frame exposure t_0 (expressed in camera frame).
struct RollingShutterMotion {
  // Camera angular velocity [wx, wy, wz] in rad/s (camera frame).
  Vec3 omega_cam{0.0, 0.0, 0.0};
  // Optional camera linear velocity [vx, vy, vz] in m/s (camera frame).
  Vec3 vel_cam{0.0, 0.0, 0.0};
  bool active = false;
};

// Dual-mode rolling shutter corner compensator:
//   Mode 1 (Gyro-driven, frame-1 instant): de-skews corner rays to mid-frame t_0
//           using camera angular velocity (and optional exact time-varying LM).
//   Mode 2 (Gyro-free fallback): tracks per-(family, tag_id) corner pixel velocities
//           across consecutive timestamped frames and shifts corners to mid-frame t_0.
class RollingShutterCorrector {
 public:
  struct Config {
    double max_track_dt_s = 0.25;          // Expire tracks older than this
    double min_track_dt_s = 1e-4;          // Ignore duplicate timestamps
    double max_corner_speed_px_s = 25000.0;  // Sanity clamp against mismatched IDs
  };

  RollingShutterCorrector() = default;
  explicit RollingShutterCorrector(const Config& cfg) : cfg_(cfg) {}

  // Mode 1: Frame-1 instant gyro-driven corner ray de-skew to mid-frame t_0.
  static TagObservation deskew_gyro(const TagObservation& obs,
                                    const CameraModel& camera,
                                    const RollingShutterMotion& motion) noexcept;

  static std::vector<TagObservation> deskew_gyro_batch(
      const std::vector<TagObservation>& observations,
      const CameraModel& camera,
      const RollingShutterMotion& motion);

  // Mode 2: Gyro-free fallback tracking corner velocity across consecutive frames.
  // First frame for a given (camera_id, family_id, tag_id) initializes the track
  // and returns obs unchanged; subsequent frames shift corners to mid-frame t_0.
  TagObservation deskew_gyro_free(const TagObservation& obs,
                                  const CameraModel& camera);

  std::vector<TagObservation> deskew_gyro_free_batch(
      const std::vector<TagObservation>& observations,
      const CameraModel& camera);

  void reset() { tracks_.clear(); }

 private:
  struct TrackKey {
    int32_t camera_id = 0;
    uint32_t family_id = 0;
    int32_t tag_id = -1;
    bool operator==(const TrackKey& o) const noexcept {
      return camera_id == o.camera_id && family_id == o.family_id && tag_id == o.tag_id;
    }
  };
  struct TrackKeyHash {
    size_t operator()(const TrackKey& k) const noexcept {
      size_t h = std::hash<int32_t>{}(k.camera_id);
      h ^= std::hash<uint32_t>{}(k.family_id) + 0x9e3779b9 + (h << 6) + (h >> 2);
      h ^= std::hash<int32_t>{}(k.tag_id) + 0x9e3779b9 + (h << 6) + (h >> 2);
      return h;
    }
  };
  struct TrackState {
    double timestamp_s = 0.0;
    std::array<std::array<double, 2>, 4> raw_corners{};
    std::array<double, 4> corner_dt_s{};
  };

  Config cfg_{};
  std::unordered_map<TrackKey, TrackState, TrackKeyHash> tracks_;
};

// ============================================================================
// IMU / Gravity / Heading Prior & Timestamped Gyro Ring Buffer
// ============================================================================

struct GyroSample {
  double timestamp_s = 0.0;
  double yaw_rad = 0.0;
  Mat3 orientation = mat3_identity();
  bool has_full_orientation = false;
  Vec3 angular_velocity{0.0, 0.0, 0.0};
};

// Fixed-capacity timestamped gyro/IMU ring buffer with linear yaw interpolation
// (unwrap-safe across +/-pi) and SO(3) SLERP for full orientation matrices.
class GyroHistory {
 public:
  explicit GyroHistory(size_t capacity = 512)
      : capacity_(std::max<size_t>(2, capacity)), buf_(capacity_) {}

  void push(const GyroSample& sample);
  bool interpolate(double timestamp_s, GyroSample& out) const noexcept;
  size_t size() const noexcept { return count_; }
  bool empty() const noexcept { return count_ == 0; }
  void clear() noexcept {
    head_ = 0;
    count_ = 0;
  }

 private:
  inline size_t ring_index(size_t logical_idx) const noexcept {
    const size_t idx = head_ + logical_idx;
    return (idx >= capacity_) ? (idx - capacity_) : idx;
  }

  size_t capacity_ = 512;
  size_t head_ = 0;
  size_t count_ = 0;
  std::vector<GyroSample> buf_;  // True circular ring buffer, sorted by timestamp_s
};

enum class ImuPriorMode : uint32_t {
  None = 0,
  // Mode A: 3-axis roll/pitch/yaw orientation prior R_field_robot_prior with
  // 3x3 angular covariance rot_cov (e.g. tight gravity roll/pitch + gyro yaw).
  OrientationPrior = 1,
  // Mode B (FRC MegaTag2-style): constrains robot z ~= floor_z_m,
  // roll ~= 0, pitch ~= 0, yaw ~= gyro_yaw (optionally interpolated from GyroHistory).
  PlanarFloorHeadingPrior = 2,
};

struct ImuPrior {
  ImuPriorMode mode = ImuPriorMode::None;

  // Mode A: prior R_field_robot and its 3x3 angular covariance (rad^2, body tangent).
  Mat3 R_field_robot_prior = mat3_identity();
  Mat3 rot_cov = {1e-4, 0.0, 0.0,
                  0.0, 1e-4, 0.0,
                  0.0, 0.0, 4e-4};

  // Mode B (PlanarFloorHeadingPrior):
  double yaw_rad = 0.0;
  double floor_z_m = 0.0;
  double sigma_z_m = 0.01;
  double sigma_roll_pitch_rad = 0.01;
  double sigma_yaw_rad = 0.02;

  // Optional base level-robot rotation (defaults to identity: +Z up, yaw about +Z).
  Mat3 R_level_reference = mat3_identity();

  // Optional gyro ring buffer; when non-null, yaw/orientation is interpolated at
  // the observation's timestamp_s before solving.
  const GyroHistory* gyro_history = nullptr;

  // Factory: Mode A with explicit R_field_robot and axis standard deviations (rad).
  static ImuPrior make_orientation_prior(const Mat3& R_prior,
                                         double sigma_roll_rad,
                                         double sigma_pitch_rad,
                                         double sigma_yaw_rad) noexcept {
    ImuPrior p;
    p.mode = ImuPriorMode::OrientationPrior;
    p.R_field_robot_prior = R_prior;
    p.rot_cov = mat3_zero();
    p.rot_cov[0] = std::max(sigma_roll_rad * sigma_roll_rad, 1e-12);
    p.rot_cov[4] = std::max(sigma_pitch_rad * sigma_pitch_rad, 1e-12);
    p.rot_cov[8] = std::max(sigma_yaw_rad * sigma_yaw_rad, 1e-12);
    return p;
  }

  // Factory: Mode A with full 3x3 angular covariance matrix (rad^2).
  static ImuPrior make_orientation_prior_cov(const Mat3& R_prior,
                                             const Mat3& cov_rad2) noexcept {
    ImuPrior p;
    p.mode = ImuPriorMode::OrientationPrior;
    p.R_field_robot_prior = R_prior;
    p.rot_cov = cov_rad2;
    return p;
  }

  // Factory: Mode B (FRC MegaTag2-style planar floor + gyro heading).
  static ImuPrior make_planar_floor_heading(double yaw_rad_,
                                            double sigma_yaw_rad_ = 0.02,
                                            double sigma_roll_pitch_rad_ = 0.01,
                                            double floor_z_m_ = 0.0,
                                            double sigma_z_m_ = 0.01,
                                            const GyroHistory* history = nullptr) noexcept {
    ImuPrior p;
    p.mode = ImuPriorMode::PlanarFloorHeadingPrior;
    p.yaw_rad = yaw_rad_;
    p.floor_z_m = floor_z_m_;
    p.sigma_z_m = sigma_z_m_;
    p.sigma_roll_pitch_rad = sigma_roll_pitch_rad_;
    p.sigma_yaw_rad = sigma_yaw_rad_;
    p.gyro_history = history;
    return p;
  }
};

// ============================================================================
// Solver Options & Multi-Camera Rig Definition
// ============================================================================

enum class RobustLoss : uint32_t {
  None = 0,
  Huber = 1,
  Cauchy = 2,
};

struct SingleTagPoseOptions {
  int max_lm_iters = 10;
  double lm_tol = 1e-9;
  double correlation_slack = 0.05;
  double bimodal_temperature = 1.0;
  // Optional camera velocity for exact time-varying rolling-shutter LM residual.
  RollingShutterMotion rolling_shutter{};
};

struct MultiTagPoseOptions {
  int max_lm_iters = 20;
  double lm_tol = 1e-9;
  RobustLoss robust_loss = RobustLoss::Huber;
  // Robust kernel threshold in whitened Mahalanobis units (sigma).
  double robust_delta = 3.0;
  // Per-tag chi^2 gate (8 DOF; e.g. 25.0 rejects ~3.5+ sigma corrupted tags).
  bool enable_outlier_rejection = true;
  double outlier_tag_chi2_threshold = 25.0;
  // Check near-coplanar tag layouts via 3D SVD and search mirrored planar mode.
  bool check_coplanar_ambiguity = true;
  double correlation_slack = 0.05;
  double bimodal_temperature = 1.0;
  RollingShutterMotion rolling_shutter{};
};

struct CameraRigEntry {
  int32_t camera_id = 0;
  CameraModel camera;
  // Camera pose in robot frame: p_robot = T_robot_cam * p_cam.
  SE3 T_robot_cam;
  // Optional per-camera rolling shutter velocity (in camera frame).
  RollingShutterMotion rolling_shutter{};
};

class CameraRig {
 public:
  void add_camera(int32_t camera_id,
                  const CameraModel& camera,
                  const SE3& T_robot_cam,
                  const RollingShutterMotion& rs = {}) {
    for (size_t i = 0; i < ids_.size(); ++i) {
      if (ids_[i] == camera_id) {
        entries_[i] = CameraRigEntry{camera_id, camera, T_robot_cam, rs};
        return;
      }
    }
    ids_.push_back(camera_id);
    entries_.push_back(CameraRigEntry{camera_id, camera, T_robot_cam, rs});
  }

  const CameraRigEntry* find(int32_t camera_id) const noexcept {
    const size_t n = ids_.size();
    for (size_t i = 0; i < n; ++i) {
      if (ids_[i] == camera_id) return &entries_[i];
    }
    return nullptr;
  }

  bool empty() const noexcept { return entries_.empty(); }
  size_t size() const noexcept { return entries_.size(); }
  void clear() {
    ids_.clear();
    entries_.clear();
  }

 private:
  std::vector<int32_t> ids_;
  std::vector<CameraRigEntry> entries_;
};

struct MultiCameraOptions {
  int max_lm_iters = 25;
  double lm_tol = 1e-9;
  RobustLoss robust_loss = RobustLoss::Huber;
  double robust_delta = 3.0;
  bool enable_outlier_rejection = true;
  double outlier_tag_chi2_threshold = 25.0;
  double correlation_slack = 0.05;
  double bimodal_temperature = 1.0;
  // Optional IMU prior jointly fused with the multi-camera observations.
  ImuPrior imu_prior{};
};

// ============================================================================
// Solver Entry Points
// ============================================================================

// Single-tag planar PnP via clean-room IPPE-Square (Collins & Bartoli 2014)
// followed by anisotropic Sigma_u^-1-weighted Levenberg-Marquardt directly
// against raw distorted pixels for BOTH hypotheses.
// Returns T_cam_tag (tag pose in camera frame) with bimodal hypotheses & FIM cov.
PoseWithCovariance solve_single_tag(const TagObservation& obs,
                                    const CameraModel& camera,
                                    const SingleTagPoseOptions& opts = {});

// Multi-tag global PnP via clean-room SQPnP (Terzakis & Lourakis 2020) +
// coplanar mirror-path ambiguity check + Huber/Cauchy IRLS Levenberg-Marquardt
// with per-tag chi^2 outlier gating.
// Returns T_cam_field (field frame expressed in camera coordinates: p_cam = T_cam_field * p_field).
PoseWithCovariance solve_multi_tag(const std::vector<TagObservation>& observations,
                                   const TagFieldLayout& layout,
                                   const CameraModel& camera,
                                   const MultiTagPoseOptions& opts = {});

// First-class IMU / Gravity / Heading-Constrained MAP pose solver.
// Jointly optimizes visual reprojection residuals and IMU prior for T_field_robot
// (robot pose in field coordinates), seeded from both IPPE hypotheses (and SQPnP
// when >= 2 tags) to mathematically eliminate planar flips.
PoseWithCovariance solve_with_imu_prior(const std::vector<TagObservation>& observations,
                                        const TagFieldLayout& layout,
                                        const CameraModel& camera,
                                        const SE3& T_robot_cam,
                                        const ImuPrior& imu_prior,
                                        const MultiTagPoseOptions& opts = {});

// Single-tag convenience overload of solve_with_imu_prior.
PoseWithCovariance solve_with_imu_prior(const TagObservation& obs,
                                        const SE3& T_field_tag,
                                        const CameraModel& camera,
                                        const SE3& T_robot_cam,
                                        const ImuPrior& imu_prior,
                                        const MultiTagPoseOptions& opts = {});

// Generalized multi-camera rig solver.
// Jointly optimizes a single T_field_robot across detections from N >= 1 calibrated
// cameras with multi-seed initialization (per-camera IPPE dual hypotheses + SQPnP),
// cross-camera Huber/Cauchy IRLS LM, outlier rejection, and mode deduplication.
PoseWithCovariance solve_multi_camera(const std::vector<TagObservation>& observations,
                                      const TagFieldLayout& layout,
                                      const CameraRig& rig,
                                      const MultiCameraOptions& opts = {});

namespace detail {
// Left-perturbation Jacobian dt'_z / dxi for T'(xi) = exp(xi^) * T.
Vec6 z_prior_left_jacobian(const SE3& T) noexcept;
}  // namespace detail

}  // namespace gpu_apriltags
