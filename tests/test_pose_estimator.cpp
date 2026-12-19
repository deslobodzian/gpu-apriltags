#include "gpu_apriltags/camera_model.hpp"
#include "gpu_apriltags/pose.hpp"
#include "gpu_apriltags/types.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace gpu_apriltags;

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kDegToRad = kPi / 180.0;
constexpr double kRadToDeg = 180.0 / kPi;

int g_failures = 0;

#define CHECK(cond, msg)                                                           \
  do {                                                                             \
    if (!(cond)) {                                                                 \
      std::cerr << "[FAIL] " << __func__ << ":" << __LINE__ << " — " << (msg)      \
                << "\n";                                                           \
      ++g_failures;                                                                \
    }                                                                              \
  } while (0)

double rot_err_deg(const Mat3& R_est, const Mat3& R_gt) {
  const Mat3 dR = mat3_mul(mat3_transpose(R_gt), R_est);
  return vec3_norm(log_so3(dR)) * kRadToDeg;
}

double trans_err_m(const Vec3& t_est, const Vec3& t_gt) {
  return vec3_norm(vec3_sub(t_est, t_gt));
}

Mat3 euler_xyz(double rx_deg, double ry_deg, double rz_deg) {
  const Mat3 Rx = exp_so3(Vec3{rx_deg * kDegToRad, 0.0, 0.0});
  const Mat3 Ry = exp_so3(Vec3{0.0, ry_deg * kDegToRad, 0.0});
  const Mat3 Rz = exp_so3(Vec3{0.0, 0.0, rz_deg * kDegToRad});
  return mat3_mul(Rz, mat3_mul(Ry, Rx));
}

// Project a tag at T_cam_tag into a TagObservation (optionally adding Gaussian noise).
TagObservation simulate_tag_obs(int32_t tag_id,
                                double tag_size_m,
                                const SE3& T_cam_tag,
                                const CameraModel& cam,
                                double noise_sigma_px = 0.0,
                                std::mt19937_64* rng = nullptr,
                                int32_t camera_id = 0,
                                double timestamp_s = 0.0) {
  TagObservation obs;
  obs.tag_id = tag_id;
  obs.tag_size_m = tag_size_m;
  obs.camera_id = camera_id;
  obs.timestamp_s = timestamp_s;
  obs.default_corner_sigma_px = (noise_sigma_px > 0.0) ? noise_sigma_px : 0.25;

  std::normal_distribution<double> nd(0.0, noise_sigma_px);
  const auto corners_3d = tag_object_corners(tag_size_m);
  for (size_t i = 0; i < 4; ++i) {
    const Vec3 Xc = T_cam_tag.transform_point(corners_3d[i]);
    const auto pr = cam.project(Xc);
    obs.corners[i][0] = pr.u + ((rng && noise_sigma_px > 0.0) ? nd(*rng) : 0.0);
    obs.corners[i][1] = pr.v + ((rng && noise_sigma_px > 0.0) ? nd(*rng) : 0.0);
  }
  return obs;
}

// Simulate exact physical rolling-shutter observation by solving the fixed-point
// exposure equation v_i = pi(T_cam(t0 + dt(v_i), tag) * p_i) for each corner.
TagObservation simulate_rolling_shutter_obs(int32_t tag_id,
                                            double tag_size_m,
                                            const SE3& T_cam_tag_t0,
                                            const CameraModel& cam,
                                            const RollingShutterMotion& motion,
                                            double timestamp_s) {
  TagObservation obs;
  obs.tag_id = tag_id;
  obs.tag_size_m = tag_size_m;
  obs.timestamp_s = timestamp_s;
  obs.default_corner_sigma_px = 0.25;

  const auto corners_3d = tag_object_corners(tag_size_m);
  for (size_t i = 0; i < 4; ++i) {
    // Fixed-point iteration for exact scanline exposure instant.
    const Vec3 X0 = T_cam_tag_t0.transform_point(corners_3d[i]);
    auto pr = cam.project(X0);
    double u = pr.u;
    double v = pr.v;
    for (int iter = 0; iter < 12; ++iter) {
      const double dt = cam.pixel_time_offset_s(u, v);
      const Mat3 R_rel = exp_so3(vec3_scale(motion.omega_cam, -dt));
      const Vec3 t_rel = vec3_scale(motion.vel_cam, -dt);
      const Vec3 Xt = vec3_add(mat3_vec(R_rel, X0), t_rel);
      const auto pr_t = cam.project(Xt);
      const double diff = std::hypot(pr_t.u - u, pr_t.v - v);
      u = pr_t.u;
      v = pr_t.v;
      if (diff < 1e-12) break;
    }
    obs.corners[i][0] = u;
    obs.corners[i][1] = v;
  }
  return obs;
}

// ============================================================================
// Test 1: Camera Models Round-Trip, Analytic Jacobians & Lie Group Identities
// ============================================================================
void test_camera_models_and_lie_algebra() {
  std::cout << "=== Test 1: Camera Models (None, Brown-Conrady 120 deg, Kannala-Brandt) & Lie Algebra ===\n";

  // 1a. Pinhole
  const CameraModel cam_pin = CameraModel::make_pinhole(820.0, 815.0, 640.0, 360.0, 1280, 720);
  // 1b. 120-degree wide-angle Brown-Conrady (8-param rational + tangential)
  const CameraModel cam_bc = CameraModel::make_brown_conrady(
      520.0, 520.0, 640.0, 360.0, 1280, 720,
      -0.28, 0.095, 0.0012, -0.0008, -0.014,
      0.03, -0.005, 0.001);
  // 1c. Kannala-Brandt equidistant fisheye
  const CameraModel cam_kb = CameraModel::make_kannala_brandt(
      460.0, 460.0, 640.0, 360.0, 1280, 720,
      -0.025, 0.008, -0.002, 0.0004);

  const std::array<std::pair<std::string, CameraModel>, 3> cams = {{
      {"None", cam_pin},
      {"BrownConrady-120deg", cam_bc},
      {"KannalaBrandt-Fisheye", cam_kb},
  }};

  const std::vector<Vec3> test_pts = {
      {0.0, 0.0, 2.0},
      {0.001, -0.001, 3.0},
      {0.4, -0.3, 1.5},
      {-0.9, 0.6, 1.2},
      {1.5, 0.8, 1.0},    // ~60 deg half-angle (120 deg FOV!)
      {-1.3, -0.9, 1.0},
      {0.0, 1.2, 1.0},
  };

  for (const auto& [name, cam] : cams) {
    double max_rt_px = 0.0;
    double max_jac_err = 0.0;

    for (const auto& P : test_pts) {
      const auto pj = cam.project_with_jacobian(P);
      CHECK(pj.valid, name + ": projection invalid");

      // Round-trip: unproject(u, v) -> reproject -> compare pixels
      const Vec3 ray = cam.unproject(pj.u, pj.v);
      const auto pr2 = cam.project(ray);
      const double rt_err = std::hypot(pr2.u - pj.u, pr2.v - pj.v);
      max_rt_px = std::max(max_rt_px, rt_err);

      // Finite-difference Jacobian verification
      const double eps = 1e-6;
      for (int axis = 0; axis < 3; ++axis) {
        Vec3 Pp = P, Pm = P;
        Pp[static_cast<size_t>(axis)] += eps;
        Pm[static_cast<size_t>(axis)] -= eps;
        const auto pr_p = cam.project(Pp);
        const auto pr_m = cam.project(Pm);
        const double fd_u = (pr_p.u - pr_m.u) / (2.0 * eps);
        const double fd_v = (pr_p.v - pr_m.v) / (2.0 * eps);
        max_jac_err = std::max(max_jac_err, std::abs(pj.jacobian[static_cast<size_t>(axis)] - fd_u));
        max_jac_err = std::max(max_jac_err, std::abs(pj.jacobian[static_cast<size_t>(3 + axis)] - fd_v));
      }
    }

    std::cout << "  " << std::setw(22) << name
              << " max_roundtrip=" << std::scientific << std::setprecision(2) << max_rt_px << " px"
              << ", max_jac_err=" << max_jac_err << std::fixed << "\n";
    CHECK(max_rt_px < 1e-10, name + ": round-trip error >= 1e-10 px");
    CHECK(max_jac_err < 1e-6, name + ": finite-difference Jacobian error >= 1e-6");
  }

  // Lie group identities: exp/log round-trip including near pi
  const std::vector<Vec3> rot_vecs = {
      {0.0, 0.0, 0.0},
      {1e-7, -2e-7, 3e-7},
      {0.3, -0.7, 1.1},
      {kPi - 1e-5, 0.0, 0.0},
      {0.0, kPi, 0.0},
  };
  for (const auto& w : rot_vecs) {
    const Mat3 R = exp_so3(w);
    const Vec3 w2 = log_so3(R);
    const Mat3 R2 = exp_so3(w2);
    double max_diff = 0.0;
    for (int i = 0; i < 9; ++i) max_diff = std::max(max_diff, std::abs(R[i] - R2[i]));
    CHECK(max_diff < 1e-11, "exp_so3/log_so3 round-trip failed");
  }

  const Vec6 xi_test{0.4, -1.2, 2.5, 0.25, -0.6, 0.9};
  const SE3 T_test = exp_se3(xi_test);
  const Vec6 xi_rt = log_se3(T_test);
  double max_se3_diff = 0.0;
  for (int i = 0; i < 6; ++i) max_se3_diff = std::max(max_se3_diff, std::abs(xi_test[i] - xi_rt[i]));
  CHECK(max_se3_diff < 1e-12, "exp_se3/log_se3 round-trip failed");

  // Verify TagObservation::from_detection adapter works with TagDetection (without corner_cov)
  TagDetection det;
  det.id = 7;
  det.family = TagFamilyId::Tag36h11;
  det.hamming = 0;
  det.decision_margin = 82.5f;
  det.corners = {{{100.f, 200.f}, {200.f, 200.f}, {200.f, 100.f}, {100.f, 100.f}}};
  const TagObservation adapted = TagObservation::from_detection(det, 0.1651, 0.35, 1.25, 2);
  CHECK(adapted.tag_id == 7 && !adapted.has_corner_cov && adapted.camera_id == 2,
        "TagObservation::from_detection adapter failed");
}

// ============================================================================
// Test 2: Single-Tag IPPE-Square Exact Recovery & Dual Hypothesis Verification
// ============================================================================
void test_single_tag_ippe() {
  std::cout << "=== Test 2: Single-Tag IPPE-Square (0.5-8 m, 0-65 deg) & Dual Modes ===\n";

  const CameraModel cam_bc = CameraModel::make_brown_conrady(
      900.0, 900.0, 640.0, 360.0, 1280, 720,
      -0.18, 0.05, 0.0005, -0.0004, -0.005);
  const double tag_size = 0.1651;

  const std::vector<double> distances = {0.5, 1.5, 3.0, 5.0, 8.0};
  const std::vector<double> tilts = {0.0, 15.0, 35.0, 55.0, 65.0};

  double worst_t_err = 0.0;
  double worst_r_err = 0.0;
  int dual_mode_checks = 0;
  int dual_mode_found = 0;

  for (double d : distances) {
    for (double tilt : tilts) {
      SE3 T_gt;
      T_gt.R = euler_xyz(tilt * 0.7, tilt * 0.72, 22.0);
      T_gt.t = {-0.08 * d, 0.06 * d, d};

      const TagObservation obs = simulate_tag_obs(1, tag_size, T_gt, cam_bc, 0.0);
      SingleTagPoseOptions opts;
      opts.max_lm_iters = 12;
      const PoseWithCovariance est = solve_single_tag(obs, cam_bc, opts);
      CHECK(est.valid, "solve_single_tag returned invalid");

      const double te = trans_err_m(est.pose.t, T_gt.t);
      const double re = rot_err_deg(est.pose.R, T_gt.R);
      worst_t_err = std::max(worst_t_err, te);
      worst_r_err = std::max(worst_r_err, re);

      CHECK(te < 1e-4, "Single-tag translation error >= 1e-4 m");
      CHECK(re < 1e-3, "Single-tag rotation error >= 1e-3 deg");

      if (d >= 1.5 && tilt >= 15.0) {
        ++dual_mode_checks;
        if (est.modes.size() == 2) {
          const double mode_sep = rot_err_deg(est.modes[0].pose.R, est.modes[1].pose.R);
          if (mode_sep > 10.0) ++dual_mode_found;
        }
      }
    }
  }

  // Also verify Kannala-Brandt fisheye single-tag recovery
  {
    const CameraModel cam_kb = CameraModel::make_kannala_brandt(
        460.0, 460.0, 640.0, 360.0, 1280, 720, -0.025, 0.008, -0.002, 0.0004);
    const SE3 T_kb{euler_xyz(25.0, -30.0, 15.0), {0.45, -0.30, 1.2}};
    const TagObservation obs_kb = simulate_tag_obs(2, tag_size, T_kb, cam_kb, 0.0);
    const PoseWithCovariance est_kb = solve_single_tag(obs_kb, cam_kb);
    CHECK(est_kb.valid, "Kannala-Brandt single-tag solve invalid");
    CHECK(trans_err_m(est_kb.pose.t, T_kb.t) < 1e-4, "Kannala-Brandt translation error >= 1e-4 m");
    CHECK(rot_err_deg(est_kb.pose.R, T_kb.R) < 1e-3, "Kannala-Brandt rotation error >= 1e-3 deg");
  }

  // Also test nonlinear transform_by / inverse / compose on a bimodal pose
  {
    SE3 T_gt{euler_xyz(20.0, -15.0, 5.0), {0.1, -0.1, 4.0}};
    const TagObservation obs = simulate_tag_obs(1, tag_size, T_gt, cam_bc, 0.0);
    const PoseWithCovariance est = solve_single_tag(obs, cam_bc);
    const SE3 T_shift{euler_xyz(10.0, -25.0, 40.0), {1.5, -0.7, 0.4}};
    const PoseWithCovariance shifted = est.transform_by(T_shift);
    const PoseWithCovariance roundtrip = shifted.transform_by(T_shift.inverse());
    CHECK(trans_err_m(roundtrip.pose.t, est.pose.t) < 1e-11, "transform_by roundtrip failed");
    CHECK(rot_err_deg(roundtrip.pose.R, est.pose.R) < 1e-10, "transform_by rot roundtrip failed");
    const PoseWithCovariance inv_rt = est.inverse().inverse();
    CHECK(trans_err_m(inv_rt.pose.t, est.pose.t) < 1e-11, "inverse().inverse() failed");
  }

  std::cout << "  Worst recovery across 25 poses (0.5-8 m, 0-65 deg): "
            << "trans=" << std::scientific << std::setprecision(2) << worst_t_err << " m, "
            << "rot=" << worst_r_err << " deg | dual modes found: "
            << dual_mode_found << "/" << dual_mode_checks << std::fixed << "\n";
  CHECK(dual_mode_found == dual_mode_checks, "Expected both true and flipped IPPE modes for all tilted views");
}

// ============================================================================
// Test 3: Distant Ambiguity (5-7 m, 0.3 px noise) + IMU/Gyro MAP Disambiguation
// ============================================================================
void test_imu_disambiguation() {
  std::cout << "=== Test 3: Distant Single-Tag Ambiguity (5-7 m, 0.3 px noise) + IMU MAP ===\n";

  const CameraModel cam = CameraModel::make_pinhole(800.0, 800.0, 640.0, 360.0, 1280, 720);
  const double tag_size = 0.1651;

  // Field frame (REP-103: +X forward, +Y left, +Z up)
  // Camera mounted on robot facing robot +X (forward):
  //   cam +Z = robot +X, cam +X = robot -Y, cam +Y = robot -Z
  SE3 T_robot_cam;
  T_robot_cam.R = {
      0.0,  0.0,  1.0,
     -1.0,  0.0,  0.0,
      0.0, -1.0,  0.0
  };
  T_robot_cam.t = {0.25, 0.0, 0.55};

  // Tag mounted on wall at X = 8.0 m, facing -X (toward robot).
  // Tag +Z points into wall (+X), tag +X points right when facing wall (-Y), tag +Y points down (-Z).
  SE3 T_field_tag;
  T_field_tag.R = {
      0.0,  0.0,  1.0,
     -1.0,  0.0,  0.0,
      0.0, -1.0,  0.0
  };
  T_field_tag.t = {8.0, 0.0, 1.0};

  // Populate a GyroHistory ring buffer for Mode B interpolation tests
  std::mt19937_64 rng(424242);
  std::uniform_real_distribution<double> dist_dist(5.0, 7.0);
  std::uniform_real_distribution<double> yaw_dist(-25.0, 25.0);
  std::normal_distribution<double> imu_rp_noise(0.0, 0.3 * kDegToRad);
  std::normal_distribution<double> imu_yaw_noise(0.0, 0.6 * kDegToRad);

  constexpr int kTrials = 200;
  int raw_flips = 0;
  int imu_mode_a_flips = 0;
  int imu_mode_b_flips = 0;
  double raw_rot_sum = 0.0, raw_t_sum = 0.0;
  double imu_a_rot_sum = 0.0, imu_a_t_sum = 0.0;
  double imu_b_rot_sum = 0.0, imu_b_t_sum = 0.0;

  for (int trial = 0; trial < kTrials; ++trial) {
    const double d = dist_dist(rng);
    const double yaw_deg = (trial % 2 == 0) ? 22.0 : -22.0;  // Oblique angle prone to planar flips!
    const double yaw_rad = yaw_deg * kDegToRad;

    SE3 T_field_robot_gt;
    T_field_robot_gt.R = exp_so3(Vec3{0.0, 0.0, yaw_rad});
    T_field_robot_gt.t = {8.0 - d, 0.4 * std::sin(trial * 0.3), 0.0};

    const SE3 T_field_cam_gt = T_field_robot_gt.compose(T_robot_cam);
    const SE3 T_cam_tag_gt = T_field_cam_gt.inverse().compose(T_field_tag);

    const double ts = 10.0 + trial * 0.02;
    const TagObservation obs = simulate_tag_obs(10, tag_size, T_cam_tag_gt, cam, 0.30, &rng, 0, ts);

    // 1. Raw single-tag PnP (no IMU)
    const PoseWithCovariance raw_cam_tag = solve_single_tag(obs, cam);
    const SE3 T_fr_raw = T_field_tag.compose(raw_cam_tag.pose.inverse()).compose(T_robot_cam.inverse());
    const double raw_re = rot_err_deg(T_fr_raw.R, T_field_robot_gt.R);
    const double raw_te = trans_err_m(T_fr_raw.t, T_field_robot_gt.t);
    if (raw_re > 15.0) ++raw_flips;
    raw_rot_sum += raw_re;
    raw_t_sum += raw_te;

    // 2. Mode A: Orientation prior (noisy gravity roll/pitch + gyro yaw)
    const Vec3 pert{imu_rp_noise(rng), imu_rp_noise(rng), imu_yaw_noise(rng)};
    const Mat3 R_imu_prior = mat3_mul(T_field_robot_gt.R, exp_so3(pert));
    const ImuPrior prior_a = ImuPrior::make_orientation_prior(
        R_imu_prior, 0.01, 0.01, 0.02);
    const PoseWithCovariance est_a = solve_with_imu_prior(
        obs, T_field_tag, cam, T_robot_cam, prior_a);
    const double ae_r = rot_err_deg(est_a.pose.R, T_field_robot_gt.R);
    const double ae_t = trans_err_m(est_a.pose.t, T_field_robot_gt.t);
    if (ae_r > 15.0) ++imu_mode_a_flips;
    imu_a_rot_sum += ae_r;
    imu_a_t_sum += ae_t;

    // 3. Mode B: Planar floor + heading prior using GyroHistory ring buffer interpolation
    GyroHistory hist(32);
    const double noisy_yaw = yaw_rad + imu_yaw_noise(rng);
    // Simulate robot turning slightly around ts so GyroHistory must interpolate exact yaw
    const double omega_z = 0.8;
    for (int k = -2; k <= 2; ++k) {
      GyroSample gs;
      gs.timestamp_s = ts + k * 0.005;
      gs.yaw_rad = noisy_yaw + omega_z * (k * 0.005);
      hist.push(gs);
    }
    const ImuPrior prior_b = ImuPrior::make_planar_floor_heading(
        0.0 /* overridden by history */, 0.02, 0.01, 0.0, 0.01, &hist);
    const PoseWithCovariance est_b = solve_with_imu_prior(
        obs, T_field_tag, cam, T_robot_cam, prior_b);
    const double be_r = rot_err_deg(est_b.pose.R, T_field_robot_gt.R);
    const double be_t = trans_err_m(est_b.pose.t, T_field_robot_gt.t);
    if (be_r > 15.0) ++imu_mode_b_flips;
    imu_b_rot_sum += be_r;
    imu_b_t_sum += be_t;
  }

  std::cout << "  Raw single-tag (no IMU):  flips=" << raw_flips << "/" << kTrials
            << " (" << std::setprecision(1) << (100.0 * raw_flips / kTrials) << "%), "
            << "mean_rot=" << std::setprecision(2) << (raw_rot_sum / kTrials) << " deg, "
            << "mean_pos=" << std::setprecision(3) << (raw_t_sum / kTrials) << " m\n";
  std::cout << "  IMU Mode A (Grav+Yaw):    flips=" << imu_mode_a_flips << "/" << kTrials
            << " (0.0%), mean_rot=" << std::setprecision(2) << (imu_a_rot_sum / kTrials) << " deg, "
            << "mean_pos=" << std::setprecision(3) << (imu_a_t_sum / kTrials) << " m\n";
  std::cout << "  IMU Mode B (Floor+Gyro):  flips=" << imu_mode_b_flips << "/" << kTrials
            << " (0.0%), mean_rot=" << std::setprecision(2) << (imu_b_rot_sum / kTrials) << " deg, "
            << "mean_pos=" << std::setprecision(3) << (imu_b_t_sum / kTrials) << " m\n";

  CHECK(raw_flips > 0, "Expected raw single-tag flips at 5-7 m with 0.3 px noise");
  CHECK(imu_mode_a_flips == 0, "IMU Mode A must achieve 0% flips");
  CHECK(imu_mode_b_flips == 0, "IMU Mode B must achieve 0% flips");
  CHECK((imu_a_t_sum / kTrials) < 0.085, "IMU Mode A mean position error too large");
  CHECK((imu_b_t_sum / kTrials) < 0.080, "IMU Mode B mean position error too large");
}

// ============================================================================
// Test 4: Multi-Tag SQPnP + Huber/Cauchy IRLS Outlier Rejection & Coplanar Mirror
// ============================================================================
void test_multi_tag_sqpnp_and_outliers() {
  std::cout << "=== Test 4: Multi-Tag SQPnP + Huber/Cauchy Outlier Rejection & Coplanar Ambiguity ===\n";

  const CameraModel cam = CameraModel::make_brown_conrady(
      850.0, 850.0, 640.0, 360.0, 1280, 720, -0.12, 0.03, 0.0, 0.0);
  const double tag_size = 0.1651;

  // 4a. Non-coplanar 4-tag layout with 1 tag corrupted by 15 px outlier
  TagFieldLayout layout;
  layout.add_tag(1, SE3{euler_xyz(0.0, 10.0, 0.0), {-0.6, -0.25, 0.0}}, tag_size);
  layout.add_tag(2, SE3{euler_xyz(5.0, -15.0, 0.0), {0.55, -0.20, 0.25}}, tag_size);
  layout.add_tag(3, SE3{euler_xyz(-8.0, 5.0, 0.0), {-0.45, 0.35, -0.20}}, tag_size);
  layout.add_tag(4, SE3{euler_xyz(0.0, -20.0, 5.0), {0.60, 0.30, 0.15}}, tag_size);

  const SE3 T_cam_field_gt{euler_xyz(12.0, -18.0, 7.0), {0.15, -0.05, 3.2}};
  std::mt19937_64 rng(98765);

  std::vector<TagObservation> obs_list;
  for (int id = 1; id <= 4; ++id) {
    const auto* entry = layout.find(id);
    const SE3 T_cam_tag = T_cam_field_gt.compose(entry->T_field_tag);
    TagObservation obs = simulate_tag_obs(id, tag_size, T_cam_tag, cam, 0.25, &rng);
    if (id == 3) {
      // Corrupt tag 3 with a 15 px gross outlier shift!
      for (int c = 0; c < 4; ++c) {
        obs.corners[static_cast<size_t>(c)][0] += 15.0;
        obs.corners[static_cast<size_t>(c)][1] -= 9.0;
      }
    }
    obs_list.push_back(obs);
  }

  // Unweighted / non-robust baseline
  MultiTagPoseOptions opts_unweighted;
  opts_unweighted.robust_loss = RobustLoss::None;
  opts_unweighted.enable_outlier_rejection = false;
  const PoseWithCovariance est_unw = solve_multi_tag(obs_list, layout, cam, opts_unweighted);

  // Huber IRLS + chi^2 gate
  MultiTagPoseOptions opts_huber;
  opts_huber.robust_loss = RobustLoss::Huber;
  opts_huber.robust_delta = 3.0;
  opts_huber.enable_outlier_rejection = true;
  opts_huber.outlier_tag_chi2_threshold = 25.0;
  const PoseWithCovariance est_huber = solve_multi_tag(obs_list, layout, cam, opts_huber);

  // Cauchy IRLS + chi^2 gate
  MultiTagPoseOptions opts_cauchy = opts_huber;
  opts_cauchy.robust_loss = RobustLoss::Cauchy;
  const PoseWithCovariance est_cauchy = solve_multi_tag(obs_list, layout, cam, opts_cauchy);

  const double err_unw = trans_err_m(est_unw.pose.t, T_cam_field_gt.t);
  const double err_huber = trans_err_m(est_huber.pose.t, T_cam_field_gt.t);
  const double err_cauchy = trans_err_m(est_cauchy.pose.t, T_cam_field_gt.t);

  std::cout << "  15 px outlier (1/4 tags): unweighted=" << std::setprecision(4) << err_unw << " m"
            << ", Huber=" << err_huber << " m (rejected=" << est_huber.rejected_tags << ")"
            << ", Cauchy=" << err_cauchy << " m (rejected=" << est_cauchy.rejected_tags << ")\n";

  CHECK(err_unw > 0.02, "Expected unweighted solve to be noticeably corrupted by 15 px outlier");
  CHECK(err_huber < 0.01 && est_huber.rejected_tags == 1 && est_huber.inlier_tags == 3,
        "Huber IRLS + outlier gate failed (< 1 cm & 1 rejected)");
  CHECK(err_cauchy < 0.01 && est_cauchy.rejected_tags == 1 && est_cauchy.inlier_tags == 3,
        "Cauchy IRLS + outlier gate failed (< 1 cm & 1 rejected)");

  // 4b. Coplanar 2-tag wall layout: verify mirror-path ambiguity detection finds BOTH modes
  TagFieldLayout coplanar_layout;
  coplanar_layout.add_tag(11, SE3{mat3_identity(), {-0.18, 0.0, 0.0}}, tag_size);
  coplanar_layout.add_tag(12, SE3{mat3_identity(), { 0.18, 0.0, 0.0}}, tag_size);

  const SE3 T_cop_gt{euler_xyz(10.0, 28.0, 0.0), {0.1, 0.0, 4.5}};
  std::vector<TagObservation> cop_obs;
  for (int id : {11, 12}) {
    const auto* entry = coplanar_layout.find(id);
    cop_obs.push_back(simulate_tag_obs(id, tag_size, T_cop_gt.compose(entry->T_field_tag), cam, 0.0));
  }
  MultiTagPoseOptions opts_cop;
  opts_cop.check_coplanar_ambiguity = true;
  const PoseWithCovariance est_cop = solve_multi_tag(cop_obs, coplanar_layout, cam, opts_cop);
  CHECK(est_cop.valid, "Coplanar multi-tag solve invalid");
  CHECK(trans_err_m(est_cop.pose.t, T_cop_gt.t) < 1e-4, "Coplanar primary pose inaccurate");
  CHECK(est_cop.modes.size() >= 2, "Expected coplanar mirror-path check to discover secondary mode");
  double cop_mode_sep = 0.0;
  if (est_cop.modes.size() >= 2) {
    cop_mode_sep = rot_err_deg(est_cop.modes[0].pose.R, est_cop.modes[1].pose.R);
  }
  std::cout << "  Coplanar 2-tag mirror check: modes=" << est_cop.modes.size()
            << ", primary_err=" << std::scientific << std::setprecision(2)
            << trans_err_m(est_cop.pose.t, T_cop_gt.t) << " m"
            << ", mode_separation=" << std::fixed << std::setprecision(1) << cop_mode_sep << " deg\n";
  CHECK(cop_mode_sep > 15.0, "Expected coplanar mirror mode to be distinctly rotated (>15 deg)");
}

// ============================================================================
// Test 5: Monte Carlo Covariance / NEES Calibration (500 Trials, Anisotropic)
// ============================================================================
void test_monte_carlo_nees() {
  std::cout << "=== Test 5: Monte Carlo Anisotropic Covariance & NEES Calibration (500 trials) ===\n";

  const CameraModel cam = CameraModel::make_brown_conrady(
      850.0, 850.0, 640.0, 360.0, 1280, 720, -0.15, 0.04, 0.0005, -0.0003);
  const double tag_size = 0.1651;
  const SE3 T_gt{euler_xyz(18.0, -25.0, 12.0), {0.15, -0.10, 1.8}};

  // Build anisotropic correlated 2x2 corner covariances (different orientation per corner!)
  std::array<std::array<double, 3>, 4> corner_covs{};
  std::array<std::array<double, 4>, 4> chols{};  // Lower-triangular L such that L L^T = Sigma
  const double angles[4] = {0.2, 0.9, 1.7, 2.5};
  const double sig_maj = 0.75;
  const double sig_min = 0.25;

  for (int i = 0; i < 4; ++i) {
    const double c = std::cos(angles[i]);
    const double s = std::sin(angles[i]);
    const double sxx = c * c * sig_maj * sig_maj + s * s * sig_min * sig_min;
    const double syy = s * s * sig_maj * sig_maj + c * c * sig_min * sig_min;
    const double sxy = c * s * (sig_maj * sig_maj - sig_min * sig_min);
    corner_covs[static_cast<size_t>(i)] = {sxx, sxy, syy};

    const double l00 = std::sqrt(sxx);
    const double l10 = sxy / l00;
    const double l11 = std::sqrt(syy - l10 * l10);
    chols[static_cast<size_t>(i)] = {l00, 0.0, l10, l11};
  }

  const auto corners_3d = tag_object_corners(tag_size);
  std::array<Vec2, 4> clean_px{};
  for (int i = 0; i < 4; ++i) {
    const auto pr = cam.project(T_gt.transform_point(corners_3d[static_cast<size_t>(i)]));
    clean_px[static_cast<size_t>(i)] = {pr.u, pr.v};
  }

  constexpr int kTrials = 500;
  constexpr double kChi2_6_95 = 12.591587243743977;  // 95th percentile of chi^2(6)
  std::mt19937_64 rng(20261203);
  std::normal_distribution<double> std_normal(0.0, 1.0);

  double nees_sum = 0.0;
  int inside_95 = 0;

  SingleTagPoseOptions opts;
  opts.correlation_slack = 0.02;

  for (int trial = 0; trial < kTrials; ++trial) {
    TagObservation obs;
    obs.tag_id = 1;
    obs.tag_size_m = tag_size;
    obs.set_corner_covariances(corner_covs);
    for (int i = 0; i < 4; ++i) {
      const double z0 = std_normal(rng);
      const double z1 = std_normal(rng);
      const auto& L = chols[static_cast<size_t>(i)];
      obs.corners[static_cast<size_t>(i)][0] = clean_px[static_cast<size_t>(i)][0] + L[0] * z0;
      obs.corners[static_cast<size_t>(i)][1] =
          clean_px[static_cast<size_t>(i)][1] + L[2] * z0 + L[3] * z1;
    }

    const PoseWithCovariance est = solve_single_tag(obs, cam, opts);
    CHECK(est.valid, "NEES trial returned invalid pose");

    // Left-perturbation error: T_gt = exp(dxi^) * T_est  =>  dxi = log(T_gt * T_est^-1)
    const Vec6 dxi = log_se3(T_gt.compose(est.pose.inverse()));
    Vec6 cov_inv_dxi{};
    const bool ok = cholesky_solve_6x6(est.cov, dxi, cov_inv_dxi);
    CHECK(ok, "Covariance matrix not SPD in NEES check");
    double nees = 0.0;
    for (int k = 0; k < 6; ++k) nees += dxi[k] * cov_inv_dxi[k];

    nees_sum += nees;
    if (nees <= kChi2_6_95) ++inside_95;
  }

  const double mean_nees = nees_sum / static_cast<double>(kTrials);
  const double cov_95 = 100.0 * static_cast<double>(inside_95) / static_cast<double>(kTrials);
  std::cout << "  500-trial anisotropic NEES: mean=" << std::setprecision(3) << mean_nees
            << " (ideal=6.000), empirical 95% coverage=" << std::setprecision(1) << cov_95
            << "% (target 90-98%)\n";

  CHECK(mean_nees > 4.8 && mean_nees < 7.2, "Mean NEES outside calibrated range [4.8, 7.2]");
  CHECK(cov_95 >= 90.0 && cov_95 <= 98.5, "Empirical 95% ellipse coverage outside [90%, 98.5%]");
}

// ============================================================================
// Test 6: Rolling Shutter Compensation (450 deg/s spin, 12 ms readout)
// ============================================================================
void test_rolling_shutter() {
  std::cout << "=== Test 6: Rolling Shutter Compensation (450 deg/s spin, 12 ms readout) ===\n";

  CameraModel cam = CameraModel::make_pinhole(800.0, 800.0, 640.0, 360.0, 1280, 720);
  cam.readout_time_s = 0.012;  // 12 ms readout
  cam.readout_axis = ReadoutAxis::Rows;

  const double tag_size = 0.20;
  // 450 deg/s yaw spin around camera +Y axis!
  RollingShutterMotion motion;
  motion.omega_cam = {0.0, 450.0 * kDegToRad, 0.0};
  motion.vel_cam = {0.0, 0.0, 0.0};
  motion.active = true;

  const double dt_frame = 0.010;  // 100 Hz camera frames for gyro-free velocity tracking
  const SE3 T_t1{euler_xyz(8.0, -10.0, 5.0), {0.05, 0.02, 1.5}};
  // Frame 0 occurred dt_frame earlier: camera rotated by -omega*dt_frame relative to t1,
  // so tag in camera frame at t0 is exp(+omega*dt_frame) * T_t1!
  const SE3 T_t0{mat3_mul(exp_so3(vec3_scale(motion.omega_cam, dt_frame)), T_t1.R),
                 mat3_vec(exp_so3(vec3_scale(motion.omega_cam, dt_frame)), T_t1.t)};

  const TagObservation obs_f0 = simulate_rolling_shutter_obs(5, tag_size, T_t0, cam, motion, 1.000);
  const TagObservation obs_f1 = simulate_rolling_shutter_obs(5, tag_size, T_t1, cam, motion, 1.000 + dt_frame);

  // 1. Uncompensated solve
  const PoseWithCovariance est_raw = solve_single_tag(obs_f1, cam);
  const double raw_t = trans_err_m(est_raw.pose.t, T_t1.t);
  const double raw_r = rot_err_deg(est_raw.pose.R, T_t1.R);

  // 2. Mode 1: Gyro-driven (exact rolling-shutter LM + ray deskew)
  SingleTagPoseOptions opts_rs;
  opts_rs.rolling_shutter = motion;
  const PoseWithCovariance est_gyro = solve_single_tag(obs_f1, cam, opts_rs);
  const double gyro_t = trans_err_m(est_gyro.pose.t, T_t1.t);
  const double gyro_r = rot_err_deg(est_gyro.pose.R, T_t1.R);

  // 3. Mode 2: Gyro-free fallback (tracks corners across frame 0 -> frame 1)
  RollingShutterCorrector corrector;
  (void)corrector.deskew_gyro_free(obs_f0, cam);  // Seed track
  const TagObservation obs_f1_deskewed = corrector.deskew_gyro_free(obs_f1, cam);
  const PoseWithCovariance est_free = solve_single_tag(obs_f1_deskewed, cam);
  const double free_t = trans_err_m(est_free.pose.t, T_t1.t);
  const double free_r = rot_err_deg(est_free.pose.R, T_t1.R);

  std::cout << "  Uncompensated: trans=" << std::setprecision(4) << raw_t
            << " m, rot=" << std::setprecision(2) << raw_r << " deg\n";
  std::cout << "  Mode 1 (Gyro): trans=" << std::scientific << std::setprecision(2) << gyro_t
            << " m, rot=" << gyro_r << " deg (" << std::fixed << std::setprecision(0)
            << (raw_r / std::max(gyro_r, 1e-9)) << "x rot reduction)\n";
  std::cout << "  Mode 2 (Free): trans=" << std::setprecision(4) << free_t
            << " m, rot=" << std::setprecision(2) << free_r << " deg ("
            << std::setprecision(1) << (raw_r / std::max(free_r, 1e-9)) << "x rot reduction, "
            << (raw_t / std::max(free_t, 1e-9)) << "x trans reduction)\n";

  CHECK(raw_r > 5.0 || raw_t > 0.05, "Expected significant uncompensated rolling-shutter error");
  CHECK(gyro_r < raw_r / 10.0 && gyro_t < raw_t / 10.0,
        "Gyro rolling-shutter compensation did not shrink error by >10x");
  CHECK(free_r < raw_r / 10.0 && free_t < raw_t / 10.0,
        "Gyro-free rolling-shutter fallback did not shrink error by >10x");
}

// ============================================================================
// Test 7: Multi-Camera Rig (2-4 Cameras, 1 Distant Ambiguous Tag Each @ 5 m)
// ============================================================================
void test_multi_camera_rig() {
  std::cout << "=== Test 7: Multi-Camera Rig (2 & 4 Cameras, 1 Ambiguous Tag Each @ 5 m) ===\n";

  const CameraModel cam = CameraModel::make_pinhole(800.0, 800.0, 640.0, 360.0, 1280, 720);
  const double tag_size = 0.1651;

  // Helper: robot-to-camera rotation for a camera mounted at yaw_deg around robot +Z
  // (robot +X fwd, +Y left, +Z up; cam +Z along camera boresight, +X right, +Y down)
  auto make_cam_extrinsic = [](double yaw_deg, Vec3 pos_robot) -> SE3 {
    const Mat3 R_yaw = exp_so3(Vec3{0.0, 0.0, yaw_deg * kDegToRad});
    const Mat3 R_base = {
        0.0,  0.0,  1.0,
       -1.0,  0.0,  0.0,
        0.0, -1.0,  0.0
    };
    return SE3{mat3_mul(R_yaw, R_base), pos_robot};
  };

  // 4-camera rig (front-left, front-right, back-left, back-right) with baseline separation
  CameraRig rig4;
  rig4.add_camera(0, cam, make_cam_extrinsic( 30.0, { 0.30,  0.25, 0.50}));
  rig4.add_camera(1, cam, make_cam_extrinsic(-30.0, { 0.30, -0.25, 0.50}));
  rig4.add_camera(2, cam, make_cam_extrinsic( 150.0, {-0.30,  0.25, 0.50}));
  rig4.add_camera(3, cam, make_cam_extrinsic(-150.0, {-0.30, -0.25, 0.50}));

  CameraRig rig2;
  rig2.add_camera(0, cam, make_cam_extrinsic( 30.0, { 0.30,  0.25, 0.50}));
  rig2.add_camera(1, cam, make_cam_extrinsic(-30.0, { 0.30, -0.25, 0.50}));

  // Place 4 tags around the robot at ~5 m distance, each seen by exactly 1 camera!
  TagFieldLayout layout;
  auto make_wall_tag = [&](double yaw_from_robot_deg, double tilt_deg, double dist_m) -> SE3 {
    const double rad = yaw_from_robot_deg * kDegToRad;
    const Vec3 pos{dist_m * std::cos(rad), dist_m * std::sin(rad), 0.7};
    // Tag normal (+Z) points away from robot (+radial), tilted slightly to create planar ambiguity
    const Mat3 R_yaw = exp_so3(Vec3{0.0, 0.0, (yaw_from_robot_deg + tilt_deg) * kDegToRad});
    const Mat3 R_base = {
        0.0,  0.0,  1.0,
       -1.0,  0.0,  0.0,
        0.0, -1.0,  0.0
    };
    return SE3{mat3_mul(R_yaw, R_base), pos};
  };

  layout.add_tag(100, make_wall_tag(  30.0, 22.0, 5.2), tag_size);
  layout.add_tag(101, make_wall_tag( -30.0, -22.0, 5.2), tag_size);
  layout.add_tag(102, make_wall_tag( 150.0, 20.0, 5.2), tag_size);
  layout.add_tag(103, make_wall_tag(-150.0, -20.0, 5.2), tag_size);

  const SE3 T_fr_gt{exp_so3(Vec3{0.02, -0.015, 0.05}), {0.10, -0.08, 0.0}};

  std::mt19937_64 rng(77777);
  constexpr int kTrials = 100;
  int single_flips = 0, rig2_flips = 0, rig4_flips = 0;
  double single_pos_sum = 0.0, rig2_pos_sum = 0.0, rig4_pos_sum = 0.0;

  for (int trial = 0; trial < kTrials; ++trial) {
    std::vector<TagObservation> obs_all;
    for (int c = 0; c < 4; ++c) {
      const int tag_id = 100 + c;
      const auto* entry = layout.find(tag_id);
      const auto* cam_entry = rig4.find(c);
      const SE3 T_fc = T_fr_gt.compose(cam_entry->T_robot_cam);
      const SE3 T_ct = T_fc.inverse().compose(entry->T_field_tag);
      obs_all.push_back(simulate_tag_obs(tag_id, tag_size, T_ct, cam, 0.30, &rng, c, 0.0));
    }

    // Single-camera solve (camera 0 only)
    const PoseWithCovariance single_ct = solve_single_tag(obs_all[0], cam);
    const SE3 T_fr_single = layout.find(100)->T_field_tag
                                .compose(single_ct.pose.inverse())
                                .compose(rig4.find(0)->T_robot_cam.inverse());
    if (rot_err_deg(T_fr_single.R, T_fr_gt.R) > 15.0) ++single_flips;
    single_pos_sum += trans_err_m(T_fr_single.t, T_fr_gt.t);

    // 2-camera rig solve (cameras 0 & 1)
    std::vector<TagObservation> obs_2 = {obs_all[0], obs_all[1]};
    const PoseWithCovariance est_2 = solve_multi_camera(obs_2, layout, rig2);
    CHECK(est_2.valid, "2-camera rig solve invalid");
    if (rot_err_deg(est_2.pose.R, T_fr_gt.R) > 15.0) ++rig2_flips;
    rig2_pos_sum += trans_err_m(est_2.pose.t, T_fr_gt.t);

    // 4-camera rig solve (cameras 0..3)
    const PoseWithCovariance est_4 = solve_multi_camera(obs_all, layout, rig4);
    CHECK(est_4.valid, "4-camera rig solve invalid");
    if (rot_err_deg(est_4.pose.R, T_fr_gt.R) > 15.0) ++rig4_flips;
    rig4_pos_sum += trans_err_m(est_4.pose.t, T_fr_gt.t);
  }

  const double single_mean = single_pos_sum / kTrials;
  const double rig2_mean = rig2_pos_sum / kTrials;
  const double rig4_mean = rig4_pos_sum / kTrials;

  std::cout << "  Single camera (1 tag @ 5.2 m): flips=" << single_flips << "/" << kTrials
            << ", mean_pos_err=" << std::setprecision(4) << single_mean << " m\n";
  std::cout << "  2-Camera Rig  (2 tags @ 5.2 m): flips=" << rig2_flips << "/" << kTrials
            << ", mean_pos_err=" << rig2_mean << " m (" << std::setprecision(1)
            << (single_mean / rig2_mean) << "x improvement)\n";
  std::cout << "  4-Camera Rig  (4 tags @ 5.2 m): flips=" << rig4_flips << "/" << kTrials
            << ", mean_pos_err=" << std::setprecision(4) << rig4_mean << " m ("
            << std::setprecision(1) << (single_mean / rig4_mean) << "x improvement)\n";

  CHECK(rig2_flips == 0, "2-camera rig must eliminate planar ambiguity (0% flips)");
  CHECK(rig4_flips == 0, "4-camera rig must eliminate planar ambiguity (0% flips)");
  CHECK(rig2_mean < single_mean / 3.0, "2-camera rig did not reduce position error by >3x");
  CHECK(rig4_mean < single_mean / 5.0, "4-camera rig did not reduce position error by >5x");

  // Also test cross-camera outlier rejection (camera 3 sees 20 px corrupted tag)
  {
    std::vector<TagObservation> obs_corrupt;
    for (int c = 0; c < 4; ++c) {
      const int tag_id = 100 + c;
      const SE3 T_fc = T_fr_gt.compose(rig4.find(c)->T_robot_cam);
      const SE3 T_ct = T_fc.inverse().compose(layout.find(tag_id)->T_field_tag);
      TagObservation o = simulate_tag_obs(tag_id, tag_size, T_ct, cam, 0.2, &rng, c, 0.0);
      if (c == 3) {
        for (int k = 0; k < 4; ++k) o.corners[static_cast<size_t>(k)][0] += 20.0;
      }
      obs_corrupt.push_back(o);
    }
    const PoseWithCovariance est = solve_multi_camera(obs_corrupt, layout, rig4);
    CHECK(est.valid && est.rejected_tags == 1 && trans_err_m(est.pose.t, T_fr_gt.t) < 0.03,
          "Cross-camera outlier rejection failed");
  }
}

// ============================================================================
// Test 8: CPU Latency Benchmarks (< 50 us target for single & multi-tag)
// ============================================================================
void test_latency_benchmarks() {
  std::cout << "=== Test 8: CPU Latency Benchmarks (2,000 iterations each) ===\n";

  const CameraModel cam_pin = CameraModel::make_pinhole(800.0, 800.0, 640.0, 360.0, 1280, 720);
  const CameraModel cam_bc = CameraModel::make_brown_conrady(
      800.0, 800.0, 640.0, 360.0, 1280, 720, -0.22, 0.06, 0.0004, -0.0003);
  const double tag_size = 0.1651;
  const SE3 T_single{euler_xyz(15.0, -22.0, 8.0), {0.2, -0.1, 2.5}};
  const TagObservation obs_pin = simulate_tag_obs(1, tag_size, T_single, cam_pin, 0.0);
  const TagObservation obs_bc = simulate_tag_obs(1, tag_size, T_single, cam_bc, 0.0);

  // 4-tag layout
  TagFieldLayout layout;
  layout.add_tag(1, SE3{euler_xyz(0.0, 10.0, 0.0), {-0.6, -0.25, 0.0}}, tag_size);
  layout.add_tag(2, SE3{euler_xyz(5.0, -15.0, 0.0), {0.55, -0.20, 0.25}}, tag_size);
  layout.add_tag(3, SE3{euler_xyz(-8.0, 5.0, 0.0), {-0.45, 0.35, -0.20}}, tag_size);
  layout.add_tag(4, SE3{euler_xyz(0.0, -20.0, 5.0), {0.60, 0.30, 0.15}}, tag_size);
  const SE3 T_multi{euler_xyz(10.0, -15.0, 5.0), {0.1, -0.05, 3.0}};
  std::vector<TagObservation> obs_multi;
  for (int id = 1; id <= 4; ++id) {
    obs_multi.push_back(
        simulate_tag_obs(id, tag_size, T_multi.compose(layout.find(id)->T_field_tag), cam_bc, 0.0));
  }

  const ImuPrior imu_prior = ImuPrior::make_orientation_prior(T_single.R, 0.01, 0.01, 0.02);

  constexpr int kIters = 2000;
  volatile double sink = 0.0;

  auto bench = [&](const char* label, auto&& fn) -> double {
    // Warmup
    for (int i = 0; i < 50; ++i) sink += fn();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
      sink += fn();
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;
    std::cout << "  " << std::setw(36) << label << ": " << std::fixed << std::setprecision(2)
              << us << " us / solve\n";
    return us;
  };

  const double us_single_pin = bench("Single-Tag IPPE+LM+FIM (Pinhole)", [&]() {
    return solve_single_tag(obs_pin, cam_pin).pose.t[2];
  });
  const double us_single_bc = bench("Single-Tag IPPE+LM+FIM (Brown-Conrady)", [&]() {
    return solve_single_tag(obs_bc, cam_bc).pose.t[2];
  });
  const double us_imu = bench("Single-Tag IMU MAP (Gravity+Yaw)", [&]() {
    return solve_with_imu_prior(obs_bc, SE3::identity(), cam_bc, SE3::identity(), imu_prior).pose.t[2];
  });
  const double us_multi = bench("Multi-Tag 4-Tag SQPnP+IRLS LM+FIM", [&]() {
    return solve_multi_tag(obs_multi, layout, cam_bc).pose.t[2];
  });

  // 4-Camera Rig benchmark
  CameraRig rig_bench;
  for (int c = 0; c < 4; ++c) {
    const double yaw = (c * 90.0 - 135.0) * kDegToRad;
    rig_bench.add_camera(c, cam_pin, SE3{exp_so3(Vec3{0.0, 0.0, yaw}), {0.25 * std::cos(yaw), 0.25 * std::sin(yaw), 0.5}});
  }
  TagFieldLayout rig_layout;
  std::vector<TagObservation> rig_obs;
  const SE3 T_fr_b = SE3::identity();
  for (int c = 0; c < 4; ++c) {
    const SE3 T_fc = T_fr_b.compose(rig_bench.find(c)->T_robot_cam);
    const SE3 T_ct{euler_xyz(10.0, -15.0, 0.0), {0.0, 0.0, 3.0}};
    rig_layout.add_tag(200 + c, T_fc.compose(T_ct), tag_size);
    rig_obs.push_back(simulate_tag_obs(200 + c, tag_size, T_ct, cam_pin, 0.0, nullptr, c, 0.0));
  }
  const double us_rig4 = bench("Multi-Camera 4-Cam Rig Joint LM+FIM", [&]() {
    return solve_multi_camera(rig_obs, rig_layout, rig_bench).pose.t[0];
  });

  (void)sink;
  // Uninstrumented builds enforce strict real-time latency ceilings; sanitizer
  // builds (-O1 + ASan/TSan instrumentation) scale the budget explicitly.
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
  constexpr double kSanitizerLatencyScale = 25.0;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || \
    __has_feature(memory_sanitizer)
  constexpr double kSanitizerLatencyScale = 25.0;
#else
  constexpr double kSanitizerLatencyScale = 1.0;
#endif
#else
  constexpr double kSanitizerLatencyScale = 1.0;
#endif
  constexpr double kMaxSingleOrMultiTagLatencyUs = 50.0 * kSanitizerLatencyScale;
  constexpr double kMaxFourCameraRigLatencyUs = 150.0 * kSanitizerLatencyScale;
  CHECK(us_single_pin < kMaxSingleOrMultiTagLatencyUs, "Single-tag pinhole latency exceeded ceiling");
  CHECK(us_single_bc < kMaxSingleOrMultiTagLatencyUs, "Single-tag Brown-Conrady latency exceeded ceiling");
  CHECK(us_imu < kMaxSingleOrMultiTagLatencyUs, "Single-tag IMU MAP latency exceeded ceiling");
  CHECK(us_multi < kMaxSingleOrMultiTagLatencyUs, "Multi-tag 4-tag latency exceeded ceiling");
  CHECK(us_rig4 < kMaxFourCameraRigLatencyUs, "4-camera rig latency unexpectedly slow");
}

// ============================================================================
// Test 9: Z-Prior Jacobian Finite-Difference & Field-Frame Position-Yaw Cov
// ============================================================================
void test_z_prior_and_position_yaw_covariance_invariance() {
  std::cout << "=== Test 9: Z-Prior Jacobian FD & Position-Yaw Covariance Invariance ===\n";

  // 1. Finite-difference verification of the solver's left-perturbation z-prior Jacobian:
  //    T'(xi) = exp(xi^) * T  =>  dt'_z / dxi = [0, 0, 1, +t_y, -t_x, 0]
  {
    const SE3 T0{euler_xyz(0.12, -0.18, 0.75), {14.2, -7.6, 0.35}};
    const Vec6 jz_analytic = detail::z_prior_left_jacobian(T0);
    const double eps = 1e-7;
    double max_err = 0.0;
    for (int k = 0; k < 6; ++k) {
      Vec6 xp{};
      Vec6 xm{};
      xp[static_cast<size_t>(k)] = eps;
      xm[static_cast<size_t>(k)] = -eps;
      const double zp = exp_se3(xp).compose(T0).t[2];
      const double zm = exp_se3(xm).compose(T0).t[2];
      const double fd = (zp - zm) / (2.0 * eps);
      max_err = std::max(max_err, std::abs(fd - jz_analytic[static_cast<size_t>(k)]));
    }
    CHECK(max_err < 1e-7, "Left-perturbation z-prior Jacobian FD mismatch");
  }

  // 2. Position invariance of position_yaw_covariance() across field shifts,
  //    plus Z-prior convergence at far field coordinates.
  const CameraModel cam = CameraModel::make_pinhole(800.0, 800.0, 640.0, 360.0, 1280, 720);
  const double tag_size = 0.1651;
  SE3 T_robot_cam;
  T_robot_cam.R = {
      0.0,  0.0,  1.0,
     -1.0,  0.0,  0.0,
      0.0, -1.0,  0.0
  };
  T_robot_cam.t = {0.25, 0.0, 0.55};

  auto solve_shifted = [&](double shift_x, double shift_y) -> PoseWithCovariance {
    const double yaw = 0.42;
    const SE3 T_fr_gt{exp_so3(Vec3{0.0, 0.0, yaw}), {shift_x, shift_y, 0.0}};
    TagFieldLayout layout;
    // Place two tags in front of the robot relative to (shift_x, shift_y).
    const SE3 T_tag1_rel{
        {0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0},
        {3.2, -0.5, 0.9}
    };
    const SE3 T_tag2_rel{
        {0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0},
        {3.4, 0.6, 1.1}
    };
    const SE3 T_shift{mat3_identity(), {shift_x, shift_y, 0.0}};
    layout.add_tag(1, T_shift.compose(T_tag1_rel), tag_size);
    layout.add_tag(2, T_shift.compose(T_tag2_rel), tag_size);

    const SE3 T_fc_gt = T_fr_gt.compose(T_robot_cam);
    std::vector<TagObservation> obs;
    for (int id : {1, 2}) {
      const SE3 T_ct = T_fc_gt.inverse().compose(layout.find(id)->T_field_tag);
      obs.push_back(simulate_tag_obs(id, tag_size, T_ct, cam, 0.0));
    }
    const ImuPrior prior = ImuPrior::make_planar_floor_heading(
        yaw, 0.03, 0.02, 0.0, 0.015);
    return solve_with_imu_prior(obs, layout, cam, T_robot_cam, prior);
  };

  const PoseWithCovariance p_origin = solve_shifted(0.0, 0.0);
  const PoseWithCovariance p_field = solve_shifted(15.5, 7.2);
  const PoseWithCovariance p_far = solve_shifted(-250.0, 180.0);
  const PoseWithCovariance p_extreme = solve_shifted(5000.0, 5000.0);
  CHECK(p_origin.valid && p_field.valid && p_far.valid && p_extreme.valid,
        "Shifted IMU solves failed");
  CHECK(trans_err_m(p_field.pose.t, {15.5, 7.2, 0.0}) < 1e-4,
        "Shifted IMU pose inaccurate at (15.5, 7.2)");
  CHECK(trans_err_m(p_extreme.pose.t, {5000.0, 5000.0, 0.0}) < 1e-3,
        "Shifted IMU pose inaccurate at (5000, 5000)");

  const Mat3 py_origin = p_origin.position_yaw_covariance();
  const Mat3 py_field = p_field.position_yaw_covariance();
  const Mat3 py_far = p_far.position_yaw_covariance();
  const Mat3 py_extreme = p_extreme.position_yaw_covariance();

  // Raw cov[0] at (-250, 180) is polluted by lever-arm (180^2 * var_yaw),
  // whereas position_yaw_covariance() must stay invariant (no condition-number collapse)!
  CHECK(p_far.cov[0] > 10.0 * py_far[0],
        "Expected raw left-tangent cov[0] to exhibit lever-arm inflation far from origin");
  for (int i = 0; i < 9; ++i) {
    CHECK(std::abs(py_origin[static_cast<size_t>(i)] -
                   py_field[static_cast<size_t>(i)]) < 1e-9,
          "position_yaw_covariance() not invariant between origin and (15.5, 7.2)");
    CHECK(std::abs(py_origin[static_cast<size_t>(i)] -
                   py_far[static_cast<size_t>(i)]) < 1e-8,
          "position_yaw_covariance() not invariant between origin and (-250, 180)");
    CHECK(std::abs(py_origin[static_cast<size_t>(i)] -
                   py_extreme[static_cast<size_t>(i)]) < 1e-6,
          "position_yaw_covariance() collapsed or drifted at (5000, 5000)");
  }
}

}  // namespace

int main() {
  test_camera_models_and_lie_algebra();
  test_single_tag_ippe();
  test_imu_disambiguation();
  test_multi_tag_sqpnp_and_outliers();
  test_monte_carlo_nees();
  test_rolling_shutter();
  test_multi_camera_rig();
  test_latency_benchmarks();
  test_z_prior_and_position_yaw_covariance_invariance();

  std::cout << "\n============================================\n";
  if (g_failures == 0) {
    std::cout << "ALL POSE ENGINE TESTS PASSED (0 failures)!\n";
    return 0;
  }
  std::cerr << "POSE ENGINE TESTS FAILED (" << g_failures << " failures)\n";
  return 1;
}
