// ============================================================================
// test_realworld.cpp
// Self-test of tests/realworld_scene_generator.hpp + full Detector & Pose
// integration stress suite.
//
// Build modes:
//   1. Standalone scene-generator verification (zero repo build dependencies):
//      clang++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -DREALWORLD_STANDALONE \
//        -Itests tests/test_realworld.cpp -o build_realworld/test_realworld_standalone
//
//   2. Full GPU detector stress test (links build/libgpu_apriltags.a):
//      clang++ -std=c++20 -O2 -Wall -Wextra -Wpedantic \
//        -Iinclude -Itests tests/test_realworld.cpp build/libgpu_apriltags.a \
//        -framework Metal -framework Foundation -o build_realworld/test_realworld_gpu
//
//   3. Full GPU detector + Pose Engine end-to-end stress test:
//      clang++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -DREALWORLD_WITH_POSE \
//        -Iinclude -Itests tests/test_realworld.cpp src/pose_estimator.cpp \
//        build/libgpu_apriltags.a -framework Metal -framework Foundation \
//        -o build_realworld/test_realworld_e2e
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "realworld_scene_generator.hpp"

#ifndef REALWORLD_STANDALONE
#include "gpu_apriltags/detector.hpp"
#include "gpu_apriltags/types.hpp"
#ifdef REALWORLD_WITH_POSE
#include "gpu_apriltags/camera_model.hpp"
#include "gpu_apriltags/pose.hpp"
#endif
#endif

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const std::string& label, const std::string& detail = "") {
  if (cond) {
    ++g_passed;
    std::cout << "  [PASS] " << label;
    if (!detail.empty()) std::cout << " (" << detail << ")";
    std::cout << "\n";
  } else {
    ++g_failed;
    std::cout << "  [FAIL] " << label;
    if (!detail.empty()) std::cout << " (" << detail << ")";
    std::cout << "\n";
  }
}

double sample_bilinear_u8(const std::vector<uint8_t>& img, int w, int h, double x, double y) {
  // Pixel (ix, iy) has continuous center (ix + 0.5, iy + 0.5)
  const double fx = std::clamp(x - 0.5, 0.0, static_cast<double>(w - 1));
  const double fy = std::clamp(y - 0.5, 0.0, static_cast<double>(h - 1));
  const int x0 = static_cast<int>(std::floor(fx));
  const int y0 = static_cast<int>(std::floor(fy));
  const int x1 = std::min(w - 1, x0 + 1);
  const int y1 = std::min(h - 1, y0 + 1);
  const double wx = fx - x0;
  const double wy = fy - y0;
  const double v00 = img[static_cast<size_t>(y0) * w + x0];
  const double v10 = img[static_cast<size_t>(y0) * w + x1];
  const double v01 = img[static_cast<size_t>(y1) * w + x0];
  const double v11 = img[static_cast<size_t>(y1) * w + x1];
  return (v00 * (1.0 - wx) + v10 * wx) * (1.0 - wy) +
         (v01 * (1.0 - wx) + v11 * wx) * wy;
}

double image_mean_patch(const std::vector<uint8_t>& img, int w, int h, int x0, int y0, int x1, int y1) {
  x0 = std::clamp(x0, 0, w - 1);
  x1 = std::clamp(x1, 0, w - 1);
  y0 = std::clamp(y0, 0, h - 1);
  y1 = std::clamp(y1, 0, h - 1);
  double sum = 0.0;
  int cnt = 0;
  for (int y = y0; y <= y1; ++y) {
    for (int x = x0; x <= x1; ++x) {
      sum += img[static_cast<size_t>(y) * w + x];
      ++cnt;
    }
  }
  return (cnt > 0) ? (sum / cnt) : 0.0;
}

double image_std_patch(const std::vector<uint8_t>& img, int w, int h, int x0, int y0, int x1, int y1) {
  const double mu = image_mean_patch(img, w, h, x0, y0, x1, y1);
  x0 = std::clamp(x0, 0, w - 1);
  x1 = std::clamp(x1, 0, w - 1);
  y0 = std::clamp(y0, 0, h - 1);
  y1 = std::clamp(y1, 0, h - 1);
  double sq = 0.0;
  int cnt = 0;
  for (int y = y0; y <= y1; ++y) {
    for (int x = x0; x <= x1; ++x) {
      const double d = img[static_cast<size_t>(y) * w + x] - mu;
      sq += d * d;
      ++cnt;
    }
  }
  return (cnt > 1) ? std::sqrt(sq / (cnt - 1)) : 0.0;
}

// Measure edge transition width (10%-90% intensity span) along a horizontal or vertical slice
double measure_step_width_x(const std::vector<uint8_t>& img, int w, int h, int y, int x_start, int x_end) {
  y = std::clamp(y, 0, h - 1);
  x_start = std::clamp(x_start, 0, w - 1);
  x_end = std::clamp(x_end, 0, w - 1);
  double lo = 255.0, hi = 0.0;
  for (int x = x_start; x <= x_end; ++x) {
    const double v = img[static_cast<size_t>(y) * w + x];
    lo = std::min(lo, v);
    hi = std::max(hi, v);
  }
  const double t10 = lo + 0.15 * (hi - lo);
  const double t90 = lo + 0.85 * (hi - lo);
  int count_mid = 0;
  for (int x = x_start; x <= x_end; ++x) {
    const double v = img[static_cast<size_t>(y) * w + x];
    if (v > t10 && v < t90) ++count_mid;
  }
  return static_cast<double>(count_mid);
}

// ============================================================================
// Self-Test 1: Camera Projection <-> Unprojection Round-Trip Accuracy
// ============================================================================
void test_camera_models() {
  std::cout << "\n[1] Camera Intrinsics & Lens Distortion Round-Trip\n";
  const std::array<std::pair<std::string, realworld::CameraIntrinsics>, 3> cams = {{
      {"pinhole_70deg", realworld::CameraIntrinsics::make_pinhole(1280, 720, 70.0)},
      {"brown_conrady_120deg", realworld::CameraIntrinsics::make_brown_conrady_120(1280, 720)},
      {"kannala_brandt_150deg", realworld::CameraIntrinsics::make_kannala_brandt_150(1280, 800)},
  }};

  for (const auto& [name, cam] : cams) {
    double max_err_px = 0.0;
    int tested = 0;
    for (int gy = 1; gy <= 9; ++gy) {
      for (int gx = 1; gx <= 9; ++gx) {
        const double u = (gx / 10.0) * cam.width;
        const double v = (gy / 10.0) * cam.height;
        realworld::Vec3 ray;
        if (!cam.unproject(u, v, ray)) continue;
        double u2 = 0.0, v2 = 0.0;
        if (!cam.project(ray, u2, v2)) continue;
        max_err_px = std::max(max_err_px, std::hypot(u2 - u, v2 - v));
        ++tested;
      }
    }
    std::ostringstream oss;
    oss << "tested=" << tested << ", max_err=" << std::scientific << std::setprecision(2) << max_err_px << " px";
    check(tested == 81 && max_err_px < 1e-10, "Round-trip unproject->project: " + name, oss.str());
  }
}

// ============================================================================
// Self-Test 2: Tag Family Bitmaps, Contrast & AprilTag CCW Corner Ordering
// ============================================================================
void test_tag_families_and_contrast() {
  std::cout << "\n[2] Tag Family Bitmaps, Contrast & CCW Corner Geometry\n";
  const std::array<realworld::TagFamilyKind, 3> fams = {
      realworld::TagFamilyKind::Tag36h11,
      realworld::TagFamilyKind::Tag25h9,
      realworld::TagFamilyKind::TagStandard41h12,
  };
  const auto cam = realworld::CameraIntrinsics::make_pinhole(640, 480, 65.0);

  for (auto fam : fams) {
    realworld::RenderSceneRequest req;
    req.name = std::string("clean_") + realworld::tag_family_name(fam);
    req.camera = cam;
    req.background = realworld::BackgroundKind::Uniform;
    req.uniform_bg_level = 128.0;
    req.tags.push_back(realworld::make_tag_at_ray(fam, 3, 0.1651, 0.0, 0.0, 0.90, 0.0, 0.0, 0.0));
    auto scene = realworld::render_realworld_scene(req);
    const auto& gt = scene.ground_truth[0];

    // Check official AprilTag CCW ordering for an unrotated head-on tag:
    // p[0] = BL (-x, +y), p[1] = BR (+x, +y), p[2] = TR (+x, -y), p[3] = TL (-x, -y)
    const bool ccw_ok =
        gt.distorted_corners[0][0] < gt.distorted_center[0] &&
        gt.distorted_corners[0][1] > gt.distorted_center[1] &&
        gt.distorted_corners[1][0] > gt.distorted_center[0] &&
        gt.distorted_corners[1][1] > gt.distorted_center[1] &&
        gt.distorted_corners[2][0] > gt.distorted_center[0] &&
        gt.distorted_corners[2][1] < gt.distorted_center[1] &&
        gt.distorted_corners[3][0] < gt.distorted_center[0] &&
        gt.distorted_corners[3][1] < gt.distorted_center[1];

    // Check rendered contrast across border transition (inside border vs outside border)
    const auto& meta = realworld::get_tag_family_meta(fam);
    const double cell_uv = 2.0 / static_cast<double>(meta.width_at_border);
    const double u_in = -1.0 + 0.5 * cell_uv;
    const double u_out = -1.0 - 0.5 * cell_uv;
    double px_in = 0.0, py_in = 0.0, px_out = 0.0, py_out = 0.0;
    const double hs = 0.5 * gt.tag_size_m;
    cam.project(gt.T_cam_tag.transform({u_in * hs, 0.0, 0.0}), px_in, py_in);
    cam.project(gt.T_cam_tag.transform({u_out * hs, 0.0, 0.0}), px_out, py_out);
    const double v_in = sample_bilinear_u8(scene.image, cam.width, cam.height, px_in, py_in);
    const double v_out = sample_bilinear_u8(scene.image, cam.width, cam.height, px_out, py_out);
    const bool polarity_ok = meta.reversed_border ? (v_in > 200.0 && v_out < 50.0)
                                                  : (v_in < 50.0 && v_out > 200.0);

    std::ostringstream oss;
    oss << "size=" << std::fixed << std::setprecision(1) << gt.apparent_size_px
        << "px, border_in=" << v_in << ", border_out=" << v_out;
    check(gt.fully_in_frame && ccw_ok && polarity_ok,
          std::string("Family geometry & border contrast: ") + realworld::tag_family_name(fam),
          oss.str());
  }
}

// ============================================================================
// Self-Test 3: Scenario 1 — Wide-Angle Distortion (BC 120 deg & KB 150 deg)
// ============================================================================
void test_scenario_wide_angle_distortion() {
  std::cout << "\n[3] Scenario 1: Wide-Angle Lens Distortion (BC 120 deg + KB 150 deg)\n";
  auto scenes = realworld::generate_wide_angle_distortion_suite(1000);
  check(scenes.size() == 4, "Generated 4 wide-angle distortion scenes");

  bool saw_bc = false;
  bool saw_kb = false;
  for (const auto& sc : scenes) {
    if (sc.camera.distortion == realworld::DistortionKind::BrownConrady) saw_bc = true;
    if (sc.camera.distortion == realworld::DistortionKind::KannalaBrandt) saw_kb = true;

    double min_bow = 1e9, max_bow = 0.0;
    bool all_visible = true;
    for (const auto& gt : sc.ground_truth) {
      all_visible = all_visible && gt.fully_in_frame;
      min_bow = std::min(min_bow, gt.max_edge_bow_px);
      max_bow = std::max(max_bow, gt.max_edge_bow_px);
    }
    std::ostringstream oss;
    oss << sc.ground_truth.size() << " tags, bow=[" << std::fixed << std::setprecision(2)
        << min_bow << ", " << max_bow << "] px";
    check(all_visible && min_bow >= 2.0 && max_bow <= 15.0,
          "Distortion bow in [2, 15] px & all corners visible: " + sc.name, oss.str());
  }
  check(saw_bc && saw_kb, "Includes both Brown-Conrady 120 deg and Kannala-Brandt 150 deg models");

  // Direct pixel verification: on a clean fisheye edge tag, the rendered dark border passes through
  // the curved distorted edge midpoint rather than the straight corner-to-corner chord!
  realworld::RenderSceneRequest req;
  req.name = "verify_curved_edge_pixel";
  req.camera = realworld::CameraIntrinsics::make_kannala_brandt_150(1280, 800);
  req.background = realworld::BackgroundKind::Uniform;
  req.uniform_bg_level = 180.0;
  req.tags.push_back(realworld::make_tag_at_ray(realworld::TagFamilyKind::Tag36h11, 0, 0.1651, 0.0, -0.76, 0.28));
  auto sc = realworld::render_realworld_scene(req);
  const auto& gt = sc.ground_truth[0];
  // Top edge (TR->TL, v = -1.0, u = 0.0): just inside black border at v = -0.875, u = 0.0
  const double hs = 0.5 * gt.tag_size_m;
  double mx = 0.0, my = 0.0;
  sc.camera.project(gt.T_cam_tag.transform({0.0, -0.875 * hs, 0.0}), mx, my);
  const double v_true_curve = sample_bilinear_u8(sc.image, sc.camera.width, sc.camera.height, mx, my);
  // Straight chord midpoint between TL (c[3]) and TR (c[2]), offset inward slightly:
  const double chord_x = 0.5 * (gt.distorted_corners[2][0] + gt.distorted_corners[3][0]);
  const double chord_y = 0.5 * (gt.distorted_corners[2][1] + gt.distorted_corners[3][1]);
  const double bow_err = std::hypot(mx - chord_x, my - chord_y);
  std::ostringstream oss;
  oss << "bow=" << std::fixed << std::setprecision(2) << gt.max_edge_bow_px
      << "px, true_border_intensity=" << v_true_curve << ", chord_offset=" << bow_err << "px";
  check(gt.max_edge_bow_px >= 4.0 && v_true_curve < 45.0,
        "Rendered fisheye border tracks exact curved projection", oss.str());
}

// ============================================================================
// Self-Test 4: Scenario 2 — Partial Occlusion (10%, 20%, 30%, 40% + 2/3-bit)
// ============================================================================
void test_scenario_partial_occlusion() {
  std::cout << "\n[4] Scenario 2: Partial Occlusion (10/20/30/40% + 2-bit/3-bit Payload)\n";
  auto scenes = realworld::generate_partial_occlusion_suite(2000);
  check(scenes.size() == 4, "Generated 4 partial occlusion scenes");

  // Verify exact area fractions:
  // Scene 0 tag 0: ~10%, Scene 1 tag 0: ~20%, Scene 2 tags 0&1: ~30%, Scene 3 tags 0&1: ~40%
  const double f10 = scenes[0].ground_truth[0].occluded_area_fraction;
  const double f20 = scenes[1].ground_truth[0].occluded_area_fraction;
  const double f30a = scenes[2].ground_truth[0].occluded_area_fraction;
  const double f30b = scenes[2].ground_truth[1].occluded_area_fraction;
  const double f40a = scenes[3].ground_truth[0].occluded_area_fraction;
  const double f40b = scenes[3].ground_truth[1].occluded_area_fraction;

  auto fmt_pct = [](double f) {
    std::ostringstream s;
    s << std::fixed << std::setprecision(1) << (f * 100.0) << "%";
    return s.str();
  };
  check(std::fabs(f10 - 0.10) < 0.025, "10% edge occlusion fraction", fmt_pct(f10));
  check(std::fabs(f20 - 0.20) < 0.025, "20% corner occlusion fraction", fmt_pct(f20));
  check(std::fabs(f30a - 0.30) < 0.030 && std::fabs(f30b - 0.30) < 0.025,
        "30% glare & edge occlusion fractions", fmt_pct(f30a) + ", " + fmt_pct(f30b));
  check(std::fabs(f40a - 0.40) < 0.025 && std::fabs(f40b - 0.40) < 0.025,
        "40% severe dark & white occlusion fractions", fmt_pct(f40a) + ", " + fmt_pct(f40b));

  // Verify exact 2-bit and 3-bit contiguous 8-connected payload bit occlusions
  const auto& gt_2bit = scenes[0].ground_truth[1];
  const auto& gt_3bit = scenes[1].ground_truth[1];
  check(gt_2bit.occluded_payload_bits == 2 && gt_2bit.occluded_bits_8connected,
        "2-bit contiguous 8-connected payload occlusion",
        "bits=" + std::to_string(gt_2bit.occluded_payload_bits));
  check(gt_3bit.occluded_payload_bits == 3 && gt_3bit.occluded_bits_8connected,
        "3-bit contiguous 8-connected payload occlusion",
        "bits=" + std::to_string(gt_3bit.occluded_payload_bits));
}

// ============================================================================
// Self-Test 5: Scenario 3 — Motion Blur, Defocus, Shot+Read Noise & Clipping
// ============================================================================
void test_scenario_blur_noise_exposure() {
  std::cout << "\n[5] Scenario 3: Motion Blur, Defocus Blur, Sensor Noise & Clipped Exposure\n";
  auto scenes = realworld::generate_blur_noise_exposure_suite(3000);
  check(scenes.size() == 9, "Generated 9 blur/noise/exposure scenes");

  // Controlled step-edge check for linear motion blur anisotropy (0 deg horizontal blur widens
  // vertical edges strongly while leaving horizontal edges sharp)
  const auto cam = realworld::CameraIntrinsics::make_pinhole(640, 480, 65.0);
  auto render_clean_with_deg = [&](const realworld::DegradationConfig& deg) {
    realworld::RenderSceneRequest req;
    req.name = "deg_probe";
    req.camera = cam;
    req.background = realworld::BackgroundKind::Uniform;
    req.uniform_bg_level = 128.0;
    req.degradation = deg;
    req.seed = 3333;
    req.tags.push_back(realworld::make_tag_at_ray(realworld::TagFamilyKind::Tag36h11, 0, 0.1651, 0.0, 0.0, 0.85));
    return realworld::render_realworld_scene(req);
  };

  auto sc_sharp = render_clean_with_deg({});
  realworld::DegradationConfig mb_cfg;
  mb_cfg.motion_blur_len_px = 12.0;
  mb_cfg.motion_blur_angle_deg = 0.0;
  auto sc_mb = render_clean_with_deg(mb_cfg);

  const auto& gt = sc_sharp.ground_truth[0];
  const int cy = static_cast<int>(std::round(gt.distorted_center[1]));
  const int left_x = static_cast<int>(std::round(gt.distorted_corners[3][0]));
  const double w_sharp = measure_step_width_x(sc_sharp.image, cam.width, cam.height, cy, left_x - 16, left_x + 12);
  const double w_mb = measure_step_width_x(sc_mb.image, cam.width, cam.height, cy, left_x - 16, left_x + 12);
  std::ostringstream oss_mb;
  oss_mb << "sharp_edge=" << w_sharp << "px, motion_12px_edge=" << w_mb << "px";
  check(w_mb >= w_sharp + 6.0, "12 px horizontal motion blur widens vertical edge transition", oss_mb.str());

  // Defocus monotonicity check: sigma 1.0 < sigma 2.5
  realworld::DegradationConfig def1, def2;
  def1.defocus_sigma_px = 1.0;
  def2.defocus_sigma_px = 2.5;
  auto sc_d1 = render_clean_with_deg(def1);
  auto sc_d2 = render_clean_with_deg(def2);
  const double wd1 = measure_step_width_x(sc_d1.image, cam.width, cam.height, cy, left_x - 16, left_x + 12);
  const double wd2 = measure_step_width_x(sc_d2.image, cam.width, cam.height, cy, left_x - 16, left_x + 12);
  std::ostringstream oss_def;
  oss_def << "sigma1=" << wd1 << "px, sigma2.5=" << wd2 << "px";
  check(wd2 > wd1 && wd1 > w_sharp, "Defocus blur monotonically widens edge transition", oss_def.str());

  // Noise std check on uniform background corner patch
  realworld::DegradationConfig noise_cfg;
  noise_cfg.read_noise_sigma = 10.0;
  noise_cfg.shot_noise_gain = 0.6;
  auto sc_noise = render_clean_with_deg(noise_cfg);
  const double bg_std = image_std_patch(sc_noise.image, cam.width, cam.height, 10, 10, 110, 110);
  const double expected_std = std::hypot(10.0, 0.6 * std::sqrt(128.0));
  std::ostringstream oss_n;
  oss_n << "measured_std=" << std::fixed << std::setprecision(2) << bg_std
        << ", expected~" << expected_std;
  check(std::fabs(bg_std - expected_std) < 1.5, "Shot + Gaussian read noise variance matches model", oss_n.str());

  // Exposure clipping check: over-exposed mean >> sharp mean >> under-exposed mean
  realworld::DegradationConfig over_cfg, under_cfg;
  over_cfg.exposure_gain = 1.65;
  over_cfg.exposure_offset = 0.08;
  over_cfg.exposure_gamma = 0.55;
  under_cfg.exposure_gain = 0.48;
  under_cfg.exposure_gamma = 1.65;
  auto sc_over = render_clean_with_deg(over_cfg);
  auto sc_under = render_clean_with_deg(under_cfg);
  const double m_sharp = image_mean_patch(sc_sharp.image, cam.width, cam.height, 0, 0, cam.width - 1, cam.height - 1);
  const double m_over = image_mean_patch(sc_over.image, cam.width, cam.height, 0, 0, cam.width - 1, cam.height - 1);
  const double m_under = image_mean_patch(sc_under.image, cam.width, cam.height, 0, 0, cam.width - 1, cam.height - 1);
  std::ostringstream oss_exp;
  oss_exp << "under=" << std::fixed << std::setprecision(1) << m_under
          << ", nominal=" << m_sharp << ", over=" << m_over;
  check(m_under < 55.0 && m_over > 205.0 && m_over > m_sharp + 60.0,
        "Over/under-exposed clipped gamma curves", oss_exp.str());
}

// ============================================================================
// Self-Test 6: Scenario 4 — Rolling-Shutter Skew (300-600 deg/s, 8-15 ms)
// ============================================================================
void test_scenario_rolling_shutter() {
  std::cout << "\n[6] Scenario 4: Rolling-Shutter Skew (300-600 deg/s, 8-15 ms)\n";
  auto scenes = realworld::generate_rolling_shutter_suite(4000);
  check(scenes.size() == 3, "Generated 3 rolling-shutter scenes");

  double prev_max_shear = 0.0;
  for (const auto& sc : scenes) {
    double max_shear = 0.0;
    bool all_vis = true;
    for (const auto& gt : sc.ground_truth) {
      all_vis = all_vis && gt.fully_in_frame;
      max_shear = std::max(max_shear, gt.max_rs_shear_px);
    }
    std::ostringstream oss;
    oss << "max_rs_shear=" << std::fixed << std::setprecision(2) << max_shear << " px";
    check(all_vis && max_shear > 8.0 && max_shear > prev_max_shear,
          "Rolling-shutter shear scales strictly & tags visible: " + sc.name, oss.str());
    prev_max_shear = max_shear;
  }

  // Pixel-level proof: render a clean high-spin tag (600 deg/s, 15 ms readout) at top of frame
  // and verify the rendered dark tag sits at `distorted_corners` (rolling-shutter shifted),
  // NOT at `global_shutter_corners`!
  realworld::RenderSceneRequest req;
  req.name = "rs_pixel_alignment_probe";
  req.camera = realworld::CameraIntrinsics::make_pinhole(1280, 720, 75.0);
  req.camera.readout_time_s = 0.015;
  req.rolling_shutter.enabled = true;
  req.rolling_shutter.omega_cam_rad_s = {0.0, 600.0 * realworld::kDegToRad, 0.0};
  req.background = realworld::BackgroundKind::Uniform;
  req.uniform_bg_level = 200.0;
  req.tags.push_back(realworld::make_tag_at_ray(realworld::TagFamilyKind::Tag36h11, 0, 0.1651, 0.0, -0.25, 1.15));
  auto sc = realworld::render_realworld_scene(req);
  const auto& gt = sc.ground_truth[0];

  // Sample 1/16 inward from corner 3 (TL) along diagonal toward center: should be black border (< 45)
  // at distorted_corners, while global_shutter_corners is shifted > 30 px away onto bright background!
  const double rs_px = gt.distorted_corners[3][0] + 0.06 * (gt.distorted_center[0] - gt.distorted_corners[3][0]);
  const double rs_py = gt.distorted_corners[3][1] + 0.06 * (gt.distorted_center[1] - gt.distorted_corners[3][1]);
  const double gs_px = gt.global_shutter_corners[3][0] + 0.06 * (gt.distorted_center[0] - gt.distorted_corners[3][0]);
  const double gs_py = gt.global_shutter_corners[3][1] + 0.06 * (gt.distorted_center[1] - gt.distorted_corners[3][1]);
  const double v_rs = sample_bilinear_u8(sc.image, sc.camera.width, sc.camera.height, rs_px, rs_py);
  const double v_gs = sample_bilinear_u8(sc.image, sc.camera.width, sc.camera.height, gs_px, gs_py);
  std::ostringstream oss;
  oss << "shift=" << std::fixed << std::setprecision(1) << gt.max_rs_shear_px
      << "px, I(rs_border)=" << v_rs << ", I(gs_pos)=" << v_gs;
  check(gt.max_rs_shear_px > 20.0 && v_rs < 50.0 && v_gs > 175.0,
        "Rendered rolling-shutter pixels align with exact distorted_corners", oss.str());
}

// ============================================================================
// Self-Test 7: Scenario 5 — Small / Distant Tags & Pose Ambiguity Sweep
// ============================================================================
void test_scenario_small_distant_ambiguity() {
  std::cout << "\n[7] Scenario 5: Small/Distant Tags (1-8m, 12-24px, 0-65 deg) & Distractors\n";
  auto scenes = realworld::generate_small_distant_ambiguity_suite(5000);
  check(scenes.size() == 8, "Generated 8 small/distant/ambiguity/distractor scenes");

  // Check distance sweep covers [1.0 m .. 8.0 m]
  double min_dist = 1e9, max_dist = 0.0;
  double min_small_px = 1e9, max_small_px = 0.0;
  double max_tilt = 0.0;
  bool found_empty = false;

  for (const auto& sc : scenes) {
    if (sc.category == realworld::ScenarioCategory::EmptyDistractor) {
      found_empty = true;
      const double bg_std = image_std_patch(sc.image, sc.camera.width, sc.camera.height,
                                            0, 0, sc.camera.width - 1, sc.camera.height - 1);
      check(sc.ground_truth.empty() && bg_std > 35.0,
            "Empty cluttered distractor frame has 0 GT tags & rich texture",
            "std=" + std::to_string(static_cast<int>(bg_std)));
      continue;
    }
    for (const auto& gt : sc.ground_truth) {
      min_dist = std::min(min_dist, gt.distance_m);
      max_dist = std::max(max_dist, gt.distance_m);
      max_tilt = std::max(max_tilt, gt.tilt_deg);
      if (sc.name == "frc_720p_small_12to24px") {
        min_small_px = std::min(min_small_px, gt.apparent_size_px);
        max_small_px = std::max(max_small_px, gt.apparent_size_px);
      }
    }
  }

  std::ostringstream oss_d;
  oss_d << "dist=[" << std::fixed << std::setprecision(2) << min_dist << ", " << max_dist << "] m";
  check(min_dist <= 1.05 && max_dist >= 7.95, "Distance sweep covers 1.0 m to 8.0 m", oss_d.str());

  std::ostringstream oss_s;
  oss_s << "small_720p=[" << std::fixed << std::setprecision(1) << min_small_px << ", " << max_small_px << "] px";
  check(min_small_px >= 12.0 && min_small_px <= 16.0 && max_small_px <= 26.0,
        "Small 720p tag sweep covers 12-24 px regime", oss_s.str());

  std::ostringstream oss_t;
  oss_t << "max_tilt=" << std::fixed << std::setprecision(1) << max_tilt << " deg";
  check(max_tilt >= 60.0 && found_empty, "Tilt sweep reaches >= 60 deg & includes empty distractor", oss_t.str());
}

// ============================================================================
// Self-Test 8: Scenario 6 — Multi-Tag & Multi-Camera Rig (2-4 Cameras)
// ============================================================================
void test_scenario_multi_camera_rig() {
  std::cout << "\n[8] Scenario 6: Multi-Tag & Multi-Camera Rig (Coplanar & Non-Coplanar)\n";
  auto rigs = realworld::generate_multi_camera_rig_suite(6000);
  check(rigs.size() == 2, "Generated 2 multi-camera rig scenarios (2-cam coplanar + 4-cam non-coplanar)");

  for (const auto& rig : rigs) {
    double max_t_err = 0.0;
    double max_r_err = 0.0;
    int total_visible = 0;
    bool every_cam_sees_tag = true;

    for (size_t c = 0; c < rig.mounts.size(); ++c) {
      const auto& sc = rig.camera_scenes[c];
      if (sc.ground_truth.empty()) every_cam_sees_tag = false;
      total_visible += static_cast<int>(sc.ground_truth.size());

      for (const auto& gt : sc.ground_truth) {
        // Find matching field tag entry
        const realworld::FieldTagEntry* entry = nullptr;
        for (const auto& e : rig.field_layout) {
          if (e.id == gt.id) {
            entry = &e;
            break;
          }
        }
        if (!entry) {
          max_t_err = 1e9;
          continue;
        }
        // Verify exact SE(3) chain: T_field_robot * T_robot_cam * T_cam_tag == T_field_tag
        const realworld::SE3 T_reconstructed = rig.T_field_robot * rig.mounts[c].T_robot_cam * gt.T_cam_tag;
        max_t_err = std::max(max_t_err, (T_reconstructed.t - entry->T_field_tag.t).norm());
        max_r_err = std::max(max_r_err, realworld::rotation_error_deg(T_reconstructed.R, entry->T_field_tag.R));
      }
    }

    // Check coplanarity via variance along X axis / 3x3 scatter determinant
    realworld::Vec3 mean{0.0, 0.0, 0.0};
    for (const auto& e : rig.field_layout) mean = mean + e.T_field_tag.t;
    mean = mean * (1.0 / static_cast<double>(rig.field_layout.size()));
    double cov[3][3] = {};
    for (const auto& e : rig.field_layout) {
      const realworld::Vec3 d = e.T_field_tag.t - mean;
      const double a[3] = {d.x, d.y, d.z};
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) cov[i][j] += a[i] * a[j];
    }
    const double det_cov =
        cov[0][0] * (cov[1][1] * cov[2][2] - cov[1][2] * cov[2][1]) -
        cov[0][1] * (cov[1][0] * cov[2][2] - cov[1][2] * cov[2][0]) +
        cov[0][2] * (cov[1][0] * cov[2][1] - cov[1][1] * cov[2][0]);
    const bool planarity_ok = rig.is_coplanar_layout ? (std::fabs(det_cov) < 1e-10)
                                                     : (std::fabs(det_cov) > 1e-2);

    std::ostringstream oss;
    oss << rig.mounts.size() << " cams, " << total_visible << " tag obs, max_t_err="
        << std::scientific << std::setprecision(2) << max_t_err << " m, max_r_err="
        << max_r_err << " deg, det_cov=" << det_cov;
    check(every_cam_sees_tag && max_t_err < 1e-12 && max_r_err < 1e-10 && planarity_ok,
          "Multi-cam SE(3) chain & planarity check: " + rig.name, oss.str());
  }
}

// ============================================================================
// Optional Full Detector (+ Pose Engine) Integration Stress Suite
// ============================================================================
#ifndef REALWORLD_STANDALONE

inline gpu_apriltags::CameraIntrinsics to_detector_intrinsics(const realworld::CameraIntrinsics& c) {
  gpu_apriltags::CameraIntrinsics out{};
  out.model = static_cast<gpu_apriltags::DistortionModel>(static_cast<uint32_t>(c.distortion));
  out.fx = static_cast<float>(c.fx);
  out.fy = static_cast<float>(c.fy);
  out.cx = static_cast<float>(c.cx);
  out.cy = static_cast<float>(c.cy);
  out.k1 = static_cast<float>(c.k1);
  out.k2 = static_cast<float>(c.k2);
  out.p1 = static_cast<float>(c.p1);
  out.p2 = static_cast<float>(c.p2);
  out.k3 = static_cast<float>(c.k3);
  out.k4 = static_cast<float>(c.k4);
  out.k5 = static_cast<float>(c.k5);
  out.k6 = static_cast<float>(c.k6);
  return out;
}

#ifdef REALWORLD_WITH_POSE
inline gpu_apriltags::CameraModel to_pose_camera_model(const realworld::CameraIntrinsics& c) {
  gpu_apriltags::CameraModel m;
  if (c.distortion == realworld::DistortionKind::BrownConrady) {
    m = gpu_apriltags::CameraModel::make_brown_conrady(
        c.fx, c.fy, c.cx, c.cy, c.width, c.height,
        c.k1, c.k2, c.p1, c.p2, c.k3, c.k4, c.k5, c.k6);
  } else if (c.distortion == realworld::DistortionKind::KannalaBrandt) {
    m = gpu_apriltags::CameraModel::make_kannala_brandt(
        c.fx, c.fy, c.cx, c.cy, c.width, c.height,
        c.k1, c.k2, c.k3, c.k4);
  } else {
    m = gpu_apriltags::CameraModel::make_pinhole(c.fx, c.fy, c.cx, c.cy, c.width, c.height);
  }
  m.readout_time_s = c.readout_time_s;
  return m;
}

inline gpu_apriltags::SE3 to_pose_se3(const realworld::SE3& T) {
  gpu_apriltags::SE3 out;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      out.R[static_cast<size_t>(i * 3 + j)] = T.R.m[i][j];
  out.t = {T.t.x, T.t.y, T.t.z};
  return out;
}
#endif

void run_gpu_detector_stress_suite() {
  std::cout << "\n[9] GPU Metal Detector Real-World Integration Stress Suite\n";
  if (!gpu_apriltags::GpuAprilTagDetector::is_metal_available()) {
    std::cout << "  [SKIP] Metal GPU unavailable on this host.\n";
    return;
  }

  auto scenes = realworld::generate_full_realworld_suite(20260101);
  int total_gt = 0, total_tp = 0, total_fp = 0;
  double total_sq_err = 0.0;

  for (const auto& sc : scenes) {
    gpu_apriltags::DetectorConfig cfg;
    cfg.families = {
        gpu_apriltags::TagFamilyId::Tag36h11,
        gpu_apriltags::TagFamilyId::Tag25h9,
        gpu_apriltags::TagFamilyId::TagStandard41h12,
    };
    cfg.quad_decimate = 1.0f;
    cfg.max_hamming = 2;
    cfg.allow_contiguous_3bit = true;
    cfg.camera = to_detector_intrinsics(sc.camera);

    gpu_apriltags::GpuAprilTagDetector det(cfg);
    gpu_apriltags::ImageView view{
        sc.image.data(),
        static_cast<uint32_t>(sc.camera.width),
        static_cast<uint32_t>(sc.camera.height),
        static_cast<uint32_t>(sc.camera.width),
    };
    auto res = det.detect(view);

    int tp = 0;
    double sq_err = 0.0;
    std::vector<bool> used(res.detections.size(), false);
    for (const auto& gt : sc.ground_truth) {
      int best_idx = -1;
      double best_dist = std::max(12.0, 0.40 * gt.apparent_size_px);
      for (size_t i = 0; i < res.detections.size(); ++i) {
        if (used[i]) continue;
        if (res.detections[i].id != gt.id) continue;
        if (static_cast<uint32_t>(res.detections[i].family) != static_cast<uint32_t>(gt.family)) continue;
        const double cd = std::hypot(res.detections[i].center[0] - gt.distorted_center[0],
                                     res.detections[i].center[1] - gt.distorted_center[1]);
        if (cd < best_dist) {
          best_dist = cd;
          best_idx = static_cast<int>(i);
        }
      }
      if (best_idx >= 0) {
        used[static_cast<size_t>(best_idx)] = true;
        ++tp;
        const auto& d = res.detections[static_cast<size_t>(best_idx)];
        for (int c = 0; c < 4; ++c) {
          const double dx = d.corners[static_cast<size_t>(c)][0] - gt.distorted_corners[static_cast<size_t>(c)][0];
          const double dy = d.corners[static_cast<size_t>(c)][1] - gt.distorted_corners[static_cast<size_t>(c)][1];
          sq_err += dx * dx + dy * dy;
        }
      }
    }
    const int fp = static_cast<int>(res.detections.size()) - tp;
    total_gt += static_cast<int>(sc.ground_truth.size());
    total_tp += tp;
    total_fp += fp;
    total_sq_err += sq_err;

    const double rms = (tp > 0) ? std::sqrt(sq_err / (4.0 * tp)) : 0.0;
    std::cout << "  [" << realworld::scenario_category_name(sc.category) << "] "
              << std::left << std::setw(34) << sc.name
              << " TP=" << tp << "/" << sc.ground_truth.size()
              << " FP=" << fp
              << " RMS=" << std::fixed << std::setprecision(3) << rms << " px\n";

    if (sc.category == realworld::ScenarioCategory::EmptyDistractor) {
      check(fp == 0, "Zero false positives on empty cluttered distractor scene", "FP=" + std::to_string(fp));
    }
  }

  const double overall_recall = (total_gt > 0) ? (100.0 * total_tp / total_gt) : 100.0;
  const double overall_rms = (total_tp > 0) ? std::sqrt(total_sq_err / (4.0 * total_tp)) : 0.0;
  std::ostringstream oss;
  oss << "TP=" << total_tp << "/" << total_gt << " (" << std::fixed << std::setprecision(1)
      << overall_recall << "%), FP=" << total_fp << ", RMS=" << std::setprecision(3) << overall_rms << " px";
  check(total_tp > 0, "End-to-end GPU detector real-world stress summary", oss.str());

#ifdef REALWORLD_WITH_POSE
  std::cout << "\n[10] End-to-End Detector + Pose Engine Multi-Camera Rig Verification\n";
  auto rigs = realworld::generate_multi_camera_rig_suite(6000);
  for (const auto& rig : rigs) {
    gpu_apriltags::TagFieldLayout layout;
    for (const auto& e : rig.field_layout) {
      layout.add_tag(e.id, to_pose_se3(e.T_field_tag), e.tag_size_m);
    }
    gpu_apriltags::CameraRig pose_rig;
    std::vector<gpu_apriltags::TagObservation> all_obs;

    for (size_t c = 0; c < rig.mounts.size(); ++c) {
      const auto cm = to_pose_camera_model(rig.mounts[c].intrinsics);
      pose_rig.add_camera(static_cast<int32_t>(c), cm, to_pose_se3(rig.mounts[c].T_robot_cam));

      gpu_apriltags::DetectorConfig cfg;
      cfg.families = {gpu_apriltags::TagFamilyId::Tag36h11};
      cfg.camera = to_detector_intrinsics(rig.mounts[c].intrinsics);
      gpu_apriltags::GpuAprilTagDetector det(cfg);
      const auto& sc = rig.camera_scenes[c];
      auto res = det.detect({sc.image.data(),
                             static_cast<uint32_t>(sc.camera.width),
                             static_cast<uint32_t>(sc.camera.height),
                             static_cast<uint32_t>(sc.camera.width)});
      for (const auto& d : res.detections) {
        all_obs.push_back(gpu_apriltags::TagObservation::from_detection(
            d, 0.1651, 0.5, 0.0, static_cast<int32_t>(c)));
      }
    }

    auto pose_res = gpu_apriltags::solve_multi_camera(all_obs, layout, pose_rig);
    const auto T_gt = to_pose_se3(rig.T_field_robot);
    const double t_err_m = gpu_apriltags::vec3_norm(gpu_apriltags::vec3_sub(pose_res.pose.t, T_gt.t));
    const double r_err_deg = gpu_apriltags::vec3_norm(
        gpu_apriltags::log_so3(gpu_apriltags::mat3_mul(gpu_apriltags::mat3_transpose(T_gt.R), pose_res.pose.R))) *
        realworld::kRadToDeg;
    std::ostringstream poss;
    poss << "obs=" << all_obs.size() << ", valid=" << pose_res.valid
         << ", t_err=" << std::fixed << std::setprecision(3) << (t_err_m * 100.0) << " cm"
         << ", r_err=" << std::setprecision(3) << r_err_deg << " deg"
         << ", reproj_rms=" << pose_res.reproj_rms_px << " px";
    check(pose_res.valid && t_err_m < 0.05 && r_err_deg < 1.5,
          "Multi-camera rig E2E localization: " + rig.name, poss.str());
  }
#endif

  // ==========================================================================
  // [11] Phase 3C: Stage 6.5 Photometric Interior-Edge Refinement & Single-CB
  //      Multi-Camera Batch (`detect_batch`) Verification
  // ==========================================================================
  std::cout << "\n[11] Phase 3C: Stage 6.5 Photometric Refinement & Single-CB detect_batch\n";
  auto eval_scene = [&](const realworld::RealWorldScene& sc, bool photo,
                        int& out_tp, double& out_rms, bool& out_all_cov_spd,
                        double* out_pose_t_cm = nullptr, double* out_pose_r_deg = nullptr,
                        int* out_pose_flips = nullptr) {
    gpu_apriltags::DetectorConfig cfg;
    cfg.families = {
        gpu_apriltags::TagFamilyId::Tag36h11,
        gpu_apriltags::TagFamilyId::Tag25h9,
        gpu_apriltags::TagFamilyId::TagStandard41h12,
    };
    cfg.quad_decimate = 1.0f;
    cfg.max_hamming = 2;
    cfg.allow_contiguous_3bit = true;
    cfg.refine_photometric_interior = photo;
    cfg.camera = to_detector_intrinsics(sc.camera);
    gpu_apriltags::GpuAprilTagDetector det(cfg);
    auto res = det.detect({sc.image.data(),
                           static_cast<uint32_t>(sc.camera.width),
                           static_cast<uint32_t>(sc.camera.height),
                           static_cast<uint32_t>(sc.camera.width)});
    out_tp = 0;
    out_all_cov_spd = true;
    double sq = 0.0;
    std::vector<bool> used(res.detections.size(), false);
    std::vector<std::pair<size_t, size_t>> matched;
    for (size_t gi = 0; gi < sc.ground_truth.size(); ++gi) {
      const auto& gt = sc.ground_truth[gi];
      int best_i = -1;
      double best_d = std::max(12.0, 0.40 * gt.apparent_size_px);
      for (size_t i = 0; i < res.detections.size(); ++i) {
        if (used[i]) continue;
        if (res.detections[i].id != gt.id) continue;
        if (static_cast<uint32_t>(res.detections[i].family) != static_cast<uint32_t>(gt.family)) continue;
        const double cd = std::hypot(res.detections[i].center[0] - gt.distorted_center[0],
                                     res.detections[i].center[1] - gt.distorted_center[1]);
        if (cd < best_d) { best_d = cd; best_i = static_cast<int>(i); }
      }
      if (best_i >= 0) {
        used[static_cast<size_t>(best_i)] = true;
        ++out_tp;
        matched.push_back({gi, static_cast<size_t>(best_i)});
        const auto& d = res.detections[static_cast<size_t>(best_i)];
        if (!d.has_corner_cov) {
          out_all_cov_spd = false;
        } else {
          for (int k = 0; k < 4; ++k) {
            const auto& c = d.corner_cov[static_cast<size_t>(k)];
            if (!(c[0] > 0.0f && c[2] > 0.0f && (c[0] * c[2] - c[1] * c[1]) > 0.0f)) {
              out_all_cov_spd = false;
            }
          }
        }
        for (int c = 0; c < 4; ++c) {
          const double dx = d.corners[static_cast<size_t>(c)][0] - gt.distorted_corners[static_cast<size_t>(c)][0];
          const double dy = d.corners[static_cast<size_t>(c)][1] - gt.distorted_corners[static_cast<size_t>(c)][1];
          sq += dx * dx + dy * dy;
        }
      }
    }
    out_rms = (out_tp > 0) ? std::sqrt(sq / (4.0 * out_tp)) : 0.0;
#ifdef REALWORLD_WITH_POSE
    if (out_pose_t_cm && out_pose_r_deg && out_pose_flips && !matched.empty()) {
      const auto cm = to_pose_camera_model(sc.camera);
      double sq_t = 0.0, sq_r = 0.0;
      int flips = 0, cnt = 0;
      for (const auto& [gi, di] : matched) {
        const auto& gt = sc.ground_truth[gi];
        const auto obs = gpu_apriltags::TagObservation::from_detection(res.detections[di], gt.tag_size_m, 0.5);
        const auto pose = gpu_apriltags::solve_single_tag(obs, cm);
        if (!pose.valid) continue;
        const auto T_gt = to_pose_se3(gt.T_cam_tag);
        const double t_cm = gpu_apriltags::vec3_norm(gpu_apriltags::vec3_sub(pose.pose.t, T_gt.t)) * 100.0;
        const double r_deg = gpu_apriltags::vec3_norm(
            gpu_apriltags::log_so3(gpu_apriltags::mat3_mul(gpu_apriltags::mat3_transpose(T_gt.R), pose.pose.R))) *
            realworld::kRadToDeg;
        if (r_deg > 25.0) ++flips;
        sq_t += t_cm * t_cm;
        sq_r += r_deg * r_deg;
        ++cnt;
      }
      *out_pose_t_cm = (cnt > 0) ? std::sqrt(sq_t / cnt) : 0.0;
      *out_pose_r_deg = (cnt > 0) ? std::sqrt(sq_r / cnt) : 0.0;
      *out_pose_flips = flips;
    }
#else
    (void)out_pose_t_cm; (void)out_pose_r_deg; (void)out_pose_flips;
#endif
  };

  auto find_scene = [&](const std::string& name) -> const realworld::RealWorldScene* {
    for (const auto& sc : scenes) {
      if (sc.name == name) return &sc;
    }
    return nullptr;
  };

  // 11a. Kannala-Brandt 150 deg fisheye dramatic RMS reduction
  for (const std::string& kb_name : {"distort_kb150_fisheye_tag36h11", "distort_kb150_1080p_edges"}) {
    if (const auto* sc = find_scene(kb_name)) {
      int tp0 = 0, tp1 = 0;
      double rms0 = 0.0, rms1 = 0.0;
      bool cov0 = false, cov1 = false;
      eval_scene(*sc, false, tp0, rms0, cov0);
      eval_scene(*sc, true, tp1, rms1, cov1);
      std::ostringstream oss;
      oss << "TP=" << tp1 << "/" << sc->ground_truth.size()
          << ", Stage5=" << std::fixed << std::setprecision(3) << rms0
          << "px -> Stage6.5=" << rms1 << "px (" << std::setprecision(1) << (rms0 / std::max(rms1, 1e-6))
          << "x), cov_spd=" << (cov1 ? "yes" : "no");
      check(tp1 == static_cast<int>(sc->ground_truth.size()) && rms1 < 0.15 && rms1 < rms0 * 0.25 && cov1,
            "Stage 6.5 Kannala-Brandt 150 deg fisheye: " + kb_name, oss.str());
    }
  }

  // 11b. Brown-Conrady 120 deg wide-angle improvement
  if (const auto* sc = find_scene("distort_bc120_corners_tag36h11")) {
    int tp0 = 0, tp1 = 0;
    double rms0 = 0.0, rms1 = 0.0;
    bool cov0 = false, cov1 = false;
    eval_scene(*sc, false, tp0, rms0, cov0);
    eval_scene(*sc, true, tp1, rms1, cov1);
    std::ostringstream oss;
    oss << "Stage5=" << std::fixed << std::setprecision(3) << rms0
        << "px -> Stage6.5=" << rms1 << "px, cov_spd=" << (cov1 ? "yes" : "no");
    check(tp1 == static_cast<int>(sc->ground_truth.size()) && rms1 < rms0 && rms1 < 0.06 && cov1,
          "Stage 6.5 Brown-Conrady 120 deg improvement", oss.str());
  }

  // 11c. 10% edge occlusion & 14 px motion blur dramatic improvement
  if (const auto* sc = find_scene("occlude_10pct_edge_and_2bit")) {
    int tp0 = 0, tp1 = 0;
    double rms0 = 0.0, rms1 = 0.0;
    bool cov0 = false, cov1 = false;
    eval_scene(*sc, false, tp0, rms0, cov0);
    eval_scene(*sc, true, tp1, rms1, cov1);
    std::ostringstream oss;
    oss << "Stage5=" << std::fixed << std::setprecision(3) << rms0
        << "px -> Stage6.5=" << rms1 << "px (" << std::setprecision(1) << (rms0 / std::max(rms1, 1e-6)) << "x)";
    check(tp1 == 2 && rms1 < 0.10 && rms1 < rms0 * 0.20,
          "Stage 6.5 partial occlusion recovery (occlude_10pct_edge_and_2bit)", oss.str());
  }
  if (const auto* sc = find_scene("motion_blur_14px")) {
    int tp0 = 0, tp1 = 0;
    double rms0 = 0.0, rms1 = 0.0;
    bool cov0 = false, cov1 = false;
    eval_scene(*sc, false, tp0, rms0, cov0);
    eval_scene(*sc, true, tp1, rms1, cov1);
    std::ostringstream oss;
    oss << "TP=" << tp1 << "/" << sc->ground_truth.size()
        << ", Stage5=" << std::fixed << std::setprecision(3) << rms0
        << "px -> Stage6.5=" << rms1 << "px";
    check(tp1 >= tp0 && rms1 < rms0 * 0.65,
          "Stage 6.5 heavy motion blur improvement (motion_blur_14px)", oss.str());
  }

  // 11d. 65 deg oblique tilt & small/distant 1-8 m pose accuracy
  if (const auto* sc = find_scene("frc_1080p_tilt_0to65deg")) {
    int tp0 = 0, tp1 = 0;
    double rms0 = 0.0, rms1 = 0.0;
    bool cov0 = false, cov1 = false;
    eval_scene(*sc, false, tp0, rms0, cov0);
    eval_scene(*sc, true, tp1, rms1, cov1);
    std::ostringstream oss;
    oss << "TP=" << tp1 << "/" << sc->ground_truth.size()
        << ", Stage5=" << std::fixed << std::setprecision(3) << rms0
        << "px -> Stage6.5=" << rms1 << "px";
    check(tp1 == static_cast<int>(sc->ground_truth.size()) && rms1 <= rms0 + 0.01 && rms1 < 0.10,
          "Stage 6.5 65 deg oblique tilt accuracy", oss.str());
  }
  if (const auto* sc = find_scene("frc_720p_small_12to24px")) {
    int tp0 = 0, tp1 = 0, fl0 = 0, fl1 = 0;
    double rms0 = 0.0, rms1 = 0.0, pt0 = 0.0, pr0 = 0.0, pt1 = 0.0, pr1 = 0.0;
    bool cov0 = false, cov1 = false;
    eval_scene(*sc, false, tp0, rms0, cov0, &pt0, &pr0, &fl0);
    eval_scene(*sc, true, tp1, rms1, cov1, &pt1, &pr1, &fl1);
    std::ostringstream oss;
    oss << "Stage5=" << std::fixed << std::setprecision(3) << rms0 << "px (flips=" << fl0 << ", t="
        << std::setprecision(2) << pt0 << "cm) -> Stage6.5=" << std::setprecision(3) << rms1
        << "px (flips=" << fl1 << ", t=" << std::setprecision(2) << pt1 << "cm)";
    check(tp1 == static_cast<int>(sc->ground_truth.size()) && rms1 < rms0 && fl1 == 0,
          "Stage 6.5 small 12-24 px tags accuracy & zero pose flips", oss.str());
  }
  if (const auto* sc = find_scene("frc_1080p_dist_80dm")) {
    int tp0 = 0, tp1 = 0, fl0 = 0, fl1 = 0;
    double rms0 = 0.0, rms1 = 0.0, pt0 = 0.0, pr0 = 0.0, pt1 = 0.0, pr1 = 0.0;
    bool cov0 = false, cov1 = false;
    eval_scene(*sc, false, tp0, rms0, cov0, &pt0, &pr0, &fl0);
    eval_scene(*sc, true, tp1, rms1, cov1, &pt1, &pr1, &fl1);
    std::ostringstream oss;
    oss << "Stage5=" << std::fixed << std::setprecision(3) << rms0 << "px (t="
        << std::setprecision(2) << pt0 << "cm) -> Stage6.5=" << std::setprecision(3) << rms1
        << "px (t=" << std::setprecision(2) << pt1 << "cm)";
    check(tp1 == static_cast<int>(sc->ground_truth.size()) && rms1 <= rms0 + 0.01 && pt1 <= pt0 + 0.25,
          "Stage 6.5 8 m distant tag pose accuracy", oss.str());
  }

  // 11e. Single-CB 4-camera detect_batch() bit-exact parity with per-camera CameraIntrinsics
  {
    auto rigs4 = realworld::generate_multi_camera_rig_suite(6000);
    const auto& rig = rigs4.back();  // rig_4cam_noncoplanar_field
    gpu_apriltags::DetectorConfig bcfg;
    bcfg.families = {gpu_apriltags::TagFamilyId::Tag36h11};
    bcfg.refine_photometric_interior = true;
    gpu_apriltags::GpuAprilTagDetector bdet(bcfg);

    std::vector<gpu_apriltags::ImageView> views;
    std::vector<gpu_apriltags::CameraIntrinsics> intrs;
    std::vector<gpu_apriltags::DetectionResult> singles;
    for (size_t c = 0; c < rig.camera_scenes.size(); ++c) {
      const auto& cs = rig.camera_scenes[c];
      views.push_back({cs.image.data(), static_cast<uint32_t>(cs.camera.width),
                       static_cast<uint32_t>(cs.camera.height), static_cast<uint32_t>(cs.camera.width)});
      const auto cam_i = to_detector_intrinsics(cs.camera);
      intrs.push_back(cam_i);

      gpu_apriltags::DetectorConfig scfg = bcfg;
      scfg.camera = cam_i;
      gpu_apriltags::GpuAprilTagDetector sdet(scfg);
      singles.push_back(sdet.detect(views.back()));
    }
    auto sort_dets = [](std::vector<gpu_apriltags::TagDetection> v) {
      std::sort(v.begin(), v.end(), [](const auto& x, const auto& y) {
        if (x.family != y.family) return static_cast<uint32_t>(x.family) < static_cast<uint32_t>(y.family);
        if (x.id != y.id) return x.id < y.id;
        if (x.center[0] != y.center[0]) return x.center[0] < y.center[0];
        return x.center[1] < y.center[1];
      });
      return v;
    };
    const auto batch_res = bdet.detect_batch(views, intrs);
    bool exact_ok = (batch_res.size() == singles.size());
    double max_diff = 0.0;
    size_t total_dets = 0;
    for (size_t c = 0; c < singles.size() && exact_ok; ++c) {
      const auto sa = sort_dets(batch_res[c].detections);
      const auto sb = sort_dets(singles[c].detections);
      total_dets += sa.size();
      if (sa.size() != sb.size()) {
        exact_ok = false;
        break;
      }
      for (size_t i = 0; i < sb.size(); ++i) {
        const auto& a = sa[i];
        const auto& b = sb[i];
        if (a.id != b.id || a.family != b.family || a.rotation != b.rotation) {
          exact_ok = false;
          break;
        }
        for (int k = 0; k < 4; ++k) {
          max_diff = std::max(max_diff,
                              static_cast<double>(std::hypot(a.corners[k][0] - b.corners[k][0],
                                                             a.corners[k][1] - b.corners[k][1])));
        }
      }
    }
    std::ostringstream oss;
    oss << "cams=" << batch_res.size() << ", total_dets=" << total_dets
        << ", max_corner_diff=" << std::fixed << std::setprecision(6) << max_diff << " px";
    check(exact_ok && max_diff == 0.0 && total_dets == 11u,
          "Single-CB 4-camera detect_batch() bit-exact parity (with Stage 6.5)", oss.str());
  }
}
#endif

}  // namespace

int main() {
  std::cout << "=== Real-World AprilTag Stress Scene Generator & Verification Suite ===\n";
#ifdef REALWORLD_STANDALONE
  std::cout << "Mode: REALWORLD_STANDALONE (self-test of scene generator & ground truth)\n";
#elif defined(REALWORLD_WITH_POSE)
  std::cout << "Mode: FULL GPU DETECTOR + POSE ENGINE E2E\n";
#else
  std::cout << "Mode: FULL GPU DETECTOR INTEGRATION\n";
#endif

  test_camera_models();
  test_tag_families_and_contrast();
  test_scenario_wide_angle_distortion();
  test_scenario_partial_occlusion();
  test_scenario_blur_noise_exposure();
  test_scenario_rolling_shutter();
  test_scenario_small_distant_ambiguity();
  test_scenario_multi_camera_rig();

#ifndef REALWORLD_STANDALONE
  run_gpu_detector_stress_suite();
#endif

  std::cout << "\n====================================================================\n";
  std::cout << "Summary: " << g_passed << " passed, " << g_failed << " failed.\n";
  return (g_failed == 0) ? 0 : 1;
}
