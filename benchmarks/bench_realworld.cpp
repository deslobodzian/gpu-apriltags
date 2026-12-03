// ============================================================================
// bench_realworld.cpp
// Comprehensive Real-World AprilTag Benchmark & Accuracy Sweep Harness.
//
// Evaluates recall, false positives, wrong IDs, subpixel corner RMS, latency
// (median / P95 / FPS), optional 6-DoF pose accuracy & flip rates, and 4-camera
// batched async rig throughput across all 6 real-world stress categories:
//   1. Wide-Angle Lens Distortion (Brown-Conrady 120 deg + Kannala-Brandt 150 deg)
//   2. Partial Occlusion (10%, 20%, 30%, 40% + 2-bit / 3-bit contiguous payload)
//   3. Motion Blur (2-14 px), Defocus Blur (sigma 0.5-3.0), Noise & Clipped Exposure
//   4. Rolling-Shutter Skew (300-600 deg/s, 8-15 ms readout)
//   5. Small / Distant Tags (1-8 m, 12-24 px, 0-65 deg tilt) & Empty Distractors
//   6. Multi-Tag Coplanar/Non-Coplanar & 4-Camera Batched Async Rig Workload
//
// Build modes:
//   1. Standalone catalog / dry-run check (zero link deps):
//      clang++ -std=c++20 -O3 -Wall -Wextra -Wpedantic -DREALWORLD_STANDALONE \
//        -Itests benchmarks/bench_realworld.cpp -o build_realworld/bench_realworld_dryrun
//
//   2. Full GPU Metal real-world benchmark:
//      clang++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Wpedantic \
//        -Iinclude -Itests benchmarks/bench_realworld.cpp build/libgpu_apriltags.a \
//        -framework Metal -framework Foundation -o build_realworld/bench_realworld
//
//   3. Full GPU Metal + FP64 Pose Engine benchmark (add -DREALWORLD_WITH_POSE):
//      clang++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Wpedantic -DREALWORLD_WITH_POSE \
//        -Iinclude -Itests benchmarks/bench_realworld.cpp src/pose_estimator.cpp \
//        build/libgpu_apriltags.a -framework Metal -framework Foundation \
//        -o build_realworld/bench_realworld_pose
//
// Usage:
//   ./bench_realworld [--iters N] [--warmup W] [--csv path/to/out.csv] [--ab-distortion] [--ab-photometric]
// ============================================================================

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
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

using Clock = std::chrono::steady_clock;

struct BenchOptions {
  int warmup_iters = 5;
  int timed_iters = 25;
  bool ab_distortion = false;   // Compare uncalibrated vs calibrated Stage 5/6 on distorted scenes
  bool ab_photometric = false;  // Compare Stage 5 vs Stage 6.5 photometric interior-edge refinement
  std::string csv_path;
};

struct TimingSummary {
  double median_ms = 0.0;
  double p95_ms = 0.0;
  double mean_ms = 0.0;
  double min_ms = 0.0;
  double max_ms = 0.0;
  double fps_median = 0.0;
};

#ifndef REALWORLD_STANDALONE
TimingSummary summarize_ms(std::vector<double> samples) {
  TimingSummary s{};
  if (samples.empty()) return s;
  std::sort(samples.begin(), samples.end());
  const size_t n = samples.size();
  s.min_ms = samples.front();
  s.max_ms = samples.back();
  s.median_ms = (n % 2 == 1) ? samples[n / 2] : 0.5 * (samples[n / 2 - 1] + samples[n / 2]);
  const double pos = 0.95 * static_cast<double>(n - 1);
  const size_t lo = static_cast<size_t>(std::floor(pos));
  const size_t hi = std::min(n - 1, lo + 1);
  s.p95_ms = samples[lo] * (1.0 - (pos - lo)) + samples[hi] * (pos - lo);
  s.mean_ms = std::accumulate(samples.begin(), samples.end(), 0.0) / static_cast<double>(n);
  s.fps_median = (s.median_ms > 0.0) ? (1000.0 / s.median_ms) : 0.0;
  return s;
}

struct EvalDetection {
  uint32_t family = 0;
  int id = -1;
  int hamming = 0;
  float decision_margin = 0.0f;
  std::array<double, 2> center{};
  std::array<std::array<double, 2>, 4> corners{};
  std::array<std::array<double, 3>, 4> corner_cov{};
  bool has_corner_cov = false;
};

struct ScenarioRow {
  std::string backend;
  std::string category;
  std::string scene_name;
  int width = 0;
  int height = 0;
  int gt_count = 0;
  int det_count = 0;
  int tp = 0;
  int fp = 0;
  int wrong_id = 0;
  double recall = 1.0;
  double rms_corner_px = 0.0;
  double max_corner_px = 0.0;
  double mean_margin = 0.0;
  TimingSummary timing{};
  // Optional pose telemetry (populated when REALWORLD_WITH_POSE is enabled)
  bool has_pose = false;
  double pose_trans_rms_cm = 0.0;
  double pose_rot_rms_deg = 0.0;
  int pose_flips = 0;
  double pose_solve_us = 0.0;
};

void match_detections_to_gt(
    const std::vector<realworld::RealWorldGroundTruthTag>& gt,
    const std::vector<EvalDetection>& dets,
    ScenarioRow& row,
    std::vector<std::pair<size_t, size_t>>* matched_pairs_out = nullptr) {
  row.gt_count = static_cast<int>(gt.size());
  row.det_count = static_cast<int>(dets.size());

  std::vector<bool> gt_used(gt.size(), false);
  std::vector<bool> det_used(dets.size(), false);

  struct Cand {
    size_t g;
    size_t d;
    double dist;
    bool id_match;
  };
  std::vector<Cand> cands;
  for (size_t g = 0; g < gt.size(); ++g) {
    const double max_d = std::max(14.0, 0.45 * gt[g].apparent_size_px);
    for (size_t d = 0; d < dets.size(); ++d) {
      const double cd = std::hypot(dets[d].center[0] - gt[g].distorted_center[0],
                                   dets[d].center[1] - gt[g].distorted_center[1]);
      if (cd <= max_d) {
        const bool ok_id = (dets[d].id == gt[g].id &&
                            dets[d].family == static_cast<uint32_t>(gt[g].family));
        cands.push_back({g, d, cd, ok_id});
      }
    }
  }
  // Prefer exact ID matches first, then nearest center distance
  std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
    if (a.id_match != b.id_match) return a.id_match > b.id_match;
    return a.dist < b.dist;
  });

  double sum_sq = 0.0;
  double max_err = 0.0;
  double sum_margin = 0.0;
  for (const auto& c : cands) {
    if (gt_used[c.g] || det_used[c.d]) continue;
    gt_used[c.g] = true;
    det_used[c.d] = true;
    if (c.id_match) {
      ++row.tp;
      if (matched_pairs_out) matched_pairs_out->push_back({c.g, c.d});
      for (int k = 0; k < 4; ++k) {
        const double dx = dets[c.d].corners[static_cast<size_t>(k)][0] -
                          gt[c.g].distorted_corners[static_cast<size_t>(k)][0];
        const double dy = dets[c.d].corners[static_cast<size_t>(k)][1] -
                          gt[c.g].distorted_corners[static_cast<size_t>(k)][1];
        const double e = std::hypot(dx, dy);
        sum_sq += e * e;
        max_err = std::max(max_err, e);
      }
      sum_margin += dets[c.d].decision_margin;
    } else {
      ++row.wrong_id;
    }
  }

  row.fp = row.det_count - row.tp;
  row.recall = (row.gt_count > 0) ? (static_cast<double>(row.tp) / row.gt_count) : 1.0;
  if (row.tp > 0) {
    row.rms_corner_px = std::sqrt(sum_sq / (4.0 * row.tp));
    row.max_corner_px = max_err;
    row.mean_margin = sum_margin / row.tp;
  }
}

void print_markdown_summary(const std::vector<ScenarioRow>& rows) {
  std::cout << "\n### Per-Scenario Real-World Stress Results\n\n";
  std::cout << "| Backend | Category | Scene | Res | TP/GT | FP | WrongID | Recall | RMS Corner (px) | Max Corner (px) | Med (ms) | P95 (ms) | FPS |";
  const bool any_pose = std::any_of(rows.begin(), rows.end(), [](const ScenarioRow& r) { return r.has_pose; });
  if (any_pose) {
    std::cout << " Pose Trans (cm) | Pose Rot (deg) | Flips | Pose (µs) |";
  }
  std::cout << "\n";
  std::cout << "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|";
  if (any_pose) std::cout << "---:|---:|---:|---:|";
  std::cout << "\n";

  std::cout << std::fixed;
  for (const auto& r : rows) {
    std::cout << "| " << r.backend
              << " | " << r.category
              << " | " << r.scene_name
              << " | " << r.width << "x" << r.height
              << " | " << r.tp << "/" << r.gt_count
              << " | " << r.fp
              << " | " << r.wrong_id
              << " | " << std::setprecision(1) << (r.recall * 100.0) << "%"
              << " | ";
    if (r.tp > 0) {
      std::cout << std::setprecision(3) << r.rms_corner_px << " | " << r.max_corner_px;
    } else {
      std::cout << "— | —";
    }
    std::cout << " | " << std::setprecision(2) << r.timing.median_ms
              << " | " << r.timing.p95_ms
              << " | " << std::setprecision(1) << r.timing.fps_median << " |";
    if (any_pose) {
      if (r.has_pose) {
        std::cout << " " << std::setprecision(2) << r.pose_trans_rms_cm
                  << " | " << std::setprecision(2) << r.pose_rot_rms_deg
                  << " | " << r.pose_flips
                  << " | " << std::setprecision(1) << r.pose_solve_us << " |";
      } else {
        std::cout << " — | — | — | — |";
      }
    }
    std::cout << "\n";
  }

  // Category rollup
  struct CatAgg {
    int scenes = 0;
    int gt = 0;
    int tp = 0;
    int fp = 0;
    int wrong_id = 0;
    double weighted_sq_rms = 0.0;
    double sum_med_ms = 0.0;
  };
  std::map<std::pair<std::string, std::string>, CatAgg> aggs;
  for (const auto& r : rows) {
    auto& a = aggs[{r.backend, r.category}];
    a.scenes++;
    a.gt += r.gt_count;
    a.tp += r.tp;
    a.fp += r.fp;
    a.wrong_id += r.wrong_id;
    a.weighted_sq_rms += r.rms_corner_px * r.rms_corner_px * static_cast<double>(r.tp);
    a.sum_med_ms += r.timing.median_ms;
  }

  std::cout << "\n### Category Rollup\n\n";
  std::cout << "| Backend | Category | Scenes | TP/GT | FP | WrongID | Recall | RMS Corner (px) | Mean Median (ms) |\n";
  std::cout << "|---|---|---:|---:|---:|---:|---:|---:|---:|\n";
  for (const auto& [key, a] : aggs) {
    const double rec = (a.gt > 0) ? (100.0 * a.tp / a.gt) : 100.0;
    const double rms = (a.tp > 0) ? std::sqrt(a.weighted_sq_rms / a.tp) : 0.0;
    const double avg_ms = (a.scenes > 0) ? (a.sum_med_ms / a.scenes) : 0.0;
    std::cout << "| " << key.first
              << " | " << key.second
              << " | " << a.scenes
              << " | " << a.tp << "/" << a.gt
              << " | " << a.fp
              << " | " << a.wrong_id
              << " | " << std::setprecision(1) << rec << "%"
              << " | " << std::setprecision(3) << rms
              << " | " << std::setprecision(2) << avg_ms << " |\n";
  }
}

void write_csv_results(const std::string& path, const std::vector<ScenarioRow>& rows) {
  std::ofstream ofs(path);
  if (!ofs) {
    std::cerr << "Error: could not write CSV to " << path << "\n";
    return;
  }
  ofs << "backend,category,scene_name,width,height,gt,det,tp,fp,wrong_id,recall,"
         "rms_corner_px,max_corner_px,mean_margin,median_ms,p95_ms,mean_ms,fps_median,"
         "pose_trans_rms_cm,pose_rot_rms_deg,pose_flips,pose_solve_us\n";
  ofs << std::fixed;
  for (const auto& r : rows) {
    ofs << r.backend << ","
        << r.category << ","
        << r.scene_name << ","
        << r.width << ","
        << r.height << ","
        << r.gt_count << ","
        << r.det_count << ","
        << r.tp << ","
        << r.fp << ","
        << r.wrong_id << ","
        << std::setprecision(4) << r.recall << ","
        << r.rms_corner_px << ","
        << r.max_corner_px << ","
        << std::setprecision(2) << r.mean_margin << ","
        << std::setprecision(4) << r.timing.median_ms << ","
        << r.timing.p95_ms << ","
        << r.timing.mean_ms << ","
        << std::setprecision(2) << r.timing.fps_median << ","
        << std::setprecision(3) << r.pose_trans_rms_cm << ","
        << r.pose_rot_rms_deg << ","
        << r.pose_flips << ","
        << std::setprecision(2) << r.pose_solve_us << "\n";
  }
  std::cout << "\nWrote CSV benchmark report to: " << path << "\n";
}
#endif  // !REALWORLD_STANDALONE

#ifndef REALWORLD_STANDALONE

gpu_apriltags::CameraIntrinsics to_gpu_intrinsics(const realworld::CameraIntrinsics& c) {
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

std::vector<EvalDetection> convert_gpu_dets(const std::vector<gpu_apriltags::TagDetection>& src) {
  std::vector<EvalDetection> out;
  out.reserve(src.size());
  for (const auto& d : src) {
    EvalDetection e;
    e.family = static_cast<uint32_t>(d.family);
    e.id = d.id;
    e.hamming = d.hamming;
    e.decision_margin = d.decision_margin;
    e.center = {d.center[0], d.center[1]};
    for (size_t k = 0; k < 4; ++k) {
      e.corners[k] = {d.corners[k][0], d.corners[k][1]};
      e.corner_cov[k] = {d.corner_cov[k][0], d.corner_cov[k][1], d.corner_cov[k][2]};
    }
    e.has_corner_cov = d.has_corner_cov;
    out.push_back(e);
  }
  return out;
}

#ifdef REALWORLD_WITH_POSE
gpu_apriltags::CameraModel to_pose_camera(const realworld::CameraIntrinsics& c) {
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

gpu_apriltags::SE3 to_pose_se3(const realworld::SE3& T) {
  gpu_apriltags::SE3 out;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      out.R[static_cast<size_t>(i * 3 + j)] = T.R.m[i][j];
  out.t = {T.t.x, T.t.y, T.t.z};
  return out;
}
#endif

ScenarioRow benchmark_gpu_single_scene(
    const realworld::RealWorldScene& sc,
    const BenchOptions& opts,
    bool pass_camera_calibration,
    bool enable_photometric,
    const std::string& backend_label) {
  gpu_apriltags::DetectorConfig cfg;
  cfg.families = {
      gpu_apriltags::TagFamilyId::Tag36h11,
      gpu_apriltags::TagFamilyId::Tag25h9,
      gpu_apriltags::TagFamilyId::TagStandard41h12,
  };
  cfg.quad_decimate = 1.0f;
  cfg.max_hamming = 2;
  cfg.allow_contiguous_3bit = true;
  cfg.refine_photometric_interior = enable_photometric;
  if (pass_camera_calibration) {
    cfg.camera = to_gpu_intrinsics(sc.camera);
  }

  gpu_apriltags::GpuAprilTagDetector det(cfg);
  det.warmup(static_cast<uint32_t>(sc.camera.width), static_cast<uint32_t>(sc.camera.height));

  // Copy image into unified-memory SharedImageBuffer once for zero-copy benchmarking
  auto shared = det.allocate_shared_image(
      static_cast<uint32_t>(sc.camera.width), static_cast<uint32_t>(sc.camera.height));
  for (int y = 0; y < sc.camera.height; ++y) {
    std::memcpy(shared.data() + static_cast<size_t>(y) * shared.stride(),
                sc.image.data() + static_cast<size_t>(y) * sc.camera.width,
                static_cast<size_t>(sc.camera.width));
  }

  gpu_apriltags::DetectionResult last_res;
  for (int i = 0; i < opts.warmup_iters; ++i) {
    last_res = det.detect(shared);
  }

  std::vector<double> samples_ms;
  samples_ms.reserve(static_cast<size_t>(opts.timed_iters));
  for (int i = 0; i < opts.timed_iters; ++i) {
    const auto t0 = Clock::now();
    last_res = det.detect(shared);
    const auto t1 = Clock::now();
    samples_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }

  ScenarioRow row;
  row.backend = backend_label;
  row.category = realworld::scenario_category_name(sc.category);
  row.scene_name = sc.name;
  row.width = sc.camera.width;
  row.height = sc.camera.height;
  row.timing = summarize_ms(std::move(samples_ms));

  auto eval_dets = convert_gpu_dets(last_res.detections);
  std::vector<std::pair<size_t, size_t>> matched;
  match_detections_to_gt(sc.ground_truth, eval_dets, row, &matched);

#ifdef REALWORLD_WITH_POSE
  if (!matched.empty()) {
    const auto cam_model = to_pose_camera(sc.camera);
    gpu_apriltags::SingleTagPoseOptions popts;
    if (sc.rolling_shutter.enabled) {
      popts.rolling_shutter.active = true;
      popts.rolling_shutter.omega_cam = {
          sc.rolling_shutter.omega_cam_rad_s.x,
          sc.rolling_shutter.omega_cam_rad_s.y,
          sc.rolling_shutter.omega_cam_rad_s.z,
      };
      popts.rolling_shutter.vel_cam = {
          sc.rolling_shutter.vel_cam_m_s.x,
          sc.rolling_shutter.vel_cam_m_s.y,
          sc.rolling_shutter.vel_cam_m_s.z,
      };
    }

    double sq_t_cm = 0.0;
    double sq_r_deg = 0.0;
    double total_pose_us = 0.0;
    int valid_poses = 0;
    int flips = 0;

    for (const auto& [gi, di] : matched) {
      const auto& gt = sc.ground_truth[gi];
      const auto& d = last_res.detections[di];
      auto obs = gpu_apriltags::TagObservation::from_detection(d, gt.tag_size_m, 0.5);
      const auto pt0 = Clock::now();
      const auto pose = gpu_apriltags::solve_single_tag(obs, cam_model, popts);
      const auto pt1 = Clock::now();
      total_pose_us += std::chrono::duration<double, std::micro>(pt1 - pt0).count();
      if (!pose.valid) continue;

      const auto T_gt = to_pose_se3(gt.T_cam_tag);
      const double t_err_cm = gpu_apriltags::vec3_norm(gpu_apriltags::vec3_sub(pose.pose.t, T_gt.t)) * 100.0;
      const double r_err_deg = gpu_apriltags::vec3_norm(
          gpu_apriltags::log_so3(gpu_apriltags::mat3_mul(gpu_apriltags::mat3_transpose(T_gt.R), pose.pose.R))) *
          realworld::kRadToDeg;
      if (r_err_deg > 25.0) ++flips;
      sq_t_cm += t_err_cm * t_err_cm;
      sq_r_deg += r_err_deg * r_err_deg;
      ++valid_poses;
    }

    if (valid_poses > 0) {
      row.has_pose = true;
      row.pose_trans_rms_cm = std::sqrt(sq_t_cm / valid_poses);
      row.pose_rot_rms_deg = std::sqrt(sq_r_deg / valid_poses);
      row.pose_flips = flips;
      row.pose_solve_us = total_pose_us / valid_poses;
    }
  }
#endif

  return row;
}

// Benchmark 4-camera synchronous rig workload (sequential vs async pipelined!)
void benchmark_4cam_rig_workload(
    const realworld::MultiCameraRigFrame& rig,
    const BenchOptions& opts,
    std::vector<ScenarioRow>& rows_out) {
  if (rig.camera_scenes.empty()) return;
  const int W = rig.camera_scenes[0].camera.width;
  const int H = rig.camera_scenes[0].camera.height;
  const size_t n_cams = rig.camera_scenes.size();

  gpu_apriltags::DetectorConfig cfg;
  cfg.families = {gpu_apriltags::TagFamilyId::Tag36h11};
  cfg.quad_decimate = 1.0f;
  cfg.inflight_frames = 3;
  cfg.camera = to_gpu_intrinsics(rig.camera_scenes[0].camera);

  gpu_apriltags::GpuAprilTagDetector det(cfg);
  det.warmup(static_cast<uint32_t>(W), static_cast<uint32_t>(H));

  std::vector<gpu_apriltags::SharedImageBuffer> shared_cams;
  shared_cams.reserve(n_cams);
  for (size_t c = 0; c < n_cams; ++c) {
    auto buf = det.allocate_shared_image(static_cast<uint32_t>(W), static_cast<uint32_t>(H));
    for (int y = 0; y < H; ++y) {
      std::memcpy(buf.data() + static_cast<size_t>(y) * buf.stride(),
                  rig.camera_scenes[c].image.data() + static_cast<size_t>(y) * W,
                  static_cast<size_t>(W));
    }
    shared_cams.push_back(std::move(buf));
  }

  // Pipelined async batch across all N cameras (up to 3 in flight concurrently)
  auto run_rig_once_async = [&](std::vector<gpu_apriltags::DetectionResult>& out) {
    out.resize(n_cams);
    std::vector<gpu_apriltags::AsyncTicket> tickets;
    tickets.reserve(n_cams);
    size_t next_wait = 0;
    for (size_t c = 0; c < n_cams; ++c) {
      if (tickets.size() - next_wait >= cfg.inflight_frames) {
        out[next_wait] = tickets[next_wait].wait();
        ++next_wait;
      }
      tickets.push_back(det.detect_async(shared_cams[c]));
    }
    while (next_wait < n_cams) {
      out[next_wait] = tickets[next_wait].wait();
      ++next_wait;
    }
  };

  std::vector<gpu_apriltags::DetectionResult> rig_res;
  for (int i = 0; i < opts.warmup_iters; ++i) {
    run_rig_once_async(rig_res);
  }

  std::vector<double> rig_ms;
  rig_ms.reserve(static_cast<size_t>(opts.timed_iters));
  for (int i = 0; i < opts.timed_iters; ++i) {
    const auto t0 = Clock::now();
    run_rig_once_async(rig_res);
    const auto t1 = Clock::now();
    rig_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }

  // Aggregate accuracy across all cameras in the rig
  ScenarioRow row;
  row.backend = "metal_gpu_async_" + std::to_string(n_cams) + "cam";
  row.category = "multi_cam_batched";
  row.scene_name = rig.name;
  row.width = W;
  row.height = H;
  row.timing = summarize_ms(std::move(rig_ms));

  double total_sq = 0.0;
  for (size_t c = 0; c < n_cams; ++c) {
    ScenarioRow cam_r;
    auto eval_dets = convert_gpu_dets(rig_res[c].detections);
    match_detections_to_gt(rig.camera_scenes[c].ground_truth, eval_dets, cam_r);
    row.gt_count += cam_r.gt_count;
    row.det_count += cam_r.det_count;
    row.tp += cam_r.tp;
    row.fp += cam_r.fp;
    row.wrong_id += cam_r.wrong_id;
    total_sq += cam_r.rms_corner_px * cam_r.rms_corner_px * 4.0 * cam_r.tp;
    row.max_corner_px = std::max(row.max_corner_px, cam_r.max_corner_px);
  }
  row.recall = (row.gt_count > 0) ? (static_cast<double>(row.tp) / row.gt_count) : 1.0;
  row.rms_corner_px = (row.tp > 0) ? std::sqrt(total_sq / (4.0 * row.tp)) : 0.0;

#ifdef REALWORLD_WITH_POSE
  gpu_apriltags::TagFieldLayout layout;
  for (const auto& e : rig.field_layout) {
    layout.add_tag(e.id, to_pose_se3(e.T_field_tag), e.tag_size_m);
  }
  gpu_apriltags::CameraRig pose_rig;
  std::vector<gpu_apriltags::TagObservation> all_obs;
  for (size_t c = 0; c < n_cams; ++c) {
    pose_rig.add_camera(static_cast<int32_t>(c),
                        to_pose_camera(rig.mounts[c].intrinsics),
                        to_pose_se3(rig.mounts[c].T_robot_cam));
    for (const auto& d : rig_res[c].detections) {
      all_obs.push_back(gpu_apriltags::TagObservation::from_detection(
          d, 0.1651, 0.5, 0.0, static_cast<int32_t>(c)));
    }
  }
  const auto pt0 = Clock::now();
  const auto pose = gpu_apriltags::solve_multi_camera(all_obs, layout, pose_rig);
  const auto pt1 = Clock::now();
  if (pose.valid) {
    const auto T_gt = to_pose_se3(rig.T_field_robot);
    row.has_pose = true;
    row.pose_trans_rms_cm = gpu_apriltags::vec3_norm(gpu_apriltags::vec3_sub(pose.pose.t, T_gt.t)) * 100.0;
    row.pose_rot_rms_deg = gpu_apriltags::vec3_norm(
        gpu_apriltags::log_so3(gpu_apriltags::mat3_mul(gpu_apriltags::mat3_transpose(T_gt.R), pose.pose.R))) *
        realworld::kRadToDeg;
    row.pose_flips = (row.pose_rot_rms_deg > 25.0) ? 1 : 0;
    row.pose_solve_us = std::chrono::duration<double, std::micro>(pt1 - pt0).count();
  }
#endif

  rows_out.push_back(row);

  // Single-CB multi-camera batch detection (`detect_batch`) with per-camera intrinsics
  auto run_batch_mode = [&](bool enable_photo, const std::string& label) {
    gpu_apriltags::DetectorConfig bcfg = cfg;
    bcfg.refine_photometric_interior = enable_photo;
    gpu_apriltags::GpuAprilTagDetector bdet(bcfg);
    bdet.warmup(static_cast<uint32_t>(W), static_cast<uint32_t>(H));

    std::vector<gpu_apriltags::SharedImageBuffer> bshared;
    bshared.reserve(n_cams);
    std::vector<const gpu_apriltags::SharedImageBuffer*> ptrs;
    ptrs.reserve(n_cams);
    std::vector<gpu_apriltags::CameraIntrinsics> cam_intrinsics;
    cam_intrinsics.reserve(n_cams);
    for (size_t c = 0; c < n_cams; ++c) {
      auto buf = bdet.allocate_shared_image(static_cast<uint32_t>(W), static_cast<uint32_t>(H));
      for (int y = 0; y < H; ++y) {
        std::memcpy(buf.data() + static_cast<size_t>(y) * buf.stride(),
                    rig.camera_scenes[c].image.data() + static_cast<size_t>(y) * W,
                    static_cast<size_t>(W));
      }
      bshared.push_back(std::move(buf));
      cam_intrinsics.push_back(to_gpu_intrinsics(rig.camera_scenes[c].camera));
    }
    for (size_t c = 0; c < n_cams; ++c) {
      ptrs.push_back(&bshared[c]);
    }

    std::vector<gpu_apriltags::DetectionResult> batch_res;
    for (int i = 0; i < opts.warmup_iters; ++i) {
      batch_res = bdet.detect_batch(ptrs, cam_intrinsics);
    }

    std::vector<double> batch_ms;
    batch_ms.reserve(static_cast<size_t>(opts.timed_iters));
    for (int i = 0; i < opts.timed_iters; ++i) {
      const auto t0 = Clock::now();
      batch_res = bdet.detect_batch(ptrs, cam_intrinsics);
      const auto t1 = Clock::now();
      batch_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }

    ScenarioRow brow;
    brow.backend = label;
    brow.category = "multi_cam_batched";
    brow.scene_name = rig.name;
    brow.width = W;
    brow.height = H;
    brow.timing = summarize_ms(std::move(batch_ms));

    double b_total_sq = 0.0;
    for (size_t c = 0; c < n_cams; ++c) {
      ScenarioRow cam_r;
      auto eval_dets = convert_gpu_dets(batch_res[c].detections);
      match_detections_to_gt(rig.camera_scenes[c].ground_truth, eval_dets, cam_r);
      brow.gt_count += cam_r.gt_count;
      brow.det_count += cam_r.det_count;
      brow.tp += cam_r.tp;
      brow.fp += cam_r.fp;
      brow.wrong_id += cam_r.wrong_id;
      b_total_sq += cam_r.rms_corner_px * cam_r.rms_corner_px * 4.0 * cam_r.tp;
      brow.max_corner_px = std::max(brow.max_corner_px, cam_r.max_corner_px);
    }
    brow.recall = (brow.gt_count > 0) ? (static_cast<double>(brow.tp) / brow.gt_count) : 1.0;
    brow.rms_corner_px = (brow.tp > 0) ? std::sqrt(b_total_sq / (4.0 * brow.tp)) : 0.0;

#ifdef REALWORLD_WITH_POSE
    gpu_apriltags::TagFieldLayout blayout;
    for (const auto& e : rig.field_layout) {
      blayout.add_tag(e.id, to_pose_se3(e.T_field_tag), e.tag_size_m);
    }
    gpu_apriltags::CameraRig bpose_rig;
    std::vector<gpu_apriltags::TagObservation> ball_obs;
    for (size_t c = 0; c < n_cams; ++c) {
      bpose_rig.add_camera(static_cast<int32_t>(c),
                           to_pose_camera(rig.mounts[c].intrinsics),
                           to_pose_se3(rig.mounts[c].T_robot_cam));
      for (const auto& d : batch_res[c].detections) {
        ball_obs.push_back(gpu_apriltags::TagObservation::from_detection(
            d, 0.1651, 0.5, 0.0, static_cast<int32_t>(c)));
      }
    }
    const auto bpt0 = Clock::now();
    const auto bpose = gpu_apriltags::solve_multi_camera(ball_obs, blayout, bpose_rig);
    const auto bpt1 = Clock::now();
    if (bpose.valid) {
      const auto T_gt = to_pose_se3(rig.T_field_robot);
      brow.has_pose = true;
      brow.pose_trans_rms_cm = gpu_apriltags::vec3_norm(gpu_apriltags::vec3_sub(bpose.pose.t, T_gt.t)) * 100.0;
      brow.pose_rot_rms_deg = gpu_apriltags::vec3_norm(
          gpu_apriltags::log_so3(gpu_apriltags::mat3_mul(gpu_apriltags::mat3_transpose(T_gt.R), bpose.pose.R))) *
          realworld::kRadToDeg;
      brow.pose_flips = (brow.pose_rot_rms_deg > 25.0) ? 1 : 0;
      brow.pose_solve_us = std::chrono::duration<double, std::micro>(bpt1 - bpt0).count();
    }
#endif
    rows_out.push_back(brow);
  };

  run_batch_mode(false, "metal_gpu_batch_" + std::to_string(n_cams) + "cam");
  if (opts.ab_photometric) {
    run_batch_mode(true, "metal_gpu_batch_photo_" + std::to_string(n_cams) + "cam");
  }
}

#endif  // !REALWORLD_STANDALONE

}  // namespace

int main(int argc, char** argv) {
  BenchOptions opts;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--iters" && i + 1 < argc) {
      opts.timed_iters = std::max(1, std::stoi(argv[++i]));
    } else if (arg == "--warmup" && i + 1 < argc) {
      opts.warmup_iters = std::max(0, std::stoi(argv[++i]));
    } else if (arg == "--csv" && i + 1 < argc) {
      opts.csv_path = argv[++i];
    } else if (arg == "--ab-distortion") {
      opts.ab_distortion = true;
    } else if (arg == "--ab-photometric") {
      opts.ab_photometric = true;
    } else if (arg == "--help" || arg == "-h") {
      std::cout << "Usage: bench_realworld [--iters N] [--warmup W] [--csv out.csv] [--ab-distortion] [--ab-photometric]\n";
      return 0;
    }
  }

  std::cout << "=== Real-World AprilTag Stress Benchmark Harness ===\n";
  const auto t_gen0 = Clock::now();
  auto scenes = realworld::generate_full_realworld_suite(20260101);
  auto rigs = realworld::generate_multi_camera_rig_suite(6000);
  const auto t_gen1 = Clock::now();
  const double gen_ms = std::chrono::duration<double, std::milli>(t_gen1 - t_gen0).count();

  int total_single_tags = 0;
  for (const auto& s : scenes) total_single_tags += static_cast<int>(s.ground_truth.size());
  int total_rig_cams = 0, total_rig_tags = 0;
  for (const auto& r : rigs) {
    total_rig_cams += static_cast<int>(r.camera_scenes.size());
    for (const auto& cs : r.camera_scenes) total_rig_tags += static_cast<int>(cs.ground_truth.size());
  }

  std::cout << "Generated " << scenes.size() << " single-camera stress scenes (" << total_single_tags
            << " GT tags) + " << rigs.size() << " multi-camera rigs (" << total_rig_cams
            << " camera views, " << total_rig_tags << " GT tags) in "
            << std::fixed << std::setprecision(1) << gen_ms << " ms.\n";

#ifdef REALWORLD_STANDALONE
  std::cout << "\nMode: REALWORLD_STANDALONE dry-run (catalog & ground-truth inspection)\n\n";
  std::cout << "| Category | Scene | Res | Distortion | Tags | Size Range (px) | Max Bow (px) | Max RS Shear (px) | Max Occ (%) |\n";
  std::cout << "|---|---|---|---|---:|---|---:|---:|---:|\n";
  for (const auto& sc : scenes) {
    double min_sz = 1e9, max_sz = 0.0, max_bow = 0.0, max_rs = 0.0, max_occ = 0.0;
    for (const auto& gt : sc.ground_truth) {
      min_sz = std::min(min_sz, gt.apparent_size_px);
      max_sz = std::max(max_sz, gt.apparent_size_px);
      max_bow = std::max(max_bow, gt.max_edge_bow_px);
      max_rs = std::max(max_rs, gt.max_rs_shear_px);
      max_occ = std::max(max_occ, gt.occluded_area_fraction * 100.0);
    }
    std::cout << "| " << realworld::scenario_category_name(sc.category)
              << " | " << sc.name
              << " | " << sc.camera.width << "x" << sc.camera.height
              << " | " << realworld::distortion_kind_name(sc.camera.distortion)
              << " | " << sc.ground_truth.size()
              << " | ";
    if (!sc.ground_truth.empty()) {
      std::cout << std::setprecision(1) << min_sz << "–" << max_sz;
    } else {
      std::cout << "—";
    }
    std::cout << " | " << std::setprecision(2) << max_bow
              << " | " << std::setprecision(2) << max_rs
              << " | " << std::setprecision(1) << max_occ << " |\n";
  }
  for (const auto& rig : rigs) {
    int n_tags = 0;
    for (const auto& cs : rig.camera_scenes) n_tags += static_cast<int>(cs.ground_truth.size());
    std::cout << "| multi_cam_rig | " << rig.name
              << " | " << rig.mounts.size() << "x "
              << rig.camera_scenes[0].camera.width << "x" << rig.camera_scenes[0].camera.height
              << " | " << realworld::distortion_kind_name(rig.camera_scenes[0].camera.distortion)
              << " | " << n_tags
              << " | coplanar=" << (rig.is_coplanar_layout ? "yes" : "no")
              << " | — | — | — |\n";
  }
  return 0;
#else
  if (!gpu_apriltags::GpuAprilTagDetector::is_metal_available()) {
    std::cerr << "Error: Metal GPU is not available on this host.\n";
    return 1;
  }
  const auto dev = gpu_apriltags::GpuAprilTagDetector::query_device_info();
  std::cout << "GPU Device: " << dev.name << " (unified=" << (dev.has_unified_memory ? "yes" : "no")
            << ", simd_width=" << dev.simd_width << ")\n";
  std::cout << "Benchmark settings: warmup=" << opts.warmup_iters
            << ", timed_iters=" << opts.timed_iters << "\n";

  std::vector<ScenarioRow> rows;
  rows.reserve(scenes.size() + rigs.size() + 8);

  for (const auto& sc : scenes) {
    rows.push_back(benchmark_gpu_single_scene(sc, opts, true, false, "metal_gpu_cal"));
    if (opts.ab_photometric) {
      rows.push_back(benchmark_gpu_single_scene(sc, opts, true, true, "metal_gpu_photo"));
    }
    if (opts.ab_distortion && sc.category == realworld::ScenarioCategory::WideAngleDistortion) {
      rows.push_back(benchmark_gpu_single_scene(sc, opts, false, false, "metal_gpu_uncal"));
    }
  }
  for (const auto& rig : rigs) {
    benchmark_4cam_rig_workload(rig, opts, rows);
  }

  print_markdown_summary(rows);
  if (!opts.csv_path.empty()) {
    write_csv_results(opts.csv_path, rows);
  }
  return 0;
#endif
}
