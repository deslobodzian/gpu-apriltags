#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

extern "C" {
#include "apriltag.h"
#include "tag16h5.h"
#include "tag25h9.h"
#include "tag36h11.h"
#include "tagStandard41h12.h"
}

#include "gpu_apriltags/detector.hpp"
#include "gpu_apriltags/tag_families.hpp"
#include "gpu_apriltags/types.hpp"
#include "scene_generator.hpp"
#include "verify_metrics.hpp"

namespace {

int g_failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failures;
    } else {
        std::cout << "[PASS] " << msg << "\n";
    }
}

std::vector<bench::Detection> to_bench_dets(const std::vector<gpu_apriltags::TagDetection>& src) {
    std::vector<bench::Detection> out;
    out.reserve(src.size());
    for (const auto& d : src) {
        bench::Detection b{};
        b.id = d.id;
        b.hamming = d.hamming;
        b.decision_margin = d.decision_margin;
        b.center = {static_cast<double>(d.center[0]), static_cast<double>(d.center[1])};
        for (int c = 0; c < 4; ++c) {
            b.corners[c] = {
                static_cast<double>(d.corners[c][0]),
                static_cast<double>(d.corners[c][1]),
            };
        }
        out.push_back(b);
    }
    return out;
}

std::vector<bench::Detection> detect_cpu_ref(const bench::TestScene& scene, float quad_decimate = 1.0f) {
    apriltag_family_t* fam = tag36h11_create();
    apriltag_detector_t* td = apriltag_detector_create();
    apriltag_detector_add_family_bits(td, fam, 2);
    td->quad_decimate = quad_decimate;
    td->nthreads = 4;
    td->refine_edges = true;
    td->decode_sharpening = 0.25;

    image_u8_t im = {
        scene.width,
        scene.height,
        scene.width,
        const_cast<uint8_t*>(scene.image.data()),
    };
    zarray_t* detections = apriltag_detector_detect(td, &im);
    std::vector<bench::Detection> out;
    out.reserve(static_cast<size_t>(zarray_size(detections)));
    for (int i = 0; i < zarray_size(detections); ++i) {
        apriltag_detection_t* det = nullptr;
        zarray_get(detections, i, &det);
        bench::Detection d{};
        d.id = det->id;
        d.hamming = det->hamming;
        d.decision_margin = det->decision_margin;
        d.center = {det->c[0], det->c[1]};
        for (int c = 0; c < 4; ++c) {
            d.corners[c] = {det->p[c][0], det->p[c][1]};
        }
        out.push_back(d);
    }
    apriltag_detections_destroy(detections);
    apriltag_detector_destroy(td);
    tag36h11_destroy(fam);
    return out;
}

// Compute RMS corner difference between GPU and CPU detections matched by (id, closest center).
double rms_corner_diff_vs_cpu(
    const std::vector<bench::Detection>& gpu_dets,
    const std::vector<bench::Detection>& cpu_dets,
    int& out_matched) {
    out_matched = 0;
    double sum_sq = 0.0;
    std::vector<bool> used(cpu_dets.size(), false);
    for (const auto& gd : gpu_dets) {
        size_t best_j = cpu_dets.size();
        double best_dist = 12.0;
        for (size_t j = 0; j < cpu_dets.size(); ++j) {
            if (used[j] || cpu_dets[j].id != gd.id) continue;
            const double cd = bench::dist2d(gd.center, cpu_dets[j].center);
            if (cd < best_dist) {
                best_dist = cd;
                best_j = j;
            }
        }
        if (best_j < cpu_dets.size()) {
            used[best_j] = true;
            ++out_matched;
            for (int c = 0; c < 4; ++c) {
                const double d = bench::dist2d(gd.corners[c], cpu_dets[best_j].corners[c]);
                sum_sq += d * d;
            }
        }
    }
    return (out_matched > 0) ? std::sqrt(sum_sq / (4.0 * out_matched)) : 0.0;
}

gpu_apriltags::SharedImageBuffer upload_shared(
    gpu_apriltags::GpuAprilTagDetector& det,
    const uint8_t* data,
    int width,
    int height) {
    auto sb = det.allocate_shared_image(
        static_cast<uint32_t>(width), static_cast<uint32_t>(height), 64);
    uint8_t* dst = sb.data();
    const uint32_t stride = sb.stride();
    for (int y = 0; y < height; ++y) {
        std::memcpy(
            dst + static_cast<size_t>(y) * stride,
            data + static_cast<size_t>(y) * width,
            static_cast<size_t>(width));
    }
    return sb;
}

void test_16_scenes_and_roi_parity(const std::string& shader_dir) {
    std::cout << "\n--- Test 1: 16 Synthetic Scenes (Accuracy vs GT & CPU + ROI-off vs ROI-on Parity) ---\n";
    const auto suite = bench::generate_standard_suite();

    gpu_apriltags::DetectorConfig cfg_off{};
    cfg_off.families = {gpu_apriltags::TagFamilyId::Tag36h11};
    cfg_off.quad_decimate = 1.0f;
    cfg_off.refine_edges = true;
    cfg_off.roi.mode = gpu_apriltags::RoiMode::Disabled;
    cfg_off.shader_dir = shader_dir;

    gpu_apriltags::DetectorConfig cfg_auto = cfg_off;
    cfg_auto.roi.mode = gpu_apriltags::RoiMode::AutoTileFilter;

    gpu_apriltags::GpuAprilTagDetector det_off(cfg_off);
    gpu_apriltags::GpuAprilTagDetector det_auto(cfg_auto);

    for (const auto& sc : suite) {
        auto sb_off = upload_shared(det_off, sc.image.data(), sc.width, sc.height);
        auto sb_auto = upload_shared(det_auto, sc.image.data(), sc.width, sc.height);

        const auto res_off = det_off.detect(sb_off);
        const auto res_auto = det_auto.detect(sb_auto);
        const auto gpu_off = to_bench_dets(res_off.detections);
        const auto gpu_auto = to_bench_dets(res_auto.detections);
        const auto cpu_ref = detect_cpu_ref(sc, 1.0f);

        const auto st_off = bench::evaluate_detections(sc.ground_truth, gpu_off);
        const auto st_auto = bench::evaluate_detections(sc.ground_truth, gpu_auto);
        int cpu_matched = 0;
        const double diff_vs_cpu = rms_corner_diff_vs_cpu(gpu_auto, cpu_ref, cpu_matched);

        std::ostringstream oss;
        oss << sc.name
            << " | ROI_OFF TP=" << st_off.tp << "/" << st_off.gt_count
            << " FP=" << st_off.fp
            << " rms=" << std::fixed << std::setprecision(3) << st_off.rms_corner_err_px << "px"
            << " | ROI_AUTO TP=" << st_auto.tp << "/" << st_auto.gt_count
            << " FP=" << st_auto.fp
            << " rms=" << st_auto.rms_corner_err_px << "px"
            << " vsCPU=" << diff_vs_cpu << "px"
            << " rej=" << std::setprecision(1) << (res_auto.stats.tile_rejection_rate() * 100.0f) << "%"
            << " ovfl=0x" << std::hex << res_auto.stats.overflow_flags << std::dec;

        bool ok = false;
        const bool no_drop = (st_auto.tp >= st_off.tp);
        const bool no_ovfl = (res_off.stats.overflow_flags == 0 && res_auto.stats.overflow_flags == 0);
        if (sc.type == bench::SceneType::Sparse) {
            ok = no_ovfl && no_drop &&
                 st_off.tp == st_off.gt_count && st_off.fp == 0 &&
                 st_auto.tp == st_auto.gt_count && st_auto.fp == 0 &&
                 st_auto.corner_order_mismatches == 0 &&
                 st_auto.rms_corner_err_px < 0.75;
        } else if (sc.type == bench::SceneType::Dense) {
            ok = no_ovfl && no_drop &&
                 st_off.tp == st_off.gt_count && st_off.fp == 0 &&
                 st_auto.tp == st_auto.gt_count && st_auto.fp == 0 &&
                 st_auto.corner_order_mismatches == 0 &&
                 st_auto.rms_corner_err_px < 1.0;
        } else if (sc.type == bench::SceneType::Challenging) {
            ok = no_ovfl && no_drop &&
                 st_off.fp == 0 && st_auto.fp == 0 &&
                 st_auto.recall >= 0.75 &&
                 st_auto.corner_order_mismatches == 0 &&
                 st_auto.rms_corner_err_px < 1.5;
        } else {
            ok = no_ovfl && st_off.fp == 0 && st_auto.fp == 0 &&
                 st_off.det_count == 0 && st_auto.det_count == 0;
        }
        check(ok, oss.str());
    }
}

void test_multi_family_gpu(const std::string& shader_dir) {
    std::cout << "\n--- Test 2: Multi-Family GPU Decoding (tag36h11, tag25h9, tag16h5, tagStandard41h12) ---\n";
    struct FamCase {
        gpu_apriltags::TagFamilyId fam_id;
        const char* name;
        int tag_id;
    };
    const FamCase cases[4] = {
        {gpu_apriltags::TagFamilyId::Tag36h11, "tag36h11", 42},
        {gpu_apriltags::TagFamilyId::Tag25h9, "tag25h9", 12},
        {gpu_apriltags::TagFamilyId::Tag16h5, "tag16h5", 7},
        {gpu_apriltags::TagFamilyId::TagStandard41h12, "tagStandard41h12", 123},
    };

    // Test each family individually AND with all 4 enabled simultaneously
    for (const auto& c : cases) {
        bench::TagPlacement p{};
        p.id = c.tag_id;
        p.cx = 320.25;
        p.cy = 240.75;
        p.size_px = 110.0;
        p.roll_deg = 33.0;
        p.pitch_deg = 14.0;
        p.yaw_deg = -16.0;
        const auto sc = bench::generate_family_tag_scene(c.name, 640, 480, p);

        gpu_apriltags::DetectorConfig cfg{};
        cfg.families = {c.fam_id};
        cfg.quad_decimate = 1.0f;
        cfg.refine_edges = true;
        cfg.roi.mode = gpu_apriltags::RoiMode::AutoTileFilter;
        cfg.shader_dir = shader_dir;

        gpu_apriltags::GpuAprilTagDetector det(cfg);
        auto sb = upload_shared(det, sc.image.data(), sc.width, sc.height);
        const auto res = det.detect(sb);
        const auto b_dets = to_bench_dets(res.detections);
        const auto st = bench::evaluate_detections(sc.ground_truth, b_dets);

        const bool fam_match = (!res.detections.empty() && res.detections[0].family == c.fam_id);
        std::ostringstream oss;
        oss << "single-family " << c.name << " id=" << c.tag_id
            << " -> TP=" << st.tp << "/" << st.gt_count
            << " FP=" << st.fp
            << " fam_ok=" << (fam_match ? "yes" : "no")
            << " order_mismatch=" << st.corner_order_mismatches
            << " rms=" << std::fixed << std::setprecision(3) << st.rms_corner_err_px << "px";
        check(st.tp == 1 && st.fp == 0 && fam_match &&
              st.corner_order_mismatches == 0 && st.rms_corner_err_px < 0.5,
              oss.str());
    }

    // Combined multi-family detector test
    gpu_apriltags::DetectorConfig multi_cfg{};
    multi_cfg.families = {
        gpu_apriltags::TagFamilyId::Tag36h11,
        gpu_apriltags::TagFamilyId::Tag25h9,
        gpu_apriltags::TagFamilyId::Tag16h5,
        gpu_apriltags::TagFamilyId::TagStandard41h12,
    };
    multi_cfg.quad_decimate = 1.0f;
    multi_cfg.refine_edges = true;
    multi_cfg.shader_dir = shader_dir;
    gpu_apriltags::GpuAprilTagDetector multi_det(multi_cfg);

    for (const auto& c : cases) {
        bench::TagPlacement p{};
        p.id = c.tag_id;
        p.cx = 320.0;
        p.cy = 240.0;
        p.size_px = 110.0;
        p.roll_deg = 120.0;
        const auto sc = bench::generate_family_tag_scene(c.name, 640, 480, p);
        auto sb = upload_shared(multi_det, sc.image.data(), sc.width, sc.height);
        const auto res = multi_det.detect(sb);

        bool found_exact = false;
        for (const auto& d : res.detections) {
            if (d.family == c.fam_id && d.id == c.tag_id) found_exact = true;
        }
        std::ostringstream oss;
        oss << "multi-family detector on " << c.name << " id=" << c.tag_id
            << " -> found=" << (found_exact ? "yes" : "no")
            << " total_dets=" << res.detections.size();
        check(found_exact, oss.str());
    }
}

void test_edge_cases(const std::string& shader_dir) {
    std::cout << "\n--- Test 3: Edge Cases (Blank, Pure Noise, Odd Dims, Shared vs View, Async, Temporal) ---\n";

    gpu_apriltags::DetectorConfig cfg{};
    cfg.families = {gpu_apriltags::TagFamilyId::Tag36h11};
    cfg.quad_decimate = 1.0f;
    cfg.refine_edges = true;
    cfg.inflight_frames = 2;
    cfg.roi.mode = gpu_apriltags::RoiMode::AutoTileFilter;
    cfg.shader_dir = shader_dir;
    gpu_apriltags::GpuAprilTagDetector det(cfg);

    // 3a. Blank / zero-contrast frame
    {
        std::vector<uint8_t> blank(1280u * 720u, 128);
        gpu_apriltags::ImageView v{blank.data(), 1280, 720, 1280};
        const auto res = det.detect(v);
        std::ostringstream oss;
        oss << "blank 1280x720 -> dets=" << res.detections.size()
            << " active_tiles=" << res.stats.active_tiles << "/" << res.stats.total_tiles
            << " ovfl=0x" << std::hex << res.stats.overflow_flags << std::dec;
        check(res.detections.empty() && res.stats.overflow_flags == 0, oss.str());
    }

    // 3b. 100% uniform random noise frame
    {
        std::vector<uint8_t> noise(1280u * 720u);
        std::mt19937 rng(2025);
        std::uniform_int_distribution<int> dist(0, 255);
        for (auto& px : noise) px = static_cast<uint8_t>(dist(rng));
        gpu_apriltags::ImageView v{noise.data(), 1280, 720, 1280};
        const auto res = det.detect(v);
        std::ostringstream oss;
        oss << "100% random noise 1280x720 -> dets=" << res.detections.size()
            << " ovfl=0x" << std::hex << res.stats.overflow_flags << std::dec;
        check(res.detections.empty(), oss.str());
    }

    // 3c. Odd / non-multiple-of-16 dimensions (643x481 and 1277x719)
    struct OddDim { int w, h; };
    for (const auto& dim : std::vector<OddDim>{{643, 481}, {1277, 719}}) {
        bench::TagPlacement p{};
        p.id = 88;
        p.cx = dim.w * 0.52;
        p.cy = dim.h * 0.48;
        p.size_px = 96.0;
        p.roll_deg = 22.0;
        p.pitch_deg = 15.0;
        p.yaw_deg = -10.0;
        const auto sc = bench::generate_single_tag_scene(dim.w, dim.h, p, 110.0, 2.5, 0.0, 777);

        auto sb = upload_shared(det, sc.image.data(), sc.width, sc.height);
        const auto res = det.detect(sb);
        const auto st = bench::evaluate_detections(sc.ground_truth, to_bench_dets(res.detections));
        std::ostringstream oss;
        oss << "odd dims " << dim.w << "x" << dim.h
            << " -> TP=" << st.tp << "/" << st.gt_count
            << " FP=" << st.fp
            << " rms=" << std::fixed << std::setprecision(3) << st.rms_corner_err_px << "px";
        check(st.tp == 1 && st.fp == 0 && st.rms_corner_err_px < 0.5, oss.str());
    }

    // 3d. SharedImageBuffer zero-copy vs raw ImageView host input parity + detect_async parity
    {
        bench::SceneOptions opts{1280, 720, bench::SceneType::Sparse, 4242};
        const auto sc = bench::generate_benchmark_scene(opts);

        gpu_apriltags::ImageView host_view{
            sc.image.data(),
            static_cast<uint32_t>(sc.width),
            static_cast<uint32_t>(sc.height),
            static_cast<uint32_t>(sc.width),
        };
        auto sb = upload_shared(det, sc.image.data(), sc.width, sc.height);

        const auto res_view = det.detect(host_view);
        const auto res_shared = det.detect(sb);
        auto ticket = det.detect_async(sb);
        const auto res_async = ticket.wait();

        const auto d_view = to_bench_dets(res_view.detections);
        const auto d_shared = to_bench_dets(res_shared.detections);
        const auto d_async = to_bench_dets(res_async.detections);

        int m_vs = 0, m_sa = 0;
        const double diff_vs = rms_corner_diff_vs_cpu(d_view, d_shared, m_vs);
        const double diff_sa = rms_corner_diff_vs_cpu(d_shared, d_async, m_sa);

        std::ostringstream oss;
        oss << "SharedImageBuffer vs ImageView vs detect_async parity -> counts="
            << d_view.size() << "/" << d_shared.size() << "/" << d_async.size()
            << " diff(view,shared)=" << std::fixed << std::setprecision(5) << diff_vs << "px"
            << " diff(shared,async)=" << diff_sa << "px";
        check(d_view.size() == sc.ground_truth.size() &&
              d_shared.size() == d_view.size() &&
              d_async.size() == d_view.size() &&
              m_vs == static_cast<int>(d_view.size()) &&
              m_sa == static_cast<int>(d_view.size()) &&
              diff_vs < 1e-3 && diff_sa < 1e-3,
              oss.str());
    }

    // 3e. TemporalTracking multi-frame stream correctness
    {
        gpu_apriltags::DetectorConfig tcfg = cfg;
        tcfg.roi.mode = gpu_apriltags::RoiMode::TemporalTracking;
        tcfg.roi.temporal_refresh_interval = 10;
        tcfg.roi.temporal_margin_tiles = 2;
        gpu_apriltags::GpuAprilTagDetector tdet(tcfg);

        const auto stream = bench::generate_temporal_stream(1280, 720, 20, 9001);
        int total_gt = 0, total_tp = 0, total_fp = 0;
        for (const auto& sc : stream) {
            auto sb = upload_shared(tdet, sc.image.data(), sc.width, sc.height);
            const auto res = tdet.detect(sb);
            const auto st = bench::evaluate_detections(sc.ground_truth, to_bench_dets(res.detections));
            total_gt += st.gt_count;
            total_tp += st.tp;
            total_fp += st.fp;
        }
        std::ostringstream oss;
        oss << "TemporalTracking 20-frame stream (1280x720) -> TP="
            << total_tp << "/" << total_gt << " FP=" << total_fp;
        check(total_tp == total_gt && total_fp == 0, oss.str());
    }
}

void test_phase1_precision_and_hygiene(const std::string& shader_dir) {
    std::cout << "\n--- Test 4: Phase 0/1A/1B (Corner Covariance, MTLMathModeSafe, Distortion, 3-Bit Gate, Debug, Lazy) ---\n";

    // 4a. Corner covariance validity & positive-definiteness (refine_edges on vs off)
    {
        bench::TagPlacement p{};
        p.id = 42;
        p.cx = 340.25;
        p.cy = 230.75;
        p.size_px = 120.0;
        p.roll_deg = 28.0;
        p.pitch_deg = 22.0;
        p.yaw_deg = -18.0;
        const auto sc = bench::generate_single_tag_scene(640, 480, p, 120.0, 2.0, 0.0, 1234);

        gpu_apriltags::DetectorConfig cfg{};
        cfg.families = {gpu_apriltags::TagFamilyId::Tag36h11};
        cfg.refine_edges = true;
        cfg.shader_dir = shader_dir;
        gpu_apriltags::GpuAprilTagDetector det(cfg);
        auto sb = upload_shared(det, sc.image.data(), sc.width, sc.height);
        const auto res = det.detect(sb);

        bool cov_spd = (!res.detections.empty() && res.detections[0].has_corner_cov);
        float min_eig_det = 1e9f;
        float max_std = 0.0f;
        if (cov_spd) {
            const auto& d = res.detections[0];
            for (int c = 0; c < 4; ++c) {
                const float sxx = d.corner_cov[c][0];
                const float sxy = d.corner_cov[c][1];
                const float syy = d.corner_cov[c][2];
                const float det2 = sxx * syy - sxy * sxy;
                if (!std::isfinite(sxx) || !std::isfinite(sxy) || !std::isfinite(syy) ||
                    sxx <= 0.0f || syy <= 0.0f || det2 <= 0.0f) {
                    cov_spd = false;
                }
                min_eig_det = std::min(min_eig_det, det2);
                max_std = std::max(max_std, std::sqrt(std::max(sxx, syy)));
            }
        }

        // Also verify refine_edges = false leaves has_corner_cov == false
        cfg.refine_edges = false;
        gpu_apriltags::GpuAprilTagDetector det_noref(cfg);
        auto sb2 = upload_shared(det_noref, sc.image.data(), sc.width, sc.height);
        const auto res_noref = det_noref.detect(sb2);
        const bool noref_ok = (!res_noref.detections.empty() && !res_noref.detections[0].has_corner_cov);

        std::ostringstream oss;
        oss << "corner_cov SPD (refine=true -> has_cov="
            << (!res.detections.empty() && res.detections[0].has_corner_cov ? "yes" : "no")
            << " min_det=" << std::scientific << std::setprecision(2) << min_eig_det
            << " max_std=" << std::fixed << std::setprecision(3) << max_std << "px"
            << "; refine=false -> has_cov=" << (noref_ok ? "no" : "yes") << ")";
        check(cov_spd && max_std > 0.005f && max_std < 2.0f && noref_ok, oss.str());
    }

    // 4b. MTLMathModeSafe separate library compilation (both embedded & disk hot-reload if available)
    {
        gpu_apriltags::DetectorConfig cfg_emb{};
        cfg_emb.families = {gpu_apriltags::TagFamilyId::Tag36h11};
        cfg_emb.refine_edges = true;
        gpu_apriltags::GpuAprilTagDetector det_emb(cfg_emb);

        bench::TagPlacement p{};
        p.id = 7;
        p.cx = 320.0;
        p.cy = 240.0;
        p.size_px = 100.0;
        p.roll_deg = 15.0;
        const auto sc = bench::generate_single_tag_scene(640, 480, p, 128.0, 1.5, 0.0, 5678);
        auto sb = upload_shared(det_emb, sc.image.data(), sc.width, sc.height);
        const auto res = det_emb.detect(sb);
        const bool ok = (res.detections.size() == 1 && res.detections[0].id == 7 &&
                         res.detections[0].has_corner_cov);
        std::ostringstream oss;
        oss << "MTLMathModeSafe Stage 5/6 compilation & execution -> dets="
            << res.detections.size() << " id=" << (res.detections.empty() ? -1 : res.detections[0].id);
        check(ok, oss.str());
    }

    // 4c. Lens distortion-aware Stage 5 & 6 (Brown-Conrady wide-angle barrel warp)
    {
        // Render an undistorted tag near the upper-left corner, then forward-warp into distorted image.
        const int W = 640, H = 480;
        const float fx = 360.0f, fy = 360.0f, cx = 320.0f, cy = 240.0f;
        const float k1 = -0.32f, k2 = 0.10f;

        bench::TagPlacement p{};
        p.id = 19;
        p.cx = 175.0;
        p.cy = 135.0;
        p.size_px = 115.0;
        p.roll_deg = 12.0;
        const auto undist_sc = bench::generate_single_tag_scene(W, H, p, 128.0, 0.0, 0.0, 999);

        auto distort_pt = [&](float ux, float uy) -> std::array<float, 2> {
            float x = (ux - cx) / fx;
            float y = (uy - cy) / fy;
            float r2 = x * x + y * y;
            float K = 1.0f + k1 * r2 + k2 * r2 * r2;
            return {fx * (x * K) + cx, fy * (y * K) + cy};
        };
        auto undistort_pt = [&](float dx, float dy) -> std::array<float, 2> {
            float xd = (dx - cx) / fx;
            float yd = (dy - cy) / fy;
            float x = xd, y = yd;
            for (int it = 0; it < 12; ++it) {
                float r2 = x * x + y * y;
                float K = 1.0f + k1 * r2 + k2 * r2 * r2;
                float dK = k1 + 2.0f * k2 * r2;
                float fxv = x * K - xd;
                float fyv = y * K - yd;
                float j00 = K + 2.0f * x * x * dK;
                float j01 = 2.0f * x * y * dK;
                float j11 = K + 2.0f * y * y * dK;
                float det = j00 * j11 - j01 * j01;
                x -= ( j11 * fxv - j01 * fyv) / det;
                y -= (-j01 * fxv + j00 * fyv) / det;
            }
            return {fx * x + cx, fy * y + cy};
        };

        std::vector<uint8_t> dist_img(static_cast<size_t>(W) * H, 128);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                auto u = undistort_pt(x + 0.5f, y + 0.5f);
                float sx = u[0] - 0.5f;
                float sy = u[1] - 0.5f;
                int x0 = static_cast<int>(std::floor(sx));
                int y0 = static_cast<int>(std::floor(sy));
                if (x0 >= 0 && y0 >= 0 && x0 + 1 < W && y0 + 1 < H) {
                    float a = sx - x0, b = sy - y0;
                    float v00 = undist_sc.image[y0 * W + x0];
                    float v10 = undist_sc.image[y0 * W + x0 + 1];
                    float v01 = undist_sc.image[(y0 + 1) * W + x0];
                    float v11 = undist_sc.image[(y0 + 1) * W + x0 + 1];
                    float v = (v00 + a * (v10 - v00)) * (1.0f - b) + (v01 + a * (v11 - v01)) * b;
                    dist_img[y * W + x] = static_cast<uint8_t>(std::clamp(std::lround(v), 0L, 255L));
                }
            }
        }

        // Compute true distorted GT corners
        bench::TestScene dist_sc = undist_sc;
        dist_sc.image = dist_img;
        for (int c = 0; c < 4; ++c) {
            auto dp = distort_pt(static_cast<float>(undist_sc.ground_truth[0].corners[c][0]),
                                 static_cast<float>(undist_sc.ground_truth[0].corners[c][1]));
            dist_sc.ground_truth[0].corners[c] = {dp[0], dp[1]};
        }

        gpu_apriltags::DetectorConfig cfg{};
        cfg.families = {gpu_apriltags::TagFamilyId::Tag36h11};
        cfg.refine_edges = true;
        cfg.shader_dir = shader_dir;
        cfg.camera.model = gpu_apriltags::DistortionModel::BrownConrady;
        cfg.camera.fx = fx;
        cfg.camera.fy = fy;
        cfg.camera.cx = cx;
        cfg.camera.cy = cy;
        cfg.camera.k1 = k1;
        cfg.camera.k2 = k2;

        gpu_apriltags::GpuAprilTagDetector det(cfg);
        auto sb = upload_shared(det, dist_sc.image.data(), W, H);
        const auto res = det.detect(sb);
        const auto st = bench::evaluate_detections(dist_sc.ground_truth, to_bench_dets(res.detections));
        const bool cov_ok = (!res.detections.empty() && res.detections[0].has_corner_cov);

        std::ostringstream oss;
        oss << "Brown-Conrady distortion-aware Stage 5/6 -> TP=" << st.tp << "/" << st.gt_count
            << " FP=" << st.fp << " rms=" << std::fixed << std::setprecision(3)
            << st.rms_corner_err_px << "px has_cov=" << (cov_ok ? "yes" : "no");
        check(st.tp == 1 && st.fp == 0 && st.rms_corner_err_px < 0.35 && cov_ok, oss.str());
    }

    // 4d. 8-connected 3-bit occlusion gate (tag36h11, max_hamming=2):
    //     accepts 3 contiguous corrupted payload bits, rejects 3 scattered bits,
    //     and respects allow_contiguous_3bit=false.
    {
        bench::TagPlacement p{};
        p.id = 5;
        p.cx = 323.0;
        p.cy = 243.0;
        p.size_px = 160.0;
        p.roll_deg = 0.0;
        const auto sc_base = bench::generate_single_tag_scene(640, 480, p, 128.0, 0.0, 0.0, 3141);

        auto flip_cell = [](bench::TestScene& img_sc, int ox, int oy, int bx, int by) {
            const int x0 = ox + bx * 20 + 2;
            const int y0 = oy + by * 20 + 2;
            const uint8_t cur = img_sc.image[(y0 + 8) * img_sc.width + (x0 + 8)];
            const uint8_t inv = (cur > 127) ? 15u : 240u;
            for (int y = y0; y < y0 + 16; ++y) {
                for (int x = x0; x < x0 + 16; ++x) {
                    img_sc.image[y * img_sc.width + x] = inv;
                }
            }
        };

        // 3 contiguous (8-connected) payload bits: (2,2), (3,2), (3,3)
        auto sc_contig = sc_base;
        flip_cell(sc_contig, 243, 163, 2, 2);
        flip_cell(sc_contig, 243, 163, 3, 2);
        flip_cell(sc_contig, 243, 163, 3, 3);

        // 3 scattered (non-8-connected) payload bits: (1,1), (3,3), (5,5)
        auto sc_scatter = sc_base;
        flip_cell(sc_scatter, 243, 163, 1, 1);
        flip_cell(sc_scatter, 243, 163, 3, 3);
        flip_cell(sc_scatter, 243, 163, 5, 5);

        gpu_apriltags::DetectorConfig cfg_on{};
        cfg_on.families = {gpu_apriltags::TagFamilyId::Tag36h11};
        cfg_on.max_hamming = 2;
        cfg_on.allow_contiguous_3bit = true;
        cfg_on.shader_dir = shader_dir;
        gpu_apriltags::GpuAprilTagDetector det_on(cfg_on);

        auto sb_contig = upload_shared(det_on, sc_contig.image.data(), sc_contig.width, sc_contig.height);
        const auto res_contig_on = det_on.detect(sb_contig);
        auto sb_scatter = upload_shared(det_on, sc_scatter.image.data(), sc_scatter.width, sc_scatter.height);
        const auto res_scatter_on = det_on.detect(sb_scatter);

        gpu_apriltags::DetectorConfig cfg_off = cfg_on;
        cfg_off.allow_contiguous_3bit = false;
        gpu_apriltags::GpuAprilTagDetector det_off(cfg_off);
        auto sb_off = upload_shared(det_off, sc_contig.image.data(), sc_contig.width, sc_contig.height);
        const auto res_contig_off = det_off.detect(sb_off);

        const bool ok = (res_contig_on.detections.size() == 1 &&
                         res_contig_on.detections[0].id == 5 &&
                         res_contig_on.detections[0].hamming == 3 &&
                         res_scatter_on.detections.empty() &&
                         res_contig_off.detections.empty());
        std::ostringstream oss;
        oss << "8-connected 3-bit occlusion gate (max_hamming=2) -> contig_on="
            << res_contig_on.detections.size() << " (id="
            << (res_contig_on.detections.empty() ? -1 : res_contig_on.detections[0].id)
            << ", h=" << (res_contig_on.detections.empty() ? -1 : res_contig_on.detections[0].hamming)
            << ") scatter_on=" << res_scatter_on.detections.size()
            << " contig_off=" << res_contig_off.detections.size();
        check(ok, oss.str());
    }

    // 4e. Lazy workspace default sizing + dynamic growth + capture_debug_buffers cleanliness
    {
        gpu_apriltags::DetectorConfig cfg{};
        cfg.families = {gpu_apriltags::TagFamilyId::Tag36h11};
        cfg.capture_debug_buffers = true;
        cfg.shader_dir = shader_dir;
        const bool default_lazy = (cfg.max_width == 0 && cfg.max_height == 0);
        gpu_apriltags::GpuAprilTagDetector det(cfg);

        // Frame 1: 640x480 with tag
        bench::TagPlacement p{};
        p.id = 11;
        p.cx = 320.0;
        p.cy = 240.0;
        p.size_px = 96.0;
        const auto sc_small = bench::generate_single_tag_scene(640, 480, p, 128.0, 1.0, 0.0, 111);
        auto sb1 = upload_shared(det, sc_small.image.data(), 640, 480);
        const auto r1 = det.detect(sb1);

        // Frame 2: blank 640x480 -> capture_debug_buffers must show all 127 & 0xFFFFFFFF (zero stale data!)
        std::vector<uint8_t> blank(640u * 480u, 128);
        auto sb2 = upload_shared(det, blank.data(), 640, 480);
        const auto r2 = det.detect(sb2);
        bool debug_clean = (r2.debug != nullptr && r2.debug->threshold.size() == 640u * 480u &&
                            r2.debug->labels.size() == 640u * 480u);
        if (debug_clean) {
            for (uint8_t v : r2.debug->threshold) {
                if (v != 127u) { debug_clean = false; break; }
            }
            for (uint32_t l : r2.debug->labels) {
                if (l != 0xFFFFFFFFu) { debug_clean = false; break; }
            }
        }

        // Frame 3: grow dynamically to 1920x1080 on the same detector
        const auto sc_hd = bench::generate_benchmark_scene({1920, 1080, bench::SceneType::Sparse, 2026});
        auto sb3 = upload_shared(det, sc_hd.image.data(), 1920, 1080);
        const auto r3 = det.detect(sb3);
        const auto st3 = bench::evaluate_detections(sc_hd.ground_truth, to_bench_dets(r3.detections));

        std::ostringstream oss;
        oss << "Lazy workspace + dynamic 640p->1080p growth + debug_capture clean -> lazy="
            << (default_lazy ? "yes" : "no") << " r1_dets=" << r1.detections.size()
            << " debug_clean=" << (debug_clean ? "yes" : "no")
            << " r3_TP=" << st3.tp << "/" << st3.gt_count;
        check(default_lazy && r1.detections.size() == 1 && debug_clean &&
              st3.tp == st3.gt_count && st3.fp == 0 && r3.stats.overflow_flags == 0,
              oss.str());
    }
}

void test_phase3c_photometric_and_batch(const std::string& shader_dir) {
    std::cout << "\n--- Test 5: Phase 3C (Stage 6.5 Photometric Refinement & Single-CB detect_batch) ---\n";

    // 5a. Stage 6.5 photometric interior-edge refinement across all 4 built-in tag families
    {
        struct FamCase {
            gpu_apriltags::TagFamilyId id;
            const char* name;
            int tag_id;
        };
        const FamCase cases[] = {
            {gpu_apriltags::TagFamilyId::Tag36h11, "tag36h11", 42},
            {gpu_apriltags::TagFamilyId::Tag25h9, "tag25h9", 12},
            {gpu_apriltags::TagFamilyId::Tag16h5, "tag16h5", 7},
            {gpu_apriltags::TagFamilyId::TagStandard41h12, "tagStandard41h12", 123},
        };
        for (const auto& fc : cases) {
            bench::TagPlacement fp{};
            fp.id = fc.tag_id;
            fp.cx = 320.25;
            fp.cy = 240.75;
            fp.size_px = 128.0;
            fp.roll_deg = 17.5;
            fp.pitch_deg = 12.0;
            fp.yaw_deg = -14.0;
            const auto sc = bench::generate_family_tag_scene(fc.name, 640, 480, fp);
            gpu_apriltags::DetectorConfig cfg{};
            cfg.families = {fc.id};
            cfg.refine_photometric_interior = true;
            cfg.photometric_max_iters = 5;
            cfg.shader_dir = shader_dir;
            gpu_apriltags::GpuAprilTagDetector det(cfg);
            auto sb = upload_shared(det, sc.image.data(), sc.width, sc.height);
            const auto res = det.detect(sb);
            const auto st = bench::evaluate_detections(sc.ground_truth, to_bench_dets(res.detections));
            bool cov_spd = (!res.detections.empty() && res.detections[0].has_corner_cov);
            if (cov_spd) {
                for (int k = 0; k < 4; ++k) {
                    const auto& c = res.detections[0].corner_cov[k];
                    const float det_c = c[0] * c[2] - c[1] * c[1];
                    if (!(c[0] > 0.0f && c[2] > 0.0f && det_c > 0.0f)) cov_spd = false;
                }
            }
            std::ostringstream oss;
            oss << "Stage 6.5 photometric " << fc.name << " id=" << fc.tag_id
                << " -> TP=" << st.tp << "/" << st.gt_count << " FP=" << st.fp
                << " rms=" << std::fixed << std::setprecision(3) << st.rms_corner_err_px
                << "px cov_spd=" << (cov_spd ? "yes" : "no");
            check(st.tp == 1 && st.fp == 0 && st.rms_corner_err_px < 0.06 && cov_spd, oss.str());
        }
    }

    // 5b. Stage 6.5 photometric refinement on Brown-Conrady wide-angle distortion
    {
        bench::TagPlacement p{};
        p.id = 9;
        p.cx = 490.0;
        p.cy = 140.0;
        p.size_px = 140.0;
        p.roll_deg = 12.0;
        const auto clean = bench::generate_single_tag_scene(640, 480, p, 128.0, 0.0, 0.0, 9091);

        gpu_apriltags::CameraIntrinsics cam{};
        cam.model = gpu_apriltags::DistortionModel::BrownConrady;
        cam.fx = 420.0f;
        cam.fy = 420.0f;
        cam.cx = 320.0f;
        cam.cy = 240.0f;
        cam.k1 = -0.28f;
        cam.k2 = 0.07f;

        auto distort_pt = [&](double ux, double uy) -> std::array<double, 2> {
            const double x = (ux - cam.cx) / cam.fx;
            const double y = (uy - cam.cy) / cam.fy;
            const double r2 = x * x + y * y;
            const double K = 1.0 + cam.k1 * r2 + cam.k2 * r2 * r2;
            return {cam.fx * (x * K) + cam.cx, cam.fy * (y * K) + cam.cy};
        };

        auto undistort_pt = [&](double dx, double dy) -> std::array<double, 2> {
            const double xd = (dx - cam.cx) / cam.fx;
            const double yd = (dy - cam.cy) / cam.fy;
            double x = xd, y = yd;
            for (int it = 0; it < 12; ++it) {
                const double r2 = x * x + y * y;
                const double K = 1.0 + cam.k1 * r2 + cam.k2 * r2 * r2;
                const double dK = cam.k1 + 2.0 * cam.k2 * r2;
                const double fxv = x * K - xd;
                const double fyv = y * K - yd;
                const double j00 = K + 2.0 * x * x * dK;
                const double j01 = 2.0 * x * y * dK;
                const double j11 = K + 2.0 * y * y * dK;
                const double det = j00 * j11 - j01 * j01;
                x -= (j11 * fxv - j01 * fyv) / det;
                y -= (-j01 * fxv + j00 * fyv) / det;
            }
            return {cam.fx * x + cam.cx, cam.fy * y + cam.cy};
        };

        bench::TestScene dist_sc = clean;
        std::fill(dist_sc.image.begin(), dist_sc.image.end(), 128u);
        for (int y = 0; y < clean.height; ++y) {
            for (int x = 0; x < clean.width; ++x) {
                const auto u = undistort_pt(x + 0.5, y + 0.5);
                const double sx = u[0] - 0.5;
                const double sy = u[1] - 0.5;
                if (sx < 0.0 || sy < 0.0 || sx >= clean.width - 1 || sy >= clean.height - 1) continue;
                const int x0 = static_cast<int>(std::floor(sx));
                const int y0 = static_cast<int>(std::floor(sy));
                const double a = sx - x0;
                const double b = sy - y0;
                const double v00 = clean.image[y0 * clean.width + x0];
                const double v10 = clean.image[y0 * clean.width + x0 + 1];
                const double v01 = clean.image[(y0 + 1) * clean.width + x0];
                const double v11 = clean.image[(y0 + 1) * clean.width + x0 + 1];
                const double v = (v00 + a * (v10 - v00)) * (1.0 - b) + (v01 + a * (v11 - v01)) * b;
                dist_sc.image[y * clean.width + x] = static_cast<uint8_t>(std::clamp(std::lround(v), 0L, 255L));
            }
        }
        for (int k = 0; k < 4; ++k) {
            const auto d = distort_pt(clean.ground_truth[0].corners[k][0], clean.ground_truth[0].corners[k][1]);
            dist_sc.ground_truth[0].corners[k][0] = d[0];
            dist_sc.ground_truth[0].corners[k][1] = d[1];
        }

        gpu_apriltags::DetectorConfig cfg{};
        cfg.families = {gpu_apriltags::TagFamilyId::Tag36h11};
        cfg.camera = cam;
        cfg.refine_photometric_interior = true;
        cfg.shader_dir = shader_dir;
        gpu_apriltags::GpuAprilTagDetector det(cfg);
        auto sb = upload_shared(det, dist_sc.image.data(), dist_sc.width, dist_sc.height);
        const auto res = det.detect(sb);
        const auto st = bench::evaluate_detections(dist_sc.ground_truth, to_bench_dets(res.detections));
        const bool cov_ok = (!res.detections.empty() && res.detections[0].has_corner_cov);
        std::ostringstream oss;
        oss << "Stage 6.5 Brown-Conrady photometric -> TP=" << st.tp << "/" << st.gt_count
            << " FP=" << st.fp << " rms=" << std::fixed << std::setprecision(3)
            << st.rms_corner_err_px << "px has_cov=" << (cov_ok ? "yes" : "no");
        check(st.tp == 1 && st.fp == 0 && st.rms_corner_err_px < 0.15 && cov_ok, oss.str());
    }

    // 5c. Single-CB detect_batch() bit-exact parity vs single-frame detect()
    //     across 4 heterogeneous views (dynamic slot growth > inflight_frames=2,
    //     mixed resolutions, ImageView + SharedImageBuffer + photometric ON/OFF).
    {
        const auto sc0 = bench::generate_benchmark_scene({640, 480, bench::SceneType::Sparse, 101});
        const auto sc1 = bench::generate_benchmark_scene({1280, 720, bench::SceneType::Dense, 202});
        const auto sc2 = bench::generate_benchmark_scene({1920, 1080, bench::SceneType::Sparse, 303});
        const auto sc3 = bench::generate_benchmark_scene({640, 480, bench::SceneType::Empty, 404});
        const std::vector<const bench::TestScene*> scs = {&sc0, &sc1, &sc2, &sc3};

        auto compare_exact = [](std::vector<gpu_apriltags::TagDetection> a,
                                std::vector<gpu_apriltags::TagDetection> b,
                                double& max_diff_px) -> bool {
            if (a.size() != b.size()) return false;
            auto cmp = [](const gpu_apriltags::TagDetection& x, const gpu_apriltags::TagDetection& y) {
                if (x.family != y.family) return static_cast<uint32_t>(x.family) < static_cast<uint32_t>(y.family);
                if (x.id != y.id) return x.id < y.id;
                if (x.center[0] != y.center[0]) return x.center[0] < y.center[0];
                return x.center[1] < y.center[1];
            };
            std::sort(a.begin(), a.end(), cmp);
            std::sort(b.begin(), b.end(), cmp);
            for (size_t i = 0; i < a.size(); ++i) {
                if (a[i].id != b[i].id || a[i].family != b[i].family ||
                    a[i].hamming != b[i].hamming || a[i].rotation != b[i].rotation) {
                    return false;
                }
                for (int k = 0; k < 4; ++k) {
                    const double d = std::hypot(a[i].corners[k][0] - b[i].corners[k][0],
                                                a[i].corners[k][1] - b[i].corners[k][1]);
                    max_diff_px = std::max(max_diff_px, d);
                }
            }
            return true;
        };

        for (bool use_photo : {false, true}) {
            gpu_apriltags::DetectorConfig cfg{};
            cfg.families = {gpu_apriltags::TagFamilyId::Tag36h11};
            cfg.inflight_frames = 2;  // Batch of 4 forces dynamic slot growth!
            cfg.refine_photometric_interior = use_photo;
            cfg.shader_dir = shader_dir;
            gpu_apriltags::GpuAprilTagDetector det(cfg);

            std::vector<gpu_apriltags::ImageView> views;
            std::vector<gpu_apriltags::SharedImageBuffer> shared_bufs;
            std::vector<const gpu_apriltags::SharedImageBuffer*> shared_ptrs;
            std::vector<gpu_apriltags::CameraIntrinsics> per_cam_cams(scs.size());
            std::vector<gpu_apriltags::DetectionResult> ref_single;
            for (size_t i = 0; i < scs.size(); ++i) {
                views.push_back({scs[i]->image.data(), static_cast<uint32_t>(scs[i]->width),
                                 static_cast<uint32_t>(scs[i]->height), static_cast<uint32_t>(scs[i]->width)});
                shared_bufs.push_back(upload_shared(det, scs[i]->image.data(), scs[i]->width, scs[i]->height));
                ref_single.push_back(det.detect(shared_bufs.back()));
            }
            for (auto& sb : shared_bufs) shared_ptrs.push_back(&sb);

            const auto batch_views = det.detect_batch(views);
            const auto batch_shared = det.detect_batch(shared_ptrs, per_cam_cams);

            bool parity_ok = (batch_views.size() == scs.size() && batch_shared.size() == scs.size());
            double max_view_diff = 0.0, max_shared_diff = 0.0;
            for (size_t i = 0; i < scs.size() && parity_ok; ++i) {
                parity_ok = parity_ok &&
                            compare_exact(ref_single[i].detections, batch_views[i].detections, max_view_diff) &&
                            compare_exact(ref_single[i].detections, batch_shared[i].detections, max_shared_diff);
            }

            // Verify empty batch & mismatched intrinsics validation
            const auto empty_res = det.detect_batch(std::vector<gpu_apriltags::ImageView>{});
            bool threw_mismatch = false;
            try {
                std::vector<gpu_apriltags::CameraIntrinsics> bad_intr(2);
                (void)det.detect_batch(shared_ptrs, bad_intr);
            } catch (const std::invalid_argument&) {
                threw_mismatch = true;
            }

            std::ostringstream oss;
            oss << "detect_batch 4-view heterogeneous parity (photo=" << (use_photo ? "on" : "off")
                << ") -> max_diff_view=" << std::fixed << std::setprecision(6) << max_view_diff
                << "px max_diff_shared=" << max_shared_diff
                << "px empty_ok=" << (empty_res.empty() ? "yes" : "no")
                << " mismatch_throws=" << (threw_mismatch ? "yes" : "no");
            check(parity_ok && max_view_diff == 0.0 && max_shared_diff == 0.0 &&
                  empty_res.empty() && threw_mismatch, oss.str());
        }
    }
}

void test_phase3a_direct_esm_tracker(const std::string& shader_dir) {
    std::cout << "\n--- Test 6: Phase 3A 1-Kernel Direct ESM Homography Video Tracker ---\n";

    // 5a. 30-frame 1080p moving/rotating video stream (sync DirectEsmTracking)
    const auto stream_1080 = bench::generate_temporal_stream(1920, 1080, 30, 7777);
    std::vector<std::vector<bench::Detection>> sync_per_frame;
    {
        gpu_apriltags::DetectorConfig cfg{};
        cfg.families = {gpu_apriltags::TagFamilyId::Tag36h11};
        cfg.quad_decimate = 1.0f;
        cfg.refine_edges = true;
        cfg.roi.mode = gpu_apriltags::RoiMode::DirectEsmTracking;
        cfg.roi.temporal_refresh_interval = 15;
        cfg.shader_dir = shader_dir;

        gpu_apriltags::GpuAprilTagDetector det(cfg);
        det.warmup(1920, 1080);

        int total_tp = 0, total_gt = 0, total_fp = 0, order_err = 0;
        int esm_frames = 0;
        double sum_sq = 0.0;
        double sum_esm_gpu_ms = 0.0;
        double sum_esm_wall_ms = 0.0;
        bool all_cov_spd = true;

        for (size_t f = 0; f < stream_1080.size(); ++f) {
            const auto& sc = stream_1080[f];
            auto sb = upload_shared(det, sc.image.data(), sc.width, sc.height);
            const auto res = det.detect(sb);
            const auto b_dets = to_bench_dets(res.detections);
            sync_per_frame.push_back(b_dets);
            const auto st = bench::evaluate_detections(sc.ground_truth, b_dets);
            total_tp += st.tp;
            total_gt += st.gt_count;
            total_fp += st.fp;
            order_err += st.corner_order_mismatches;
            sum_sq += st.rms_corner_err_px * st.rms_corner_err_px * 4.0 * st.tp;

            if (res.stats.active_tiles == 0u && res.stats.final_detections > 0u) {
                ++esm_frames;
                sum_esm_gpu_ms += res.stats.timings.total_gpu_ms;
                sum_esm_wall_ms += res.stats.timings.total_wall_ms;
            }
            for (const auto& d : res.detections) {
                if (!d.has_corner_cov) {
                    all_cov_spd = false;
                } else {
                    for (int c = 0; c < 4; ++c) {
                        const double sxx = d.corner_cov[c][0];
                        const double sxy = d.corner_cov[c][1];
                        const double syy = d.corner_cov[c][2];
                        if (!(sxx > 0.0 && syy > 0.0 && (sxx * syy - sxy * sxy) > 0.0)) {
                            all_cov_spd = false;
                        }
                    }
                }
            }
        }

        const double rms = (total_tp > 0) ? std::sqrt(sum_sq / (4.0 * total_tp)) : 999.0;
        const double avg_gpu = (esm_frames > 0) ? (sum_esm_gpu_ms / esm_frames) : 0.0;
        const double avg_wall = (esm_frames > 0) ? (sum_esm_wall_ms / esm_frames) : 0.0;

        std::ostringstream oss;
        oss << "DirectEsmTracking 30-frame 1080p stream -> TP=" << total_tp << "/" << total_gt
            << " FP=" << total_fp << " order_err=" << order_err
            << " rms=" << std::fixed << std::setprecision(4) << rms << "px"
            << " esm_frames=" << esm_frames << "/30"
            << " avg_esm_gpu=" << std::setprecision(3) << avg_gpu << "ms"
            << " avg_esm_wall=" << avg_wall << "ms"
            << " cov_spd=" << (all_cov_spd ? "yes" : "no");
        check(total_tp == total_gt && total_fp == 0 && order_err == 0 &&
              rms < 0.05 && esm_frames >= 26 && all_cov_spd,
              oss.str());
    }

    // 5b. Pipelined detect_async (depth=2) parity on 30-frame 1080p stream
    {
        gpu_apriltags::DetectorConfig cfg{};
        cfg.families = {gpu_apriltags::TagFamilyId::Tag36h11};
        cfg.quad_decimate = 1.0f;
        cfg.refine_edges = true;
        cfg.inflight_frames = 2;
        cfg.roi.mode = gpu_apriltags::RoiMode::DirectEsmTracking;
        cfg.roi.temporal_refresh_interval = 15;
        cfg.shader_dir = shader_dir;

        gpu_apriltags::GpuAprilTagDetector det(cfg);
        det.warmup(1920, 1080);

        constexpr size_t kDepth = 2;
        std::vector<gpu_apriltags::SharedImageBuffer> ring;
        ring.reserve(kDepth);
        for (size_t i = 0; i < kDepth; ++i) {
            ring.push_back(det.allocate_shared_image(1920, 1080, 64));
        }

        auto copy_into = [](gpu_apriltags::SharedImageBuffer& sb, const bench::TestScene& sc) {
            uint8_t* dst = sb.data();
            const uint32_t stride = sb.stride();
            for (int y = 0; y < sc.height; ++y) {
                std::memcpy(dst + static_cast<size_t>(y) * stride,
                            sc.image.data() + static_cast<size_t>(y) * sc.width,
                            static_cast<size_t>(sc.width));
            }
        };

        std::vector<gpu_apriltags::AsyncTicket> tickets(kDepth);
        std::vector<bool> active(kDepth, false);
        std::vector<size_t> slot_frame(kDepth, 0);

        int total_tp = 0, total_gt = 0, total_fp = 0, esm_frames = 0;
        double sum_sq = 0.0;
        double max_sync_diff = 0.0;

        auto finish_slot = [&](size_t s) {
            if (!active[s]) return;
            const auto res = tickets[s].wait();
            active[s] = false;
            const size_t fi = slot_frame[s];
            const auto b_dets = to_bench_dets(res.detections);
            const auto st = bench::evaluate_detections(stream_1080[fi].ground_truth, b_dets);
            total_tp += st.tp;
            total_gt += st.gt_count;
            total_fp += st.fp;
            sum_sq += st.rms_corner_err_px * st.rms_corner_err_px * 4.0 * st.tp;
            if (res.stats.active_tiles == 0u && res.stats.final_detections > 0u) ++esm_frames;

            int matched = 0;
            const double diff = rms_corner_diff_vs_cpu(b_dets, sync_per_frame[fi], matched);
            if (matched == st.gt_count) max_sync_diff = std::max(max_sync_diff, diff);
        };

        for (size_t f = 0; f < stream_1080.size(); ++f) {
            const size_t s = f % kDepth;
            finish_slot(s);
            copy_into(ring[s], stream_1080[f]);
            tickets[s] = det.detect_async(ring[s]);
            slot_frame[s] = f;
            active[s] = true;
        }
        for (size_t s = 0; s < kDepth; ++s) finish_slot(s);

        const double rms = (total_tp > 0) ? std::sqrt(sum_sq / (4.0 * total_tp)) : 999.0;
        std::ostringstream oss;
        oss << "DirectEsmTracking pipelined detect_async (depth=2) -> TP=" << total_tp << "/" << total_gt
            << " FP=" << total_fp << " rms=" << std::fixed << std::setprecision(4) << rms << "px"
            << " max_diff_vs_sync=" << max_sync_diff << "px"
            << " esm_frames=" << esm_frames << "/30";
        check(total_tp == total_gt && total_fp == 0 && rms < 0.05 &&
              max_sync_diff < 0.08 && esm_frames >= 24,
              oss.str());
    }

    // 5c. Fast motion (~22 px/frame) + rotation (6 deg/frame) + sudden 28 px jump
    {
        gpu_apriltags::DetectorConfig cfg{};
        cfg.families = {gpu_apriltags::TagFamilyId::Tag36h11};
        cfg.roi.mode = gpu_apriltags::RoiMode::DirectEsmTracking;
        cfg.roi.temporal_refresh_interval = 30;
        cfg.roi.esm_max_corner_shift_px = 45.0f;
        cfg.shader_dir = shader_dir;

        gpu_apriltags::GpuAprilTagDetector det(cfg);
        det.warmup(1280, 720);

        int tp = 0, gt = 0, fp = 0, esm_frames = 0;
        double sum_sq = 0.0;
        double cx = 240.0, cy = 220.0;
        for (int f = 0; f < 10; ++f) {
            if (f > 0) {
                cx += 22.0;
                cy += 10.0;
                if (f == 5) {
                    // Sudden unpredicted 28 px acceleration jump!
                    cx += 24.0;
                    cy += 14.0;
                }
            }
            bench::TagPlacement p{};
            p.id = 19;
            p.cx = cx;
            p.cy = cy;
            p.size_px = 110.0;
            p.roll_deg = -10.0 + 6.0 * f;
            p.pitch_deg = 12.0 * std::sin(0.4 * f);
            p.yaw_deg = 14.0 * std::cos(0.3 * f);
            const auto sc = bench::generate_single_tag_scene(1280, 720, p, 128.0, 2.0, 0.0, 4100u + f);
            auto sb = upload_shared(det, sc.image.data(), sc.width, sc.height);
            const auto res = det.detect(sb);
            const auto st = bench::evaluate_detections(sc.ground_truth, to_bench_dets(res.detections));
            tp += st.tp;
            gt += st.gt_count;
            fp += st.fp;
            sum_sq += st.rms_corner_err_px * st.rms_corner_err_px * 4.0 * st.tp;
            if (res.stats.active_tiles == 0u && res.stats.final_detections > 0u) ++esm_frames;
        }
        const double rms = (tp > 0) ? std::sqrt(sum_sq / (4.0 * tp)) : 999.0;
        std::ostringstream oss;
        oss << "DirectEsmTracking fast motion (22px/f + 28px jump + 6deg/f) -> TP=" << tp << "/" << gt
            << " FP=" << fp << " rms=" << std::fixed << std::setprecision(4) << rms << "px"
            << " esm_frames=" << esm_frames << "/9";
        check(tp == gt && fp == 0 && rms < 0.06 && esm_frames >= 7, oss.str());
    }

    // 5d. Track-loss automatic recovery (full occlusion / blank -> reappearance far away)
    {
        gpu_apriltags::DetectorConfig cfg{};
        cfg.families = {gpu_apriltags::TagFamilyId::Tag36h11};
        cfg.roi.mode = gpu_apriltags::RoiMode::DirectEsmTracking;
        cfg.roi.temporal_refresh_interval = 30;
        cfg.shader_dir = shader_dir;

        gpu_apriltags::GpuAprilTagDetector det(cfg);
        det.warmup(640, 480);

        bench::TagPlacement p{};
        p.id = 42;
        p.cx = 200.0;
        p.cy = 200.0;
        p.size_px = 96.0;
        p.roll_deg = 12.0;

        // Frame 0: keyframe acquire
        auto sc0 = bench::generate_single_tag_scene(640, 480, p, 128.0, 2.0, 0.0, 5000);
        auto r0 = det.detect(upload_shared(det, sc0.image.data(), 640, 480));

        // Frame 1: smooth ESM track
        p.cx += 4.0; p.cy += 3.0;
        auto sc1 = bench::generate_single_tag_scene(640, 480, p, 128.0, 2.0, 0.0, 5001);
        auto r1 = det.detect(upload_shared(det, sc1.image.data(), 640, 480));

        // Frame 2: tag disappears completely (blank frame -> must report 0 dets, 0 FP!)
        std::vector<uint8_t> blank(640u * 480u, 128);
        auto r2 = det.detect(upload_shared(det, blank.data(), 640, 480));

        // Frame 3: tag reappears 220 px away -> automatic keyframe reacquisition!
        p.cx = 430.0; p.cy = 310.0; p.roll_deg = -35.0;
        auto sc3 = bench::generate_single_tag_scene(640, 480, p, 128.0, 2.0, 0.0, 5003);
        auto r3 = det.detect(upload_shared(det, sc3.image.data(), 640, 480));

        // Frame 4: resumes fast 1-kernel ESM tracking at new location
        p.cx += 3.5; p.cy -= 2.5;
        auto sc4 = bench::generate_single_tag_scene(640, 480, p, 128.0, 2.0, 0.0, 5004);
        auto r4 = det.detect(upload_shared(det, sc4.image.data(), 640, 480));

        const bool ok = (r0.detections.size() == 1 && r0.detections[0].id == 42) &&
                        (r1.detections.size() == 1 && r1.detections[0].id == 42 && r1.stats.active_tiles == 0u) &&
                        (r2.detections.empty()) &&
                        (r3.detections.size() == 1 && r3.detections[0].id == 42) &&
                        (r4.detections.size() == 1 && r4.detections[0].id == 42 && r4.stats.active_tiles == 0u);
        std::ostringstream oss;
        oss << "DirectEsmTracking track-loss & auto-recovery -> f0=" << r0.detections.size()
            << " f1=" << r1.detections.size() << "(esm=" << (r1.stats.active_tiles == 0u ? "yes" : "no") << ")"
            << " f2_blank=" << r2.detections.size()
            << " f3_reacq=" << r3.detections.size()
            << " f4_resume=" << r4.detections.size() << "(esm=" << (r4.stats.active_tiles == 0u ? "yes" : "no") << ")";
        check(ok, oss.str());
    }

    // 5e. Calibrated Lens Distortion Moving-Tag ESM Tracking (Brown-Conrady & Kannala-Brandt)
    {
        const int W = 800, H = 600;
        const float fx = 460.0f, fy = 460.0f, cx = 400.0f, cy = 300.0f;

        auto run_distorted_sequence = [&](gpu_apriltags::DistortionModel model,
                                          float k1, float k2, const char* label) {
            auto distort_pt = [&](float ux, float uy) -> std::array<float, 2> {
                const float x = (ux - cx) / fx;
                const float y = (uy - cy) / fy;
                if (model == gpu_apriltags::DistortionModel::KannalaBrandt) {
                    const float r = std::hypot(x, y);
                    if (r < 1e-6f) return {ux, uy};
                    const float th = std::atan(r);
                    const float t2 = th * th;
                    const float thd = th * (1.0f + k1 * t2 + k2 * t2 * t2);
                    const float s = thd / r;
                    return {fx * (s * x) + cx, fy * (s * y) + cy};
                }
                const float r2 = x * x + y * y;
                const float K = 1.0f + k1 * r2 + k2 * r2 * r2;
                return {fx * (x * K) + cx, fy * (y * K) + cy};
            };
            auto undistort_pt = [&](float dx, float dy) -> std::array<float, 2> {
                const float xd = (dx - cx) / fx;
                const float yd = (dy - cy) / fy;
                if (model == gpu_apriltags::DistortionModel::KannalaBrandt) {
                    const float rd = std::hypot(xd, yd);
                    if (rd < 1e-6f) return {dx, dy};
                    float th = std::min(rd, 1.45f);
                    for (int it = 0; it < 8; ++it) {
                        const float t2 = th * th;
                        const float f = th * (1.0f + k1 * t2 + k2 * t2 * t2) - rd;
                        const float df = 1.0f + 3.0f * k1 * t2 + 5.0f * k2 * t2 * t2;
                        th = std::clamp(th - f / std::max(std::fabs(df), 1e-5f), 0.0f, 1.52f);
                    }
                    const float s = std::tan(th) / rd;
                    return {fx * (xd * s) + cx, fy * (yd * s) + cy};
                }
                float x = xd, y = yd;
                for (int it = 0; it < 8; ++it) {
                    const float r2 = x * x + y * y;
                    const float K = 1.0f + k1 * r2 + k2 * r2 * r2;
                    const float dK = k1 + 2.0f * k2 * r2;
                    const float fxv = x * K - xd;
                    const float fyv = y * K - yd;
                    const float j00 = K + 2.0f * x * x * dK;
                    const float j01 = 2.0f * x * y * dK;
                    const float j11 = K + 2.0f * y * y * dK;
                    const float det = j00 * j11 - j01 * j01;
                    x -= (j11 * fxv - j01 * fyv) / det;
                    y -= (-j01 * fxv + j00 * fyv) / det;
                }
                return {fx * x + cx, fy * y + cy};
            };

            gpu_apriltags::DetectorConfig cfg{};
            cfg.families = {gpu_apriltags::TagFamilyId::Tag36h11};
            cfg.refine_edges = true;
            cfg.roi.mode = gpu_apriltags::RoiMode::DirectEsmTracking;
            cfg.roi.temporal_refresh_interval = 20;
            cfg.shader_dir = shader_dir;
            cfg.camera.model = model;
            cfg.camera.fx = fx; cfg.camera.fy = fy;
            cfg.camera.cx = cx; cfg.camera.cy = cy;
            cfg.camera.k1 = k1; cfg.camera.k2 = k2;

            gpu_apriltags::GpuAprilTagDetector det(cfg);
            det.warmup(W, H);

            int tp = 0, gt = 0, fp = 0, esm_frames = 0;
            double sum_sq_esm = 0.0;
            int esm_tp = 0;

            for (int f = 0; f < 6; ++f) {
                bench::TagPlacement p{};
                p.id = 23;
                p.cx = 170.0 + 10.0 * f;
                p.cy = 145.0 + 7.0 * f;
                p.size_px = 145.0;
                p.roll_deg = 12.0 + 2.5 * f;
                p.pitch_deg = 10.0;
                const auto undist_sc = bench::generate_single_tag_scene(W, H, p, 128.0, 0.0, 0.0, 6100u + f);

                std::vector<uint8_t> dist_img(static_cast<size_t>(W) * H, 128);
                for (int y = 0; y < H; ++y) {
                    for (int x = 0; x < W; ++x) {
                        auto u = undistort_pt(x + 0.5f, y + 0.5f);
                        const float sx = u[0] - 0.5f, sy = u[1] - 0.5f;
                        const int x0 = static_cast<int>(std::floor(sx));
                        const int y0 = static_cast<int>(std::floor(sy));
                        if (x0 >= 0 && y0 >= 0 && x0 + 1 < W && y0 + 1 < H) {
                            const float a = sx - x0, b = sy - y0;
                            const float v00 = undist_sc.image[y0 * W + x0];
                            const float v10 = undist_sc.image[y0 * W + x0 + 1];
                            const float v01 = undist_sc.image[(y0 + 1) * W + x0];
                            const float v11 = undist_sc.image[(y0 + 1) * W + x0 + 1];
                            const float v = (v00 + a * (v10 - v00)) * (1.0f - b) + (v01 + a * (v11 - v01)) * b;
                            dist_img[y * W + x] = static_cast<uint8_t>(std::clamp(std::lround(v), 0L, 255L));
                        }
                    }
                }

                bench::TestScene dist_sc = undist_sc;
                dist_sc.image = dist_img;
                for (int c = 0; c < 4; ++c) {
                    auto dp = distort_pt(static_cast<float>(undist_sc.ground_truth[0].corners[c][0]),
                                         static_cast<float>(undist_sc.ground_truth[0].corners[c][1]));
                    dist_sc.ground_truth[0].corners[c] = {dp[0], dp[1]};
                }

                const auto res = det.detect(upload_shared(det, dist_sc.image.data(), W, H));
                const auto st = bench::evaluate_detections(dist_sc.ground_truth, to_bench_dets(res.detections));
                tp += st.tp;
                gt += st.gt_count;
                fp += st.fp;
                if (res.stats.active_tiles == 0u && res.stats.final_detections > 0u) {
                    ++esm_frames;
                    esm_tp += st.tp;
                    sum_sq_esm += st.rms_corner_err_px * st.rms_corner_err_px * 4.0 * st.tp;
                }
            }
            const double esm_rms = (esm_tp > 0) ? std::sqrt(sum_sq_esm / (4.0 * esm_tp)) : 999.0;
            std::ostringstream oss;
            oss << "DirectEsmTracking distorted sequence (" << label << ") -> TP=" << tp << "/" << gt
                << " FP=" << fp << " esm_frames=" << esm_frames << "/5"
                << " esm_rms=" << std::fixed << std::setprecision(4) << esm_rms << "px";
            check(tp == gt && fp == 0 && esm_frames == 5 && esm_rms < 0.20, oss.str());
        };

        run_distorted_sequence(gpu_apriltags::DistortionModel::BrownConrady, -0.28f, 0.08f, "Brown-Conrady");
        run_distorted_sequence(gpu_apriltags::DistortionModel::KannalaBrandt, -0.05f, 0.01f, "Kannala-Brandt");
    }

    // 5f. Reversed-border family (tagStandard41h12) ESM tracking
    {
        gpu_apriltags::DetectorConfig cfg{};
        cfg.families = {gpu_apriltags::TagFamilyId::TagStandard41h12};
        cfg.roi.mode = gpu_apriltags::RoiMode::DirectEsmTracking;
        cfg.roi.temporal_refresh_interval = 20;
        cfg.shader_dir = shader_dir;

        gpu_apriltags::GpuAprilTagDetector det(cfg);
        det.warmup(640, 480);

        int tp = 0, gt = 0, fp = 0, esm_frames = 0;
        double sum_sq = 0.0;
        for (int f = 0; f < 6; ++f) {
            bench::TagPlacement p{};
            p.id = 123;
            p.cx = 280.0 + 6.5 * f;
            p.cy = 220.0 + 4.0 * f;
            p.size_px = 110.0;
            p.roll_deg = 25.0 + 3.0 * f;
            p.pitch_deg = 12.0;
            const auto sc = bench::generate_family_tag_scene("tagStandard41h12", 640, 480, p, 128.0, 2.0, 0.0, 7100u + f);
            const auto res = det.detect(upload_shared(det, sc.image.data(), 640, 480));
            const auto st = bench::evaluate_detections(sc.ground_truth, to_bench_dets(res.detections));
            tp += st.tp;
            gt += st.gt_count;
            fp += st.fp;
            sum_sq += st.rms_corner_err_px * st.rms_corner_err_px * 4.0 * st.tp;
            if (res.stats.active_tiles == 0u && res.stats.final_detections > 0u) ++esm_frames;
        }
        const double rms = (tp > 0) ? std::sqrt(sum_sq / (4.0 * tp)) : 999.0;
        std::ostringstream oss;
        oss << "DirectEsmTracking reversed-border tagStandard41h12 -> TP=" << tp << "/" << gt
            << " FP=" << fp << " esm_frames=" << esm_frames << "/5"
            << " rms=" << std::fixed << std::setprecision(4) << rms << "px";
        check(tp == gt && fp == 0 && esm_frames == 5 && rms < 0.06, oss.str());
    }
}

void test_sparse_megakernel(const std::string& shader_dir) {
    std::cout << "\n--- Test 7: Phase 3B SparseMegakernel (16 Scenes, Multi-Family, Odd Dims, Async, Distortion, Cov) ---\n";
    const auto suite = bench::generate_standard_suite();

    // 7a. All 16 standard scenes at min_tag_px=22 and min_tag_px=16
    for (uint32_t min_px : {22u, 16u}) {
        gpu_apriltags::DetectorConfig cfg{};
        cfg.families = {gpu_apriltags::TagFamilyId::Tag36h11};
        cfg.pipeline_mode = gpu_apriltags::PipelineMode::SparseMegakernel;
        cfg.min_tag_px = min_px;
        cfg.refine_edges = true;
        cfg.max_hamming = 2;
        cfg.shader_dir = shader_dir;

        gpu_apriltags::GpuAprilTagDetector det(cfg);
        for (const auto& sc : suite) {
            auto sb = upload_shared(det, sc.image.data(), sc.width, sc.height);
            const auto res = det.detect(sb);
            const auto st = bench::evaluate_detections(sc.ground_truth, to_bench_dets(res.detections));

            std::ostringstream oss;
            oss << "Sparse(min" << min_px << ") " << sc.name
                << " | TP=" << st.tp << "/" << st.gt_count
                << " FP=" << st.fp
                << " rms=" << std::fixed << std::setprecision(3) << st.rms_corner_err_px << "px"
                << " crops=" << res.stats.candidate_quads
                << " ovfl=0x" << std::hex << res.stats.overflow_flags << std::dec;

            const bool no_ovfl = (res.stats.overflow_flags == 0);
            bool ok = false;
            if (sc.type == bench::SceneType::Sparse) {
                ok = no_ovfl && st.tp == st.gt_count && st.fp == 0 &&
                     st.corner_order_mismatches == 0 && st.rms_corner_err_px < 0.25;
            } else if (sc.type == bench::SceneType::Dense) {
                ok = no_ovfl && st.tp == st.gt_count && st.fp == 0 &&
                     st.corner_order_mismatches == 0 && st.rms_corner_err_px < 0.25;
            } else if (sc.type == bench::SceneType::Challenging) {
                ok = no_ovfl && st.tp == st.gt_count && st.fp == 0 &&
                     st.corner_order_mismatches == 0 && st.rms_corner_err_px < 0.50;
            } else {
                ok = no_ovfl && st.fp == 0 && st.det_count == 0;
            }
            if (!ok && (!res.detections.empty() || st.tp < st.gt_count)) {
                for (const auto& d : res.detections) {
                    oss << "\n       det id=" << d.id << " h=" << d.hamming
                        << " margin=" << std::setprecision(1) << d.decision_margin
                        << " ctr=(" << d.center[0] << "," << d.center[1] << ")";
                }
            }
            check(ok, oss.str());
        }
    }

    // 7b. All 4 families individually & combined (including tagStandard41h12 reversed border!)
    struct FamCase {
        gpu_apriltags::TagFamilyId fam_id;
        const char* name;
        int tag_id;
    };
    const FamCase cases[4] = {
        {gpu_apriltags::TagFamilyId::Tag36h11, "tag36h11", 42},
        {gpu_apriltags::TagFamilyId::Tag25h9, "tag25h9", 12},
        {gpu_apriltags::TagFamilyId::Tag16h5, "tag16h5", 7},
        {gpu_apriltags::TagFamilyId::TagStandard41h12, "tagStandard41h12", 123},
    };
    for (const auto& c : cases) {
        bench::TagPlacement p{};
        p.id = c.tag_id;
        p.cx = 320.25;
        p.cy = 240.75;
        p.size_px = 110.0;
        p.roll_deg = 33.0;
        p.pitch_deg = 14.0;
        p.yaw_deg = -16.0;
        const auto sc = bench::generate_family_tag_scene(c.name, 640, 480, p);

        gpu_apriltags::DetectorConfig cfg{};
        cfg.families = {c.fam_id};
        cfg.pipeline_mode = gpu_apriltags::PipelineMode::SparseMegakernel;
        cfg.min_tag_px = 22;
        cfg.refine_edges = true;
        cfg.shader_dir = shader_dir;

        gpu_apriltags::GpuAprilTagDetector det(cfg);
        auto sb = upload_shared(det, sc.image.data(), sc.width, sc.height);
        const auto res = det.detect(sb);
        const auto st = bench::evaluate_detections(sc.ground_truth, to_bench_dets(res.detections));
        const bool fam_match = (!res.detections.empty() && res.detections[0].family == c.fam_id);

        std::ostringstream oss;
        oss << "Sparse single-family " << c.name << " id=" << c.tag_id
            << " -> TP=" << st.tp << "/" << st.gt_count << " FP=" << st.fp
            << " fam_ok=" << (fam_match ? "yes" : "no")
            << " rms=" << std::fixed << std::setprecision(3) << st.rms_corner_err_px << "px";
        check(st.tp == 1 && st.fp == 0 && fam_match &&
              st.corner_order_mismatches == 0 && st.rms_corner_err_px < 0.25, oss.str());
    }

    {
        gpu_apriltags::DetectorConfig multi_cfg{};
        multi_cfg.families = {
            gpu_apriltags::TagFamilyId::Tag36h11,
            gpu_apriltags::TagFamilyId::Tag25h9,
            gpu_apriltags::TagFamilyId::Tag16h5,
            gpu_apriltags::TagFamilyId::TagStandard41h12,
        };
        multi_cfg.pipeline_mode = gpu_apriltags::PipelineMode::SparseMegakernel;
        multi_cfg.min_tag_px = 22;
        multi_cfg.refine_edges = true;
        multi_cfg.shader_dir = shader_dir;
        gpu_apriltags::GpuAprilTagDetector multi_det(multi_cfg);

        for (const auto& c : cases) {
            bench::TagPlacement p{};
            p.id = c.tag_id;
            p.cx = 320.0;
            p.cy = 240.0;
            p.size_px = 110.0;
            p.roll_deg = 120.0;
            const auto sc = bench::generate_family_tag_scene(c.name, 640, 480, p);
            auto sb = upload_shared(multi_det, sc.image.data(), sc.width, sc.height);
            const auto res = multi_det.detect(sb);
            bool found_exact = false;
            for (const auto& d : res.detections) {
                if (d.family == c.fam_id && d.id == c.tag_id) found_exact = true;
            }
            std::ostringstream oss;
            oss << "Sparse multi-family on " << c.name << " id=" << c.tag_id
                << " -> found=" << (found_exact ? "yes" : "no")
                << " total_dets=" << res.detections.size();
            check(found_exact, oss.str());
        }
    }

    // 7c. Blank, uniform random noise, odd dims (643x481, 1277x719), ImageView vs Shared vs Async
    {
        gpu_apriltags::DetectorConfig cfg{};
        cfg.families = {gpu_apriltags::TagFamilyId::Tag36h11};
        cfg.pipeline_mode = gpu_apriltags::PipelineMode::SparseMegakernel;
        cfg.min_tag_px = 22;
        cfg.refine_edges = true;
        cfg.inflight_frames = 2;
        cfg.shader_dir = shader_dir;
        gpu_apriltags::GpuAprilTagDetector det(cfg);

        std::vector<uint8_t> blank(1280u * 720u, 128);
        const auto r_blank = det.detect(gpu_apriltags::ImageView{blank.data(), 1280, 720, 1280});
        check(r_blank.detections.empty() && r_blank.stats.overflow_flags == 0,
              "Sparse blank 1280x720 -> 0 dets");

        std::vector<uint8_t> noise(1280u * 720u);
        std::mt19937 rng(2025);
        std::uniform_int_distribution<int> dist(0, 255);
        for (auto& px : noise) px = static_cast<uint8_t>(dist(rng));
        const auto r_noise = det.detect(gpu_apriltags::ImageView{noise.data(), 1280, 720, 1280});
        check(r_noise.detections.empty(), "Sparse 100% random noise 1280x720 -> 0 dets");

        for (const auto& dim : std::vector<std::pair<int, int>>{{643, 481}, {1277, 719}}) {
            bench::TagPlacement p{};
            p.id = 88;
            p.cx = dim.first * 0.52;
            p.cy = dim.second * 0.48;
            p.size_px = 96.0;
            p.roll_deg = 22.0;
            p.pitch_deg = 15.0;
            p.yaw_deg = -10.0;
            const auto sc = bench::generate_single_tag_scene(dim.first, dim.second, p, 110.0, 2.5, 0.0, 777);
            auto sb = upload_shared(det, sc.image.data(), sc.width, sc.height);
            const auto res = det.detect(sb);
            const auto st = bench::evaluate_detections(sc.ground_truth, to_bench_dets(res.detections));
            std::ostringstream oss;
            oss << "Sparse odd dims " << dim.first << "x" << dim.second
                << " -> TP=" << st.tp << "/" << st.gt_count << " FP=" << st.fp
                << " rms=" << std::fixed << std::setprecision(3) << st.rms_corner_err_px << "px";
            check(st.tp == 1 && st.fp == 0 && st.rms_corner_err_px < 0.25, oss.str());
        }

        const auto sc = bench::generate_benchmark_scene({1280, 720, bench::SceneType::Sparse, 4242});
        gpu_apriltags::ImageView hv{sc.image.data(), 1280, 720, 1280};
        auto sb = upload_shared(det, sc.image.data(), 1280, 720);
        const auto r_view = det.detect(hv);
        const auto r_shared = det.detect(sb);
        auto t1 = det.detect_async(sb);
        auto t2 = det.detect_async(sb);
        const auto r_a1 = t1.wait();
        const auto r_a2 = t2.wait();

        const auto dv = to_bench_dets(r_view.detections);
        const auto ds = to_bench_dets(r_shared.detections);
        const auto da1 = to_bench_dets(r_a1.detections);
        const auto da2 = to_bench_dets(r_a2.detections);
        int m1 = 0, m2 = 0, m3 = 0;
        const double d_vs = rms_corner_diff_vs_cpu(dv, ds, m1);
        const double d_sa1 = rms_corner_diff_vs_cpu(ds, da1, m2);
        const double d_sa2 = rms_corner_diff_vs_cpu(ds, da2, m3);
        check(dv.size() == sc.ground_truth.size() && ds.size() == dv.size() &&
              da1.size() == dv.size() && da2.size() == dv.size() &&
              m1 == static_cast<int>(dv.size()) && m2 == static_cast<int>(dv.size()) &&
              m3 == static_cast<int>(dv.size()) && d_vs < 1e-3 && d_sa1 < 1e-3 && d_sa2 < 1e-3,
              "Sparse ImageView vs SharedImageBuffer vs 2-in-flight detect_async parity");
    }

    // 7d. Brown-Conrady distorted tag + SPD corner_cov
    {
        const int W = 640, H = 480;
        const float fx = 360.0f, fy = 360.0f, cx = 320.0f, cy = 240.0f;
        const float k1 = -0.32f, k2 = 0.10f;

        bench::TagPlacement p{};
        p.id = 19;
        p.cx = 175.0;
        p.cy = 135.0;
        p.size_px = 115.0;
        p.roll_deg = 12.0;
        const auto undist_sc = bench::generate_single_tag_scene(W, H, p, 128.0, 0.0, 0.0, 999);

        auto distort_pt = [&](float ux, float uy) -> std::array<float, 2> {
            float x = (ux - cx) / fx;
            float y = (uy - cy) / fy;
            float r2 = x * x + y * y;
            float K = 1.0f + k1 * r2 + k2 * r2 * r2;
            return {fx * (x * K) + cx, fy * (y * K) + cy};
        };
        auto undistort_pt = [&](float dx, float dy) -> std::array<float, 2> {
            float xd = (dx - cx) / fx;
            float yd = (dy - cy) / fy;
            float x = xd, y = yd;
            for (int it = 0; it < 12; ++it) {
                float r2 = x * x + y * y;
                float K = 1.0f + k1 * r2 + k2 * r2 * r2;
                float dK = k1 + 2.0f * k2 * r2;
                float fxv = x * K - xd;
                float fyv = y * K - yd;
                float j00 = K + 2.0f * x * x * dK;
                float j01 = 2.0f * x * y * dK;
                float j11 = K + 2.0f * y * y * dK;
                float det = j00 * j11 - j01 * j01;
                x -= (j11 * fxv - j01 * fyv) / det;
                y -= (-j01 * fxv + j00 * fyv) / det;
            }
            return {fx * x + cx, fy * y + cy};
        };

        std::vector<uint8_t> dist_img(static_cast<size_t>(W) * H, 128);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                auto u = undistort_pt(x + 0.5f, y + 0.5f);
                float sx = u[0] - 0.5f;
                float sy = u[1] - 0.5f;
                int x0 = static_cast<int>(std::floor(sx));
                int y0 = static_cast<int>(std::floor(sy));
                if (x0 >= 0 && y0 >= 0 && x0 + 1 < W && y0 + 1 < H) {
                    float a = sx - x0, b = sy - y0;
                    float v00 = undist_sc.image[y0 * W + x0];
                    float v10 = undist_sc.image[y0 * W + x0 + 1];
                    float v01 = undist_sc.image[(y0 + 1) * W + x0];
                    float v11 = undist_sc.image[(y0 + 1) * W + x0 + 1];
                    float v = (v00 + a * (v10 - v00)) * (1.0f - b) + (v01 + a * (v11 - v01)) * b;
                    dist_img[y * W + x] = static_cast<uint8_t>(std::clamp(std::lround(v), 0L, 255L));
                }
            }
        }
        bench::TestScene dist_sc = undist_sc;
        dist_sc.image = dist_img;
        for (int c = 0; c < 4; ++c) {
            auto dp = distort_pt(static_cast<float>(undist_sc.ground_truth[0].corners[c][0]),
                                 static_cast<float>(undist_sc.ground_truth[0].corners[c][1]));
            dist_sc.ground_truth[0].corners[c] = {dp[0], dp[1]};
        }

        gpu_apriltags::DetectorConfig cfg{};
        cfg.families = {gpu_apriltags::TagFamilyId::Tag36h11};
        cfg.pipeline_mode = gpu_apriltags::PipelineMode::SparseMegakernel;
        cfg.min_tag_px = 22;
        cfg.refine_edges = true;
        cfg.shader_dir = shader_dir;
        cfg.camera.model = gpu_apriltags::DistortionModel::BrownConrady;
        cfg.camera.fx = fx;
        cfg.camera.fy = fy;
        cfg.camera.cx = cx;
        cfg.camera.cy = cy;
        cfg.camera.k1 = k1;
        cfg.camera.k2 = k2;

        gpu_apriltags::GpuAprilTagDetector det(cfg);
        auto sb = upload_shared(det, dist_sc.image.data(), W, H);
        const auto res = det.detect(sb);
        const auto st = bench::evaluate_detections(dist_sc.ground_truth, to_bench_dets(res.detections));
        bool cov_spd = (!res.detections.empty() && res.detections[0].has_corner_cov);
        if (cov_spd) {
            for (int c = 0; c < 4; ++c) {
                const float sxx = res.detections[0].corner_cov[c][0];
                const float sxy = res.detections[0].corner_cov[c][1];
                const float syy = res.detections[0].corner_cov[c][2];
                if (!std::isfinite(sxx) || !std::isfinite(sxy) || !std::isfinite(syy) ||
                    sxx <= 0.0f || syy <= 0.0f || (sxx * syy - sxy * sxy) <= 0.0f) {
                    cov_spd = false;
                }
            }
        }
        std::ostringstream oss;
        oss << "Sparse Brown-Conrady distortion + SPD corner_cov -> TP=" << st.tp << "/" << st.gt_count
            << " FP=" << st.fp << " rms=" << std::fixed << std::setprecision(3) << st.rms_corner_err_px
            << "px cov_spd=" << (cov_spd ? "yes" : "no");
        check(st.tp == 1 && st.fp == 0 && st.rms_corner_err_px < 0.35 && cov_spd, oss.str());
    }
}

void test_phase3_composability(const std::string& shader_dir) {
    std::cout << "\n--- Test 8: Phase 3A+3B+3C Full Composability (Sparse + Photometric, Sparse + ESM, Sparse + Batch) ---\n";

    // 8a. SparseMegakernel + Stage 6.5 Photometric Interior-Edge Refinement (same CB)
    {
        const auto sc = bench::generate_benchmark_scene({1280, 720, bench::SceneType::Dense, 8801});
        gpu_apriltags::DetectorConfig cfg{};
        cfg.families = {gpu_apriltags::TagFamilyId::Tag36h11};
        cfg.pipeline_mode = gpu_apriltags::PipelineMode::SparseMegakernel;
        cfg.min_tag_px = 22;
        cfg.refine_edges = true;
        cfg.refine_photometric_interior = true;
        cfg.photometric_max_iters = 5;
        cfg.shader_dir = shader_dir;

        gpu_apriltags::GpuAprilTagDetector det(cfg);
        auto sb = upload_shared(det, sc.image.data(), sc.width, sc.height);
        const auto res = det.detect(sb);
        const auto st = bench::evaluate_detections(sc.ground_truth, to_bench_dets(res.detections));
        bool all_cov_spd = (!res.detections.empty());
        for (const auto& d : res.detections) {
            if (!d.has_corner_cov) {
                all_cov_spd = false;
                break;
            }
            for (int c = 0; c < 4; ++c) {
                const float det_c = d.corner_cov[c][0] * d.corner_cov[c][2] -
                                    d.corner_cov[c][1] * d.corner_cov[c][1];
                if (!(d.corner_cov[c][0] > 0.0f && d.corner_cov[c][2] > 0.0f && det_c > 0.0f)) {
                    all_cov_spd = false;
                }
            }
        }
        std::ostringstream oss;
        oss << "SparseMegakernel + Stage 6.5 Photometric (720p dense) -> TP=" << st.tp << "/" << st.gt_count
            << " FP=" << st.fp << " rms=" << std::fixed << std::setprecision(4) << st.rms_corner_err_px
            << "px cov_spd=" << (all_cov_spd ? "yes" : "no");
        check(st.tp == st.gt_count && st.fp == 0 && st.rms_corner_err_px < 0.08 && all_cov_spd, oss.str());
    }

    // 8b. SparseMegakernel + DirectEsmTracking (fast Sparse keyframes + 1-kernel ESM inter-frames + track-loss recovery)
    {
        const auto stream = bench::generate_temporal_stream(1280, 720, 15, 8802);
        gpu_apriltags::DetectorConfig cfg{};
        cfg.families = {gpu_apriltags::TagFamilyId::Tag36h11};
        cfg.pipeline_mode = gpu_apriltags::PipelineMode::SparseMegakernel;
        cfg.min_tag_px = 22;
        cfg.refine_edges = true;
        cfg.roi.mode = gpu_apriltags::RoiMode::DirectEsmTracking;
        cfg.roi.temporal_refresh_interval = 10;
        cfg.shader_dir = shader_dir;

        gpu_apriltags::GpuAprilTagDetector det(cfg);
        det.warmup(1280, 720);

        int tp = 0, gt = 0, fp = 0, esm_frames = 0;
        double sum_sq = 0.0;
        for (size_t f = 0; f < stream.size(); ++f) {
            const auto& sc = stream[f];
            const auto res = det.detect(upload_shared(det, sc.image.data(), sc.width, sc.height));
            const auto st = bench::evaluate_detections(sc.ground_truth, to_bench_dets(res.detections));
            tp += st.tp;
            gt += st.gt_count;
            fp += st.fp;
            sum_sq += st.rms_corner_err_px * st.rms_corner_err_px * 4.0 * st.tp;
            if (res.stats.candidate_quads == 0u && res.stats.final_detections > 0u) ++esm_frames;
        }
        // Blank frame + reacquire via SparseMegakernel
        std::vector<uint8_t> blank(1280u * 720u, 128);
        const auto r_blank = det.detect(upload_shared(det, blank.data(), 1280, 720));
        const auto r_reacq = det.detect(upload_shared(det, stream[0].image.data(), 1280, 720));
        const auto st_reacq = bench::evaluate_detections(stream[0].ground_truth, to_bench_dets(r_reacq.detections));
        const double rms = (tp > 0) ? std::sqrt(sum_sq / (4.0 * tp)) : 999.0;

        std::ostringstream oss;
        oss << "SparseMegakernel + DirectEsmTracking (15f + blank/reacq) -> TP=" << tp << "/" << gt
            << " FP=" << fp << " rms=" << std::fixed << std::setprecision(4) << rms
            << "px esm_frames=" << esm_frames << "/15 blank=" << r_blank.detections.size()
            << " reacq=" << st_reacq.tp << "/" << st_reacq.gt_count;
        check(tp == gt && fp == 0 && rms < 0.06 && esm_frames >= 12 &&
              r_blank.detections.empty() && st_reacq.tp == st_reacq.gt_count && st_reacq.fp == 0,
              oss.str());
    }

    // 8c. SparseMegakernel + Single-CB detect_batch() (4 heterogeneous views, photo=off & photo=on)
    {
        const auto sc0 = bench::generate_benchmark_scene({640, 480, bench::SceneType::Sparse, 8810});
        const auto sc1 = bench::generate_benchmark_scene({1280, 720, bench::SceneType::Dense, 8811});
        const auto sc2 = bench::generate_benchmark_scene({1920, 1080, bench::SceneType::Sparse, 8812});
        const auto sc3 = bench::generate_benchmark_scene({640, 480, bench::SceneType::Empty, 8813});
        const std::vector<const bench::TestScene*> scs = {&sc0, &sc1, &sc2, &sc3};

        for (bool use_photo : {false, true}) {
            gpu_apriltags::DetectorConfig cfg{};
            cfg.families = {gpu_apriltags::TagFamilyId::Tag36h11};
            cfg.pipeline_mode = gpu_apriltags::PipelineMode::SparseMegakernel;
            cfg.min_tag_px = 22;
            cfg.inflight_frames = 2;
            cfg.refine_photometric_interior = use_photo;
            cfg.shader_dir = shader_dir;

            gpu_apriltags::GpuAprilTagDetector det(cfg);
            std::vector<gpu_apriltags::SharedImageBuffer> sbs;
            std::vector<const gpu_apriltags::SharedImageBuffer*> ptrs;
            std::vector<gpu_apriltags::DetectionResult> ref_single;
            for (const auto* sc : scs) {
                sbs.push_back(upload_shared(det, sc->image.data(), sc->width, sc->height));
                ref_single.push_back(det.detect(sbs.back()));
            }
            for (auto& sb : sbs) ptrs.push_back(&sb);

            const auto batch_res = det.detect_batch(ptrs);
            bool ok = (batch_res.size() == scs.size());
            double max_diff = 0.0;
            for (size_t i = 0; i < scs.size() && ok; ++i) {
                const auto da = to_bench_dets(ref_single[i].detections);
                const auto db = to_bench_dets(batch_res[i].detections);
                if (da.size() != db.size()) {
                    ok = false;
                    break;
                }
                if (!da.empty()) {
                    int matched = 0;
                    const double d = rms_corner_diff_vs_cpu(da, db, matched);
                    if (matched != static_cast<int>(da.size())) ok = false;
                    max_diff = std::max(max_diff, d);
                }
            }
            std::ostringstream oss;
            oss << "SparseMegakernel + detect_batch 4-view parity (photo=" << (use_photo ? "on" : "off")
                << ") -> max_diff=" << std::fixed << std::setprecision(6) << max_diff << "px";
            check(ok && max_diff < 1e-4, oss.str());
        }
    }
}

std::string find_runfiles_shader_dir() {
    namespace fs = std::filesystem;
    std::vector<fs::path> candidates;
    candidates.emplace_back("shaders");
    candidates.emplace_back("external/gpu_apriltags/shaders");
    candidates.emplace_back("external/gpu_apriltags+/shaders");
    candidates.emplace_back("../gpu_apriltags/shaders");
    candidates.emplace_back("../gpu_apriltags+/shaders");
    if (const char* srcdir = std::getenv("TEST_SRCDIR")) {
        fs::path root(srcdir);
        candidates.push_back(root / "_main" / "shaders");
        candidates.push_back(root / "gpu_apriltags" / "shaders");
        candidates.push_back(root / "gpu_apriltags+" / "shaders");
        candidates.push_back(root / "_main" / "external" / "gpu_apriltags" / "shaders");
        candidates.push_back(root / "_main" / "external" / "gpu_apriltags+" / "shaders");
    }
    for (const auto& dir : candidates) {
        std::error_code ec;
        if (fs::is_regular_file(dir / "stage0_roi.metal", ec) &&
            fs::is_regular_file(dir.parent_path() / "include" / "gpu_apriltags" / "gpu_types.h", ec)) {
            return dir.string();
        }
    }
    return {};
}

void test_shader_cache_cold_concurrent_and_differential(const std::string& cli_shader_dir) {
    namespace fs = std::filesystem;
    std::cout << "\n--- Test 0: Cold Concurrent Embedded Shader Cache, Non-Poisoning, and Differential Parity ---\n";

    // 0a. Failed shader compilation on uncached shader_dir throws and must not poison embedded cache.
    {
        const char* tmp_base = std::getenv("TEST_TMPDIR");
        fs::path bad_root = (tmp_base && tmp_base[0] != '\0')
                                ? fs::path(tmp_base)
                                : fs::temp_directory_path();
        fs::path bad_dir = bad_root / "gpu_apriltags_bad_shader_test";
        std::error_code ec;
        fs::remove_all(bad_dir, ec);
        fs::create_directories(bad_dir, ec);
        {
            std::ofstream out(bad_dir / "stage0_roi.metal");
            out << "#error deliberate metal shader compilation failure\n";
        }
        bool threw = false;
        try {
            gpu_apriltags::DetectorConfig bad_cfg{};
            bad_cfg.families = {gpu_apriltags::TagFamilyId::Tag36h11};
            bad_cfg.shader_dir = bad_dir.string();
            gpu_apriltags::GpuAprilTagDetector bad_det(bad_cfg);
            (void)bad_det;
        } catch (const std::exception&) {
            threw = true;
        }
        fs::remove_all(bad_dir, ec);
        check(threw, "Failed compile on broken shader_dir throws without crashing");
    }

    const auto sc0 = bench::generate_benchmark_scene({640, 480, bench::SceneType::Sparse, 9810});
    const auto sc1 = bench::generate_benchmark_scene({1280, 720, bench::SceneType::Sparse, 9811});
    const auto sc2 = bench::generate_benchmark_scene({640, 480, bench::SceneType::Challenging, 9812});
    const std::vector<const bench::TestScene*> scs = {&sc0, &sc1, &sc2};

    // 0b. First use (cold embedded cache) from 4 threads simultaneously + concurrent execution on independent queues,
    //     also verifying GPU_APRILTAGS_CACHE_DIR persists the embedded .metallib atomically with zero .tmp.* leftovers.
    {
        const char* tmp_base = std::getenv("TEST_TMPDIR");
        fs::path cache_root = (tmp_base && tmp_base[0] != '\0')
                                  ? fs::path(tmp_base)
                                  : fs::temp_directory_path();
        fs::path embedded_cache_dir = cache_root / "gpu_apriltags_embedded_cache_test" / "nested";
        std::error_code ec;
        fs::remove_all(embedded_cache_dir.parent_path(), ec);

        const char* prev_env = std::getenv("GPU_APRILTAGS_CACHE_DIR");
        const bool had_prev = (prev_env != nullptr);
        const std::string prev_val = had_prev ? std::string(prev_env) : std::string();
        ::setenv("GPU_APRILTAGS_CACHE_DIR", embedded_cache_dir.c_str(), 1);
        struct EnvGuard {
            bool had;
            std::string val;
            ~EnvGuard() {
                if (had) {
                    ::setenv("GPU_APRILTAGS_CACHE_DIR", val.c_str(), 1);
                } else {
                    ::unsetenv("GPU_APRILTAGS_CACHE_DIR");
                }
            }
        } env_guard{had_prev, prev_val};

        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        std::atomic<int> failures{0};
        std::vector<std::thread> threads;
        threads.reserve(4);
        for (int t = 0; t < 4; ++t) {
            threads.emplace_back([&, t]() {
                ready.fetch_add(1, std::memory_order_release);
                while (!go.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
                try {
                    gpu_apriltags::DetectorConfig cfg{};
                    cfg.families = {gpu_apriltags::TagFamilyId::Tag36h11};
                    cfg.pipeline_mode = (t % 2 == 0)
                                            ? gpu_apriltags::PipelineMode::DenseAprilTag3
                                            : gpu_apriltags::PipelineMode::SparseMegakernel;
                    cfg.roi.mode = gpu_apriltags::RoiMode::AutoTileFilter;
                    cfg.shader_dir.clear();  // Embedded shaders -> cold shared cache path

                    gpu_apriltags::GpuAprilTagDetector det(cfg);
                    const auto& sc = *scs[static_cast<size_t>(t % 3)];
                    auto sb = upload_shared(det, sc.image.data(), sc.width, sc.height);
                    for (int iter = 0; iter < 4; ++iter) {
                        const auto r = det.detect(sb);
                        const auto st = bench::evaluate_detections(
                            sc.ground_truth, to_bench_dets(r.detections));
                        if (st.tp != st.gt_count || st.fp != 0) ++failures;
                    }
                } catch (...) {
                    ++failures;
                }
            });
        }
        while (ready.load(std::memory_order_acquire) < 4) {
            std::this_thread::yield();
        }
        go.store(true, std::memory_order_release);
        for (auto& th : threads) th.join();
        check(failures.load() == 0,
              "Cold first-use concurrent construction + detection across 4 independent embedded detectors -> 0 failures");

        int metallib_count = 0;
        int tmp_count = 0;
        uintmax_t metallib_bytes = 0;
        if (fs::is_directory(embedded_cache_dir, ec)) {
            for (const auto& entry : fs::directory_iterator(embedded_cache_dir, ec)) {
                const std::string fname = entry.path().filename().string();
                if (fname.find(".tmp.") != std::string::npos) {
                    ++tmp_count;
                } else if (fname.rfind("gpu_apriltags_pso_", 0) == 0 &&
                           entry.path().extension() == ".metallib") {
                    ++metallib_count;
                    metallib_bytes = fs::file_size(entry.path(), ec);
                }
            }
        }
        check(metallib_count == 1 && metallib_bytes > 0 && tmp_count == 0,
              "Embedded cold compile persists single non-empty .metallib in GPU_APRILTAGS_CACHE_DIR with 0 .tmp.* leftovers");
        fs::remove_all(embedded_cache_dir.parent_path(), ec);
    }

    // 0c. Differential test: cached embedded shader bundle vs uncached disk shader_dir must produce identical detections.
    {
        const std::string uncached_dir = cli_shader_dir.empty() ? find_runfiles_shader_dir() : cli_shader_dir;
        check(!uncached_dir.empty(), "Located shaders/ directory for uncached differential reference");
        if (!uncached_dir.empty()) {
            for (gpu_apriltags::PipelineMode mode : {gpu_apriltags::PipelineMode::DenseAprilTag3,
                                                     gpu_apriltags::PipelineMode::SparseMegakernel}) {
                gpu_apriltags::DetectorConfig cfg_cached{};
                cfg_cached.families = {gpu_apriltags::TagFamilyId::Tag36h11};
                cfg_cached.pipeline_mode = mode;
                cfg_cached.roi.mode = gpu_apriltags::RoiMode::AutoTileFilter;
                cfg_cached.shader_dir.clear();

                gpu_apriltags::DetectorConfig cfg_uncached = cfg_cached;
                cfg_uncached.shader_dir = uncached_dir;

                gpu_apriltags::GpuAprilTagDetector det_cached(cfg_cached);
                gpu_apriltags::GpuAprilTagDetector det_uncached(cfg_uncached);

                bool identical = true;
                double max_corner_diff = 0.0;
                int total_tags = 0;
                for (const auto* sc : scs) {
                    auto sb_c = upload_shared(det_cached, sc->image.data(), sc->width, sc->height);
                    auto sb_u = upload_shared(det_uncached, sc->image.data(), sc->width, sc->height);
                    auto dc = det_cached.detect(sb_c).detections;
                    auto du = det_uncached.detect(sb_u).detections;
                    auto by_id = [](const gpu_apriltags::TagDetection& a,
                                    const gpu_apriltags::TagDetection& b) {
                        if (a.id != b.id) return a.id < b.id;
                        if (a.center[0] != b.center[0]) return a.center[0] < b.center[0];
                        return a.center[1] < b.center[1];
                    };
                    std::sort(dc.begin(), dc.end(), by_id);
                    std::sort(du.begin(), du.end(), by_id);
                    if (dc.size() != du.size() || dc.size() != sc->ground_truth.size()) {
                        identical = false;
                        break;
                    }
                    total_tags += static_cast<int>(dc.size());
                    for (size_t i = 0; i < dc.size(); ++i) {
                        if (dc[i].id != du[i].id || dc[i].hamming != du[i].hamming) {
                            identical = false;
                            break;
                        }
                        for (int c = 0; c < 4; ++c) {
                            const double dx = static_cast<double>(dc[i].corners[c][0]) -
                                              static_cast<double>(du[i].corners[c][0]);
                            const double dy = static_cast<double>(dc[i].corners[c][1]) -
                                              static_cast<double>(du[i].corners[c][1]);
                            max_corner_diff = std::max(max_corner_diff, std::hypot(dx, dy));
                        }
                    }
                }
                std::ostringstream oss;
                oss << "Differential cached embedded vs uncached shader_dir ("
                    << (mode == gpu_apriltags::PipelineMode::DenseAprilTag3 ? "Dense" : "Sparse")
                    << ", tags=" << total_tags << ", max_corner_diff="
                    << std::fixed << std::setprecision(6) << max_corner_diff << "px)";
                check(identical && total_tags > 0 && max_corner_diff < 1e-5, oss.str());
            }
        }
    }

    // 0d. Persistent atomic MTLBinaryArchive cache lifecycle via GPU_APRILTAGS_CACHE_DIR:
    //     cold creation -> warm reload parity -> truncated/corrupt archive recovery & self-heal -> unwritable dir skip.
    {
        const std::string disk_shader_dir = cli_shader_dir.empty() ? find_runfiles_shader_dir() : cli_shader_dir;
        check(!disk_shader_dir.empty(), "Located shaders/ directory for persistent binary archive lifecycle test");
        if (!disk_shader_dir.empty()) {
            const char* tmp_base = std::getenv("TEST_TMPDIR");
            fs::path cache_root = (tmp_base && tmp_base[0] != '\0')
                                      ? fs::path(tmp_base)
                                      : fs::temp_directory_path();
            fs::path test_root = cache_root / "gpu_apriltags_archive_lifecycle_test";
            fs::path cache_dir = test_root / "persistent" / "metal";
            std::error_code ec;
            fs::remove_all(test_root, ec);

            const char* prev_env = std::getenv("GPU_APRILTAGS_CACHE_DIR");
            const bool had_prev = (prev_env != nullptr);
            const std::string prev_val = had_prev ? std::string(prev_env) : std::string();
            struct EnvRestore {
                bool had;
                std::string val;
                ~EnvRestore() {
                    if (had) {
                        ::setenv("GPU_APRILTAGS_CACHE_DIR", val.c_str(), 1);
                    } else {
                        ::unsetenv("GPU_APRILTAGS_CACHE_DIR");
                    }
                }
            } env_restore{had_prev, prev_val};

            ::setenv("GPU_APRILTAGS_CACHE_DIR", cache_dir.c_str(), 1);

            auto scan_cache_dir = [&](const fs::path& dir, fs::path& out_archive, int& out_tmp) {
                int archives = 0;
                out_tmp = 0;
                out_archive.clear();
                std::error_code scan_ec;
                if (!fs::is_directory(dir, scan_ec)) return 0;
                for (const auto& entry : fs::directory_iterator(dir, scan_ec)) {
                    const std::string fname = entry.path().filename().string();
                    if (fname.find(".tmp.") != std::string::npos) {
                        ++out_tmp;
                    } else if (fname.rfind("gpu_apriltags_pso_", 0) == 0 &&
                               entry.path().extension() == ".metallib") {
                        ++archives;
                        out_archive = entry.path();
                    }
                }
                return archives;
            };

            auto run_and_sort = [&](gpu_apriltags::GpuAprilTagDetector& det, const bench::TestScene& sc) {
                auto sb = upload_shared(det, sc.image.data(), sc.width, sc.height);
                auto dets = det.detect(sb).detections;
                std::sort(dets.begin(), dets.end(),
                          [](const gpu_apriltags::TagDetection& a, const gpu_apriltags::TagDetection& b) {
                              if (a.id != b.id) return a.id < b.id;
                              if (a.center[0] != b.center[0]) return a.center[0] < b.center[0];
                              return a.center[1] < b.center[1];
                          });
                return dets;
            };

            auto dets_equal = [](const std::vector<gpu_apriltags::TagDetection>& a,
                                 const std::vector<gpu_apriltags::TagDetection>& b,
                                 size_t expected_count) {
                if (a.size() != b.size() || a.size() != expected_count) return false;
                for (size_t i = 0; i < a.size(); ++i) {
                    if (a[i].id != b[i].id || a[i].hamming != b[i].hamming) return false;
                    for (int c = 0; c < 4; ++c) {
                        const double dx = static_cast<double>(a[i].corners[c][0]) -
                                          static_cast<double>(b[i].corners[c][0]);
                        const double dy = static_cast<double>(a[i].corners[c][1]) -
                                          static_cast<double>(b[i].corners[c][1]);
                        if (std::hypot(dx, dy) >= 1e-5) return false;
                    }
                }
                return true;
            };

            gpu_apriltags::DetectorConfig cfg{};
            cfg.families = {gpu_apriltags::TagFamilyId::Tag36h11};
            cfg.pipeline_mode = gpu_apriltags::PipelineMode::DenseAprilTag3;
            cfg.roi.mode = gpu_apriltags::RoiMode::AutoTileFilter;
            cfg.shader_dir = disk_shader_dir;

            // (1) Cold compile creates persistent .metallib in auto-created GPU_APRILTAGS_CACHE_DIR with 0 .tmp.* files.
            std::vector<gpu_apriltags::TagDetection> cold_dets;
            {
                gpu_apriltags::GpuAprilTagDetector det_cold(cfg);
                cold_dets = run_and_sort(det_cold, sc0);
            }
            fs::path archive_file;
            int tmp_files = 0;
            const int archive_count_cold = scan_cache_dir(cache_dir, archive_file, tmp_files);
            const uintmax_t cold_size = (!archive_file.empty()) ? fs::file_size(archive_file, ec) : 0;
            check(archive_count_cold == 1 && cold_size > 1024 && tmp_files == 0 &&
                      cold_dets.size() == sc0.ground_truth.size(),
                  "GPU_APRILTAGS_CACHE_DIR cold compile creates persistent .metallib with 0 .tmp.* leftovers");

            // (2) Warm reload from persisted .metallib produces identical detections and 0 .tmp.* files.
            std::vector<gpu_apriltags::TagDetection> warm_dets;
            {
                gpu_apriltags::GpuAprilTagDetector det_warm(cfg);
                warm_dets = run_and_sort(det_warm, sc0);
            }
            fs::path archive_file_warm;
            int tmp_files_warm = 0;
            const int archive_count_warm = scan_cache_dir(cache_dir, archive_file_warm, tmp_files_warm);
            check(archive_count_warm == 1 && archive_file_warm == archive_file && tmp_files_warm == 0 &&
                      dets_equal(cold_dets, warm_dets, sc0.ground_truth.size()),
                  "GPU_APRILTAGS_CACHE_DIR warm reload produces identical detections with 0 .tmp.* leftovers");

            // (3) Truncated/corrupted .metallib recovers gracefully, detects identically, and heals atomically.
            constexpr const char* kCorruptPayload = "CORRUPT_TRUNCATED_METALLIB";
            if (!archive_file.empty()) {
                std::ofstream corrupt(archive_file, std::ios::binary | std::ios::trunc);
                corrupt << kCorruptPayload;
            }
            std::vector<gpu_apriltags::TagDetection> recovered_dets;
            bool recovered_ok = false;
            try {
                gpu_apriltags::GpuAprilTagDetector det_recovered(cfg);
                recovered_dets = run_and_sort(det_recovered, sc0);
                recovered_ok = true;
            } catch (...) {
                recovered_ok = false;
            }
            fs::path archive_file_healed;
            int tmp_files_healed = 0;
            const int archive_count_healed = scan_cache_dir(cache_dir, archive_file_healed, tmp_files_healed);
            const uintmax_t healed_size =
                (!archive_file_healed.empty()) ? fs::file_size(archive_file_healed, ec) : 0;
            check(recovered_ok && archive_count_healed == 1 && healed_size > 1024 && tmp_files_healed == 0 &&
                      dets_equal(cold_dets, recovered_dets, sc0.ground_truth.size()),
                  "Truncated/corrupted .metallib recovers gracefully, detects identically, and self-heals atomically");

            // (4) Unwritable/non-directory GPU_APRILTAGS_CACHE_DIR skips disk caching gracefully without crashing.
            fs::path blocking_file = test_root / "not_a_directory";
            {
                std::ofstream f(blocking_file);
                f << "file";
            }
            ::setenv("GPU_APRILTAGS_CACHE_DIR", blocking_file.c_str(), 1);
            bool unwritable_ok = false;
            std::vector<gpu_apriltags::TagDetection> unwritable_dets;
            try {
                gpu_apriltags::GpuAprilTagDetector det_unwritable(cfg);
                unwritable_dets = run_and_sort(det_unwritable, sc0);
                unwritable_ok = true;
            } catch (...) {
                unwritable_ok = false;
            }
            check(unwritable_ok && dets_equal(cold_dets, unwritable_dets, sc0.ground_truth.size()),
                  "Unwritable GPU_APRILTAGS_CACHE_DIR (regular file path) skips cache gracefully without crashing");

            fs::remove_all(test_root, ec);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string shader_dir;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--shader-dir" && i + 1 < argc) {
            shader_dir = argv[++i];
        }
    }

    if (!gpu_apriltags::GpuAprilTagDetector::is_metal_available()) {
        std::cerr << "Error: Metal GPU device not available.\n";
        return 1;
    }

    const auto dev = gpu_apriltags::GpuAprilTagDetector::query_device_info();
    std::cout << "=== Metal GPU AprilTag Verification Test Suite ===\n";
    std::cout << "GPU: " << dev.name << " | Apple9=" << (dev.supports_apple9 ? "yes" : "no") << "\n";

    test_shader_cache_cold_concurrent_and_differential(shader_dir);
    test_16_scenes_and_roi_parity(shader_dir);
    test_multi_family_gpu(shader_dir);
    test_edge_cases(shader_dir);
    test_phase1_precision_and_hygiene(shader_dir);
    test_phase3c_photometric_and_batch(shader_dir);
    test_phase3a_direct_esm_tracker(shader_dir);
    test_sparse_megakernel(shader_dir);
    test_phase3_composability(shader_dir);

    // 9. Regression tests: Dense detect_batch ROI remapping, thread safety, Sparse tile_rejection_rate
    auto test_regression_fixes = [&](const std::string& sdir) {
        std::cout << "\n--- Test 9: Regression Fixes (Dense Batch ESM/External, Multi-Thread, Sparse Tile Stats) ---\n";

        const auto sc0 = bench::generate_benchmark_scene({640, 480, bench::SceneType::Sparse, 9910});
        const auto sc1 = bench::generate_benchmark_scene({1280, 720, bench::SceneType::Sparse, 9911});
        const auto sc2 = bench::generate_benchmark_scene({640, 480, bench::SceneType::Challenging, 9912});
        const std::vector<const bench::TestScene*> scs = {&sc0, &sc1, &sc2};

        // 9a. DenseAprilTag3 detect_batch with DirectEsmTracking & ExternalMask must not zero tile_mask
        for (gpu_apriltags::RoiMode mode : {gpu_apriltags::RoiMode::DirectEsmTracking,
                                            gpu_apriltags::RoiMode::ExternalMask}) {
            gpu_apriltags::DetectorConfig cfg{};
            cfg.families = {gpu_apriltags::TagFamilyId::Tag36h11};
            cfg.pipeline_mode = gpu_apriltags::PipelineMode::DenseAprilTag3;
            cfg.roi.mode = mode;
            cfg.inflight_frames = 2;
            cfg.shader_dir = sdir;

            gpu_apriltags::GpuAprilTagDetector det(cfg);
            std::vector<gpu_apriltags::SharedImageBuffer> sbs;
            std::vector<const gpu_apriltags::SharedImageBuffer*> ptrs;
            for (const auto* sc : scs) {
                sbs.push_back(upload_shared(det, sc->image.data(), sc->width, sc->height));
            }
            for (auto& sb : sbs) ptrs.push_back(&sb);

            const auto res = det.detect_batch(ptrs);
            int tp = 0, gt = 0, fp = 0;
            for (size_t i = 0; i < scs.size(); ++i) {
                const auto st = bench::evaluate_detections(scs[i]->ground_truth, to_bench_dets(res[i].detections));
                tp += st.tp;
                gt += st.gt_count;
                fp += st.fp;
            }
            std::ostringstream oss;
            oss << "Dense detect_batch (roi=" << (mode == gpu_apriltags::RoiMode::DirectEsmTracking ? "ESM" : "External")
                << ", 3 views) -> TP=" << tp << "/" << gt << " FP=" << fp;
            check(res.size() == 3 && tp == gt && fp == 0, oss.str());
        }

        // 9b. Multi-threaded concurrent detect() + detect_batch() (triggers slots growth) + set_roi_config()
        {
            gpu_apriltags::DetectorConfig cfg{};
            cfg.families = {gpu_apriltags::TagFamilyId::Tag36h11};
            cfg.pipeline_mode = gpu_apriltags::PipelineMode::SparseMegakernel;
            cfg.min_tag_px = 22;
            cfg.inflight_frames = 2;  // Smaller than 4-cam batch to force dynamic slot growth under contention
            cfg.shader_dir = sdir;

            gpu_apriltags::GpuAprilTagDetector det(cfg);
            auto sb0 = upload_shared(det, sc0.image.data(), sc0.width, sc0.height);
            auto sb1 = upload_shared(det, sc1.image.data(), sc1.width, sc1.height);
            auto sb2 = upload_shared(det, sc2.image.data(), sc2.width, sc2.height);

            std::atomic<int> failures{0};
            std::vector<std::thread> threads;
            for (int t = 0; t < 3; ++t) {
                threads.emplace_back([&, t]() {
                    for (int iter = 0; iter < 6; ++iter) {
                        const auto& sc = (t == 0) ? sc0 : ((t == 1) ? sc1 : sc2);
                        const auto& sb = (t == 0) ? sb0 : ((t == 1) ? sb1 : sb2);
                        const auto r = det.detect(sb);
                        const auto st = bench::evaluate_detections(sc.ground_truth, to_bench_dets(r.detections));
                        if (st.tp != st.gt_count || st.fp != 0) ++failures;
                    }
                });
            }
            threads.emplace_back([&]() {
                const std::vector<const gpu_apriltags::SharedImageBuffer*> batch_ptrs = {&sb0, &sb1, &sb2, &sb0};
                for (int iter = 0; iter < 4; ++iter) {
                    const auto br = det.detect_batch(batch_ptrs);
                    if (br.size() != 4) { ++failures; continue; }
                    if (bench::evaluate_detections(sc0.ground_truth, to_bench_dets(br[0].detections)).tp !=
                        static_cast<int>(sc0.ground_truth.size())) ++failures;
                    if (bench::evaluate_detections(sc1.ground_truth, to_bench_dets(br[1].detections)).tp !=
                        static_cast<int>(sc1.ground_truth.size())) ++failures;
                    if (iter == 1) {
                        gpu_apriltags::RoiConfig rc = det.config().roi;
                        det.set_roi_config(rc);
                    }
                }
            });
            for (auto& th : threads) th.join();
            check(failures.load() == 0, "Multi-threaded concurrent detect() + 4-cam detect_batch() + set_roi_config() -> 0 failures");
        }

        // 9c. SparseMegakernel tile_rejection_rate() must stay in [0, 1] on cluttered single- and dual-polarity scenes
        {
            const auto sc_clutter = bench::generate_benchmark_scene({1920, 1080, bench::SceneType::Empty, 9920});
            for (bool dual_pol : {false, true}) {
                gpu_apriltags::DetectorConfig cfg{};
                cfg.families = dual_pol
                                   ? std::vector<gpu_apriltags::TagFamilyId>{gpu_apriltags::TagFamilyId::Tag36h11,
                                                                             gpu_apriltags::TagFamilyId::TagStandard41h12}
                                   : std::vector<gpu_apriltags::TagFamilyId>{gpu_apriltags::TagFamilyId::Tag36h11};
                cfg.pipeline_mode = gpu_apriltags::PipelineMode::SparseMegakernel;
                cfg.min_tag_px = 16;
                cfg.shader_dir = sdir;

                gpu_apriltags::GpuAprilTagDetector det(cfg);
                auto sb = upload_shared(det, sc_clutter.image.data(), sc_clutter.width, sc_clutter.height);
                const auto res = det.detect(sb);
                const float rej = res.stats.tile_rejection_rate();
                std::ostringstream oss;
                oss << "SparseMegakernel tile_rejection_rate (dual_pol=" << (dual_pol ? "yes" : "no")
                    << ") -> active=" << res.stats.active_tiles << "/" << res.stats.total_tiles
                    << " rej=" << std::fixed << std::setprecision(1) << (rej * 100.0f) << "%";
                check(res.stats.total_tiles > 0u && res.stats.active_tiles <= res.stats.total_tiles &&
                      rej >= 0.0f && rej <= 1.0f, oss.str());
            }
        }

        // 9d. Zero-copy page-aligned ImageView::backing_bytes on non-page-multiple 1280x720 +
        //     detect_batch + safe fallback on unaligned/undersized backing_bytes
        {
            const size_t page_size = static_cast<size_t>(getpagesize());
            const auto sc_720p = bench::generate_benchmark_scene({1280, 720, bench::SceneType::Sparse, 9930});
            const size_t total_720p = static_cast<size_t>(sc_720p.width) * static_cast<size_t>(sc_720p.height);
            const size_t backing_720p = ((total_720p + page_size - 1u) / page_size) * page_size;

            void* raw_720p = nullptr;
            const int rc_720p = posix_memalign(&raw_720p, page_size, backing_720p);
            check(rc_720p == 0 && raw_720p != nullptr, "posix_memalign 1280x720 page-rounded buffer");
            if (rc_720p == 0 && raw_720p != nullptr) {
                std::unique_ptr<void, decltype(&std::free)> aligned_guard(raw_720p, &std::free);
                auto* aligned_720p = static_cast<uint8_t*>(raw_720p);
                std::memcpy(aligned_720p, sc_720p.image.data(), total_720p);
                if (backing_720p > total_720p) {
                    std::memset(aligned_720p + total_720p, 0, backing_720p - total_720p);
                }

                // Also test a page-multiple frame (1024x512 = 524,288 B) with undersized backing_bytes
                // to verify explicit backing_bytes < total_bytes safely falls back to staging copy.
                const auto sc_pm = bench::generate_benchmark_scene({1024, 512, bench::SceneType::Sparse, 9931});
                const size_t total_pm = static_cast<size_t>(sc_pm.width) * static_cast<size_t>(sc_pm.height);
                const size_t backing_pm = ((total_pm + page_size - 1u) / page_size) * page_size;
                void* raw_pm = nullptr;
                const int rc_pm = posix_memalign(&raw_pm, page_size, backing_pm);
                check(rc_pm == 0 && raw_pm != nullptr, "posix_memalign 1024x512 buffer");
                std::unique_ptr<void, decltype(&std::free)> pm_guard(raw_pm, &std::free);
                auto* aligned_pm = static_cast<uint8_t*>(raw_pm);
                if (aligned_pm) {
                    std::memcpy(aligned_pm, sc_pm.image.data(), total_pm);
                }

                for (auto pmode : {gpu_apriltags::PipelineMode::DenseAprilTag3,
                                   gpu_apriltags::PipelineMode::SparseMegakernel}) {
                    gpu_apriltags::DetectorConfig cfg{};
                    cfg.families = {gpu_apriltags::TagFamilyId::Tag36h11};
                    cfg.pipeline_mode = pmode;
                    cfg.min_tag_px = 22;
                    cfg.shader_dir = sdir;
                    gpu_apriltags::GpuAprilTagDetector det(cfg);

                    gpu_apriltags::ImageView unaligned_view{sc_720p.image.data(), 1280, 720, 1280, 0};
                    gpu_apriltags::ImageView zerocopy_view{aligned_720p, 1280, 720, 1280, backing_720p};
                    gpu_apriltags::ImageView bad_align_view{aligned_720p, 1280, 720, 1280, total_720p + 123u};
                    gpu_apriltags::ImageView undersized_view{aligned_720p, 1280, 720, 1280, page_size};

                    const auto r_ref = det.detect(unaligned_view);
                    const auto r_zc = det.detect(zerocopy_view);
                    const auto r_ba = det.detect(bad_align_view);
                    const auto r_us = det.detect(undersized_view);
                    const auto r_batch = det.detect_batch(
                        std::vector<gpu_apriltags::ImageView>{zerocopy_view, unaligned_view});

                    auto matches_ref = [&](const gpu_apriltags::DetectionResult& cand) {
                        const auto dref = to_bench_dets(r_ref.detections);
                        const auto dcand = to_bench_dets(cand.detections);
                        if (dref.empty() || dref.size() != dcand.size()) return false;
                        int matched = 0;
                        const double diff = rms_corner_diff_vs_cpu(dref, dcand, matched);
                        return matched == static_cast<int>(dref.size()) && diff < 1e-4;
                    };

                    const auto st_ref = bench::evaluate_detections(
                        sc_720p.ground_truth, to_bench_dets(r_ref.detections));
                    bool pm_ok = true;
                    if (aligned_pm) {
                        gpu_apriltags::ImageView pm_undersized{aligned_pm, 1024, 512, 1024, page_size};
                        const auto r_pm = det.detect(pm_undersized);
                        const auto st_pm = bench::evaluate_detections(
                            sc_pm.ground_truth, to_bench_dets(r_pm.detections));
                        pm_ok = (st_pm.tp == st_pm.gt_count && st_pm.fp == 0);
                    }

                    std::ostringstream oss;
                    oss << "Zero-copy backing_bytes 1280x720 (mode="
                        << (pmode == gpu_apriltags::PipelineMode::DenseAprilTag3 ? "Dense" : "Sparse")
                        << ", page=" << page_size << ", backing=" << backing_720p
                        << ") -> TP=" << st_ref.tp << "/" << st_ref.gt_count;
                    check(st_ref.tp == st_ref.gt_count && st_ref.fp == 0 &&
                          matches_ref(r_zc) && matches_ref(r_ba) && matches_ref(r_us) &&
                          r_batch.size() == 2 && matches_ref(r_batch[0]) && matches_ref(r_batch[1]) &&
                          pm_ok,
                          oss.str());
                }
            }
        }
    };
    test_regression_fixes(shader_dir);

    if (g_failures > 0) {
        std::cerr << "\nGPU TEST SUITE FAILED with " << g_failures << " failure(s).\n";
        return 1;
    }
    std::cout << "\nALL GPU APRILTAG TESTS PASSED!\n";
    return 0;
}
