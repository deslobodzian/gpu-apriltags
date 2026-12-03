#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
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

    test_16_scenes_and_roi_parity(shader_dir);
    test_multi_family_gpu(shader_dir);
    test_edge_cases(shader_dir);
    test_phase1_precision_and_hygiene(shader_dir);

    if (g_failures > 0) {
        std::cerr << "\nGPU TEST SUITE FAILED with " << g_failures << " failure(s).\n";
        return 1;
    }
    std::cout << "\nALL GPU APRILTAG TESTS PASSED!\n";
    return 0;
}
