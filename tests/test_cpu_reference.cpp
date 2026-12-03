#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iomanip>
#include <iostream>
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

#include "scene_generator.hpp"
#include "verify_metrics.hpp"

namespace {

std::vector<bench::Detection> detect_cpu(
    const bench::TestScene& scene,
    float quad_decimate = 1.0f,
    int nthreads = 4) {
    apriltag_family_t* fam = tag36h11_create();
    apriltag_detector_t* td = apriltag_detector_create();
    apriltag_detector_add_family_bits(td, fam, 2);
    td->quad_decimate = quad_decimate;
    td->nthreads = nthreads;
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

int g_failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failures;
    } else {
        std::cout << "[PASS] " << msg << "\n";
    }
}

void test_subpixel_corner_convention() {
    std::cout << "\n--- Test 1: Subpixel Corner Convention & Orientations ---\n";
    const double rolls[] = {0.0, 30.0, 90.0, 143.5, 180.0, 270.0};
    for (double roll : rolls) {
        bench::TagPlacement p{};
        p.id = 17;
        p.cx = 320.35;
        p.cy = 240.65;
        p.size_px = 120.0;
        p.roll_deg = roll;
        p.pitch_deg = 15.0;
        p.yaw_deg = -20.0;

        auto sc = bench::generate_single_tag_scene(640, 480, p);
        auto dets = detect_cpu(sc, 1.0f, 1);
        auto st = bench::evaluate_detections(sc.ground_truth, dets);

        std::ostringstream oss;
        oss << "roll=" << std::fixed << std::setprecision(1) << roll
            << " deg -> TP=" << st.tp << "/" << st.gt_count
            << " FP=" << st.fp
            << " order_mismatch=" << st.corner_order_mismatches
            << " rms_err=" << std::setprecision(4) << st.rms_corner_err_px << " px";
        check(st.tp == 1 && st.fp == 0 && st.corner_order_mismatches == 0 && st.rms_corner_err_px < 0.35,
              oss.str());
    }
}

void test_small_tags() {
    std::cout << "\n--- Test 2: Small Tags (24px, 32px, 40px) ---\n";
    for (double sz : {24.0, 32.0, 40.0}) {
        bench::TagPlacement p{};
        p.id = 55;
        p.cx = 320.0;
        p.cy = 240.0;
        p.size_px = sz;
        p.roll_deg = 18.0;
        p.pitch_deg = 10.0;
        p.yaw_deg = -12.0;

        auto sc = bench::generate_single_tag_scene(640, 480, p, 128.0, 3.0, 0.4);
        auto dets = detect_cpu(sc, 1.0f, 1);
        auto st = bench::evaluate_detections(sc.ground_truth, dets);

        std::ostringstream oss;
        oss << "small size=" << sz << "px -> TP=" << st.tp << "/" << st.gt_count
            << " rms_err=" << std::fixed << std::setprecision(3) << st.rms_corner_err_px << " px";
        check(st.tp == 1 && st.fp == 0 && st.rms_corner_err_px < 1.0, oss.str());
    }
}

void test_pgm_json_roundtrip() {
    std::cout << "\n--- Test 3: PGM + JSON Save & Load Roundtrip ---\n";
    bench::SceneOptions opts{640, 480, bench::SceneType::Sparse, 12345};
    auto sc = bench::generate_benchmark_scene(opts);
    const std::string tmp_prefix = "/tmp/gpu_apriltags_test_scene";
    const bool saved = bench::save_scene_pgm_and_json(sc, tmp_prefix);
    check(saved, "save_scene_pgm_and_json succeeded");

    int w = 0, h = 0;
    std::vector<uint8_t> loaded;
    const bool ok = bench::load_pgm(tmp_prefix + ".pgm", w, h, loaded);
    check(ok && w == sc.width && h == sc.height && loaded == sc.image,
          "load_pgm matches generated image byte-for-byte");

    std::filesystem::remove(tmp_prefix + ".pgm");
    std::filesystem::remove(tmp_prefix + ".json");
}

void test_multi_family_generator() {
    std::cout << "\n--- Test 3b: Multi-Family Synthetic Renderer (tag36h11/25h9/16h5/Standard41h12) ---\n";
    struct FamCase {
        const char* name;
        int tag_id;
        apriltag_family_t* (*create)();
        void (*destroy)(apriltag_family_t*);
    };
    const FamCase cases[4] = {
        {"tag36h11", 42, tag36h11_create, tag36h11_destroy},
        {"tag25h9", 12, tag25h9_create, tag25h9_destroy},
        {"tag16h5", 7, tag16h5_create, tag16h5_destroy},
        {"tagStandard41h12", 123, tagStandard41h12_create, tagStandard41h12_destroy},
    };
    for (const auto& c : cases) {
        bench::TagPlacement p{};
        p.id = c.tag_id;
        p.cx = 320.0;
        p.cy = 240.0;
        p.size_px = 100.0;
        p.roll_deg = 25.0;
        p.pitch_deg = 12.0;
        p.yaw_deg = -15.0;
        auto sc = bench::generate_family_tag_scene(c.name, 640, 480, p);

        apriltag_family_t* fam = c.create();
        apriltag_detector_t* td = apriltag_detector_create();
        apriltag_detector_add_family_bits(td, fam, 2);
        td->quad_decimate = 1.0f;
        td->nthreads = 1;
        image_u8_t im = {sc.width, sc.height, sc.width, const_cast<uint8_t*>(sc.image.data())};
        zarray_t* detections = apriltag_detector_detect(td, &im);
        std::vector<bench::Detection> dets;
        for (int i = 0; i < zarray_size(detections); ++i) {
            apriltag_detection_t* det = nullptr;
            zarray_get(detections, i, &det);
            bench::Detection d{};
            d.id = det->id;
            d.hamming = det->hamming;
            d.decision_margin = det->decision_margin;
            d.center = {det->c[0], det->c[1]};
            for (int k = 0; k < 4; ++k) d.corners[k] = {det->p[k][0], det->p[k][1]};
            dets.push_back(d);
        }
        apriltag_detections_destroy(detections);
        apriltag_detector_destroy(td);
        c.destroy(fam);

        auto st = bench::evaluate_detections(sc.ground_truth, dets);
        std::ostringstream oss;
        oss << c.name << " id=" << c.tag_id
            << " -> TP=" << st.tp << "/" << st.gt_count
            << " FP=" << st.fp
            << " order_mismatch=" << st.corner_order_mismatches
            << " rms=" << std::fixed << std::setprecision(4) << st.rms_corner_err_px << "px";
        check(st.tp == 1 && st.fp == 0 && st.corner_order_mismatches == 0 && st.rms_corner_err_px < 0.35,
              oss.str());
    }
}

void test_standard_benchmark_suite() {
    std::cout << "\n--- Test 4: Standard 16-Scene Benchmark Suite Validation (dec=1.0) ---\n";
    auto suite = bench::generate_standard_suite();
    for (const auto& sc : suite) {
        auto dets = detect_cpu(sc, 1.0f, 4);
        auto st = bench::evaluate_detections(sc.ground_truth, dets);

        std::ostringstream oss;
        oss << sc.name
            << " [area=" << std::fixed << std::setprecision(2) << (sc.tag_area_fraction * 100.0) << "%]"
            << " TP=" << st.tp << "/" << st.gt_count
            << " FP=" << st.fp
            << " recall=" << std::setprecision(1) << (st.recall * 100.0) << "%"
            << " rms=" << std::setprecision(3) << st.rms_corner_err_px << "px";

        bool ok = false;
        if (sc.type == bench::SceneType::Sparse) {
            ok = (st.tp == st.gt_count && st.fp == 0 && st.corner_order_mismatches == 0 &&
                  st.rms_corner_err_px < 0.75 &&
                  sc.tag_area_fraction >= 0.01 && sc.tag_area_fraction <= 0.10);
        } else if (sc.type == bench::SceneType::Dense) {
            ok = (st.tp == st.gt_count && st.fp == 0 && st.corner_order_mismatches == 0 &&
                  st.rms_corner_err_px < 1.0);
        } else if (sc.type == bench::SceneType::Challenging) {
            // Challenging scenes have small 26px tags + steep tilt + blur + noise + low contrast;
            // expect zero false positives and high recall (>= 75%) at decimate=1.0
            ok = (st.fp == 0 && st.recall >= 0.75 && st.corner_order_mismatches == 0 &&
                  st.rms_corner_err_px < 1.5);
        } else {
            // Empty cluttered scene must have 0 false positives!
            ok = (st.fp == 0 && st.det_count == 0);
        }
        check(ok, oss.str());
    }
}

}  // namespace

int main() {
    test_subpixel_corner_convention();
    test_small_tags();
    test_pgm_json_roundtrip();
    test_multi_family_generator();
    test_standard_benchmark_suite();

    if (g_failures > 0) {
        std::cerr << "\nFAILED with " << g_failures << " failure(s).\n";
        return 1;
    }
    std::cout << "\nALL REFERENCE TESTS PASSED!\n";
    return 0;
}
