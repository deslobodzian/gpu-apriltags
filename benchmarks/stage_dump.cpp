// Dumps the intermediate output of every GPU pipeline stage for one benchmark
// scene, together with per-stage GPU and CPU (official AprilTag 3) timings, for
// scripts/render_pipeline_video.py.
//
//   stage_dump <out_dir> [--scene sparse|dense|challenging|empty] [--width W --height H]
//
// Files written to <out_dir>:
//   frame.pgm       input image (8-bit grayscale)
//   tile_mask.bin   uint8  [tiles_y * tiles_x]   non-zero = tile kept by the ROI filter
//   threshold.bin   uint8  [work_h * work_w]     0 black / 255 white / 127 skipped
//   labels.bin      uint32 [work_h * work_w]     component root index, 0xFFFFFFFF = none
//   edges.bin       float32 [n_edges * 2]        boundary points (x, y)
//   quads.bin       float32 [n_quads * 8]        candidate quad corners
//   stages.json     sizes, counters, detections and timings

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>
#include <vector>

extern "C" {
#include "apriltag.h"
#include "common/timeprofile.h"
#include "tag36h11.h"
}

#ifdef HAVE_NAPA
#include "napa_core.h"
#endif

#include "gpu_apriltags/detector.hpp"
#include "gpu_apriltags/types.hpp"
#include "scene_generator.hpp"

namespace {

using Clock = std::chrono::steady_clock;

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

template <typename T>
void write_bin(const std::string& path, const T* data, size_t count) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(count * sizeof(T)));
    if (!f) throw std::runtime_error("failed to write " + path);
}

// Per-stage and end-to-end medians of the official CPU detector.
struct CpuProfile {
    std::map<std::string, double> stage_ms;
    double total_ms = 0.0;
};

CpuProfile profile_cpu(const bench::TestScene& scene, int nthreads, int iters) {
    apriltag_family_t* fam = tag36h11_create();
    apriltag_detector_t* td = apriltag_detector_create();
    apriltag_detector_add_family_bits(td, fam, 2);
    td->quad_decimate = 1.0f;
    td->quad_sigma = 0.0f;
    td->nthreads = nthreads;
    td->refine_edges = true;
    td->decode_sharpening = 0.25;

    image_u8_t im = {scene.width, scene.height, scene.width, const_cast<uint8_t*>(scene.image.data())};
    std::map<std::string, std::vector<double>> samples;
    std::vector<double> totals;
    for (int i = 0; i < iters + 3; ++i) {
        const auto t0 = Clock::now();
        zarray_t* dets = apriltag_detector_detect(td, &im);
        const auto t1 = Clock::now();
        apriltag_detections_destroy(dets);
        if (i < 3) continue;  // warmup
        totals.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

        // The library stamps the end of each stage; a name can appear twice.
        std::map<std::string, double> frame;
        int64_t prev = td->tp->utime;
        for (int s = 0; s < zarray_size(td->tp->stamps); ++s) {
            struct timeprofile_entry e {};
            zarray_get(td->tp->stamps, s, &e);
            frame[e.name] += static_cast<double>(e.utime - prev) / 1000.0;
            prev = e.utime;
        }
        for (const auto& [name, ms] : frame) samples[name].push_back(ms);
    }
    apriltag_detector_destroy(td);
    tag36h11_destroy(fam);

    CpuProfile out{};
    for (auto& [name, v] : samples) out.stage_ms[name] = median(v);
    out.total_ms = median(totals);
    return out;
}

void write_cpu_json(std::ostream& os, const CpuProfile& p) {
    os << "{\"total_ms\": " << p.total_ms << ", \"stages\": {";
    bool first = true;
    for (const auto& [name, ms] : p.stage_ms) {
        os << (first ? "" : ", ") << "\"" << name << "\": " << ms;
        first = false;
    }
    os << "}}";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: stage_dump <out_dir> [--scene sparse|dense|challenging|empty] [--width W --height H]\n";
        return 2;
    }
    const std::string out_dir = argv[1];
    bench::SceneOptions opts{};
    opts.width = 1920;
    opts.height = 1080;
    opts.type = bench::SceneType::Sparse;
    opts.seed = 20250101u + 8u * 1009u;  // the 1920x1080 sparse scene of the standard suite
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--scene" && i + 1 < argc) {
            const std::string s = argv[++i];
            opts.type = s == "dense"         ? bench::SceneType::Dense
                        : s == "challenging" ? bench::SceneType::Challenging
                        : s == "empty"       ? bench::SceneType::Empty
                                             : bench::SceneType::Sparse;
        } else if (arg == "--width" && i + 1 < argc) {
            opts.width = std::atoi(argv[++i]);
        } else if (arg == "--height" && i + 1 < argc) {
            opts.height = std::atoi(argv[++i]);
        } else if (arg == "--seed" && i + 1 < argc) {
            opts.seed = static_cast<uint32_t>(std::atol(argv[++i]));
        }
    }
    const bench::TestScene scene = bench::generate_benchmark_scene(opts);
    const uint32_t w = static_cast<uint32_t>(scene.width);
    const uint32_t h = static_cast<uint32_t>(scene.height);
    const int iters = 60;

    auto make_config = [](gpu_apriltags::RoiMode roi) {
        gpu_apriltags::DetectorConfig cfg{};
        cfg.families = {gpu_apriltags::TagFamilyId::Tag36h11};
        cfg.quad_decimate = 1.0f;
        cfg.refine_edges = true;
        cfg.max_hamming = 2;
        cfg.roi.mode = roi;
        return cfg;
    };
    auto fill = [&](gpu_apriltags::SharedImageBuffer& buf) {
        for (uint32_t y = 0; y < h; ++y) {
            std::memcpy(buf.data() + static_cast<size_t>(y) * buf.stride(),
                        scene.image.data() + static_cast<size_t>(y) * w, w);
        }
    };

    // 1. Normal operation (one command buffer): end-to-end latency, ROI on and off.
    double gpu_wall_ms = 0.0, gpu_exec_ms = 0.0, gpu_wall_roi_off_ms = 0.0;
    for (const bool roi_on : {true, false}) {
        gpu_apriltags::GpuAprilTagDetector det(
            make_config(roi_on ? gpu_apriltags::RoiMode::AutoTileFilter : gpu_apriltags::RoiMode::Disabled));
        det.warmup(w, h);
        auto buf = det.allocate_shared_image(w, h);
        fill(buf);
        std::vector<double> wall, exec;
        for (int i = 0; i < iters + 10; ++i) {
            const auto t0 = Clock::now();
            const auto res = det.detect(buf);
            const auto t1 = Clock::now();
            if (i < 10) continue;
            wall.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            exec.push_back(res.stats.timings.total_gpu_ms);
        }
        if (roi_on) {
            gpu_wall_ms = median(wall);
            gpu_exec_ms = median(exec);
        } else {
            gpu_wall_roi_off_ms = median(wall);
        }
    }

    // 2. Profiling mode (one command buffer per stage): per-stage GPU time + buffers.
    gpu_apriltags::DetectorConfig prof_cfg = make_config(gpu_apriltags::RoiMode::AutoTileFilter);
    prof_cfg.enable_profiling = true;
    prof_cfg.capture_debug_buffers = true;
    gpu_apriltags::GpuAprilTagDetector prof(prof_cfg);
    prof.warmup(w, h);
    auto prof_buf = prof.allocate_shared_image(w, h);
    fill(prof_buf);
    std::map<std::string, std::vector<double>> gpu_samples;
    gpu_apriltags::DetectionResult last;
    for (int i = 0; i < iters + 10; ++i) {
        last = prof.detect(prof_buf);
        if (i < 10) continue;
        const auto& t = last.stats.timings;
        gpu_samples["roi_prefilter"].push_back(t.roi_prefilter_ms);
        gpu_samples["threshold"].push_back(t.threshold_ms);
        gpu_samples["ccl"].push_back(t.ccl_ms);
        gpu_samples["edges_sort"].push_back(t.edge_extract_and_sort_ms);
        gpu_samples["quad_fit"].push_back(t.quad_fit_ms);
        gpu_samples["refine_edges"].push_back(t.refine_edges_ms);
        gpu_samples["decode_nms"].push_back(t.decode_and_nms_ms);
    }
    if (!last.debug) {
        std::cerr << "no debug capture returned\n";
        return 1;
    }
    const gpu_apriltags::DebugCapture& cap = *last.debug;

    // 3. CPU reference, same settings (full resolution, refine_edges).
    const CpuProfile cpu1 = profile_cpu(scene, 1, 15);
    const CpuProfile cpu8 = profile_cpu(scene, 8, 40);

    // 4. NAPA on the same frame, for context.
    double napa_ms = 0.0;
#ifdef HAVE_NAPA
    {
        napa_detector* nd = napa_create();
        napa_family_layout layout{};
        napa_family_info("tag36h11", &layout);
        napa_params np{};
        np.min_tag_px = 22;
        np.max_hamming = layout.recommended_hamming;
        np.min_contrast = 20;
        np.min_border_cells = 22;
        np.sharpening_x100 = 25;
        np.split_touching = 2;
        std::vector<napa_detection> found(256);
        std::vector<double> ms;
        for (int i = 0; i < 210; ++i) {
            const auto t0 = Clock::now();
            napa_detect(nd, scene.image.data(), scene.width, scene.height, scene.width, &np, found.data(), 256);
            const auto t1 = Clock::now();
            if (i >= 10) ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        napa_ms = median(ms);
        napa_destroy(nd);
    }
#endif

    // Write everything out.
    bench::save_scene_pgm_and_json(scene, out_dir + "/frame");
    write_bin(out_dir + "/tile_mask.bin", cap.tile_mask.data(), cap.tile_mask.size());
    write_bin(out_dir + "/threshold.bin", cap.threshold.data(), cap.threshold.size());
    write_bin(out_dir + "/labels.bin", cap.labels.data(), cap.labels.size());
    write_bin(out_dir + "/edges.bin", cap.edge_points.data(), cap.edge_points.size());
    write_bin(out_dir + "/quads.bin", cap.candidate_quads.data(), cap.candidate_quads.size());

    std::ofstream js(out_dir + "/stages.json");
    js << std::fixed << std::setprecision(5);
    js << "{\n"
       << "  \"scene\": \"" << bench::scene_type_name(scene.type) << "\",\n"
       << "  \"width\": " << w << ", \"height\": " << h << ",\n"
       << "  \"work_width\": " << cap.work_width << ", \"work_height\": " << cap.work_height << ",\n"
       << "  \"tiles_x\": " << cap.tiles_x << ", \"tiles_y\": " << cap.tiles_y << ", \"tile_size\": "
       << cap.tile_size << ",\n"
       << "  \"counters\": {\"total_tiles\": " << last.stats.total_tiles << ", \"active_tiles\": "
       << last.stats.active_tiles << ", \"blobs\": " << last.stats.valid_blobs << ", \"edge_points\": "
       << last.stats.edge_points << ", \"clusters\": " << last.stats.clusters << ", \"candidate_quads\": "
       << last.stats.candidate_quads << ", \"detections\": " << last.stats.final_detections << "},\n"
       << "  \"ground_truth_tags\": " << scene.ground_truth.size() << ",\n"
       << "  \"gpu\": {\"wall_ms\": " << gpu_wall_ms << ", \"gpu_exec_ms\": " << gpu_exec_ms
       << ", \"wall_roi_off_ms\": " << gpu_wall_roi_off_ms << ", \"profiled_stages\": {";
    bool first = true;
    for (auto& [name, v] : gpu_samples) {
        js << (first ? "" : ", ") << "\"" << name << "\": " << median(v);
        first = false;
    }
    js << "}},\n  \"cpu_1t\": ";
    write_cpu_json(js, cpu1);
    js << ",\n  \"cpu_8t\": ";
    write_cpu_json(js, cpu8);
    js << ",\n  \"napa_1t_ms\": " << napa_ms << ",\n  \"detections\": [";
    for (size_t i = 0; i < last.detections.size(); ++i) {
        const auto& d = last.detections[i];
        js << (i ? ", " : "") << "{\"id\": " << d.id << ", \"corners\": [";
        for (int c = 0; c < 4; ++c) {
            js << (c ? ", " : "") << "[" << d.corners[static_cast<size_t>(c)][0] << ", "
               << d.corners[static_cast<size_t>(c)][1] << "]";
        }
        js << "]}";
    }
    js << "]\n}\n";
    std::cout << "Wrote stage dump to " << out_dir << "\n";
    return 0;
}
