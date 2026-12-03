#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "bench_common.hpp"
#include "gpu_apriltags/detector.hpp"
#include "gpu_apriltags/tag_families.hpp"
#include "gpu_apriltags/types.hpp"
#include "scene_generator.hpp"
#include "verify_metrics.hpp"

namespace {

std::string roi_mode_short(gpu_apriltags::RoiMode mode) {
    switch (mode) {
        case gpu_apriltags::RoiMode::Disabled:         return "roi_off";
        case gpu_apriltags::RoiMode::AutoTileFilter:   return "roi_auto";
        case gpu_apriltags::RoiMode::TemporalTracking:  return "roi_temporal";
        case gpu_apriltags::RoiMode::ExternalMask:      return "roi_ext";
        case gpu_apriltags::RoiMode::DirectEsmTracking: return "esm_track";
    }
    return "roi_unk";
}

void convert_detections(
    const std::vector<gpu_apriltags::TagDetection>& src,
    std::vector<bench::Detection>& dst) {
    dst.clear();
    dst.reserve(src.size());
    for (const auto& d : src) {
        bench::Detection out{};
        out.id = d.id;
        out.hamming = d.hamming;
        out.decision_margin = d.decision_margin;
        out.center = {static_cast<double>(d.center[0]), static_cast<double>(d.center[1])};
        for (int c = 0; c < 4; ++c) {
            out.corners[c] = {
                static_cast<double>(d.corners[c][0]),
                static_cast<double>(d.corners[c][1]),
            };
        }
        dst.push_back(out);
    }
}

void copy_to_shared_buffer(
    const uint8_t* src,
    int width,
    int height,
    int src_stride,
    gpu_apriltags::SharedImageBuffer& dst) {
    uint8_t* dst_ptr = dst.data();
    const uint32_t dst_stride = dst.stride();
    for (int y = 0; y < height; ++y) {
        std::memcpy(
            dst_ptr + static_cast<size_t>(y) * dst_stride,
            src + static_cast<size_t>(y) * src_stride,
            static_cast<size_t>(width));
    }
}

class GpuAprilTagBackend final : public bench::IDetectorBackend {
public:
    GpuAprilTagBackend(
        gpu_apriltags::RoiMode roi_mode,
        float quad_decimate,
        bool use_shared_buffer,
        bool enable_profiling,
        const std::string& shader_dir)
        : use_shared_buffer_(use_shared_buffer) {
        gpu_apriltags::DetectorConfig cfg{};
        cfg.families = {gpu_apriltags::TagFamilyId::Tag36h11};
        cfg.quad_decimate = quad_decimate;
        cfg.quad_sigma = 0.0f;
        cfg.refine_edges = true;
        cfg.decode_sharpening = 0.25f;
        cfg.max_hamming = 2;
        cfg.max_width = 3840;
        cfg.max_height = 2160;
        cfg.inflight_frames = 2;
        cfg.roi.mode = roi_mode;
        cfg.enable_profiling = enable_profiling;
        cfg.shader_dir = shader_dir;

        detector_ = std::make_unique<gpu_apriltags::GpuAprilTagDetector>(cfg);

        std::ostringstream oss;
        oss << "metal_" << roi_mode_short(roi_mode)
            << "_dec" << std::fixed << std::setprecision(1) << quad_decimate;
        if (!use_shared_buffer_) oss << "_hostcopy";
        name_ = oss.str();
    }

    std::string name() const override { return name_; }

    void prepare(int width, int height) override {
        detector_->warmup(static_cast<uint32_t>(width), static_cast<uint32_t>(height));
        if (use_shared_buffer_) {
            if (!shared_buf_.has_value() || !shared_buf_->valid() ||
                static_cast<int>(shared_buf_->width()) != width ||
                static_cast<int>(shared_buf_->height()) != height) {
                shared_buf_.emplace(detector_->allocate_shared_image(
                    static_cast<uint32_t>(width), static_cast<uint32_t>(height), 64));
            }
            last_src_ptr_ = nullptr;
        }
        last_stats_ = {};
        gpu_ms_samples_.clear();
    }

    void detect(const bench::ImageView& img, std::vector<bench::Detection>& out) override {
        gpu_apriltags::DetectionResult res;
        if (use_shared_buffer_) {
            if (img.data != last_src_ptr_ ||
                img.width != last_w_ ||
                img.height != last_h_) {
                copy_to_shared_buffer(img.data, img.width, img.height, img.stride, *shared_buf_);
                last_src_ptr_ = img.data;
                last_w_ = img.width;
                last_h_ = img.height;
            }
            res = detector_->detect(*shared_buf_);
        } else {
            gpu_apriltags::ImageView view{
                img.data,
                static_cast<uint32_t>(img.width),
                static_cast<uint32_t>(img.height),
                static_cast<uint32_t>(img.stride),
            };
            res = detector_->detect(view);
        }
        last_stats_ = res.stats;
        if (res.stats.timings.total_gpu_ms > 0.0) {
            gpu_ms_samples_.push_back(res.stats.timings.total_gpu_ms);
        }
        convert_detections(res.detections, out);
    }

    const gpu_apriltags::FrameStats& last_stats() const noexcept { return last_stats_; }

    double median_gpu_ms() const {
        if (gpu_ms_samples_.empty()) return last_stats_.timings.total_gpu_ms;
        auto sorted = gpu_ms_samples_;
        std::sort(sorted.begin(), sorted.end());
        return sorted[sorted.size() / 2];
    }

private:
    std::unique_ptr<gpu_apriltags::GpuAprilTagDetector> detector_;
    std::optional<gpu_apriltags::SharedImageBuffer> shared_buf_;
    bool use_shared_buffer_ = true;
    const uint8_t* last_src_ptr_ = nullptr;
    int last_w_ = 0;
    int last_h_ = 0;
    std::string name_;
    gpu_apriltags::FrameStats last_stats_{};
    std::vector<double> gpu_ms_samples_;
};

// Key: (decimate_tenths, nthreads, scene_type_name, width, height) -> median_ms
using CpuKey = std::tuple<int, int, std::string, int, int>;

std::map<CpuKey, double> load_cpu_baselines(const std::string& csv_path) {
    std::map<CpuKey, double> table;
    std::ifstream f(csv_path);
    if (!f) return table;

    std::string line;
    std::getline(f, line);  // header
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string tok;
        std::vector<std::string> cols;
        while (std::getline(ss, tok, ',')) cols.push_back(tok);
        if (cols.size() < 8) continue;

        // backend format: cpu_dec1.0_t8
        const std::string& backend = cols[0];
        const auto dec_pos = backend.find("cpu_dec");
        const auto t_pos = backend.find("_t");
        if (dec_pos == std::string::npos || t_pos == std::string::npos) continue;

        const double dec_val = std::atof(backend.substr(dec_pos + 7, t_pos - (dec_pos + 7)).c_str());
        const int dec_tenths = static_cast<int>(std::lround(dec_val * 10.0));
        const int nt = std::atoi(backend.substr(t_pos + 2).c_str());
        const std::string& scene = cols[1];
        const int w = std::atoi(cols[2].c_str());
        const int h = std::atoi(cols[3].c_str());
        const double med_ms = std::atof(cols[7].c_str());
        table[{dec_tenths, nt, scene, w, h}] = med_ms;
    }
    return table;
}

double lookup_cpu_ms(
    const std::map<CpuKey, double>& table,
    float decimate,
    int nthreads,
    bench::SceneType stype,
    int w,
    int h) {
    const int dec_tenths = static_cast<int>(std::lround(decimate * 10.0f));
    auto it = table.find({dec_tenths, nthreads, bench::scene_type_name(stype), w, h});
    if (it != table.end()) return it->second;
    return 0.0;
}

struct GpuBenchRow {
    bench::BenchResult bench_res;
    float quad_decimate = 1.0f;
    gpu_apriltags::FrameStats stats{};
    double gpu_median_ms = 0.0;
};

void print_gpu_telemetry_and_speedup(
    std::ostream& os,
    const std::vector<GpuBenchRow>& rows,
    const std::map<CpuKey, double>& cpu_table) {
    os << "\n### Telemetry & Speedup vs Official CPU AprilTag (Apple M4 Pro)\n";
    os << "| Backend | Scene | Res | Wall (ms) | GPU (ms) | Active Tiles | Blobs | Edges | Clust | Quads | Dets | Ovfl | vs CPU 1T | vs CPU 4T | vs CPU 8T |\n";
    os << "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n";
    os << std::fixed;

    for (const auto& row : rows) {
        const auto& r = row.bench_res;
        const auto& s = row.stats;
        const double active_pct = (s.total_tiles > 0)
            ? (100.0 * static_cast<double>(s.active_tiles) / static_cast<double>(s.total_tiles))
            : 0.0;
        const double cpu1 = lookup_cpu_ms(cpu_table, row.quad_decimate, 1, r.scene_type, r.width, r.height);
        const double cpu4 = lookup_cpu_ms(cpu_table, row.quad_decimate, 4, r.scene_type, r.width, r.height);
        const double cpu8 = lookup_cpu_ms(cpu_table, row.quad_decimate, 8, r.scene_type, r.width, r.height);

        os << "| " << r.backend_name
           << " | " << bench::scene_type_name(r.scene_type)
           << " | " << r.width << "x" << r.height
           << " | " << std::setprecision(2) << r.latency.median_ms
           << " | " << std::setprecision(2) << row.gpu_median_ms
           << " | " << s.active_tiles << "/" << s.total_tiles
           << " (" << std::setprecision(1) << active_pct << "%)"
           << " | " << s.valid_blobs
           << " | " << s.edge_points
           << " | " << s.clusters
           << " | " << s.candidate_quads
           << " | " << s.final_detections
           << " | 0x" << std::hex << s.overflow_flags << std::dec;

        auto fmt_speedup = [&](double cpu_ms) {
            if (cpu_ms > 0.0 && r.latency.median_ms > 0.0) {
                os << " | " << std::setprecision(2) << (cpu_ms / r.latency.median_ms) << "x";
            } else {
                os << " | —";
            }
        };
        fmt_speedup(cpu1);
        fmt_speedup(cpu4);
        fmt_speedup(cpu8);
        os << " |\n";
    }
}

void run_temporal_tracking_benchmark(
    const std::map<CpuKey, double>& cpu_table,
    bool enable_profiling,
    const std::string& shader_dir) {
    using Clock = std::chrono::steady_clock;

    std::cout << "\n=== TemporalTracking Multi-Frame Stream Benchmark (30 frames, moving sparse tags) ===\n";
    std::cout << "| Config | Res | Median (ms) | P95 (ms) | Mean (ms) | FPS (med) | Avg Active Tiles | Recall | FP | RMS (px) | vs CPU 8T |\n";
    std::cout << "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n";

    struct Res { int w, h; };
    const Res resolutions[3] = {{1280, 720}, {1920, 1080}, {3840, 2160}};

    for (const auto& res : resolutions) {
        const auto stream = bench::generate_temporal_stream(res.w, res.h, 30, 9001);

        for (float dec : {1.0f, 2.0f}) {
            gpu_apriltags::DetectorConfig cfg{};
            cfg.families = {gpu_apriltags::TagFamilyId::Tag36h11};
            cfg.quad_decimate = dec;
            cfg.refine_edges = true;
            cfg.max_width = static_cast<uint32_t>(res.w);
            cfg.max_height = static_cast<uint32_t>(res.h);
            cfg.roi.mode = gpu_apriltags::RoiMode::TemporalTracking;
            cfg.roi.temporal_refresh_interval = 15;
            cfg.roi.temporal_margin_tiles = 2;
            cfg.enable_profiling = enable_profiling;
            cfg.shader_dir = shader_dir;

            gpu_apriltags::GpuAprilTagDetector detector(cfg);
            detector.warmup(static_cast<uint32_t>(res.w), static_cast<uint32_t>(res.h));

            // Pre-upload stream frames into shared buffers (simulating zero-copy camera ring)
            std::vector<gpu_apriltags::SharedImageBuffer> bufs;
            bufs.reserve(stream.size());
            for (const auto& sc : stream) {
                auto sb = detector.allocate_shared_image(
                    static_cast<uint32_t>(sc.width), static_cast<uint32_t>(sc.height), 64);
                copy_to_shared_buffer(sc.image.data(), sc.width, sc.height, sc.width, sb);
                bufs.push_back(std::move(sb));
            }

            // Warmup on frame 0 then reset temporal state for clean stream pass
            for (int w = 0; w < 3; ++w) {
                (void)detector.detect(bufs[0]);
            }
            detector.reset_temporal_roi();

            std::vector<double> samples_ms;
            samples_ms.reserve(stream.size());
            int total_gt = 0, total_tp = 0, total_fp = 0;
            double total_rms_sq = 0.0;
            double sum_active_pct = 0.0;
            std::vector<bench::Detection> dets;

            for (size_t i = 0; i < stream.size(); ++i) {
                const auto t0 = Clock::now();
                auto r = detector.detect(bufs[i]);
                const auto t1 = Clock::now();
                samples_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

                convert_detections(r.detections, dets);
                auto acc = bench::evaluate_detections(stream[i].ground_truth, dets);
                total_gt += acc.gt_count;
                total_tp += acc.tp;
                total_fp += acc.fp;
                if (acc.tp > 0) {
                    total_rms_sq += acc.rms_corner_err_px * acc.rms_corner_err_px * acc.tp;
                }
                if (r.stats.total_tiles > 0) {
                    sum_active_pct += 100.0 * static_cast<double>(r.stats.active_tiles) /
                                      static_cast<double>(r.stats.total_tiles);
                }
            }

            const auto lat = bench::summarize_latencies(samples_ms, 3);
            const double avg_active_pct = sum_active_pct / static_cast<double>(stream.size());
            const double recall = total_gt > 0 ? (100.0 * total_tp / total_gt) : 100.0;
            const double rms = total_tp > 0 ? std::sqrt(total_rms_sq / total_tp) : 0.0;
            const double cpu8 = lookup_cpu_ms(cpu_table, dec, 8, bench::SceneType::Sparse, res.w, res.h);

            std::cout << "| metal_temporal_dec" << std::fixed << std::setprecision(1) << dec
                      << " | " << res.w << "x" << res.h
                      << " | " << std::setprecision(2) << lat.median_ms
                      << " | " << lat.p95_ms
                      << " | " << lat.mean_ms
                      << " | " << std::setprecision(1) << lat.fps_median
                      << " | " << std::setprecision(1) << avg_active_pct << "%"
                      << " | " << std::setprecision(1) << recall << "%"
                      << " | " << total_fp
                      << " | " << std::setprecision(3) << rms;
            if (cpu8 > 0.0 && lat.median_ms > 0.0) {
                std::cout << " | " << std::setprecision(2) << (cpu8 / lat.median_ms) << "x";
            } else {
                std::cout << " | —";
            }
            std::cout << " |\n";
        }
    }
}

void run_async_pipelined_benchmark(
    const std::vector<bench::TestScene>& suite,
    const std::map<CpuKey, double>& cpu_table,
    const std::string& shader_dir,
    int num_frames = 60) {
    using Clock = std::chrono::steady_clock;

    std::cout << "\n=== Pipelined Async Throughput Benchmark (`detect_async` + `SharedImageBuffer`, depth=3) ===\n";
    std::cout << "| Config | Scene | Res | Effective (ms/frame) | Sustained FPS | vs CPU 8T |\n";
    std::cout << "|---|---|---|---:|---:|---:|\n";

    constexpr int kDepth = 3;
    for (float dec : {1.0f, 2.0f}) {
        gpu_apriltags::DetectorConfig cfg{};
        cfg.families = {gpu_apriltags::TagFamilyId::Tag36h11};
        cfg.quad_decimate = dec;
        cfg.refine_edges = true;
        cfg.max_width = 3840;
        cfg.max_height = 2160;
        cfg.inflight_frames = kDepth;
        cfg.roi.mode = gpu_apriltags::RoiMode::AutoTileFilter;
        cfg.shader_dir = shader_dir;

        gpu_apriltags::GpuAprilTagDetector detector(cfg);

        for (const auto& sc : suite) {
            if (sc.width < 1280) continue;
            if (sc.type != bench::SceneType::Sparse && sc.type != bench::SceneType::Dense) continue;

            detector.warmup(static_cast<uint32_t>(sc.width), static_cast<uint32_t>(sc.height));
            std::vector<gpu_apriltags::SharedImageBuffer> ring;
            ring.reserve(kDepth);
            for (int r = 0; r < kDepth; ++r) {
                auto sb = detector.allocate_shared_image(
                    static_cast<uint32_t>(sc.width), static_cast<uint32_t>(sc.height), 64);
                copy_to_shared_buffer(sc.image.data(), sc.width, sc.height, sc.width, sb);
                ring.push_back(std::move(sb));
            }

            // Warmup ring
            for (int r = 0; r < kDepth; ++r) {
                auto t = detector.detect_async(ring[static_cast<size_t>(r)]);
                (void)t.wait();
            }

            std::deque<gpu_apriltags::AsyncTicket> inflight;
            const auto t0 = Clock::now();
            for (int f = 0; f < num_frames; ++f) {
                const size_t slot = static_cast<size_t>(f % kDepth);
                if (static_cast<int>(inflight.size()) >= kDepth) {
                    (void)inflight.front().wait();
                    inflight.pop_front();
                }
                inflight.push_back(detector.detect_async(ring[slot]));
            }
            while (!inflight.empty()) {
                (void)inflight.front().wait();
                inflight.pop_front();
            }
            const auto t1 = Clock::now();

            const double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            const double ms_per_frame = total_ms / static_cast<double>(num_frames);
            const double fps = 1000.0 / ms_per_frame;
            const double cpu8 = lookup_cpu_ms(cpu_table, dec, 8, sc.type, sc.width, sc.height);

            std::cout << "| metal_async_auto_dec" << std::fixed << std::setprecision(1) << dec
                      << " | " << bench::scene_type_name(sc.type)
                      << " | " << sc.width << "x" << sc.height
                      << " | " << std::setprecision(2) << ms_per_frame
                      << " | " << std::setprecision(1) << fps;
            if (cpu8 > 0.0 && ms_per_frame > 0.0) {
                std::cout << " | " << std::setprecision(2) << (cpu8 / ms_per_frame) << "x";
            } else {
                std::cout << " | —";
            }
            std::cout << " |\n";
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string csv_path;
    std::string cpu_csv_path = "benchmarks/cpu_baseline_results.csv";
    std::string shader_dir;
    bool use_shared_buffer = true;
    // Per-stage profiling splits the frame into one command buffer per stage, which
    // inflates latency; keep it off for headline numbers (enable with --profile).
    bool enable_profiling = false;
    int warmup_iters = 5;
    int min_timed = 15;
    int max_timed = 80;
    double target_budget_ms = 500.0;
    int async_frames = 60;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--csv" && i + 1 < argc) {
            csv_path = argv[++i];
        } else if (arg == "--cpu-csv" && i + 1 < argc) {
            cpu_csv_path = argv[++i];
        } else if (arg == "--shader-dir" && i + 1 < argc) {
            shader_dir = argv[++i];
        } else if (arg == "--host-view") {
            use_shared_buffer = false;
        } else if (arg == "--profile") {
            enable_profiling = true;
        } else if (arg == "--no-profile") {
            enable_profiling = false;
        } else if (arg == "--warmup" && i + 1 < argc) {
            warmup_iters = std::atoi(argv[++i]);
        } else if (arg == "--min-iters" && i + 1 < argc) {
            min_timed = std::atoi(argv[++i]);
        } else if (arg == "--max-iters" && i + 1 < argc) {
            max_timed = std::atoi(argv[++i]);
        } else if (arg == "--budget-ms" && i + 1 < argc) {
            target_budget_ms = std::atof(argv[++i]);
        } else if (arg == "--quick") {
            warmup_iters = 2;
            min_timed = 5;
            max_timed = 15;
            target_budget_ms = 150.0;
            async_frames = 20;
        }
    }

    if (!gpu_apriltags::GpuAprilTagDetector::is_metal_available()) {
        std::cerr << "Error: No Metal GPU device available on this host.\n";
        return 1;
    }

    const auto dev = gpu_apriltags::GpuAprilTagDetector::query_device_info();
    const auto hw = bench::query_hardware_info();
    std::cout << "=== Apple Metal GPU AprilTag (tag36h11) Benchmark ===\n";
    std::cout << "GPU: " << dev.name
              << " | UnifiedMem: " << (dev.has_unified_memory ? "yes" : "no")
              << " | Metal3: " << (dev.supports_metal3 ? "yes" : "no")
              << " | Apple9: " << (dev.supports_apple9 ? "yes" : "no")
              << " | SIMD: " << dev.simd_width
              << " | TG Mem: " << (dev.max_threadgroup_memory_bytes / 1024) << " KB\n";
    std::cout << "CPU: " << hw.cpu_brand
              << " (" << hw.perf_cores << "P + " << hw.eff_cores << "E) | Input: "
              << (use_shared_buffer ? "SharedImageBuffer (zero-copy)" : "ImageView (host copy)")
              << "\n";

    // Try alternate relative path if run from benchmarks/
    auto cpu_table = load_cpu_baselines(cpu_csv_path);
    if (cpu_table.empty() && cpu_csv_path == "benchmarks/cpu_baseline_results.csv") {
        cpu_table = load_cpu_baselines("cpu_baseline_results.csv");
    }
    if (!cpu_table.empty()) {
        std::cout << "Loaded " << cpu_table.size() << " CPU baseline entries for direct speedup ratios.\n";
    } else {
        std::cout << "Note: CPU baseline CSV not found (" << cpu_csv_path
                  << "); speedup columns will display '—'.\n";
    }

    std::cout << "Generating 16 standard test scenes (4 resolutions x 4 scene types)...\n";
    const auto suite = bench::generate_standard_suite();

    const std::vector<gpu_apriltags::RoiMode> modes = {
        gpu_apriltags::RoiMode::Disabled,
        gpu_apriltags::RoiMode::AutoTileFilter,
    };
    const std::vector<float> decimates = {1.0f, 2.0f};

    std::vector<bench::BenchResult> all_bench_results;
    for (float dec : decimates) {
        for (auto mode : modes) {
            GpuAprilTagBackend backend(mode, dec, use_shared_buffer, enable_profiling, shader_dir);
            std::cout << "\nRunning backend: " << backend.name() << " ...\n";

            std::vector<bench::BenchResult> group_results;
            std::vector<GpuBenchRow> telemetry_rows;
            group_results.reserve(suite.size());
            telemetry_rows.reserve(suite.size());

            for (const auto& sc : suite) {
                auto res = bench::run_benchmark_adaptive(
                    backend, sc, warmup_iters, min_timed, max_timed, target_budget_ms);
                group_results.push_back(res);
                all_bench_results.push_back(res);

                GpuBenchRow row{};
                row.bench_res = res;
                row.quad_decimate = dec;
                row.stats = backend.last_stats();
                row.gpu_median_ms = backend.median_gpu_ms();
                telemetry_rows.push_back(row);
            }

            bench::print_markdown_table(std::cout, group_results);
            print_gpu_telemetry_and_speedup(std::cout, telemetry_rows, cpu_table);
        }
    }

    run_temporal_tracking_benchmark(cpu_table, enable_profiling, shader_dir);
    run_async_pipelined_benchmark(suite, cpu_table, shader_dir, async_frames);

    if (!csv_path.empty()) {
        std::ofstream f(csv_path);
        if (!f) {
            std::cerr << "Failed to open CSV output: " << csv_path << "\n";
            return 1;
        }
        bench::write_csv(f, all_bench_results);
        std::cout << "\nWrote GPU benchmark CSV to " << csv_path << "\n";
    }

    return 0;
}
