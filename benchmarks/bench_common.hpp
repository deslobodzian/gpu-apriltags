#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <ostream>
#include <sstream>
#include <string>
#include <vector>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

#include "scene_generator.hpp"
#include "verify_metrics.hpp"

namespace bench {

struct ImageView {
    const uint8_t* data = nullptr;
    int width = 0;
    int height = 0;
    int stride = 0;
};

// Reusable detector backend interface.
// Both the official CPU AprilTag wrapper and the Metal GPU detector implement this
// to run identical latency + accuracy benchmarks across all scenes and resolutions.
class IDetectorBackend {
public:
    virtual ~IDetectorBackend() = default;

    // Human-readable backend configuration name (e.g., "cpu_dec1.0_t8" or "metal_roi_on").
    virtual std::string name() const = 0;

    // Optional hook called once before warmup for a given image resolution
    // (allows GPU backends to preallocate reusable unified-memory/device buffers).
    virtual void prepare(int width, int height) {
        (void)width;
        (void)height;
    }

    // Run full tag36h11 detection on an 8-bit grayscale image and populate `out`.
    // Implementations must clear `out` before appending detections.
    virtual void detect(const ImageView& img, std::vector<Detection>& out) = 0;
};

struct LatencyStats {
    double median_ms = 0.0;
    double p95_ms = 0.0;
    double mean_ms = 0.0;
    double min_ms = 0.0;
    double max_ms = 0.0;
    double fps_median = 0.0;
    double fps_mean = 0.0;
    int warmup_iters = 0;
    int timed_iters = 0;
};

struct BenchResult {
    std::string backend_name;
    std::string scene_name;
    SceneType scene_type = SceneType::Sparse;
    int width = 0;
    int height = 0;
    double tag_area_fraction = 0.0;
    LatencyStats latency{};
    AccuracyStats accuracy{};
};

struct HardwareInfo {
    std::string cpu_brand = "Unknown CPU";
    int logical_cpus = 1;
    int perf_cores = 1;
    int eff_cores = 0;
    uint64_t mem_bytes = 0;
};

inline HardwareInfo query_hardware_info() {
    HardwareInfo info{};
#if defined(__APPLE__)
    char buf[256] = {};
    size_t len = sizeof(buf);
    if (sysctlbyname("machdep.cpu.brand_string", buf, &len, nullptr, 0) == 0) {
        info.cpu_brand = std::string(buf);
    }
    int val = 0;
    len = sizeof(val);
    if (sysctlbyname("hw.ncpu", &val, &len, nullptr, 0) == 0 && val > 0) {
        info.logical_cpus = val;
    }
    len = sizeof(val);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &val, &len, nullptr, 0) == 0 && val > 0) {
        info.perf_cores = val;
    } else {
        info.perf_cores = info.logical_cpus;
    }
    len = sizeof(val);
    if (sysctlbyname("hw.perflevel1.physicalcpu", &val, &len, nullptr, 0) == 0 && val >= 0) {
        info.eff_cores = val;
    }
    uint64_t mem = 0;
    len = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) == 0) {
        info.mem_bytes = mem;
    }
#endif
    return info;
}

inline LatencyStats summarize_latencies(std::vector<double> samples_ms, int warmup_iters) {
    LatencyStats st{};
    st.warmup_iters = warmup_iters;
    st.timed_iters = static_cast<int>(samples_ms.size());
    if (samples_ms.empty()) return st;

    std::sort(samples_ms.begin(), samples_ms.end());
    const size_t n = samples_ms.size();
    st.min_ms = samples_ms.front();
    st.max_ms = samples_ms.back();

    if (n % 2 == 1) {
        st.median_ms = samples_ms[n / 2];
    } else {
        st.median_ms = 0.5 * (samples_ms[n / 2 - 1] + samples_ms[n / 2]);
    }

    // Nearest-rank / linear interpolated 95th percentile
    const double p95_pos = 0.95 * static_cast<double>(n - 1);
    const size_t lo = static_cast<size_t>(std::floor(p95_pos));
    const size_t hi = std::min(n - 1, lo + 1);
    const double frac = p95_pos - static_cast<double>(lo);
    st.p95_ms = samples_ms[lo] * (1.0 - frac) + samples_ms[hi] * frac;

    const double sum = std::accumulate(samples_ms.begin(), samples_ms.end(), 0.0);
    st.mean_ms = sum / static_cast<double>(n);
    st.fps_median = (st.median_ms > 0.0) ? (1000.0 / st.median_ms) : 0.0;
    st.fps_mean = (st.mean_ms > 0.0) ? (1000.0 / st.mean_ms) : 0.0;
    return st;
}

inline BenchResult run_benchmark(
    IDetectorBackend& backend,
    const TestScene& scene,
    int warmup_iters,
    int timed_iters) {
    using Clock = std::chrono::steady_clock;

    ImageView view{};
    view.data = scene.image.data();
    view.width = scene.width;
    view.height = scene.height;
    view.stride = scene.width;

    backend.prepare(scene.width, scene.height);

    std::vector<Detection> detections;
    detections.reserve(64);

    // Warmup runs
    for (int i = 0; i < warmup_iters; ++i) {
        backend.detect(view, detections);
    }

    // Timed runs
    std::vector<double> samples_ms;
    samples_ms.reserve(static_cast<size_t>(timed_iters));
    for (int i = 0; i < timed_iters; ++i) {
        const auto t0 = Clock::now();
        backend.detect(view, detections);
        const auto t1 = Clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        samples_ms.push_back(ms);
    }

    BenchResult res{};
    res.backend_name = backend.name();
    res.scene_name = scene.name;
    res.scene_type = scene.type;
    res.width = scene.width;
    res.height = scene.height;
    res.tag_area_fraction = scene.tag_area_fraction;
    res.latency = summarize_latencies(std::move(samples_ms), warmup_iters);
    res.accuracy = evaluate_detections(scene.ground_truth, detections);
    return res;
}

// Adaptive runner: picks timed iteration count based on warmup latency so fast cases get
// many samples and slow 4K cases still finish in reasonable time with reliable statistics.
inline BenchResult run_benchmark_adaptive(
    IDetectorBackend& backend,
    const TestScene& scene,
    int warmup_iters = 5,
    int min_timed = 15,
    int max_timed = 80,
    double target_budget_ms = 500.0) {
    using Clock = std::chrono::steady_clock;

    ImageView view{};
    view.data = scene.image.data();
    view.width = scene.width;
    view.height = scene.height;
    view.stride = scene.width;

    backend.prepare(scene.width, scene.height);

    std::vector<Detection> detections;
    detections.reserve(64);

    double last_warmup_ms = 1.0;
    for (int i = 0; i < warmup_iters; ++i) {
        const auto t0 = Clock::now();
        backend.detect(view, detections);
        const auto t1 = Clock::now();
        last_warmup_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    int timed_iters = max_timed;
    if (last_warmup_ms > 0.05) {
        timed_iters = static_cast<int>(std::round(target_budget_ms / last_warmup_ms));
    }
    timed_iters = std::clamp(timed_iters, min_timed, max_timed);

    std::vector<double> samples_ms;
    samples_ms.reserve(static_cast<size_t>(timed_iters));
    for (int i = 0; i < timed_iters; ++i) {
        const auto t0 = Clock::now();
        backend.detect(view, detections);
        const auto t1 = Clock::now();
        samples_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }

    BenchResult res{};
    res.backend_name = backend.name();
    res.scene_name = scene.name;
    res.scene_type = scene.type;
    res.width = scene.width;
    res.height = scene.height;
    res.tag_area_fraction = scene.tag_area_fraction;
    res.latency = summarize_latencies(std::move(samples_ms), warmup_iters);
    res.accuracy = evaluate_detections(scene.ground_truth, detections);
    return res;
}

inline void print_markdown_table(std::ostream& os, const std::vector<BenchResult>& results) {
    os << "| Backend | Scene | Res | Median (ms) | P95 (ms) | Mean (ms) | FPS (med) | TP/GT | FP | Recall | Prec | RMS Corner (px) |\n";
    os << "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n";
    os << std::fixed;
    for (const auto& r : results) {
        os << "| " << r.backend_name
           << " | " << scene_type_name(r.scene_type)
           << " | " << r.width << "x" << r.height
           << " | " << std::setprecision(2) << r.latency.median_ms
           << " | " << std::setprecision(2) << r.latency.p95_ms
           << " | " << std::setprecision(2) << r.latency.mean_ms
           << " | " << std::setprecision(1) << r.latency.fps_median
           << " | " << r.accuracy.tp << "/" << r.accuracy.gt_count
           << " | " << r.accuracy.fp
           << " | " << std::setprecision(1) << (r.accuracy.recall * 100.0) << "%"
           << " | " << std::setprecision(1) << (r.accuracy.precision * 100.0) << "%"
           << " | ";
        if (r.accuracy.tp > 0) {
            os << std::setprecision(3) << r.accuracy.rms_corner_err_px;
        } else {
            os << "—";
        }
        os << " |\n";
    }
}

inline void write_csv(std::ostream& os, const std::vector<BenchResult>& results) {
    os << "backend,scene_type,width,height,tag_area_frac,warmup,iters,"
          "median_ms,p95_ms,mean_ms,min_ms,max_ms,fps_median,fps_mean,"
          "gt,det,tp,fp,fn,recall,precision,rms_corner_err_px,max_corner_err_px,mean_decision_margin\n";
    os << std::fixed;
    for (const auto& r : results) {
        os << r.backend_name << ","
           << scene_type_name(r.scene_type) << ","
           << r.width << ","
           << r.height << ","
           << std::setprecision(5) << r.tag_area_fraction << ","
           << r.latency.warmup_iters << ","
           << r.latency.timed_iters << ","
           << std::setprecision(4) << r.latency.median_ms << ","
           << r.latency.p95_ms << ","
           << r.latency.mean_ms << ","
           << r.latency.min_ms << ","
           << r.latency.max_ms << ","
           << std::setprecision(2) << r.latency.fps_median << ","
           << r.latency.fps_mean << ","
           << r.accuracy.gt_count << ","
           << r.accuracy.det_count << ","
           << r.accuracy.tp << ","
           << r.accuracy.fp << ","
           << r.accuracy.fn << ","
           << std::setprecision(4) << r.accuracy.recall << ","
           << r.accuracy.precision << ","
           << r.accuracy.rms_corner_err_px << ","
           << r.accuracy.max_corner_err_px << ","
           << std::setprecision(2) << r.accuracy.mean_decision_margin << "\n";
    }
}

}  // namespace bench
