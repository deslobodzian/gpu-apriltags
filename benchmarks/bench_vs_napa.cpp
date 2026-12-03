// Head-to-head benchmark: gpu_apriltags (Apple Metal) vs NAPA (CPU sparse-sampling
// detector, https://github.com/zwatx/NAPA) vs the official CPU AprilTag library.
//
// All detectors run in this one process on the same in-memory 8-bit grayscale
// frames, through the same bench_common.hpp timing loop and accuracy evaluator.
// Only the detect call is timed.
//
// NAPA is GPL-3.0-only: its source is fetched by scripts/fetch_napa.sh into the
// git-ignored benchmarks/build/napa directory and is not part of this repository.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

extern "C" {
#include "apriltag.h"
#include "tag36h11.h"
}

#include "napa_core.h"

#include "bench_common.hpp"
#include "gpu_apriltags/detector.hpp"
#include "gpu_apriltags/types.hpp"
#include "scene_generator.hpp"
#include "verify_metrics.hpp"

namespace {

// ---------------------------------------------------------------------------
// NAPA
// ---------------------------------------------------------------------------
class NapaBackend final : public bench::IDetectorBackend {
public:
    NapaBackend(int min_tag_px, int threads) {
        det_ = napa_create();
        if (!det_) throw std::runtime_error("napa_create failed");
        if (napa_params_size() != static_cast<int>(sizeof(napa_params))) {
            throw std::runtime_error("napa_params layout mismatch");
        }
        napa_family_layout layout{};
        napa_family_info("tag36h11", &layout);
        // The values NapaDetector defaults to in Python (0.6.1): min_tag_px=22,
        // max_hamming=family recommendation, split_touching="auto" (2).
        params_.min_tag_px = min_tag_px;
        params_.max_hamming = layout.recommended_hamming;
        params_.min_contrast = 20;
        params_.min_border_cells = 22;
        params_.sharpening_x100 = 25;
        params_.split_touching = 2;
        if (threads > 1 && napa_set_threads(det_, threads) != 0) {
            throw std::runtime_error("napa_set_threads failed");
        }
        std::ostringstream oss;
        oss << "napa_min" << min_tag_px << "_t" << threads;
        name_ = oss.str();
    }

    ~NapaBackend() override {
        if (det_) napa_destroy(det_);
    }

    std::string name() const override { return name_; }

    void detect(const bench::ImageView& img, std::vector<bench::Detection>& out) override {
        out.clear();
        const int n = napa_detect(det_, img.data, img.width, img.height, img.stride, &params_,
                                  found_.data(), static_cast<int>(found_.size()));
        if (n < 0) throw std::runtime_error("napa_detect failed");
        for (int i = 0; i < n; ++i) {
            const napa_detection& f = found_[static_cast<size_t>(i)];
            bench::Detection d{};
            d.id = f.id;
            d.hamming = f.hamming;
            d.decision_margin = f.decision_margin;
            // NAPA reports corners with (0, 0) at the centre of the top-left pixel and in
            // the order [bottom-right, bottom-left, top-left, top-right] of the official
            // artwork. The harness uses pixel-corner coordinates (+0.5) and the official
            // AprilTag order [bottom-left, bottom-right, top-right, top-left].
            static const int kOrder[4] = {1, 0, 3, 2};
            double cx = 0.0, cy = 0.0;
            for (int c = 0; c < 4; ++c) {
                const double x = f.corners[2 * kOrder[c]] + 0.5;
                const double y = f.corners[2 * kOrder[c] + 1] + 0.5;
                d.corners[static_cast<size_t>(c)] = {x, y};
                cx += 0.25 * x;
                cy += 0.25 * y;
            }
            d.center = {cx, cy};
            out.push_back(d);
        }
    }

private:
    napa_detector* det_ = nullptr;
    napa_params params_{};
    std::vector<napa_detection> found_ = std::vector<napa_detection>(512);
    std::string name_;
};

// ---------------------------------------------------------------------------
// Official CPU AprilTag 3
// ---------------------------------------------------------------------------
class CpuAprilTagBackend final : public bench::IDetectorBackend {
public:
    CpuAprilTagBackend(float quad_decimate, int nthreads) {
        fam_ = tag36h11_create();
        td_ = apriltag_detector_create();
        apriltag_detector_add_family_bits(td_, fam_, 2);
        td_->quad_decimate = quad_decimate;
        td_->quad_sigma = 0.0f;
        td_->nthreads = nthreads;
        td_->refine_edges = true;
        td_->decode_sharpening = 0.25;
        std::ostringstream oss;
        oss << "apriltag3_dec" << std::fixed << std::setprecision(1) << quad_decimate << "_t" << nthreads;
        name_ = oss.str();
    }

    ~CpuAprilTagBackend() override {
        if (td_) apriltag_detector_destroy(td_);
        if (fam_) tag36h11_destroy(fam_);
    }

    std::string name() const override { return name_; }

    void detect(const bench::ImageView& img, std::vector<bench::Detection>& out) override {
        out.clear();
        image_u8_t im = {img.width, img.height, img.stride, const_cast<uint8_t*>(img.data)};
        zarray_t* detections = apriltag_detector_detect(td_, &im);
        const int n = zarray_size(detections);
        for (int i = 0; i < n; ++i) {
            apriltag_detection_t* det = nullptr;
            zarray_get(detections, i, &det);
            bench::Detection d{};
            d.id = det->id;
            d.hamming = det->hamming;
            d.decision_margin = det->decision_margin;
            d.center = {det->c[0], det->c[1]};
            for (int c = 0; c < 4; ++c) d.corners[static_cast<size_t>(c)] = {det->p[c][0], det->p[c][1]};
            out.push_back(d);
        }
        apriltag_detections_destroy(detections);
    }

private:
    apriltag_family_t* fam_ = nullptr;
    apriltag_detector_t* td_ = nullptr;
    std::string name_;
};

// ---------------------------------------------------------------------------
// gpu_apriltags (Metal), zero-copy SharedImageBuffer input
// ---------------------------------------------------------------------------
class GpuBackend final : public bench::IDetectorBackend {
public:
    GpuBackend(gpu_apriltags::RoiMode roi_mode, float quad_decimate) {
        gpu_apriltags::DetectorConfig cfg{};
        cfg.families = {gpu_apriltags::TagFamilyId::Tag36h11};
        cfg.quad_decimate = quad_decimate;
        cfg.refine_edges = true;
        cfg.max_hamming = 2;
        cfg.roi.mode = roi_mode;
        detector_ = std::make_unique<gpu_apriltags::GpuAprilTagDetector>(cfg);
        const char* roi = roi_mode == gpu_apriltags::RoiMode::Disabled            ? "roi_off"
                          : roi_mode == gpu_apriltags::RoiMode::TemporalTracking  ? "roi_temporal"
                          : roi_mode == gpu_apriltags::RoiMode::DirectEsmTracking ? "esm_track"
                                                                                  : "roi_auto";
        std::ostringstream oss;
        if (roi_mode == gpu_apriltags::RoiMode::DirectEsmTracking) {
            oss << "metal_esm_track_sync";
        } else {
            oss << "metal_" << roi << "_dec" << std::fixed << std::setprecision(1) << quad_decimate;
        }
        name_ = oss.str();
    }

    std::string name() const override { return name_; }

    void prepare(int width, int height) override {
        detector_->warmup(static_cast<uint32_t>(width), static_cast<uint32_t>(height));
        if (!buf_ || static_cast<int>(buf_->width()) != width || static_cast<int>(buf_->height()) != height) {
            buf_.emplace(detector_->allocate_shared_image(static_cast<uint32_t>(width),
                                                          static_cast<uint32_t>(height), 64));
        }
        last_src_ = nullptr;
    }

    void reset_temporal() { detector_->reset_temporal_roi(); }

    // Copies a frame into the shared buffer (not timed: stands in for the camera
    // writing its frame into unified memory).
    void load(const bench::ImageView& img) {
        if (img.data == last_src_) return;
        uint8_t* dst = buf_->data();
        const uint32_t dst_stride = buf_->stride();
        for (int y = 0; y < img.height; ++y) {
            std::memcpy(dst + static_cast<size_t>(y) * dst_stride,
                        img.data + static_cast<size_t>(y) * static_cast<size_t>(img.stride),
                        static_cast<size_t>(img.width));
        }
        last_src_ = img.data;
    }

    void detect(const bench::ImageView& img, std::vector<bench::Detection>& out) override {
        load(img);
        const gpu_apriltags::DetectionResult res = detector_->detect(*buf_);
        last_gpu_ms_ = res.stats.timings.total_gpu_ms;
        last_was_esm_ = (res.stats.active_tiles == 0u && res.stats.final_detections > 0u);
        out.clear();
        for (const auto& t : res.detections) {
            bench::Detection d{};
            d.id = t.id;
            d.hamming = t.hamming;
            d.decision_margin = t.decision_margin;
            d.center = {t.center[0], t.center[1]};
            for (size_t c = 0; c < 4; ++c) d.corners[c] = {t.corners[c][0], t.corners[c][1]};
            out.push_back(d);
        }
    }

    double last_gpu_ms() const noexcept { return last_gpu_ms_; }
    bool last_was_esm() const noexcept { return last_was_esm_; }

private:
    std::unique_ptr<gpu_apriltags::GpuAprilTagDetector> detector_;
    std::optional<gpu_apriltags::SharedImageBuffer> buf_;
    const uint8_t* last_src_ = nullptr;
    double last_gpu_ms_ = 0.0;
    bool last_was_esm_ = false;
    std::string name_;
};

// ---------------------------------------------------------------------------
// gpu_apriltags (Metal) Phase 3B SparseMegakernel (sync & 2-deep pipelined async)
// ---------------------------------------------------------------------------
class GpuSparseBackend final : public bench::IDetectorBackend {
public:
    explicit GpuSparseBackend(uint32_t min_tag_px, bool async_mode = false)
        : async_mode_(async_mode) {
        gpu_apriltags::DetectorConfig cfg{};
        cfg.families = {gpu_apriltags::TagFamilyId::Tag36h11};
        cfg.pipeline_mode = gpu_apriltags::PipelineMode::SparseMegakernel;
        cfg.min_tag_px = min_tag_px;
        cfg.refine_edges = true;
        cfg.max_hamming = 2;
        cfg.inflight_frames = async_mode ? 2u : 1u;
        detector_ = std::make_unique<gpu_apriltags::GpuAprilTagDetector>(cfg);
        std::ostringstream oss;
        oss << "metal_sparse_min" << min_tag_px << (async_mode ? "_async" : "");
        name_ = oss.str();
    }

    std::string name() const override { return name_; }

    void prepare(int width, int height) override {
        detector_->warmup(static_cast<uint32_t>(width), static_cast<uint32_t>(height));
        if (!buf_ || static_cast<int>(buf_->width()) != width || static_cast<int>(buf_->height()) != height) {
            buf_.emplace(detector_->allocate_shared_image(static_cast<uint32_t>(width),
                                                          static_cast<uint32_t>(height), 64));
        }
        last_src_ = nullptr;
    }

    void load(const bench::ImageView& img) {
        if (img.data == last_src_) return;
        uint8_t* dst = buf_->data();
        const uint32_t dst_stride = buf_->stride();
        for (int y = 0; y < img.height; ++y) {
            std::memcpy(dst + static_cast<size_t>(y) * dst_stride,
                        img.data + static_cast<size_t>(y) * static_cast<size_t>(img.stride),
                        static_cast<size_t>(img.width));
        }
        last_src_ = img.data;
    }

    static void convert_dets(const gpu_apriltags::DetectionResult& res, std::vector<bench::Detection>& out) {
        out.clear();
        for (const auto& t : res.detections) {
            bench::Detection d{};
            d.id = t.id;
            d.hamming = t.hamming;
            d.decision_margin = t.decision_margin;
            d.center = {t.center[0], t.center[1]};
            for (size_t c = 0; c < 4; ++c) d.corners[c] = {t.corners[c][0], t.corners[c][1]};
            out.push_back(d);
        }
    }

    void detect(const bench::ImageView& img, std::vector<bench::Detection>& out) override {
        load(img);
        const gpu_apriltags::DetectionResult res = detector_->detect(*buf_);
        convert_dets(res, out);
    }

    // Pipelined 2-deep async still-frame throughput benchmark (per-frame wall time).
    bench::BenchResult run_async_adaptive(const bench::TestScene& scene,
                                          int warmup_iters,
                                          int min_timed,
                                          int max_timed,
                                          double target_budget_ms) {
        using Clock = std::chrono::steady_clock;
        bench::ImageView view{scene.image.data(), scene.width, scene.height, scene.width};
        prepare(scene.width, scene.height);
        load(view);

        std::vector<bench::Detection> dets;
        double last_ms = 1.0;
        {
            auto prev = detector_->detect_async(*buf_);
            for (int i = 0; i < warmup_iters; ++i) {
                const auto t0 = Clock::now();
                auto next = detector_->detect_async(*buf_);
                auto res = prev.wait();
                const auto t1 = Clock::now();
                last_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                prev = std::move(next);
                if (i + 1 == warmup_iters) convert_dets(res, dets);
            }
            (void)prev.wait();
        }

        int timed_iters = max_timed;
        if (last_ms > 0.05) {
            timed_iters = static_cast<int>(std::round(target_budget_ms / last_ms));
        }
        timed_iters = std::clamp(timed_iters, min_timed, max_timed);

        std::vector<double> samples_ms;
        samples_ms.reserve(static_cast<size_t>(timed_iters));
        auto prev = detector_->detect_async(*buf_);
        for (int i = 0; i < timed_iters; ++i) {
            const auto t0 = Clock::now();
            auto next = detector_->detect_async(*buf_);
            auto res = prev.wait();
            const auto t1 = Clock::now();
            samples_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            prev = std::move(next);
            if (i + 1 == timed_iters) convert_dets(res, dets);
        }
        (void)prev.wait();

        bench::BenchResult out{};
        out.backend_name = name_;
        out.scene_name = scene.name;
        out.scene_type = scene.type;
        out.width = scene.width;
        out.height = scene.height;
        out.tag_area_fraction = scene.tag_area_fraction;
        out.latency = bench::summarize_latencies(std::move(samples_ms), warmup_iters);
        out.accuracy = bench::evaluate_detections(scene.ground_truth, dets);
        return out;
    }

    bool is_async() const noexcept { return async_mode_; }

private:
    bool async_mode_ = false;
    std::unique_ptr<gpu_apriltags::GpuAprilTagDetector> detector_;
    std::optional<gpu_apriltags::SharedImageBuffer> buf_;
    const uint8_t* last_src_ = nullptr;
    std::string name_;
};

// ---------------------------------------------------------------------------
// Moving-tag video stream: every frame differs, as for a real camera.
// ---------------------------------------------------------------------------
struct StreamResult {
    std::string backend;
    int width = 0;
    int height = 0;
    bench::LatencyStats latency{};
    double esm_gpu_med_ms = 0.0;
    int gt = 0;
    int tp = 0;
    int fp = 0;
    double rms_px = 0.0;
};

template <typename Backend>
StreamResult run_stream(Backend& backend, const std::vector<bench::TestScene>& stream, int loops) {
    using Clock = std::chrono::steady_clock;
    const int w = stream.front().width;
    const int h = stream.front().height;
    backend.prepare(w, h);

    StreamResult out{};
    out.backend = backend.name();
    out.width = w;
    out.height = h;

    std::vector<double> samples;
    std::vector<double> esm_gpu_samples;
    std::vector<bench::Detection> dets;
    double sum_sq = 0.0;
    for (int loop = 0; loop <= loops; ++loop) {  // loop 0 is warmup
        if constexpr (requires { backend.reset_temporal(); }) backend.reset_temporal();
        for (const auto& frame : stream) {
            bench::ImageView view{frame.image.data(), frame.width, frame.height, frame.width};
            if constexpr (requires { backend.load(view); }) backend.load(view);
            const auto t0 = Clock::now();
            backend.detect(view, dets);
            const auto t1 = Clock::now();
            if (loop == 0) continue;
            samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            if constexpr (requires { backend.last_was_esm(); }) {
                if (backend.last_was_esm() && backend.last_gpu_ms() > 0.0) {
                    esm_gpu_samples.push_back(backend.last_gpu_ms());
                }
            }
            if (loop == 1) {
                const bench::AccuracyStats acc = bench::evaluate_detections(frame.ground_truth, dets);
                out.gt += acc.gt_count;
                out.tp += acc.tp;
                out.fp += acc.fp;
                sum_sq += acc.rms_corner_err_px * acc.rms_corner_err_px * 4.0 * acc.tp;
            }
        }
    }
    out.latency = bench::summarize_latencies(std::move(samples), static_cast<int>(stream.size()));
    if (!esm_gpu_samples.empty()) {
        std::sort(esm_gpu_samples.begin(), esm_gpu_samples.end());
        out.esm_gpu_med_ms = esm_gpu_samples[esm_gpu_samples.size() / 2];
    }
    if (out.tp > 0) out.rms_px = std::sqrt(sum_sq / (4.0 * out.tp));
    return out;
}

// Pipelined async runner for DirectEsmTracking (ring of pre-loaded SharedImageBuffers)
StreamResult run_esm_stream_async(const std::vector<bench::TestScene>& stream, int loops, uint32_t inflight_depth = 2) {
    using Clock = std::chrono::steady_clock;
    const int w = stream.front().width;
    const int h = stream.front().height;

    gpu_apriltags::DetectorConfig cfg{};
    cfg.families = {gpu_apriltags::TagFamilyId::Tag36h11};
    cfg.quad_decimate = 2.0f;
    cfg.refine_edges = true;
    cfg.max_hamming = 2;
    cfg.inflight_frames = inflight_depth;
    cfg.roi.mode = gpu_apriltags::RoiMode::DirectEsmTracking;
    cfg.roi.temporal_refresh_interval = 15;

    gpu_apriltags::GpuAprilTagDetector det(cfg);
    det.warmup(static_cast<uint32_t>(w), static_cast<uint32_t>(h));

    std::vector<gpu_apriltags::SharedImageBuffer> bufs;
    bufs.reserve(stream.size());
    for (const auto& sc : stream) {
        auto sb = det.allocate_shared_image(static_cast<uint32_t>(w), static_cast<uint32_t>(h), 64);
        uint8_t* dst = sb.data();
        const uint32_t stride = sb.stride();
        for (int y = 0; y < h; ++y) {
            std::memcpy(dst + static_cast<size_t>(y) * stride,
                        sc.image.data() + static_cast<size_t>(y) * static_cast<size_t>(w),
                        static_cast<size_t>(w));
        }
        bufs.push_back(std::move(sb));
    }

    StreamResult out{};
    out.backend = "metal_esm_track_async";
    out.width = w;
    out.height = h;

    std::vector<double> samples;
    std::vector<double> esm_gpu_samples;
    std::vector<bench::Detection> dets;
    double sum_sq = 0.0;
    const size_t depth = std::clamp<size_t>(inflight_depth, 1u, 3u);

    for (int loop = 0; loop <= loops; ++loop) {
        det.reset_temporal_roi();
        std::vector<gpu_apriltags::AsyncTicket> ring(depth);
        std::vector<bool> active(depth, false);
        std::vector<size_t> slot_frame(depth, 0);

        auto record_result = [&](size_t frame_idx, const gpu_apriltags::DetectionResult& res) {
            if (loop == 0) return;
            if (res.stats.active_tiles == 0u && res.stats.final_detections > 0u &&
                res.stats.timings.total_gpu_ms > 0.0) {
                esm_gpu_samples.push_back(res.stats.timings.total_gpu_ms);
            }
            if (loop == 1) {
                dets.clear();
                for (const auto& t : res.detections) {
                    bench::Detection d{};
                    d.id = t.id;
                    d.hamming = t.hamming;
                    d.decision_margin = t.decision_margin;
                    d.center = {t.center[0], t.center[1]};
                    for (size_t c = 0; c < 4; ++c) d.corners[c] = {t.corners[c][0], t.corners[c][1]};
                    dets.push_back(d);
                }
                const bench::AccuracyStats acc =
                    bench::evaluate_detections(stream[frame_idx].ground_truth, dets);
                out.gt += acc.gt_count;
                out.tp += acc.tp;
                out.fp += acc.fp;
                sum_sq += acc.rms_corner_err_px * acc.rms_corner_err_px * 4.0 * acc.tp;
            }
        };

        const auto loop_t0 = Clock::now();
        // Frame 0: acquire initial tracked tags (timed inside total loop latency)
        record_result(0, det.detect(bufs[0]));

        // Frames 1..N-1: 3-deep pipelined async tracking (with periodic keyframe refresh)
        for (size_t f = 1; f < stream.size(); ++f) {
            const size_t s = (f - 1) % depth;
            if (active[s]) {
                record_result(slot_frame[s], ring[s].wait());
                active[s] = false;
            }
            ring[s] = det.detect_async(bufs[f]);
            slot_frame[s] = f;
            active[s] = true;
        }
        // Drain remaining in-flight tickets in submission order
        for (size_t k = 0; k < depth; ++k) {
            const size_t f = (stream.size() > depth) ? (stream.size() - depth + k) : (1 + k);
            if (f >= stream.size()) continue;
            const size_t s = (f - 1) % depth;
            if (active[s]) {
                record_result(slot_frame[s], ring[s].wait());
                active[s] = false;
            }
        }
        const auto loop_t1 = Clock::now();
        if (loop > 0) {
            const double avg_frame_ms =
                std::chrono::duration<double, std::milli>(loop_t1 - loop_t0).count() /
                static_cast<double>(stream.size());
            samples.push_back(avg_frame_ms);
        }
    }
    out.latency = bench::summarize_latencies(std::move(samples), static_cast<int>(stream.size()));
    if (!esm_gpu_samples.empty()) {
        std::sort(esm_gpu_samples.begin(), esm_gpu_samples.end());
        out.esm_gpu_med_ms = esm_gpu_samples[esm_gpu_samples.size() / 2];
    }
    if (out.tp > 0) out.rms_px = std::sqrt(sum_sq / (4.0 * out.tp));
    return out;
}

void print_pivot(const std::vector<bench::BenchResult>& results, const std::vector<std::string>& backends) {
    // (scene, WxH) -> backend -> result
    std::vector<std::pair<std::string, std::string>> rows;
    std::map<std::string, std::map<std::string, const bench::BenchResult*>> table;
    for (const auto& r : results) {
        const std::string res = std::to_string(r.width) + "x" + std::to_string(r.height);
        const std::string key = res + "|" + bench::scene_type_name(r.scene_type);
        if (!table.count(key)) rows.emplace_back(res, bench::scene_type_name(r.scene_type));
        table[key][r.backend_name] = &r;
    }
    std::cout << "\n### Median latency (ms) and tags found / ground truth\n\n| Res | Scene |";
    for (const auto& b : backends) std::cout << " " << b << " |";
    std::cout << "\n|---|---|";
    for (size_t i = 0; i < backends.size(); ++i) std::cout << "---:|";
    std::cout << "\n";
    for (const auto& [res, scene] : rows) {
        std::cout << "| " << res << " | " << scene << " |";
        for (const auto& b : backends) {
            const auto it = table[res + "|" + scene].find(b);
            if (it == table[res + "|" + scene].end()) {
                std::cout << " — |";
                continue;
            }
            const auto& r = *it->second;
            std::cout << " " << std::fixed << std::setprecision(3) << r.latency.median_ms << " (" << r.accuracy.tp
                      << "/" << r.accuracy.gt_count;
            if (r.accuracy.fp > 0) std::cout << ", " << r.accuracy.fp << " FP";
            std::cout << ") |";
        }
        std::cout << "\n";
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string csv_path;
    int warmup = 10;
    int min_timed = 30;
    int max_timed = 400;
    double budget_ms = 400.0;
    int stream_loops = 10;
    bool with_cpu = true;
    bool stream_only = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--csv" && i + 1 < argc) {
            csv_path = argv[++i];
        } else if (arg == "--no-cpu") {
            with_cpu = false;
        } else if (arg == "--stream-only") {
            stream_only = true;
        } else if (arg == "--quick") {
            warmup = 3;
            min_timed = 10;
            max_timed = 60;
            budget_ms = 100.0;
            stream_loops = 3;
        }
    }

    if (!gpu_apriltags::GpuAprilTagDetector::is_metal_available()) {
        std::cerr << "Error: no Metal GPU device available.\n";
        return 1;
    }
    const auto dev = gpu_apriltags::GpuAprilTagDetector::query_device_info();
    const auto hw = bench::query_hardware_info();
    std::cout << "=== gpu_apriltags (Metal) vs NAPA vs AprilTag 3, tag36h11 ===\n"
              << "CPU: " << hw.cpu_brand << " (" << hw.perf_cores << "P + " << hw.eff_cores << "E) | GPU: "
              << dev.name << "\n";

    std::vector<bench::BenchResult> all;
    if (!stream_only) {
        const auto suite = bench::generate_standard_suite();

        std::vector<std::unique_ptr<bench::IDetectorBackend>> backends;
        backends.push_back(std::make_unique<NapaBackend>(22, 1));
        backends.push_back(std::make_unique<NapaBackend>(22, 8));
        backends.push_back(std::make_unique<NapaBackend>(16, 1));
        backends.push_back(std::make_unique<GpuSparseBackend>(22, false));
        backends.push_back(std::make_unique<GpuSparseBackend>(22, true));
        backends.push_back(std::make_unique<GpuSparseBackend>(16, false));
        backends.push_back(std::make_unique<GpuSparseBackend>(16, true));
        backends.push_back(std::make_unique<GpuBackend>(gpu_apriltags::RoiMode::AutoTileFilter, 1.0f));
        backends.push_back(std::make_unique<GpuBackend>(gpu_apriltags::RoiMode::AutoTileFilter, 2.0f));
        if (with_cpu) {
            backends.push_back(std::make_unique<CpuAprilTagBackend>(2.0f, 1));
            backends.push_back(std::make_unique<CpuAprilTagBackend>(2.0f, 8));
        }

        std::vector<std::string> names;
        for (auto& b : backends) {
            names.push_back(b->name());
            std::cout << "\nRunning " << b->name() << " ...\n";
            std::vector<bench::BenchResult> group;
            auto* sparse_b = dynamic_cast<GpuSparseBackend*>(b.get());
            for (const auto& sc : suite) {
                if (sparse_b && sparse_b->is_async()) {
                    group.push_back(sparse_b->run_async_adaptive(sc, warmup, min_timed, max_timed, budget_ms));
                } else {
                    group.push_back(bench::run_benchmark_adaptive(*b, sc, warmup, min_timed, max_timed, budget_ms));
                }
            }
            bench::print_markdown_table(std::cout, group);
            all.insert(all.end(), group.begin(), group.end());
        }
        print_pivot(all, names);
    }

    // Moving-tag video streams (3 tags over clutter, 30 distinct frames).
    std::cout << "\n### Moving-tag video stream (30 distinct frames, per-frame latency)\n\n"
              << "| Backend | Res | Median (ms) | P95 (ms) | Mean (ms) | GPU med (ms) | FPS (med) | TP/GT | FP | RMS corner (px) |\n"
              << "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n";
    const std::pair<int, int> stream_res[] = {{1280, 720}, {1920, 1080}, {3840, 2160}};
    for (const auto& [w, h] : stream_res) {
        const auto stream = bench::generate_temporal_stream(w, h, 30);
        std::vector<StreamResult> rows;
        {
            NapaBackend b(22, 1);
            rows.push_back(run_stream(b, stream, stream_loops));
        }
        {
            NapaBackend b(22, 8);
            rows.push_back(run_stream(b, stream, stream_loops));
        }
        {
            GpuSparseBackend s22(22, false);
            rows.push_back(run_stream(s22, stream, stream_loops));
        }
        {
            GpuSparseBackend s16(16, false);
            rows.push_back(run_stream(s16, stream, stream_loops));
        }
        for (float dec : {1.0f, 2.0f}) {
            GpuBackend a(gpu_apriltags::RoiMode::AutoTileFilter, dec);
            rows.push_back(run_stream(a, stream, stream_loops));
            GpuBackend t(gpu_apriltags::RoiMode::TemporalTracking, dec);
            rows.push_back(run_stream(t, stream, stream_loops));
        }
        {
            GpuBackend esm_sync(gpu_apriltags::RoiMode::DirectEsmTracking, 2.0f);
            rows.push_back(run_stream(esm_sync, stream, stream_loops));
        }
        rows.push_back(run_esm_stream_async(stream, stream_loops, 3));
        for (const auto& r : rows) {
            std::cout << "| " << r.backend << " | " << r.width << "x" << r.height << std::fixed << " | "
                      << std::setprecision(3) << r.latency.median_ms << " | " << r.latency.p95_ms << " | "
                      << r.latency.mean_ms << " | ";
            if (r.esm_gpu_med_ms > 0.0) {
                std::cout << std::setprecision(3) << r.esm_gpu_med_ms;
            } else {
                std::cout << "—";
            }
            std::cout << " | " << std::setprecision(0) << r.latency.fps_median << " | "
                      << r.tp << "/" << r.gt << " | " << r.fp << " | " << std::setprecision(3) << r.rms_px
                      << " |\n";
        }
    }

    if (!csv_path.empty()) {
        std::ofstream f(csv_path);
        if (!f) {
            std::cerr << "Failed to open CSV output: " << csv_path << "\n";
            return 1;
        }
        bench::write_csv(f, all);
        std::cout << "\nWrote CSV to " << csv_path << "\n";
    }
    return 0;
}
