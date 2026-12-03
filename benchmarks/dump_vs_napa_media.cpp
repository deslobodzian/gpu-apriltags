// Dumps real detector frames, corner overlays, fisheye curves, multi-cam rig
// views, and live-measured M4 Pro timings for scripts/render_vs_napa_video.py.
//
//   dump_vs_napa_media <out_dir>
//
// Runs real gpu-apriltags (DirectEsmTracking, SparseMegakernel, DenseAprilTag3,
// Stage 6.5 photometric interior-edge refinement, single-CB detect_batch, and
// FP64 pose_estimator) alongside real NAPA 0.6.1 on the exact same scenes as
// bench_vs_napa.cpp, bench_realworld.cpp, and test_pose_estimator.cpp.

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
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "napa_core.h"

#include "bench_common.hpp"
#include "gpu_apriltags/camera_model.hpp"
#include "gpu_apriltags/detector.hpp"
#include "gpu_apriltags/pose.hpp"
#include "gpu_apriltags/types.hpp"
#include "realworld_scene_generator.hpp"
#include "scene_generator.hpp"
#include "verify_metrics.hpp"

namespace {

using Clock = std::chrono::steady_clock;

template <typename T>
void write_bin(const std::string& path, const T* data, size_t count) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(count * sizeof(T)));
    if (!f) throw std::runtime_error("failed to write " + path);
}

std::vector<uint8_t> downsample_box(const uint8_t* src, int w, int h, int factor) {
    const int dw = w / factor;
    const int dh = h / factor;
    std::vector<uint8_t> out(static_cast<size_t>(dw) * dh);
    const int area = factor * factor;
    for (int y = 0; y < dh; ++y) {
        for (int x = 0; x < dw; ++x) {
            int sum = 0;
            for (int dy = 0; dy < factor; ++dy) {
                const uint8_t* row = src + static_cast<size_t>(y * factor + dy) * w + x * factor;
                for (int dx = 0; dx < factor; ++dx) sum += row[dx];
            }
            out[static_cast<size_t>(y) * dw + x] = static_cast<uint8_t>((sum + area / 2) / area);
        }
    }
    return out;
}

double median_vec(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

void copy_to_shared(gpu_apriltags::SharedImageBuffer& dst, const uint8_t* src, int w, int h) {
    const uint32_t stride = dst.stride();
    for (int y = 0; y < h; ++y) {
        std::memcpy(dst.data() + static_cast<size_t>(y) * stride,
                    src + static_cast<size_t>(y) * static_cast<size_t>(w),
                    static_cast<size_t>(w));
    }
}

// ---------------------------------------------------------------------------
// Backends matching bench_vs_napa.cpp
// ---------------------------------------------------------------------------
class NapaBackend final : public bench::IDetectorBackend {
public:
    NapaBackend(int min_tag_px, int threads) {
        det_ = napa_create();
        if (!det_) throw std::runtime_error("napa_create failed");
        napa_family_layout layout{};
        napa_family_info("tag36h11", &layout);
        params_.min_tag_px = min_tag_px;
        params_.max_hamming = layout.recommended_hamming;
        params_.min_contrast = 20;
        params_.min_border_cells = 22;
        params_.sharpening_x100 = 25;
        params_.split_touching = 2;
        if (threads > 1 && napa_set_threads(det_, threads) != 0) {
            throw std::runtime_error("napa_set_threads failed");
        }
        name_ = "napa_min" + std::to_string(min_tag_px) + "_t" + std::to_string(threads);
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
        static const int kOrder[4] = {1, 0, 3, 2};
        for (int i = 0; i < n; ++i) {
            const napa_detection& f = found_[static_cast<size_t>(i)];
            bench::Detection d{};
            d.id = f.id;
            d.hamming = f.hamming;
            d.decision_margin = f.decision_margin;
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

class GpuDenseBackend final : public bench::IDetectorBackend {
public:
    GpuDenseBackend(gpu_apriltags::RoiMode roi_mode, float quad_decimate) {
        gpu_apriltags::DetectorConfig cfg{};
        cfg.families = {gpu_apriltags::TagFamilyId::Tag36h11};
        cfg.quad_decimate = quad_decimate;
        cfg.refine_edges = true;
        cfg.max_hamming = 2;
        cfg.roi.mode = roi_mode;
        detector_ = std::make_unique<gpu_apriltags::GpuAprilTagDetector>(cfg);
        if (roi_mode == gpu_apriltags::RoiMode::DirectEsmTracking) {
            name_ = "metal_esm_track_sync";
        } else {
            const char* roi = roi_mode == gpu_apriltags::RoiMode::TemporalTracking ? "roi_temporal" : "roi_auto";
            std::ostringstream oss;
            oss << "metal_" << roi << "_dec" << std::fixed << std::setprecision(1) << quad_decimate;
            name_ = oss.str();
        }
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
    void load(const bench::ImageView& img) {
        if (img.data == last_src_) return;
        copy_to_shared(*buf_, img.data, img.width, img.height);
        last_src_ = img.data;
    }
    void detect(const bench::ImageView& img, std::vector<bench::Detection>& out) override {
        load(img);
        const auto res = detector_->detect(*buf_);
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

class GpuSparseBackend final : public bench::IDetectorBackend {
public:
    GpuSparseBackend(uint32_t min_tag_px, bool async_mode) {
        gpu_apriltags::DetectorConfig cfg{};
        cfg.families = {gpu_apriltags::TagFamilyId::Tag36h11};
        cfg.pipeline_mode = gpu_apriltags::PipelineMode::SparseMegakernel;
        cfg.min_tag_px = min_tag_px;
        cfg.refine_edges = true;
        cfg.max_hamming = 2;
        cfg.inflight_frames = async_mode ? 2u : 1u;
        detector_ = std::make_unique<gpu_apriltags::GpuAprilTagDetector>(cfg);
        name_ = "metal_sparse_min" + std::to_string(min_tag_px) + (async_mode ? "_async" : "");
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
        copy_to_shared(*buf_, img.data, img.width, img.height);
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
        convert_dets(detector_->detect(*buf_), out);
    }
    bench::BenchResult run_async_adaptive(const bench::TestScene& scene,
                                          int warmup_iters, int min_timed, int max_timed, double budget_ms) {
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
        int timed = max_timed;
        if (last_ms > 0.05) timed = static_cast<int>(std::round(budget_ms / last_ms));
        timed = std::clamp(timed, min_timed, max_timed);
        std::vector<double> samples_ms;
        samples_ms.reserve(static_cast<size_t>(timed));
        auto prev = detector_->detect_async(*buf_);
        for (int i = 0; i < timed; ++i) {
            const auto t0 = Clock::now();
            auto next = detector_->detect_async(*buf_);
            auto res = prev.wait();
            const auto t1 = Clock::now();
            samples_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            prev = std::move(next);
            if (i + 1 == timed) convert_dets(res, dets);
        }
        (void)prev.wait();
        bench::BenchResult out{};
        out.backend_name = name_;
        out.scene_name = scene.name;
        out.scene_type = scene.type;
        out.width = scene.width;
        out.height = scene.height;
        out.latency = bench::summarize_latencies(std::move(samples_ms), warmup_iters);
        out.accuracy = bench::evaluate_detections(scene.ground_truth, dets);
        return out;
    }

private:
    std::unique_ptr<gpu_apriltags::GpuAprilTagDetector> detector_;
    std::optional<gpu_apriltags::SharedImageBuffer> buf_;
    const uint8_t* last_src_ = nullptr;
    std::string name_;
};

struct StreamSummary {
    std::string backend;
    double median_ms = 0.0;
    double p95_ms = 0.0;
    double gpu_med_ms = 0.0;
    double fps = 0.0;
    int tp = 0;
    int gt = 0;
    int fp = 0;
    double rms_px = 0.0;
};

struct FrameOverlay {
    std::vector<bench::Detection> dets;
    double wall_ms = 0.0;
    double gpu_ms = 0.0;
    bool is_esm = false;
};

template <typename Backend>
StreamSummary run_stream(Backend& backend, const std::vector<bench::TestScene>& stream, int loops,
                         std::vector<FrameOverlay>* per_frame_out = nullptr) {
    const int w = stream.front().width;
    const int h = stream.front().height;
    backend.prepare(w, h);
    if (per_frame_out) per_frame_out->resize(stream.size());

    StreamSummary out{};
    out.backend = backend.name();
    std::vector<double> samples;
    std::vector<double> gpu_samples;
    std::vector<bench::Detection> dets;
    double sum_sq = 0.0;
    for (int loop = 0; loop <= loops; ++loop) {
        if constexpr (requires { backend.reset_temporal(); }) backend.reset_temporal();
        for (size_t fi = 0; fi < stream.size(); ++fi) {
            const auto& frame = stream[fi];
            bench::ImageView view{frame.image.data(), frame.width, frame.height, frame.width};
            if constexpr (requires { backend.load(view); }) backend.load(view);
            const auto t0 = Clock::now();
            backend.detect(view, dets);
            const auto t1 = Clock::now();
            const double dt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (loop == 0) continue;
            samples.push_back(dt_ms);
            double gms = 0.0;
            bool is_esm = false;
            if constexpr (requires { backend.last_was_esm(); }) {
                is_esm = backend.last_was_esm();
                gms = backend.last_gpu_ms();
                if (is_esm && gms > 0.0) gpu_samples.push_back(gms);
            }
            if (loop == 1) {
                const auto acc = bench::evaluate_detections(frame.ground_truth, dets);
                out.gt += acc.gt_count;
                out.tp += acc.tp;
                out.fp += acc.fp;
                sum_sq += acc.rms_corner_err_px * acc.rms_corner_err_px * 4.0 * acc.tp;
                if (per_frame_out) {
                    (*per_frame_out)[fi].dets = dets;
                    (*per_frame_out)[fi].wall_ms = dt_ms;
                    (*per_frame_out)[fi].gpu_ms = gms;
                    (*per_frame_out)[fi].is_esm = is_esm;
                }
            }
        }
    }
    const auto lat = bench::summarize_latencies(std::move(samples), static_cast<int>(stream.size()));
    out.median_ms = lat.median_ms;
    out.p95_ms = lat.p95_ms;
    out.fps = lat.fps_median;
    out.gpu_med_ms = median_vec(std::move(gpu_samples));
    if (out.tp > 0) out.rms_px = std::sqrt(sum_sq / (4.0 * out.tp));
    return out;
}

StreamSummary run_esm_async(const std::vector<bench::TestScene>& stream, int loops, uint32_t inflight_depth = 3) {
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
        copy_to_shared(sb, sc.image.data(), w, h);
        bufs.push_back(std::move(sb));
    }

    StreamSummary out{};
    out.backend = "metal_esm_track_async";
    std::vector<double> samples;
    std::vector<double> gpu_samples;
    std::vector<bench::Detection> dets;
    double sum_sq = 0.0;
    const size_t depth = std::clamp<size_t>(inflight_depth, 1u, 3u);

    for (int loop = 0; loop <= loops; ++loop) {
        det.reset_temporal_roi();
        std::vector<gpu_apriltags::AsyncTicket> ring(depth);
        std::vector<bool> active(depth, false);
        std::vector<size_t> slot_frame(depth, 0);

        auto record = [&](size_t fi, const gpu_apriltags::DetectionResult& res) {
            if (loop == 0) return;
            if (res.stats.active_tiles == 0u && res.stats.final_detections > 0u &&
                res.stats.timings.total_gpu_ms > 0.0) {
                gpu_samples.push_back(res.stats.timings.total_gpu_ms);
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
                const auto acc = bench::evaluate_detections(stream[fi].ground_truth, dets);
                out.gt += acc.gt_count;
                out.tp += acc.tp;
                out.fp += acc.fp;
                sum_sq += acc.rms_corner_err_px * acc.rms_corner_err_px * 4.0 * acc.tp;
            }
        };

        const auto t0 = Clock::now();
        record(0, det.detect(bufs[0]));
        for (size_t f = 1; f < stream.size(); ++f) {
            const size_t s = (f - 1) % depth;
            if (active[s]) {
                record(slot_frame[s], ring[s].wait());
                active[s] = false;
            }
            ring[s] = det.detect_async(bufs[f]);
            slot_frame[s] = f;
            active[s] = true;
        }
        for (size_t k = 0; k < depth; ++k) {
            const size_t f = (stream.size() > depth) ? (stream.size() - depth + k) : (1 + k);
            if (f >= stream.size()) continue;
            const size_t s = (f - 1) % depth;
            if (active[s]) {
                record(slot_frame[s], ring[s].wait());
                active[s] = false;
            }
        }
        const auto t1 = Clock::now();
        if (loop > 0) {
            samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count() /
                              static_cast<double>(stream.size()));
        }
    }
    const auto lat = bench::summarize_latencies(std::move(samples), static_cast<int>(stream.size()));
    out.median_ms = lat.median_ms;
    out.p95_ms = lat.p95_ms;
    out.fps = lat.fps_median;
    out.gpu_med_ms = median_vec(std::move(gpu_samples));
    if (out.tp > 0) out.rms_px = std::sqrt(sum_sq / (4.0 * out.tp));
    return out;
}

// ---------------------------------------------------------------------------
// Conversion helpers for realworld & pose
// ---------------------------------------------------------------------------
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

// JSON helpers
void write_dets_json(std::ostream& os, const std::vector<bench::Detection>& dets) {
    os << "[";
    for (size_t i = 0; i < dets.size(); ++i) {
        const auto& d = dets[i];
        os << (i ? ", " : "") << "{\"id\": " << d.id << ", \"corners\": [";
        for (int c = 0; c < 4; ++c) {
            os << (c ? ", " : "") << "[" << d.corners[static_cast<size_t>(c)][0] << ", "
               << d.corners[static_cast<size_t>(c)][1] << "]";
        }
        os << "]}";
    }
    os << "]";
}

void write_gpu_dets_json(std::ostream& os, const std::vector<gpu_apriltags::TagDetection>& dets) {
    os << "[";
    for (size_t i = 0; i < dets.size(); ++i) {
        const auto& d = dets[i];
        os << (i ? ", " : "") << "{\"id\": " << d.id << ", \"corners\": [";
        for (int c = 0; c < 4; ++c) {
            os << (c ? ", " : "") << "[" << d.corners[static_cast<size_t>(c)][0] << ", "
               << d.corners[static_cast<size_t>(c)][1] << "]";
        }
        os << "]}";
    }
    os << "]";
}

void write_stream_summary_json(std::ostream& os, const StreamSummary& s) {
    os << "{\"backend\": \"" << s.backend << "\", \"median_ms\": " << s.median_ms
       << ", \"p95_ms\": " << s.p95_ms << ", \"gpu_med_ms\": " << s.gpu_med_ms
       << ", \"fps\": " << s.fps << ", \"tp\": " << s.tp << ", \"gt\": " << s.gt
       << ", \"fp\": " << s.fp << ", \"rms_px\": " << s.rms_px << "}";
}

// Project curved tag border & interior bit-cell lines through CameraModel
void write_projected_tag_curves(std::ostream& os,
                                const gpu_apriltags::CameraModel& cam,
                                const gpu_apriltags::SE3& T_cam_tag,
                                double tag_size_m,
                                int grid_cells) {
    const double h = 0.5 * tag_size_m;
    auto proj_pt = [&](double x_tag, double y_tag) -> std::array<double, 2> {
        const std::array<double, 3> pt = T_cam_tag.transform_point({x_tag, y_tag, 0.0});
        const auto pr = cam.project(pt);
        return {pr.u, pr.v};
    };

    // Outer border: 4 edges, 24 samples per edge
    os << "\"border_curve\": [";
    const double corners_t[4][2] = {{-h, h}, {h, h}, {h, -h}, {-h, -h}};
    bool first = true;
    const int N = 24;
    for (int e = 0; e < 4; ++e) {
        const int e2 = (e + 1) % 4;
        for (int k = 0; k < N; ++k) {
            const double alpha = static_cast<double>(k) / N;
            const double x = corners_t[e][0] * (1.0 - alpha) + corners_t[e2][0] * alpha;
            const double y = corners_t[e][1] * (1.0 - alpha) + corners_t[e2][1] * alpha;
            const auto uv = proj_pt(x, y);
            os << (first ? "" : ", ") << "[" << uv[0] << ", " << uv[1] << "]";
            first = false;
        }
    }
    os << "], \"interior_lines\": [";
    bool first_line = true;
    const int M = 20;
    for (int idx = 1; idx < grid_cells; ++idx) {
        const double coord = -h + (2.0 * h * idx) / grid_cells;
        // Horizontal line (constant y = coord)
        os << (first_line ? "" : ", ") << "[";
        first_line = false;
        for (int k = 0; k <= M; ++k) {
            const double x = -h + (2.0 * h * k) / M;
            const auto uv = proj_pt(x, coord);
            os << (k ? ", " : "") << "[" << uv[0] << ", " << uv[1] << "]";
        }
        os << "], [";
        // Vertical line (constant x = coord)
        for (int k = 0; k <= M; ++k) {
            const double y = -h + (2.0 * h * k) / M;
            const auto uv = proj_pt(coord, y);
            os << (k ? ", " : "") << "[" << uv[0] << ", " << uv[1] << "]";
        }
        os << "]";
    }
    os << "]";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: dump_vs_napa_media <out_dir>\n";
        return 2;
    }
    const std::string out_dir = argv[1];

    if (!gpu_apriltags::GpuAprilTagDetector::is_metal_available()) {
        std::cerr << "Error: no Metal GPU available.\n";
        return 1;
    }
    const auto dev = gpu_apriltags::GpuAprilTagDetector::query_device_info();
    const auto hw = bench::query_hardware_info();
    std::cout << "[dump_vs_napa_media] Device: " << dev.name << " | CPU: " << hw.cpu_brand << "\n";

    // =========================================================================
    // ACT 1: Moving-Tag Video Stream Race (1080p & 4K)
    // =========================================================================
    std::cout << "[Act 1] Running 1080p & 4K moving-tag streams...\n";
    const auto stream_1080 = bench::generate_temporal_stream(1920, 1080, 30);
    const auto stream_4k = bench::generate_temporal_stream(3840, 2160, 30);

    // Dump 30 real 1080p frames downsampled 2x2 -> 960x540 uint8
    {
        std::ofstream f(out_dir + "/stream_1080p_frames.bin", std::ios::binary);
        for (const auto& sc : stream_1080) {
            auto ds = downsample_box(sc.image.data(), sc.width, sc.height, 2);
            f.write(reinterpret_cast<const char*>(ds.data()), static_cast<std::streamsize>(ds.size()));
        }
    }

    const int stream_loops = 8;
    std::vector<FrameOverlay> napa_1080_frames, esm_1080_frames;
    StreamSummary s1080_napa1, s1080_napa8, s1080_sparse, s1080_esm_sync, s1080_esm_async;
    {
        NapaBackend n1(22, 1);
        s1080_napa1 = run_stream(n1, stream_1080, stream_loops, &napa_1080_frames);
        NapaBackend n8(22, 8);
        s1080_napa8 = run_stream(n8, stream_1080, stream_loops);
        GpuSparseBackend sp(22, false);
        s1080_sparse = run_stream(sp, stream_1080, stream_loops);
        GpuDenseBackend es(gpu_apriltags::RoiMode::DirectEsmTracking, 2.0f);
        s1080_esm_sync = run_stream(es, stream_1080, stream_loops, &esm_1080_frames);
        s1080_esm_async = run_esm_async(stream_1080, stream_loops, 3);
    }

    StreamSummary s4k_napa1, s4k_napa8, s4k_sparse, s4k_esm_sync, s4k_esm_async;
    {
        NapaBackend n1(22, 1);
        s4k_napa1 = run_stream(n1, stream_4k, stream_loops);
        NapaBackend n8(22, 8);
        s4k_napa8 = run_stream(n8, stream_4k, stream_loops);
        GpuSparseBackend sp(22, false);
        s4k_sparse = run_stream(sp, stream_4k, stream_loops);
        GpuDenseBackend es(gpu_apriltags::RoiMode::DirectEsmTracking, 2.0f);
        s4k_esm_sync = run_stream(es, stream_4k, stream_loops);
        s4k_esm_async = run_esm_async(stream_4k, stream_loops, 3);
    }
    std::cout << "  1080p: NAPA1T=" << s1080_napa1.median_ms << "ms vs ESM_async=" << s1080_esm_async.median_ms
              << "ms (" << s1080_esm_async.fps << " FPS)\n";
    std::cout << "  4K:    NAPA1T=" << s4k_napa1.median_ms << "ms vs ESM_async=" << s4k_esm_async.median_ms
              << "ms (" << s4k_esm_async.fps << " FPS)\n";

    // =========================================================================
    // ACT 2: Cold Still-Frame & Clutter Scalability (4K dense / challenging / empty)
    // =========================================================================
    std::cout << "[Act 2] Running 4K cold still-frame benchmark suite...\n";
    const auto suite = bench::generate_standard_suite();
    std::vector<bench::TestScene> still_4k;
    for (const auto& sc : suite) {
        if (sc.width == 3840 && sc.height == 2160 &&
            (sc.type == bench::SceneType::Dense ||
             sc.type == bench::SceneType::Challenging ||
             sc.type == bench::SceneType::Empty)) {
            still_4k.push_back(sc);
        }
    }

    struct StillSceneDump {
        std::string scene_type;
        int gt_count = 0;
        std::map<std::string, double> med_ms;
        std::map<std::string, int> tp;
        std::vector<bench::Detection> sparse_dets;
    };
    std::vector<StillSceneDump> act2_dumps(still_4k.size());
    for (size_t i = 0; i < still_4k.size(); ++i) {
        act2_dumps[i].scene_type = bench::scene_type_name(still_4k[i].type);
        act2_dumps[i].gt_count = static_cast<int>(still_4k[i].ground_truth.size());
        auto ds = downsample_box(still_4k[i].image.data(), still_4k[i].width, still_4k[i].height, 4);
        write_bin(out_dir + "/still_4k_" + act2_dumps[i].scene_type + ".bin", ds.data(), ds.size());
    }

    {
        std::vector<std::unique_ptr<bench::IDetectorBackend>> backends;
        backends.push_back(std::make_unique<NapaBackend>(22, 1));
        backends.push_back(std::make_unique<NapaBackend>(22, 8));
        backends.push_back(std::make_unique<NapaBackend>(16, 1));
        backends.push_back(std::make_unique<GpuSparseBackend>(22, false));
        backends.push_back(std::make_unique<GpuSparseBackend>(22, true));
        backends.push_back(std::make_unique<GpuSparseBackend>(16, false));
        backends.push_back(std::make_unique<GpuSparseBackend>(16, true));
        backends.push_back(std::make_unique<GpuDenseBackend>(gpu_apriltags::RoiMode::AutoTileFilter, 1.0f));
        backends.push_back(std::make_unique<GpuDenseBackend>(gpu_apriltags::RoiMode::AutoTileFilter, 2.0f));

        for (auto& b : backends) {
            auto* sb = dynamic_cast<GpuSparseBackend*>(b.get());
            const bool is_async = (b->name().find("_async") != std::string::npos);
            for (size_t i = 0; i < still_4k.size(); ++i) {
                bench::BenchResult r;
                if (sb && is_async) {
                    r = sb->run_async_adaptive(still_4k[i], 8, 25, 200, 300.0);
                } else {
                    r = bench::run_benchmark_adaptive(*b, still_4k[i], 8, 25, 200, 300.0);
                }
                act2_dumps[i].med_ms[b->name()] = r.latency.median_ms;
                act2_dumps[i].tp[b->name()] = r.accuracy.tp;
                if (b->name() == "metal_sparse_min22") {
                    bench::ImageView v{still_4k[i].image.data(), still_4k[i].width, still_4k[i].height, still_4k[i].width};
                    b->detect(v, act2_dumps[i].sparse_dets);
                }
            }
        }
    }
    for (const auto& d : act2_dumps) {
        std::cout << "  4K " << d.scene_type << ": NAPA1T_min22=" << d.med_ms.at("napa_min22_t1")
                  << "ms | Sparse_min22=" << d.med_ms.at("metal_sparse_min22")
                  << "ms / async=" << d.med_ms.at("metal_sparse_min22_async")
                  << "ms | NAPA1T_min16=" << d.med_ms.at("napa_min16_t1")
                  << "ms vs Sparse_min16_async=" << d.med_ms.at("metal_sparse_min16_async") << "ms\n";
    }

    // =========================================================================
    // ACT 3A: 150 deg Kannala-Brandt Fisheye Close-Up (distort_kb150_1080p_edges)
    // =========================================================================
    std::cout << "[Act 3A] Capturing 150 deg Kannala-Brandt fisheye A/B/C...\n";
    const auto dist_suite = realworld::generate_wide_angle_distortion_suite(20260101 + 1000);
    const realworld::RealWorldScene* kb_scene = nullptr;
    for (const auto& sc : dist_suite) {
        if (sc.name == "distort_kb150_1080p_edges") {
            kb_scene = &sc;
            break;
        }
    }
    if (!kb_scene) throw std::runtime_error("distort_kb150_1080p_edges not found");
    write_bin(out_dir + "/kb150_full.bin", kb_scene->image.data(), kb_scene->image.size());

    struct KbModeResult {
        std::string mode;
        double overall_rms_px = 0.0;
        double overall_max_px = 0.0;
        double pose_trans_cm = 0.0;
        double pose_rot_deg = 0.0;
        struct TagEntry {
            int id = -1;
            int grid_cells = 8;
            std::array<std::array<double, 2>, 4> corners{};
            double rms_px = 0.0;
            double max_px = 0.0;
            double pose_trans_cm = 0.0;
            double pose_rot_deg = 0.0;
            gpu_apriltags::SE3 pose{};
            bool has_pose = false;
        };
        std::vector<TagEntry> tags;
    };

    const auto kb_cam_model = to_pose_camera(kb_scene->camera);
    auto run_kb_mode = [&](const std::string& label, bool calibrated, bool photometric) -> KbModeResult {
        gpu_apriltags::DetectorConfig cfg{};
        cfg.families = {
            gpu_apriltags::TagFamilyId::Tag36h11,
            gpu_apriltags::TagFamilyId::Tag25h9,
            gpu_apriltags::TagFamilyId::TagStandard41h12,
        };
        cfg.quad_decimate = 1.0f;
        cfg.max_hamming = 2;
        cfg.allow_contiguous_3bit = true;
        cfg.refine_photometric_interior = photometric;
        if (calibrated) cfg.camera = to_gpu_intrinsics(kb_scene->camera);
        gpu_apriltags::GpuAprilTagDetector det(cfg);
        det.warmup(static_cast<uint32_t>(kb_scene->camera.width), static_cast<uint32_t>(kb_scene->camera.height));
        auto sb = det.allocate_shared_image(static_cast<uint32_t>(kb_scene->camera.width),
                                            static_cast<uint32_t>(kb_scene->camera.height));
        copy_to_shared(sb, kb_scene->image.data(), kb_scene->camera.width, kb_scene->camera.height);
        const auto res = det.detect(sb);

        KbModeResult out{};
        out.mode = label;
        double sum_sq = 0.0, sq_t = 0.0, sq_r = 0.0;
        int n_matched = 0;
        for (const auto& gt : kb_scene->ground_truth) {
            const gpu_apriltags::TagDetection* best = nullptr;
            double best_d = 1e9;
            for (const auto& d : res.detections) {
                if (d.id == gt.id) {
                    const double dist = std::hypot(d.center[0] - gt.distorted_center[0],
                                                   d.center[1] - gt.distorted_center[1]);
                    if (dist < best_d) {
                        best_d = dist;
                        best = &d;
                    }
                }
            }
            if (!best) continue;
            KbModeResult::TagEntry te{};
            te.id = gt.id;
            te.grid_cells = (gt.family == realworld::TagFamilyKind::Tag25h9) ? 7 : 8;
            double tsq = 0.0, tmax = 0.0;
            for (int k = 0; k < 4; ++k) {
                te.corners[static_cast<size_t>(k)] = {best->corners[static_cast<size_t>(k)][0],
                                                      best->corners[static_cast<size_t>(k)][1]};
                const double e = std::hypot(te.corners[static_cast<size_t>(k)][0] - gt.distorted_corners[static_cast<size_t>(k)][0],
                                            te.corners[static_cast<size_t>(k)][1] - gt.distorted_corners[static_cast<size_t>(k)][1]);
                tsq += e * e;
                tmax = std::max(tmax, e);
            }
            te.rms_px = std::sqrt(tsq / 4.0);
            te.max_px = tmax;
            sum_sq += tsq;
            out.overall_max_px = std::max(out.overall_max_px, tmax);

            auto obs = gpu_apriltags::TagObservation::from_detection(*best, gt.tag_size_m, 0.5);
            const auto pose = gpu_apriltags::solve_single_tag(obs, kb_cam_model);
            if (pose.valid) {
                const auto T_gt = to_pose_se3(gt.T_cam_tag);
                te.pose = pose.pose;
                te.has_pose = true;
                te.pose_trans_cm = gpu_apriltags::vec3_norm(gpu_apriltags::vec3_sub(pose.pose.t, T_gt.t)) * 100.0;
                te.pose_rot_deg = gpu_apriltags::vec3_norm(
                    gpu_apriltags::log_so3(gpu_apriltags::mat3_mul(gpu_apriltags::mat3_transpose(T_gt.R), pose.pose.R))) *
                    realworld::kRadToDeg;
                sq_t += te.pose_trans_cm * te.pose_trans_cm;
                sq_r += te.pose_rot_deg * te.pose_rot_deg;
            }
            ++n_matched;
            out.tags.push_back(te);
        }
        if (n_matched > 0) {
            out.overall_rms_px = std::sqrt(sum_sq / (4.0 * n_matched));
            out.pose_trans_cm = std::sqrt(sq_t / n_matched);
            out.pose_rot_deg = std::sqrt(sq_r / n_matched);
        }
        return out;
    };

    const auto kb_uncal = run_kb_mode("uncal", false, false);
    const auto kb_s5 = run_kb_mode("stage5", true, false);
    const auto kb_s65 = run_kb_mode("stage65", true, true);
    std::cout << "  KB150 RMS: uncal=" << kb_uncal.overall_rms_px << "px -> stage5=" << kb_s5.overall_rms_px
              << "px -> stage65=" << kb_s65.overall_rms_px << "px ("
              << (kb_s5.overall_rms_px / std::max(kb_s65.overall_rms_px, 1e-6)) << "x tighter)\n";

    // =========================================================================
    // ACT 3B: Pose Disambiguation (5-7m IMU), Rolling Shutter, & 4-Cam Rig
    // =========================================================================
    std::cout << "[Act 3B] Running FP64 IMU disambiguation, rolling shutter, & 4-cam rig...\n";

    // 1. 5-7m Distant Single-Tag Ambiguity (exact test_pose_estimator.cpp setup)
    int raw_flips = 0, imu_flips = 0;
    double raw_mean_rot = 0.0, imu_mean_rot = 0.0, imu_solve_us = 0.0;
    {
        const auto cam = gpu_apriltags::CameraModel::make_pinhole(900.0, 900.0, 640.0, 360.0, 1280, 720);
        const double tag_size = 0.1651;
        gpu_apriltags::TagFieldLayout layout;
        gpu_apriltags::SE3 T_field_tag;
        T_field_tag.R = {0, 0, -1, 1, 0, 0, 0, -1, 0};
        T_field_tag.t = {8.0, 0.0, 1.0};
        layout.add_tag(10, T_field_tag, tag_size);
        gpu_apriltags::SE3 T_robot_cam;
        T_robot_cam.R = {0, 0, 1, -1, 0, 0, 0, -1, 0};
        T_robot_cam.t = {0.25, 0.0, 0.5};

        std::mt19937 rng(12345);
        std::uniform_real_distribution<double> dist_d(5.0, 7.0);
        std::uniform_real_distribution<double> lat_d(-0.8, 0.8);
        std::normal_distribution<double> pix_noise(0.0, 0.30);
        std::normal_distribution<double> rp_noise(0.0, 0.3 * realworld::kDegToRad);
        std::normal_distribution<double> yaw_noise(0.0, 0.6 * realworld::kDegToRad);

        const int kTrials = 200;
        const double h = 0.5 * tag_size;
        const std::array<gpu_apriltags::Vec3, 4> corners3d = {{
            {-h, h, 0}, {h, h, 0}, {h, -h, 0}, {-h, -h, 0}
        }};
        std::vector<double> imu_us_samples;
        for (int tr = 0; tr < kTrials; ++tr) {
            const double d = dist_d(rng);
            const double y_lat = lat_d(rng);
            const double yaw_deg = (tr % 2 == 0) ? 22.0 : -22.0;
            const double yaw_rad = yaw_deg * realworld::kDegToRad;
            gpu_apriltags::SE3 T_fr;
            T_fr.R = gpu_apriltags::exp_so3({0.0, 0.0, yaw_rad});
            T_fr.t = {8.0 - d, y_lat, 0.0};
            const auto T_fc = T_fr * T_robot_cam;
            const auto T_ct = T_fc.inverse() * T_field_tag;

            gpu_apriltags::TagObservation obs{};
            obs.tag_id = 10;
            obs.tag_size_m = tag_size;
            obs.timestamp_s = 10.0 + tr * 0.02;
            obs.has_corner_cov = true;
            for (size_t k = 0; k < 4; ++k) {
                const auto p = cam.project(T_ct.transform_point(corners3d[k]));
                obs.corners[k] = {p.u + pix_noise(rng), p.v + pix_noise(rng)};
                obs.corner_cov[k] = {0.09, 0.0, 0.09};
            }

            const auto raw = gpu_apriltags::solve_single_tag(obs, cam);
            const double raw_re = gpu_apriltags::vec3_norm(
                gpu_apriltags::log_so3(gpu_apriltags::mat3_mul(gpu_apriltags::mat3_transpose(T_ct.R), raw.pose.R))) *
                realworld::kRadToDeg;
            if (raw_re > 15.0) ++raw_flips;
            raw_mean_rot += raw_re;

            const gpu_apriltags::Vec3 pert{rp_noise(rng), rp_noise(rng), yaw_noise(rng)};
            const auto R_prior = gpu_apriltags::mat3_mul(T_fr.R, gpu_apriltags::exp_so3(pert));
            const auto imu = gpu_apriltags::ImuPrior::make_orientation_prior(R_prior, 0.01, 0.01, 0.02);
            const auto t0 = Clock::now();
            const auto est = gpu_apriltags::solve_with_imu_prior({obs}, layout, cam, T_robot_cam, imu);
            const auto t1 = Clock::now();
            imu_us_samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            const double imu_re = gpu_apriltags::vec3_norm(
                gpu_apriltags::log_so3(gpu_apriltags::mat3_mul(gpu_apriltags::mat3_transpose(T_fr.R), est.pose.R))) *
                realworld::kRadToDeg;
            if (imu_re > 15.0) ++imu_flips;
            imu_mean_rot += imu_re;
        }
        raw_mean_rot /= kTrials;
        imu_mean_rot /= kTrials;
        imu_solve_us = median_vec(std::move(imu_us_samples));
    }

    // 2. Rolling shutter (450 deg/s spin, 12 ms readout — real E2E scene from bench_realworld + exact RS test)
    double rs_uncomp_rot_deg = 0.0, rs_comp_rot_deg = 0.0, rs_comp_trans_cm = 0.0;
    {
        const auto rs_suite = realworld::generate_rolling_shutter_suite(20260101 + 4000);
        // Find the 450 deg/s scene (or highest spin scene)
        const realworld::RealWorldScene* rs_sc = &rs_suite.front();
        for (const auto& sc : rs_suite) {
            if (sc.name.find("450") != std::string::npos) {
                rs_sc = &sc;
                break;
            }
        }
        gpu_apriltags::DetectorConfig cfg{};
        cfg.families = {gpu_apriltags::TagFamilyId::Tag36h11};
        cfg.quad_decimate = 1.0f;
        cfg.refine_photometric_interior = true;
        cfg.camera = to_gpu_intrinsics(rs_sc->camera);
        gpu_apriltags::GpuAprilTagDetector det(cfg);
        det.warmup(static_cast<uint32_t>(rs_sc->camera.width), static_cast<uint32_t>(rs_sc->camera.height));
        auto sb = det.allocate_shared_image(static_cast<uint32_t>(rs_sc->camera.width),
                                            static_cast<uint32_t>(rs_sc->camera.height));
        copy_to_shared(sb, rs_sc->image.data(), rs_sc->camera.width, rs_sc->camera.height);
        const auto res = det.detect(sb);
        const auto rcam = to_pose_camera(rs_sc->camera);

        gpu_apriltags::SingleTagPoseOptions popts_comp{};
        popts_comp.rolling_shutter.active = true;
        popts_comp.rolling_shutter.omega_cam = {
            rs_sc->rolling_shutter.omega_cam_rad_s.x,
            rs_sc->rolling_shutter.omega_cam_rad_s.y,
            rs_sc->rolling_shutter.omega_cam_rad_s.z,
        };
        popts_comp.rolling_shutter.vel_cam = {
            rs_sc->rolling_shutter.vel_cam_m_s.x,
            rs_sc->rolling_shutter.vel_cam_m_s.y,
            rs_sc->rolling_shutter.vel_cam_m_s.z,
        };

        double u_sq_r = 0.0, c_sq_r = 0.0, c_sq_t = 0.0;
        int cnt = 0;
        for (const auto& gt : rs_sc->ground_truth) {
            for (const auto& d : res.detections) {
                if (d.id != gt.id) continue;
                auto obs = gpu_apriltags::TagObservation::from_detection(d, gt.tag_size_m, 0.5);
                const auto T_gt = to_pose_se3(gt.T_cam_tag);
                const auto pu = gpu_apriltags::solve_single_tag(obs, rcam);
                const auto pc = gpu_apriltags::solve_single_tag(obs, rcam, popts_comp);
                if (pu.valid && pc.valid) {
                    const double ur = gpu_apriltags::vec3_norm(gpu_apriltags::log_so3(
                        gpu_apriltags::mat3_mul(gpu_apriltags::mat3_transpose(T_gt.R), pu.pose.R))) * realworld::kRadToDeg;
                    const double cr = gpu_apriltags::vec3_norm(gpu_apriltags::log_so3(
                        gpu_apriltags::mat3_mul(gpu_apriltags::mat3_transpose(T_gt.R), pc.pose.R))) * realworld::kRadToDeg;
                    const double ct = gpu_apriltags::vec3_norm(gpu_apriltags::vec3_sub(pc.pose.t, T_gt.t)) * 100.0;
                    u_sq_r += ur * ur;
                    c_sq_r += cr * cr;
                    c_sq_t += ct * ct;
                    ++cnt;
                }
                break;
            }
        }
        if (cnt > 0) {
            rs_uncomp_rot_deg = std::sqrt(u_sq_r / cnt);
            rs_comp_rot_deg = std::sqrt(c_sq_r / cnt);
            rs_comp_trans_cm = std::sqrt(c_sq_t / cnt);
        }
    }

    // 3. 4-Camera 1280x800 Brown-Conrady 120 deg Rig (detect_batch 1 CB + FP64 solve_multi_camera)
    const auto rigs = realworld::generate_multi_camera_rig_suite(6000);
    const auto& rig4 = rigs.back();  // rig_4cam_noncoplanar_field
    double rig_seq_ms = 0.0, rig_batch_ms = 0.0, rig_pose_trans_cm = 0.0, rig_pose_rot_deg = 0.0, rig_pose_us = 0.0;
    std::vector<std::vector<gpu_apriltags::TagDetection>> rig_cam_dets(rig4.camera_scenes.size());
    {
        const int W = rig4.camera_scenes[0].camera.width;
        const int H = rig4.camera_scenes[0].camera.height;
        const size_t n_cams = rig4.camera_scenes.size();
        for (size_t c = 0; c < n_cams; ++c) {
            auto ds = downsample_box(rig4.camera_scenes[c].image.data(), W, H, 2);
            write_bin(out_dir + "/rig_cam" + std::to_string(c) + ".bin", ds.data(), ds.size());
        }

        gpu_apriltags::DetectorConfig cfg{};
        cfg.families = {gpu_apriltags::TagFamilyId::Tag36h11};
        cfg.quad_decimate = 1.0f;
        cfg.camera = to_gpu_intrinsics(rig4.camera_scenes[0].camera);
        gpu_apriltags::GpuAprilTagDetector det(cfg);
        det.warmup(static_cast<uint32_t>(W), static_cast<uint32_t>(H));

        std::vector<gpu_apriltags::SharedImageBuffer> bufs;
        std::vector<const gpu_apriltags::SharedImageBuffer*> ptrs;
        std::vector<gpu_apriltags::CameraIntrinsics> cam_in;
        for (size_t c = 0; c < n_cams; ++c) {
            auto b = det.allocate_shared_image(static_cast<uint32_t>(W), static_cast<uint32_t>(H));
            copy_to_shared(b, rig4.camera_scenes[c].image.data(), W, H);
            bufs.push_back(std::move(b));
            cam_in.push_back(to_gpu_intrinsics(rig4.camera_scenes[c].camera));
        }
        for (size_t c = 0; c < n_cams; ++c) ptrs.push_back(&bufs[c]);

        // Sequential 4-cam timing
        std::vector<double> seq_samples;
        for (int i = 0; i < 30; ++i) {
            const auto t0 = Clock::now();
            for (size_t c = 0; c < n_cams; ++c) (void)det.detect(bufs[c]);
            const auto t1 = Clock::now();
            if (i >= 5) seq_samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        rig_seq_ms = median_vec(std::move(seq_samples));

        // Single-CB detect_batch timing
        std::vector<gpu_apriltags::DetectionResult> batch_res;
        std::vector<double> batch_samples;
        for (int i = 0; i < 30; ++i) {
            const auto t0 = Clock::now();
            batch_res = det.detect_batch(ptrs, cam_in);
            const auto t1 = Clock::now();
            if (i >= 5) batch_samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        rig_batch_ms = median_vec(std::move(batch_samples));
        for (size_t c = 0; c < n_cams; ++c) rig_cam_dets[c] = batch_res[c].detections;

        // Multi-camera FP64 pose
        gpu_apriltags::TagFieldLayout layout;
        for (const auto& e : rig4.field_layout) layout.add_tag(e.id, to_pose_se3(e.T_field_tag), e.tag_size_m);
        gpu_apriltags::CameraRig pose_rig;
        std::vector<gpu_apriltags::TagObservation> all_obs;
        for (size_t c = 0; c < n_cams; ++c) {
            pose_rig.add_camera(static_cast<int32_t>(c),
                                to_pose_camera(rig4.mounts[c].intrinsics),
                                to_pose_se3(rig4.mounts[c].T_robot_cam));
            for (const auto& d : batch_res[c].detections) {
                all_obs.push_back(gpu_apriltags::TagObservation::from_detection(
                    d, 0.1651, 0.5, 0.0, static_cast<int32_t>(c)));
            }
        }
        std::vector<double> pose_us_samples;
        gpu_apriltags::PoseWithCovariance pose{};
        for (int i = 0; i < 100; ++i) {
            const auto t0 = Clock::now();
            pose = gpu_apriltags::solve_multi_camera(all_obs, layout, pose_rig);
            const auto t1 = Clock::now();
            if (i >= 10) pose_us_samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        rig_pose_us = median_vec(std::move(pose_us_samples));
        if (pose.valid) {
            const auto T_gt = to_pose_se3(rig4.T_field_robot);
            rig_pose_trans_cm = gpu_apriltags::vec3_norm(gpu_apriltags::vec3_sub(pose.pose.t, T_gt.t)) * 100.0;
            rig_pose_rot_deg = gpu_apriltags::vec3_norm(
                gpu_apriltags::log_so3(gpu_apriltags::mat3_mul(gpu_apriltags::mat3_transpose(T_gt.R), pose.pose.R))) *
                realworld::kRadToDeg;
        }
    }
    std::cout << "  IMU 5-7m: " << raw_flips << "/200 -> " << imu_flips << "/200 (" << imu_solve_us << " us)\n";
    std::cout << "  RS 450deg/s: " << rs_uncomp_rot_deg << " deg -> " << rs_comp_rot_deg << " deg\n";
    std::cout << "  4-Cam batch: " << rig_batch_ms << "ms (" << (4000.0 / rig_batch_ms)
              << " cam-FPS), pose=" << rig_pose_trans_cm << " cm / " << rig_pose_rot_deg
              << " deg (" << rig_pose_us << " us)\n";

    // =========================================================================
    // Write consolidated media_data.json
    // =========================================================================
    std::ofstream js(out_dir + "/media_data.json");
    js << std::fixed << std::setprecision(5);
    js << "{\n"
       << "  \"hardware\": {\"cpu\": \"" << hw.cpu_brand << "\", \"gpu\": \"" << dev.name
       << "\", \"p_cores\": " << hw.perf_cores << ", \"e_cores\": " << hw.eff_cores << "},\n";

    // Act 1
    js << "  \"act1_stream\": {\n"
       << "    \"num_frames\": " << stream_1080.size() << ",\n"
       << "    \"frame_w\": 960, \"frame_h\": 540, \"orig_w\": 1920, \"orig_h\": 1080,\n"
       << "    \"res_1080p\": {\n"
       << "      \"napa_1t\": "; write_stream_summary_json(js, s1080_napa1); js << ",\n"
       << "      \"napa_8t\": "; write_stream_summary_json(js, s1080_napa8); js << ",\n"
       << "      \"sparse_min22\": "; write_stream_summary_json(js, s1080_sparse); js << ",\n"
       << "      \"esm_sync\": "; write_stream_summary_json(js, s1080_esm_sync); js << ",\n"
       << "      \"esm_async\": "; write_stream_summary_json(js, s1080_esm_async); js << "\n"
       << "    },\n"
       << "    \"res_4k\": {\n"
       << "      \"napa_1t\": "; write_stream_summary_json(js, s4k_napa1); js << ",\n"
       << "      \"napa_8t\": "; write_stream_summary_json(js, s4k_napa8); js << ",\n"
       << "      \"sparse_min22\": "; write_stream_summary_json(js, s4k_sparse); js << ",\n"
       << "      \"esm_sync\": "; write_stream_summary_json(js, s4k_esm_sync); js << ",\n"
       << "      \"esm_async\": "; write_stream_summary_json(js, s4k_esm_async); js << "\n"
       << "    },\n"
       << "    \"frames_1080p\": [\n";
    for (size_t i = 0; i < stream_1080.size(); ++i) {
        js << "      {\"idx\": " << i
           << ", \"napa_ms\": " << napa_1080_frames[i].wall_ms
           << ", \"esm_wall_ms\": " << esm_1080_frames[i].wall_ms
           << ", \"esm_gpu_ms\": " << esm_1080_frames[i].gpu_ms
           << ", \"is_esm\": " << (esm_1080_frames[i].is_esm ? "true" : "false")
           << ", \"napa_dets\": "; write_dets_json(js, napa_1080_frames[i].dets);
        js << ", \"esm_dets\": "; write_dets_json(js, esm_1080_frames[i].dets);
        js << "}" << (i + 1 < stream_1080.size() ? "," : "") << "\n";
    }
    js << "    ]\n  },\n";

    // Act 2
    js << "  \"act2_still\": {\n"
       << "    \"img_w\": 960, \"img_h\": 540, \"orig_w\": 3840, \"orig_h\": 2160,\n"
       << "    \"scenes\": [\n";
    for (size_t i = 0; i < act2_dumps.size(); ++i) {
        const auto& d = act2_dumps[i];
        js << "      {\"scene\": \"" << d.scene_type << "\", \"gt\": " << d.gt_count << ", \"med_ms\": {";
        bool f = true;
        for (const auto& [k, v] : d.med_ms) {
            js << (f ? "" : ", ") << "\"" << k << "\": " << v;
            f = false;
        }
        js << "}, \"tp\": {";
        f = true;
        for (const auto& [k, v] : d.tp) {
            js << (f ? "" : ", ") << "\"" << k << "\": " << v;
            f = false;
        }
        js << "}, \"sparse_dets\": ";
        write_dets_json(js, d.sparse_dets);
        js << "}" << (i + 1 < act2_dumps.size() ? "," : "") << "\n";
    }
    js << "    ]\n  },\n";

    // Act 3A: Fisheye KB150
    auto write_kb_mode = [&](const KbModeResult& m) {
        js << "{\"mode\": \"" << m.mode << "\", \"rms_px\": " << m.overall_rms_px
           << ", \"max_px\": " << m.overall_max_px
           << ", \"pose_trans_cm\": " << m.pose_trans_cm
           << ", \"pose_rot_deg\": " << m.pose_rot_deg << ", \"tags\": [";
        for (size_t i = 0; i < m.tags.size(); ++i) {
            const auto& t = m.tags[i];
            js << (i ? ", " : "") << "{\"id\": " << t.id << ", \"rms_px\": " << t.rms_px
               << ", \"max_px\": " << t.max_px
               << ", \"pose_trans_cm\": " << t.pose_trans_cm
               << ", \"pose_rot_deg\": " << t.pose_rot_deg
               << ", \"corners\": [";
            for (int c = 0; c < 4; ++c) {
                js << (c ? ", " : "") << "[" << t.corners[static_cast<size_t>(c)][0] << ", "
                   << t.corners[static_cast<size_t>(c)][1] << "]";
            }
            js << "]";
            if (t.has_pose) {
                js << ", ";
                write_projected_tag_curves(js, kb_cam_model, t.pose, 0.1651, t.grid_cells);
            }
            js << "}";
        }
        js << "]}";
    };

    js << "  \"act3_fisheye\": {\n"
       << "    \"scene\": \"" << kb_scene->name << "\", \"w\": " << kb_scene->camera.width
       << ", \"h\": " << kb_scene->camera.height << ",\n"
       << "    \"gt_tags\": [";
    for (size_t i = 0; i < kb_scene->ground_truth.size(); ++i) {
        const auto& gt = kb_scene->ground_truth[i];
        const int gc = (gt.family == realworld::TagFamilyKind::Tag25h9) ? 7 : 8;
        js << (i ? ", " : "") << "{\"id\": " << gt.id
           << ", \"max_bow_px\": " << gt.max_edge_bow_px
           << ", \"corners\": [";
        for (int c = 0; c < 4; ++c) {
            js << (c ? ", " : "") << "[" << gt.distorted_corners[static_cast<size_t>(c)][0] << ", "
               << gt.distorted_corners[static_cast<size_t>(c)][1] << "]";
        }
        js << "], ";
        write_projected_tag_curves(js, kb_cam_model, to_pose_se3(gt.T_cam_tag), gt.tag_size_m, gc);
        js << "}";
    }
    js << "],\n"
       << "    \"uncal\": "; write_kb_mode(kb_uncal); js << ",\n"
       << "    \"stage5\": "; write_kb_mode(kb_s5); js << ",\n"
       << "    \"stage65\": "; write_kb_mode(kb_s65); js << "\n"
       << "  },\n";

    // Act 3B: Pose & 4-Cam Rig
    js << "  \"act3_pose_and_rig\": {\n"
       << "    \"imu\": {\"trials\": 200, \"raw_flips\": " << raw_flips
       << ", \"raw_mean_rot_deg\": " << raw_mean_rot
       << ", \"imu_flips\": " << imu_flips
       << ", \"imu_mean_rot_deg\": " << imu_mean_rot
       << ", \"solve_us\": " << imu_solve_us << "},\n"
       << "    \"rolling_shutter\": {\"uncomp_rot_deg\": " << rs_uncomp_rot_deg
       << ", \"comp_rot_deg\": " << rs_comp_rot_deg
       << ", \"comp_trans_cm\": " << rs_comp_trans_cm << "},\n"
       << "    \"rig_4cam\": {\"cam_w\": 640, \"cam_h\": 400, \"orig_w\": 1280, \"orig_h\": 800"
       << ", \"seq_ms\": " << rig_seq_ms
       << ", \"seq_cam_fps\": " << (4000.0 / rig_seq_ms)
       << ", \"batch_ms\": " << rig_batch_ms
       << ", \"batch_cam_fps\": " << (4000.0 / rig_batch_ms)
       << ", \"pose_trans_cm\": " << rig_pose_trans_cm
       << ", \"pose_rot_deg\": " << rig_pose_rot_deg
       << ", \"pose_us\": " << rig_pose_us
       << ", \"cameras\": [";
    for (size_t c = 0; c < rig4.camera_scenes.size(); ++c) {
        js << (c ? ", " : "") << "{\"name\": \"" << rig4.mounts[c].camera_name << "\", \"dets\": ";
        write_gpu_dets_json(js, rig_cam_dets[c]);
        js << "}";
    }
    js << "]}\n  }\n}\n";

    std::cout << "[dump_vs_napa_media] Wrote media dump to " << out_dir << "\n";
    return 0;
}
