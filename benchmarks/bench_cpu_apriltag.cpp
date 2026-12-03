#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

extern "C" {
#include "apriltag.h"
#include "common/timeprofile.h"
#include "tag36h11.h"
}

#include "bench_common.hpp"
#include "scene_generator.hpp"
#include "verify_metrics.hpp"

namespace {

class CpuAprilTagBackend final : public bench::IDetectorBackend {
public:
    CpuAprilTagBackend(float quad_decimate, int nthreads, bool refine_edges = true, float quad_sigma = 0.0f)
        : quad_decimate_(quad_decimate), nthreads_(nthreads) {
        fam_ = tag36h11_create();
        td_ = apriltag_detector_create();
        apriltag_detector_add_family_bits(td_, fam_, 2);
        td_->quad_decimate = quad_decimate;
        td_->quad_sigma = quad_sigma;
        td_->nthreads = nthreads;
        td_->refine_edges = refine_edges;
        td_->decode_sharpening = 0.25;
        td_->debug = false;

        std::ostringstream oss;
        oss << "cpu_dec" << std::fixed << std::setprecision(1) << quad_decimate_
            << "_t" << nthreads_;
        name_ = oss.str();
    }

    ~CpuAprilTagBackend() override {
        if (td_) apriltag_detector_destroy(td_);
        if (fam_) tag36h11_destroy(fam_);
    }

    std::string name() const override { return name_; }

    void detect(const bench::ImageView& img, std::vector<bench::Detection>& out) override {
        out.clear();
        image_u8_t im = {
            img.width,
            img.height,
            img.stride,
            const_cast<uint8_t*>(img.data),
        };
        zarray_t* detections = apriltag_detector_detect(td_, &im);
        const int n = zarray_size(detections);
        out.reserve(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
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
    }

    void print_last_timeprofile(std::ostream& os) const {
        if (!td_ || !td_->tp) return;
        const int n = zarray_size(td_->tp->stamps);
        if (n < 2) return;
        struct timeprofile_entry prev{}, first{};
        zarray_get(td_->tp->stamps, 0, &first);
        prev = first;
        for (int i = 1; i < n; ++i) {
            struct timeprofile_entry cur{};
            zarray_get(td_->tp->stamps, i, &cur);
            const double dt_ms = static_cast<double>(cur.utime - prev.utime) / 1000.0;
            const double cum_ms = static_cast<double>(cur.utime - first.utime) / 1000.0;
            os << "  - " << std::left << std::setw(24) << cur.name
               << std::right << std::fixed << std::setprecision(3)
               << std::setw(8) << dt_ms << " ms  (cum " << std::setw(8) << cum_ms << " ms)\n";
            prev = cur;
        }
    }

private:
    apriltag_family_t* fam_ = nullptr;
    apriltag_detector_t* td_ = nullptr;
    float quad_decimate_ = 1.0f;
    int nthreads_ = 1;
    std::string name_;
};

}  // namespace

int main(int argc, char** argv) {
    std::string csv_path;
    std::string dump_dir;
    int warmup_iters = 5;
    int min_timed = 15;
    int max_timed = 80;
    double target_budget_ms = 500.0;
    bool print_profile = true;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--csv" && i + 1 < argc) {
            csv_path = argv[++i];
        } else if (arg == "--dump-scenes" && i + 1 < argc) {
            dump_dir = argv[++i];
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
        } else if (arg == "--no-profile") {
            print_profile = false;
        }
    }

    const auto hw = bench::query_hardware_info();
    const int max_perf = std::max(1, hw.perf_cores);

    std::cout << "=== Official CPU AprilTag (tag36h11) Baseline Benchmark ===\n";
    std::cout << "CPU: " << hw.cpu_brand
              << " | Logical: " << hw.logical_cpus
              << " | P-cores: " << hw.perf_cores
              << " | E-cores: " << hw.eff_cores
              << " | RAM: " << (hw.mem_bytes / (1024ULL * 1024ULL * 1024ULL)) << " GB\n";

    std::cout << "Generating 16 standard test scenes (4 resolutions x 4 scene types)...\n";
    const auto suite = bench::generate_standard_suite();

    if (!dump_dir.empty()) {
        std::filesystem::create_directories(dump_dir);
        for (const auto& sc : suite) {
            const std::string prefix = dump_dir + "/" + sc.name;
            if (!bench::save_scene_pgm_and_json(sc, prefix)) {
                std::cerr << "Warning: failed to dump " << prefix << "\n";
            }
        }
        std::cout << "Dumped PGM + JSON ground truth scenes to " << dump_dir << "\n";
    }

    std::cout << "\nScene summary:\n";
    for (const auto& sc : suite) {
        std::cout << "  " << std::left << std::setw(24) << sc.name
                  << " gt=" << std::setw(2) << sc.ground_truth.size()
                  << " tag_area=" << std::fixed << std::setprecision(2)
                  << (sc.tag_area_fraction * 100.0) << "%\n";
    }

    std::vector<int> thread_counts = {1, 4};
    if (max_perf != 1 && max_perf != 4) {
        thread_counts.push_back(max_perf);
    }
    const std::vector<float> decimates = {1.0f, 2.0f};

    std::vector<bench::BenchResult> all_results;
    all_results.reserve(suite.size() * thread_counts.size() * decimates.size());

    for (float dec : decimates) {
        for (int nt : thread_counts) {
            CpuAprilTagBackend backend(dec, nt);
            std::cout << "\nRunning backend: " << backend.name() << " ...\n";
            std::vector<bench::BenchResult> group_results;
            for (const auto& sc : suite) {
                auto res = bench::run_benchmark_adaptive(
                    backend, sc, warmup_iters, min_timed, max_timed, target_budget_ms);
                group_results.push_back(res);
                all_results.push_back(res);
            }
            bench::print_markdown_table(std::cout, group_results);
        }
    }

    if (print_profile) {
        std::cout << "\n=== CPU Stage Breakdown (1920x1080, nthreads=1 and nthreads="
                  << max_perf << ", decimate=1.0) ===\n";
        for (int nt : {1, max_perf}) {
            CpuAprilTagBackend backend(1.0f, nt);
            for (const auto& sc : suite) {
                if (sc.width != 1920 || sc.height != 1080) continue;
                if (sc.type != bench::SceneType::Sparse &&
                    sc.type != bench::SceneType::Dense &&
                    sc.type != bench::SceneType::Empty) {
                    continue;
                }
                std::vector<bench::Detection> dets;
                bench::ImageView v{sc.image.data(), sc.width, sc.height, sc.width};
                // Warmup + one measured run
                backend.detect(v, dets);
                backend.detect(v, dets);
                std::cout << "\nProfile [" << backend.name() << " | " << sc.name << "]:\n";
                backend.print_last_timeprofile(std::cout);
            }
        }
    }

    if (!csv_path.empty()) {
        std::ofstream f(csv_path);
        if (!f) {
            std::cerr << "Failed to open CSV output: " << csv_path << "\n";
            return 1;
        }
        bench::write_csv(f, all_results);
        std::cout << "\nWrote CSV results to " << csv_path << "\n";
    }

    return 0;
}
