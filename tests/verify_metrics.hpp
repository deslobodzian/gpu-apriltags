#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

#include "scene_generator.hpp"

namespace bench {

struct Detection {
    int id = -1;
    int hamming = 0;
    float decision_margin = 0.0f;
    // Tag corners in official AprilTag CCW order: p[0..3]
    std::array<std::array<double, 2>, 4> corners{};
    std::array<double, 2> center{};
};

struct AccuracyStats {
    int gt_count = 0;
    int det_count = 0;
    int tp = 0;
    int fp = 0;
    int fn = 0;
    int corner_order_mismatches = 0;
    double recall = 1.0;
    double precision = 1.0;
    double rms_corner_err_px = 0.0;
    double max_corner_err_px = 0.0;
    double mean_center_err_px = 0.0;
    double mean_decision_margin = 0.0;
    int max_hamming = 0;
};

inline double dist2d(const std::array<double, 2>& a, const std::array<double, 2>& b) {
    return std::hypot(a[0] - b[0], a[1] - b[1]);
}

// Compute RMS and max corner error between matched GT and detected corners.
// Also checks if a cyclic rotation was needed (which indicates corner ordering mismatch).
inline void compute_corner_error(
    const std::array<std::array<double, 2>, 4>& gt,
    const std::array<std::array<double, 2>, 4>& det,
    double& out_sum_sq,
    double& out_max_err,
    bool& out_order_mismatch) {
    double direct_sum_sq = 0.0;
    double direct_max = 0.0;
    for (int c = 0; c < 4; ++c) {
        const double d = dist2d(gt[c], det[c]);
        direct_sum_sq += d * d;
        direct_max = std::max(direct_max, d);
    }

    int best_shift = 0;
    double best_sum_sq = direct_sum_sq;
    for (int shift = 1; shift < 4; ++shift) {
        double s = 0.0;
        for (int c = 0; c < 4; ++c) {
            const double d = dist2d(gt[c], det[(c + shift) & 3]);
            s += d * d;
        }
        if (s < best_sum_sq) {
            best_sum_sq = s;
            best_shift = shift;
        }
    }

    // Report exact direct-index corner error (so corner ordering bugs are caught!)
    out_sum_sq = direct_sum_sq;
    out_max_err = direct_max;
    out_order_mismatch = (best_shift != 0 && best_sum_sq * 4.0 < direct_sum_sq);
}

inline AccuracyStats evaluate_detections(
    const std::vector<GroundTruthTag>& gt_tags,
    const std::vector<Detection>& detections) {
    AccuracyStats stats{};
    stats.gt_count = static_cast<int>(gt_tags.size());
    stats.det_count = static_cast<int>(detections.size());

    std::vector<bool> gt_used(gt_tags.size(), false);
    std::vector<bool> det_used(detections.size(), false);

    // Build candidate (gt_idx, det_idx, center_dist) pairs with matching IDs
    struct MatchCand {
        size_t gt_idx;
        size_t det_idx;
        double center_dist;
    };
    std::vector<MatchCand> cands;
    for (size_t g = 0; g < gt_tags.size(); ++g) {
        const double max_dist = std::max(12.0, 0.40 * gt_tags[g].nominal_size_px);
        for (size_t d = 0; d < detections.size(); ++d) {
            if (detections[d].id != gt_tags[g].id) continue;
            const double cd = dist2d(gt_tags[g].center, detections[d].center);
            if (cd <= max_dist) {
                cands.push_back({g, d, cd});
            }
        }
    }

    std::sort(cands.begin(), cands.end(), [](const MatchCand& a, const MatchCand& b) {
        return a.center_dist < b.center_dist;
    });

    double total_corner_sq = 0.0;
    double total_center_err = 0.0;
    double total_margin = 0.0;

    for (const auto& c : cands) {
        if (gt_used[c.gt_idx] || det_used[c.det_idx]) continue;
        gt_used[c.gt_idx] = true;
        det_used[c.det_idx] = true;
        stats.tp++;

        double sum_sq = 0.0;
        double max_e = 0.0;
        bool mismatch = false;
        compute_corner_error(
            gt_tags[c.gt_idx].corners,
            detections[c.det_idx].corners,
            sum_sq,
            max_e,
            mismatch);
        total_corner_sq += sum_sq;
        stats.max_corner_err_px = std::max(stats.max_corner_err_px, max_e);
        if (mismatch) stats.corner_order_mismatches++;

        total_center_err += c.center_dist;
        total_margin += detections[c.det_idx].decision_margin;
        stats.max_hamming = std::max(stats.max_hamming, detections[c.det_idx].hamming);
    }

    stats.fp = stats.det_count - stats.tp;
    stats.fn = stats.gt_count - stats.tp;
    stats.recall = (stats.gt_count > 0)
                       ? static_cast<double>(stats.tp) / static_cast<double>(stats.gt_count)
                       : 1.0;
    stats.precision = (stats.det_count > 0)
                          ? static_cast<double>(stats.tp) / static_cast<double>(stats.det_count)
                          : 1.0;
    if (stats.tp > 0) {
        stats.rms_corner_err_px = std::sqrt(total_corner_sq / (4.0 * stats.tp));
        stats.mean_center_err_px = total_center_err / stats.tp;
        stats.mean_decision_margin = total_margin / stats.tp;
    }
    return stats;
}

}  // namespace bench
