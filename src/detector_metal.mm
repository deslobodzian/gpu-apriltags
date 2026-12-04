#include "gpu_apriltags/detector.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <vector>

#include "gpu_apriltags/gpu_types.h"
#include "gpu_apriltags/tag_families.hpp"
#include "gpu_workspace.hpp"
#include "metal_context.hpp"

namespace gpu_apriltags {

// ---------------------------------------------------------------------------
// SharedImageBuffer
// ---------------------------------------------------------------------------
struct SharedImageBuffer::Impl {
  id<MTLBuffer> buffer = nil;
  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t stride = 0;
  size_t size_bytes = 0;
};

SharedImageBuffer::SharedImageBuffer() noexcept = default;

SharedImageBuffer::SharedImageBuffer(std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}

SharedImageBuffer::~SharedImageBuffer() = default;
SharedImageBuffer::SharedImageBuffer(SharedImageBuffer&& other) noexcept = default;
SharedImageBuffer& SharedImageBuffer::operator=(SharedImageBuffer&& other) noexcept = default;

uint8_t* SharedImageBuffer::data() noexcept {
  return (impl_ && impl_->buffer) ? static_cast<uint8_t*>(impl_->buffer.contents) : nullptr;
}

const uint8_t* SharedImageBuffer::data() const noexcept {
  return (impl_ && impl_->buffer) ? static_cast<const uint8_t*>(impl_->buffer.contents) : nullptr;
}

uint32_t SharedImageBuffer::width() const noexcept { return impl_ ? impl_->width : 0u; }
uint32_t SharedImageBuffer::height() const noexcept { return impl_ ? impl_->height : 0u; }
uint32_t SharedImageBuffer::stride() const noexcept { return impl_ ? impl_->stride : 0u; }
size_t SharedImageBuffer::size_bytes() const noexcept { return impl_ ? impl_->size_bytes : 0u; }
bool SharedImageBuffer::valid() const noexcept { return impl_ && impl_->buffer != nil; }

// ---------------------------------------------------------------------------
// GpuAprilTagDetector::Impl & AsyncTicket::Impl
// ---------------------------------------------------------------------------
struct GpuAprilTagDetector::Impl {
  DetectorConfig config;
  detail::MetalContext ctx;
  detail::GpuFamilyBuffers family_buffers;
  std::vector<TagFamilySpec> active_families;

  std::vector<std::unique_ptr<detail::GpuFrameSlot>> slots;
  std::mutex slot_mutex;
  std::condition_variable slot_cv;
  std::vector<uint32_t> free_slots;
  std::atomic<uint64_t> next_frame_id{0};

  // Temporal ROI & Direct ESM tracking state (protected by temporal_mutex for async safety)
  struct TrackedTagState {
    int32_t  tag_id = -1;
    uint32_t family_id = 0;
    uint32_t family_index = 0;
    uint32_t rotation = 0;
    uint32_t width_at_border = 0;
    uint32_t total_width = 0;
    uint32_t reversed_border = 0;
    uint64_t code_bits = 0;
    float    prev_white = 220.0f;
    float    prev_black = 30.0f;
    std::array<std::array<float, 2>, 4> corners{};
    std::array<float, 9> homography{};
    std::array<std::array<float, 2>, 4> corner_vel{};
    bool has_velocity = false;
    uint64_t last_frame_id = 0;
  };

  std::mutex temporal_mutex;
  std::vector<GpuRoiHintRect> last_temporal_hints;
  uint32_t temporal_frames_since_refresh = 0;
  std::vector<TrackedTagState> esm_tracks;
  uint32_t esm_frames_since_refresh = 0;
  uint32_t esm_last_full_w = 0;
  uint32_t esm_last_full_h = 0;

  uint32_t acquire_slot() {
    std::unique_lock<std::mutex> lock(slot_mutex);
    slot_cv.wait(lock, [&]() { return !free_slots.empty(); });
    const uint32_t idx = free_slots.back();
    free_slots.pop_back();
    return idx;
  }

  void release_slot(uint32_t idx) noexcept {
    {
      std::lock_guard<std::mutex> lock(slot_mutex);
      free_slots.push_back(idx);
    }
    slot_cv.notify_all();
  }

  std::vector<uint32_t> acquire_slots(size_t count) {
    std::unique_lock<std::mutex> lock(slot_mutex);
    if (slots.size() < count) {
      const size_t old_n = slots.size();
      slots.reserve(count);
      for (size_t i = old_n; i < count; ++i) {
        slots.push_back(std::make_unique<detail::GpuFrameSlot>());
        free_slots.push_back(static_cast<uint32_t>(i));
      }
    }
    slot_cv.wait(lock, [&]() { return free_slots.size() >= count; });
    std::vector<uint32_t> acquired;
    acquired.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      acquired.push_back(free_slots.back());
      free_slots.pop_back();
    }
    return acquired;
  }

  void release_slots(const std::vector<uint32_t>& idxs) noexcept {
    {
      std::lock_guard<std::mutex> lock(slot_mutex);
      for (uint32_t idx : idxs) {
        free_slots.push_back(idx);
      }
    }
    slot_cv.notify_all();
  }

  // Thread-safe access to a caller-owned slot (safe even if another thread grows `slots`).
  detail::GpuFrameSlot& get_slot(uint32_t idx) {
    std::lock_guard<std::mutex> lock(slot_mutex);
    return *slots[idx];
  }

  // Wait until all in-flight slots are idle and hold `slot_mutex` for exclusive reconfiguration.
  std::unique_lock<std::mutex> lock_all_slots_idle() {
    std::unique_lock<std::mutex> lock(slot_mutex);
    slot_cv.wait(lock, [&]() { return free_slots.size() == slots.size(); });
    return lock;
  }

  // Pre-cached Metal PSOs (zero per-frame string/hash lookups on hot path)
  struct CachedPsos {
    id<MTLComputePipelineState> decimate = nil;
    id<MTLComputePipelineState> roi_pyr2x = nil;
    id<MTLComputePipelineState> roi_score_pyr2x = nil;
    id<MTLComputePipelineState> roi_score = nil;
    id<MTLComputePipelineState> roi_raster = nil;
    id<MTLComputePipelineState> roi_pool_h = nil;
    id<MTLComputePipelineState> roi_pool_v = nil;
    id<MTLComputePipelineState> roi_dilate = nil;
    id<MTLComputePipelineState> roi_args = nil;
    id<MTLComputePipelineState> thresh_ccl = nil;
    id<MTLComputePipelineState> ccl_seam = nil;
    id<MTLComputePipelineState> ccl_flatten = nil;
    id<MTLComputePipelineState> ccl_compact = nil;
    id<MTLComputePipelineState> extract_edges = nil;
    id<MTLComputePipelineState> edge_args = nil;
    id<MTLComputePipelineState> radix_hist = nil;
    id<MTLComputePipelineState> radix_scan_b = nil;
    id<MTLComputePipelineState> radix_scan_t = nil;
    id<MTLComputePipelineState> radix_scat = nil;
    id<MTLComputePipelineState> cluster_cnt = nil;
    id<MTLComputePipelineState> cluster_scan = nil;
    id<MTLComputePipelineState> cluster_bounds = nil;
    id<MTLComputePipelineState> cluster_flt = nil;
    id<MTLComputePipelineState> cluster_args = nil;
    id<MTLComputePipelineState> fit_quads = nil;
    id<MTLComputePipelineState> quad_args = nil;
    id<MTLComputePipelineState> refine_edges = nil;
    id<MTLComputePipelineState> decode = nil;
    id<MTLComputePipelineState> nms_args = nil;
    id<MTLComputePipelineState> nms = nil;
    id<MTLComputePipelineState> photometric = nil;
    id<MTLComputePipelineState> esm_track = nil;
    id<MTLComputePipelineState> esm_track_pinhole = nil;
    id<MTLComputePipelineState> sparse_pyr = nil;
    id<MTLComputePipelineState> sparse_ccl = nil;
    id<MTLComputePipelineState> sparse_stitch = nil;
    id<MTLComputePipelineState> sram_crop = nil;
  } pso;

  void init_cached_psos() {
    using K = detail::KernelNames;
    pso.decimate = ctx.pso(K::kDecimateAndBlur);
    pso.roi_pyr2x = ctx.pso(K::kRoiPyr2xDownsample);
    pso.roi_score_pyr2x = ctx.pso(K::kRoiScoreTilesPyr2x);
    pso.roi_score = ctx.pso(K::kRoiScoreTiles);
    pso.roi_raster = ctx.pso(K::kRoiRasterMask);
    pso.roi_pool_h = ctx.pso(K::kRoiTensorPoolH);
    pso.roi_pool_v = ctx.pso(K::kRoiTensorPoolVGate);
    pso.roi_dilate = ctx.pso(K::kRoiDilateAndCompact);
    pso.roi_args = ctx.pso(K::kRoiWriteIndirectArgs);
    pso.thresh_ccl = ctx.pso(K::kThresholdAndCclTileLocalUf);
    pso.ccl_seam = ctx.pso(K::kCclSeamStitch);
    pso.ccl_flatten = ctx.pso(K::kCclFlattenAndCount);
    pso.ccl_compact = ctx.pso(K::kCclCompactBlobs);
    pso.extract_edges = ctx.pso(K::kExtractBoundaryEdges);
    pso.edge_args = ctx.pso(K::kWriteEdgeSortIndirectArgs);
    pso.radix_hist = ctx.pso(K::kRadixSortHistogram);
    pso.radix_scan_b = ctx.pso(K::kRadixSortScanBuckets);
    pso.radix_scan_t = ctx.pso(K::kRadixSortScanTotals);
    pso.radix_scat = ctx.pso(K::kRadixSortScatter);
    pso.cluster_cnt = ctx.pso(K::kClusterCountBlockRuns);
    pso.cluster_scan = ctx.pso(K::kClusterScanBlockRuns);
    pso.cluster_bounds = ctx.pso(K::kClusterWriteRunBounds);
    pso.cluster_flt = ctx.pso(K::kClusterFilterAndCompact);
    pso.cluster_args = ctx.pso(K::kWriteClustersIndirectArgs);
    pso.fit_quads = ctx.pso(K::kFitQuadsPerCluster);
    pso.quad_args = ctx.pso(K::kWriteQuadsIndirectArgs);
    pso.refine_edges = ctx.pso(K::kRefineQuadEdges);
    pso.decode = ctx.pso(K::kDecodeCandidateQuads);
    pso.nms_args = ctx.pso(K::kWriteNmsIndirectArgs);
    pso.nms = ctx.pso(K::kNmsDeduplicateDetections);
    pso.photometric = ctx.pso(K::kPhotometricRefineDetections);
    pso.esm_track = ctx.pso(K::kEsmTrackTags);
    pso.esm_track_pinhole = ctx.pso(K::kEsmTrackTagsPinhole);
    pso.sparse_pyr = ctx.pso(K::kSparsePyramidAndTileGate);
    pso.sparse_ccl = ctx.pso(K::kSparseHa4BlockCcl);
    pso.sparse_stitch = ctx.pso(K::kSparseStitchAndPropose);
    pso.sram_crop = ctx.pso(K::kSramCropRefineAndDecode);
  }

  explicit Impl(const DetectorConfig& cfg) : config(cfg), ctx(cfg.shader_dir) {
    init_cached_psos();
    if (config.quad_decimate < 1.0f) {
      config.quad_decimate = 1.0f;
    }
    if (config.roi.tile_size == 0) {
      config.roi.tile_size = GPU_APRILTAG_ROI_TILE_SIZE;
    }
    const uint32_t ring_depth = std::clamp(config.inflight_frames, 1u, 3u);
    config.inflight_frames = ring_depth;
    slots.reserve(ring_depth);
    free_slots.reserve(ring_depth);
    for (uint32_t i = 0; i < ring_depth; ++i) {
      slots.push_back(std::make_unique<detail::GpuFrameSlot>());
    }
    for (uint32_t i = ring_depth; i > 0; --i) {
      free_slots.push_back(i - 1u);
    }

    if (config.families.empty()) {
      config.families.push_back(TagFamilyId::Tag36h11);
    }
    for (TagFamilyId fid : config.families) {
      active_families.push_back(get_builtin_family(fid));
    }
    rebuild_family_buffers();

    if (config.max_width > 0 && config.max_height > 0) {
      if (config.pipeline_mode == PipelineMode::SparseMegakernel) {
        uint32_t num_pols = 1u;
        size_t pyr_bytes = 0u;
        uint32_t total_tmm = 0u;
        const GpuSparseParams sp =
            build_sparse_params(config.max_width, config.max_height, *slots[0], num_pols, pyr_bytes, total_tmm);
        for (auto& slot : slots) {
          slot->ensure_sparse_capacity(ctx.device(), sp, num_pols, pyr_bytes, total_tmm);
        }
      } else {
        const uint32_t work_w =
            std::max(1u, static_cast<uint32_t>(std::floor(config.max_width / config.quad_decimate)));
        const uint32_t work_h =
            std::max(1u, static_cast<uint32_t>(std::floor(config.max_height / config.quad_decimate)));
        for (auto& slot : slots) {
          slot->ensure_capacity(ctx.device(), config.max_width, config.max_height, work_w, work_h,
                                config.roi.tile_size);
        }
      }
    }
  }

  void rebuild_family_buffers() {
    if (active_families.size() > GPU_APRILTAG_MAX_FAMILIES) {
      throw std::invalid_argument("Exceeded GPU_APRILTAG_MAX_FAMILIES (" +
                                  std::to_string(GPU_APRILTAG_MAX_FAMILIES) + ")");
    }
    std::vector<GpuTagFamilyDesc> descs;
    std::vector<uint64_t> flat_codes;
    descs.reserve(active_families.size());
    for (const auto& fam : active_families) {
      const uint32_t offset = static_cast<uint32_t>(flat_codes.size());
      descs.push_back(fam.to_gpu_desc(offset));
      flat_codes.insert(flat_codes.end(), fam.codes.begin(), fam.codes.end());
    }
    family_buffers.upload(ctx.device(), descs, flat_codes);
  }

  void require_pipeline_ready() const {
    if (!ctx.all_pipeline_kernels_ready()) {
      std::string list;
      for (size_t i = 0; i < ctx.missing_kernels().size(); ++i) {
        if (i > 0) list += ", ";
        list += ctx.missing_kernels()[i];
      }
      throw std::runtime_error("Metal pipeline incomplete — missing compute kernels: " + list);
    }
  }

  uint32_t build_roi_hints(detail::GpuFrameSlot& slot,
                           uint32_t full_w,
                           uint32_t full_h,
                           uint32_t tiles_x,
                           uint32_t tiles_y,
                           std::span<const RoiRect> external_rois,
                           uint32_t& out_effective_mode) {
    auto* dst = static_cast<GpuRoiHintRect*>(slot.roi_hints.contents);
    const uint32_t ts = config.roi.tile_size;
    const float inv_dec = 1.0f / config.quad_decimate;

    if (!external_rois.empty() || config.roi.mode == RoiMode::ExternalMask) {
      out_effective_mode = GPU_APRILTAG_ROI_MODE_EXTERNAL;
      uint32_t count = 0;
      for (const auto& r : external_rois) {
        if (count >= slot.max_roi_hints) break;
        if (r.width == 0 || r.height == 0) continue;
        const uint32_t x0 = std::min(r.x, full_w - 1u);
        const uint32_t y0 = std::min(r.y, full_h - 1u);
        const uint32_t x1 = std::min(r.x + r.width - 1u, full_w - 1u);
        const uint32_t y1 = std::min(r.y + r.height - 1u, full_h - 1u);

        GpuRoiHintRect h{};
        h.min_tile_x = static_cast<uint16_t>(std::min(tiles_x - 1u, static_cast<uint32_t>(x0 * inv_dec) / ts));
        h.min_tile_y = static_cast<uint16_t>(std::min(tiles_y - 1u, static_cast<uint32_t>(y0 * inv_dec) / ts));
        h.max_tile_x = static_cast<uint16_t>(std::min(tiles_x - 1u, static_cast<uint32_t>(x1 * inv_dec) / ts));
        h.max_tile_y = static_cast<uint16_t>(std::min(tiles_y - 1u, static_cast<uint32_t>(y1 * inv_dec) / ts));
        dst[count++] = h;
      }
      return count;
    }

    if (config.roi.mode == RoiMode::TemporalTracking) {
      std::lock_guard<std::mutex> lock(temporal_mutex);
      const bool need_refresh = (temporal_frames_since_refresh == 0) ||
                                (config.roi.temporal_refresh_interval > 0 &&
                                 temporal_frames_since_refresh >= config.roi.temporal_refresh_interval) ||
                                last_temporal_hints.empty();
      if (need_refresh) {
        temporal_frames_since_refresh = 1;
        out_effective_mode = GPU_APRILTAG_ROI_MODE_AUTO_TILE;
        return 0;
      }
      ++temporal_frames_since_refresh;
      out_effective_mode = GPU_APRILTAG_ROI_MODE_TEMPORAL;
      const uint32_t count = static_cast<uint32_t>(std::min<size_t>(last_temporal_hints.size(), slot.max_roi_hints));
      for (uint32_t i = 0; i < count; ++i) {
        GpuRoiHintRect h = last_temporal_hints[i];
        h.min_tile_x = static_cast<uint16_t>(std::min<uint32_t>(h.min_tile_x, tiles_x - 1u));
        h.min_tile_y = static_cast<uint16_t>(std::min<uint32_t>(h.min_tile_y, tiles_y - 1u));
        h.max_tile_x = static_cast<uint16_t>(std::min<uint32_t>(h.max_tile_x, tiles_x - 1u));
        h.max_tile_y = static_cast<uint16_t>(std::min<uint32_t>(h.max_tile_y, tiles_y - 1u));
        dst[i] = h;
      }
      return count;
    }

    if (config.roi.mode == RoiMode::DirectEsmTracking) {
      out_effective_mode = GPU_APRILTAG_ROI_MODE_AUTO_TILE;
      return 0;
    }

    out_effective_mode = static_cast<uint32_t>(config.roi.mode);
    return 0;
  }

  uint32_t try_prepare_esm_tracks(detail::GpuFrameSlot& slot,
                                  uint64_t fid,
                                  uint32_t full_w,
                                  uint32_t full_h) {
    std::lock_guard<std::mutex> lock(temporal_mutex);
    const bool need_keyframe =
        esm_tracks.empty() ||
        (esm_frames_since_refresh == 0u) ||
        (config.roi.temporal_refresh_interval > 0u &&
         esm_frames_since_refresh >= config.roi.temporal_refresh_interval) ||
        (full_w != esm_last_full_w) ||
        (full_h != esm_last_full_h);
    if (need_keyframe) {
      esm_frames_since_refresh = 1u;
      return 0u;
    }

    ++esm_frames_since_refresh;
    const uint32_t count = static_cast<uint32_t>(
        std::min<size_t>(esm_tracks.size(), std::min<size_t>(slot.max_esm_tracks, slot.max_detections)));
    auto* dst = static_cast<GpuEsmTrackInput*>(slot.esm_inputs.contents);
    for (uint32_t i = 0u; i < count; ++i) {
      const auto& tr = esm_tracks[i];
      GpuEsmTrackInput inp{};
      inp.tag_id = tr.tag_id;
      inp.family_id = tr.family_id;
      inp.family_index = tr.family_index;
      inp.rotation = tr.rotation;
      inp.wb = tr.width_at_border;
      inp.total_w = tr.total_width;
      inp.reversed_border = tr.reversed_border;
      inp.flags = GPU_APRILTAG_ESM_FLAG_HAS_WB;
      inp.code_bits = tr.code_bits;
      inp.prev_white = tr.prev_white;
      inp.prev_black = tr.prev_black;

      const float dt = (tr.has_velocity && fid > tr.last_frame_id)
                           ? std::clamp(static_cast<float>(fid - tr.last_frame_id), 1.0f, 3.0f)
                           : 0.0f;
      for (int k = 0; k < 4; ++k) {
        inp.corners[2 * k + 0] = tr.corners[k][0] + dt * tr.corner_vel[k][0];
        inp.corners[2 * k + 1] = tr.corners[k][1] + dt * tr.corner_vel[k][1];
      }
      for (int k = 0; k < 9; ++k) {
        inp.homography[k] = tr.homography[k];
      }
      dst[i] = inp;
    }
    return count;
  }

  void update_esm_tracks_from_result(const DetectionResult& res,
                                     uint64_t fid,
                                     uint32_t full_w,
                                     uint32_t full_h,
                                     bool was_esm) {
    if (config.roi.mode != RoiMode::DirectEsmTracking) return;
    std::lock_guard<std::mutex> lock(temporal_mutex);

    if (was_esm && !esm_tracks.empty() && fid < esm_tracks.front().last_frame_id) {
      return;
    }

    const float max_match_dist = std::max(120.0f, 2.5f * config.roi.esm_max_corner_shift_px);
    std::vector<bool> prev_used(esm_tracks.size(), false);
    std::vector<TrackedTagState> next_tracks;
    next_tracks.reserve(res.detections.size());

    for (const auto& d : res.detections) {
      size_t fam_idx = active_families.size();
      for (size_t fi = 0; fi < active_families.size(); ++fi) {
        if (active_families[fi].id == d.family) {
          fam_idx = fi;
          break;
        }
      }
      if (fam_idx >= active_families.size()) continue;
      const auto& fam = active_families[fam_idx];
      if (d.id < 0 || static_cast<size_t>(d.id) >= fam.codes.size()) continue;

      TrackedTagState st{};
      st.tag_id = d.id;
      st.family_id = static_cast<uint32_t>(d.family);
      st.family_index = static_cast<uint32_t>(fam_idx);
      st.rotation = static_cast<uint32_t>(d.rotation & 3);
      st.width_at_border = fam.width_at_border;
      st.total_width = fam.total_width;
      st.reversed_border = fam.reversed_border ? 1u : 0u;
      st.code_bits = fam.codes[static_cast<size_t>(d.id)];
      st.corners = d.corners;
      st.homography = d.homography;
      st.last_frame_id = fid;

      // Match against previous track for constant-velocity corner prediction
      size_t best_j = esm_tracks.size();
      float best_dist = max_match_dist;
      for (size_t j = 0; j < esm_tracks.size(); ++j) {
        if (prev_used[j]) continue;
        const auto& prev = esm_tracks[j];
        if (prev.tag_id != st.tag_id || prev.family_id != st.family_id) continue;
        const float pcx = 0.25f * (prev.corners[0][0] + prev.corners[1][0] +
                                   prev.corners[2][0] + prev.corners[3][0]);
        const float pcy = 0.25f * (prev.corners[0][1] + prev.corners[1][1] +
                                   prev.corners[2][1] + prev.corners[3][1]);
        const float dist = std::hypot(d.center[0] - pcx, d.center[1] - pcy);
        if (dist < best_dist) {
          best_dist = dist;
          best_j = j;
        }
      }

      if (best_j < esm_tracks.size()) {
        prev_used[best_j] = true;
        const auto& prev = esm_tracks[best_j];
        if (fid > prev.last_frame_id) {
          const float inv_dt = 1.0f / static_cast<float>(fid - prev.last_frame_id);
          for (int k = 0; k < 4; ++k) {
            st.corner_vel[k][0] = (d.corners[k][0] - prev.corners[k][0]) * inv_dt;
            st.corner_vel[k][1] = (d.corners[k][1] - prev.corners[k][1]) * inv_dt;
          }
          st.has_velocity = true;
        } else {
          st.corner_vel = prev.corner_vel;
          st.has_velocity = prev.has_velocity;
        }
      }

      next_tracks.push_back(st);
    }

    esm_tracks = std::move(next_tracks);
    esm_last_full_w = full_w;
    esm_last_full_h = full_h;
    if (!was_esm) {
      esm_frames_since_refresh = esm_tracks.empty() ? 0u : 1u;
    }
  }

  void update_temporal_hints_from_result(const DetectionResult& res,
                                         uint32_t tiles_x,
                                         uint32_t tiles_y) {
    if (config.roi.mode != RoiMode::TemporalTracking) return;
    std::lock_guard<std::mutex> lock(temporal_mutex);
    last_temporal_hints.clear();
    if (res.detections.empty()) return;

    const float inv_dec = 1.0f / config.quad_decimate;
    const float inv_tile = 1.0f / static_cast<float>(config.roi.tile_size);
    const int margin = static_cast<int>(config.roi.temporal_margin_tiles);

    for (const auto& d : res.detections) {
      float min_x = d.corners[0][0], max_x = d.corners[0][0];
      float min_y = d.corners[0][1], max_y = d.corners[0][1];
      for (int k = 1; k < 4; ++k) {
        min_x = std::min(min_x, d.corners[k][0]);
        max_x = std::max(max_x, d.corners[k][0]);
        min_y = std::min(min_y, d.corners[k][1]);
        max_y = std::max(max_y, d.corners[k][1]);
      }
      int tx0 = static_cast<int>(std::floor(min_x * inv_dec * inv_tile)) - margin;
      int ty0 = static_cast<int>(std::floor(min_y * inv_dec * inv_tile)) - margin;
      int tx1 = static_cast<int>(std::floor(max_x * inv_dec * inv_tile)) + margin;
      int ty1 = static_cast<int>(std::floor(max_y * inv_dec * inv_tile)) + margin;

      GpuRoiHintRect h{};
      h.min_tile_x = static_cast<uint16_t>(std::clamp(tx0, 0, static_cast<int>(tiles_x) - 1));
      h.min_tile_y = static_cast<uint16_t>(std::clamp(ty0, 0, static_cast<int>(tiles_y) - 1));
      h.max_tile_x = static_cast<uint16_t>(std::clamp(tx1, 0, static_cast<int>(tiles_x) - 1));
      h.max_tile_y = static_cast<uint16_t>(std::clamp(ty1, 0, static_cast<int>(tiles_y) - 1));
      last_temporal_hints.push_back(h);
    }
  }

  struct Submission {
    uint64_t frame_id = 0;
    uint32_t slot_idx = 0;
    uint32_t full_w = 0;
    uint32_t full_h = 0;
    uint32_t full_stride = 0;
    uint32_t tiles_x = 0;
    uint32_t tiles_y = 0;
    uint32_t work_w = 0;
    uint32_t work_h = 0;
    bool is_esm_track = false;
    uint32_t expected_esm_tracks = 0;
    double upload_ms = 0.0;
    // Per-stage GPU times of the stages already completed (enable_profiling only).
    bool profiled = false;
    StageTimings stage_timings{};
    std::chrono::steady_clock::time_point submit_wall_time;
    id<MTLCommandBuffer> cmd_buf = nil;
    // Keep input buffer alive until GPU finishes (for zero-copy SharedImageBuffer / NoCopy)
    id<MTLBuffer> retained_input = nil;
  };

  GpuFrameParams build_frame_params(const detail::GpuFrameSlot& slot,
                                    uint32_t full_w,
                                    uint32_t full_h,
                                    uint32_t full_stride,
                                    uint32_t work_w,
                                    uint32_t work_h,
                                    uint32_t work_stride,
                                    uint32_t tiles_x,
                                    uint32_t tiles_y,
                                    uint32_t effective_roi_mode,
                                    uint32_t num_hints,
                                    uint64_t fid,
                                    const CameraIntrinsics& cam) const {
    GpuFrameParams params{};
    params.full_width = full_w;
    params.full_height = full_h;
    params.full_stride = full_stride;
    params.frame_index = static_cast<uint32_t>(fid);
    params.work_width = work_w;
    params.work_height = work_h;
    params.tiles_x = tiles_x;
    params.tiles_y = tiles_y;
    params.quad_decimate = config.quad_decimate;
    params.quad_sigma = config.quad_sigma;
    params.decode_sharpening = config.decode_sharpening;
    params.cos_critical_rad = std::cos(config.critical_rad);
    params.max_line_fit_mse = config.max_line_fit_mse;
    params.min_side_length = config.min_side_length;
    params.min_decision_margin = config.min_decision_margin;
    params.roi_min_edge_energy = config.roi.min_edge_energy;
    params.roi_min_ortho_ratio = config.roi.min_ortho_ratio;
    params.roi_mode = effective_roi_mode;
    params.roi_tile_size = config.roi.tile_size;
    params.roi_min_contrast = config.roi.min_contrast;
    params.roi_halo_tiles = config.roi.halo_tiles;
    params.min_white_black_diff = config.min_white_black_diff;
    params.min_cluster_pixels = config.min_cluster_pixels;
    params.max_cluster_pixels = std::min(slot.max_edge_points, 2u * (work_w + work_h));
    params.max_nmaxima = config.max_nmaxima;
    params.max_hamming = config.max_hamming;
    params.refine_edges = config.refine_edges ? 1u : 0u;
    params.num_families = family_buffers.num_families;
    params.max_blobs = slot.max_blobs;
    params.max_edge_points = slot.max_edge_points;
    params.max_clusters = slot.max_clusters;
    params.max_quads = slot.max_quads;
    params.max_detections = slot.max_detections;
    params.num_roi_hints = num_hints;
    params.work_stride = work_stride;
    params.allow_contiguous_3bit = config.allow_contiguous_3bit ? 1u : 0u;
    params.distortion_model = static_cast<uint32_t>(cam.model);
    params.cam_fx = cam.fx;
    params.cam_fy = cam.fy;
    params.cam_cx = cam.cx;
    params.cam_cy = cam.cy;
    params.cam_k1 = cam.k1;
    params.cam_k2 = cam.k2;
    params.cam_p1 = cam.p1;
    params.cam_p2 = cam.p2;
    params.cam_k3 = cam.k3;
    params.cam_k4 = cam.k4;
    params.cam_k5 = cam.k5;
    params.cam_k6 = cam.k6;
    params.refine_photometric_interior = config.refine_photometric_interior ? 1u : 0u;
    params.photometric_max_iters = config.photometric_max_iters;
    params.esm_max_iters = config.roi.esm_max_iters;
    params.esm_min_ncc = config.roi.esm_min_ncc;
    params.esm_max_corner_shift_px = config.roi.esm_max_corner_shift_px;
    return params;
  }

  GpuSparseParams build_sparse_params(uint32_t full_w,
                                      uint32_t full_h,
                                      const detail::GpuFrameSlot& slot,
                                      uint32_t& out_num_pols,
                                      size_t& out_pyr_bytes,
                                      uint32_t& out_total_tmm) const {
    uint32_t max_wb = 6u;
    uint32_t pol_mask = 0u;
    for (const auto& fam : active_families) {
      max_wb = std::max(max_wb, fam.width_at_border);
      pol_mask |= fam.reversed_border ? 2u : 1u;
    }
    if (pol_mask == 0u) pol_mask = 1u;
    out_num_pols = (pol_mask == 3u) ? 2u : 1u;

    const uint32_t min_tag_px = std::max(8u, config.min_tag_px);
    const uint32_t s0 = std::max(1u, (min_tag_px * 3u) / (4u * max_wb));

    GpuSparseParams sp{};
    sp.base_stride = s0;
    sp.polarity_mask = pol_mask;
    sp.min_tag_px = min_tag_px;
    sp.max_sparse_blobs = slot.max_sparse_blobs;
    sp.max_raw_crops = slot.max_sparse_raw_crops;
    sp.max_sparse_crops = slot.max_sparse_crops;
    sp.base_min_contrast = std::max<uint32_t>(20u, config.roi.min_contrast);

    uint32_t num_levels = 0u;
    size_t pyr_off = 0u;
    uint32_t tmm_off = 0u;
    uint32_t blk_off = 0u;

    uint32_t w = (full_w + s0 - 1u) / s0;
    uint32_t h = (full_h + s0 - 1u) / s0;
    for (uint32_t L = 0u; L < 4u; ++L) {
      if (L > 0u && (w < 16u || h < 16u)) break;
      sp.lvl_w[L] = w;
      sp.lvl_h[L] = h;
      sp.lvl_tile_w[L] = (w + 3u) / 4u;
      sp.lvl_tile_h[L] = (h + 3u) / 4u;
      sp.lvl_blk_w[L] = (w + 31u) / 32u;
      sp.lvl_blk_h[L] = (h + 31u) / 32u;
      sp.lvl_pyr_off[L] = static_cast<uint32_t>(pyr_off);
      sp.lvl_tmm_off[L] = tmm_off;
      sp.lvl_blk_off[L] = blk_off;

      // When s0 == 1, L0 reads full_gray directly (0 bytes in sparse_pyr!).
      if (!(L == 0u && s0 == 1u)) {
        pyr_off += static_cast<size_t>(w) * static_cast<size_t>(h);
        pyr_off = (pyr_off + 15u) & ~size_t(15u);
      }
      tmm_off += sp.lvl_tile_w[L] * sp.lvl_tile_h[L];
      blk_off += sp.lvl_blk_w[L] * sp.lvl_blk_h[L];
      num_levels = L + 1u;

      w = (w + 1u) / 2u;
      h = (h + 1u) / 2u;
    }

    sp.num_levels = std::max(1u, num_levels);
    sp.total_blocks_per_pol = blk_off;
    sp.region_w = sp.lvl_blk_w[0];
    sp.region_h = sp.lvl_blk_h[0];
    out_pyr_bytes = pyr_off;
    out_total_tmm = tmm_off;
    return sp;
  }

  GpuFrameParams build_sparse_frame_params(const detail::GpuFrameSlot& slot,
                                           const GpuSparseParams& sp,
                                           uint32_t full_w,
                                           uint32_t full_h,
                                           uint32_t full_stride,
                                           uint64_t fid,
                                           const CameraIntrinsics& cam) const {
    GpuFrameParams params = build_frame_params(
        slot, full_w, full_h, full_stride, full_w, full_h, full_stride,
        sp.lvl_tile_w[0], sp.lvl_tile_h[0], GPU_APRILTAG_ROI_MODE_AUTO_TILE, 0u, fid, cam);
    params.quad_decimate = 1.0f;
    params.max_cluster_pixels = 1024u;
    params.max_blobs = slot.max_sparse_blobs;
    params.max_edge_points = 0u;
    params.max_clusters = 0u;
    params.max_quads = slot.max_sparse_crops;
    return params;
  }

  Submission submit_frame_sparse(id<MTLBuffer> full_gray_buf,
                                 uint32_t full_w,
                                 uint32_t full_h,
                                 uint32_t full_stride,
                                 uint32_t slot_idx,
                                 double upload_ms,
                                 uint64_t fid) {
    require_pipeline_ready();

    auto& slot = get_slot(slot_idx);
    uint32_t num_pols = 1u;
    size_t pyr_bytes = 0u;
    uint32_t total_tmm = 0u;
    const GpuSparseParams sp = build_sparse_params(full_w, full_h, slot, num_pols, pyr_bytes, total_tmm);
    slot.ensure_sparse_capacity(ctx.device(), sp, num_pols, pyr_bytes, total_tmm);

    const GpuFrameParams params =
        build_sparse_frame_params(slot, sp, full_w, full_h, full_stride, fid, config.camera);

    const auto wall_start = std::chrono::steady_clock::now();

    // Zero shared counters directly on CPU (slot is exclusively owned until GPU completes):
    // eliminates the entire MTLBlitCommandEncoder switch!
    std::memset(slot.counters.contents, 0, sizeof(GpuPipelineCounters));

    id<MTLCommandBuffer> cb = [ctx.queue() commandBufferWithUnretainedReferences];
    if (!cb) cb = [ctx.queue() commandBuffer];
    cb.label = @"gpu_apriltags_sparse_frame";

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    enc.label = @"apriltag_sparse_megakernel";

    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

    const bool profiling = config.enable_profiling;
    StageTimings stage_timings{};
    auto end_stage = [&](double StageTimings::* field) {
      if (!profiling) return;
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status == MTLCommandBufferStatusError) {
        std::string msg = cb.error ? std::string(cb.error.localizedDescription.UTF8String)
                                   : "unknown Metal execution error";
        throw std::runtime_error("Metal command buffer failed: " + msg);
      }
      if (cb.GPUEndTime > cb.GPUStartTime) {
        stage_timings.*field += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
      }
      cb = [ctx.queue() commandBuffer];
      cb.label = @"gpu_apriltags_sparse_stage";
      enc = [cb computeCommandEncoder];
    };

    constexpr NSUInteger kOffCrops = offsetof(GpuIndirectArgTable, crops_tg);
    constexpr NSUInteger kOffPhotometric = offsetof(GpuIndirectArgTable, photometric_tg);

    // Dispatch 1 (S1): Sparse multi-scale pyramid L0..L3 + regional noise + 4x4 tile min/max
    [enc setComputePipelineState:pso.sparse_pyr];
    [enc setBytes:&params length:sizeof(params) atIndex:0];
    [enc setBytes:&sp length:sizeof(sp) atIndex:1];
    [enc setBuffer:full_gray_buf offset:0 atIndex:2];
    [enc setBuffer:slot.sparse_pyr offset:0 atIndex:3];
    [enc setBuffer:slot.sparse_tile_mm offset:0 atIndex:4];
    [enc setBuffer:slot.sparse_region_noise offset:0 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(sp.lvl_blk_w[0], sp.lvl_blk_h[0], 1)
        threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    barrier();
    end_stage(&StageTimings::roi_prefilter_ms);

    // Dispatch 2 (S2a): HA4 warp-run-length CCL per 32x32 block across L0..L3
    [enc setComputePipelineState:pso.sparse_ccl];
    [enc setBytes:&params length:sizeof(params) atIndex:0];
    [enc setBytes:&sp length:sizeof(sp) atIndex:1];
    [enc setBuffer:full_gray_buf offset:0 atIndex:2];
    [enc setBuffer:slot.sparse_pyr offset:0 atIndex:3];
    [enc setBuffer:slot.sparse_tile_mm offset:0 atIndex:4];
    [enc setBuffer:slot.sparse_region_noise offset:0 atIndex:5];
    [enc setBuffer:slot.sparse_block_active offset:0 atIndex:6];
    [enc setBuffer:slot.sparse_border_blocks offset:0 atIndex:7];
    [enc setBuffer:slot.sparse_border_ids offset:0 atIndex:8];
    [enc setBuffer:slot.sparse_blobs offset:0 atIndex:9];
    [enc setBuffer:slot.sparse_raw_crops offset:0 atIndex:10];
    [enc setBuffer:slot.counters offset:0 atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(sp.total_blocks_per_pol, 1, num_pols)
        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    barrier();
    end_stage(&StageTimings::threshold_ms);

    // Dispatch 3 (S2b): Seam stitching + bbox merge + cross-scale dedup + crops_tg indirect args
    [enc setComputePipelineState:pso.sparse_stitch];
    [enc setBytes:&params length:sizeof(params) atIndex:0];
    [enc setBytes:&sp length:sizeof(sp) atIndex:1];
    [enc setBuffer:slot.sparse_block_active offset:0 atIndex:2];
    [enc setBuffer:slot.sparse_border_blocks offset:0 atIndex:3];
    [enc setBuffer:slot.sparse_border_ids offset:0 atIndex:4];
    [enc setBuffer:slot.sparse_blobs offset:0 atIndex:5];
    [enc setBuffer:slot.sparse_raw_crops offset:0 atIndex:6];
    [enc setBuffer:slot.sparse_crops offset:0 atIndex:7];
    [enc setBuffer:slot.counters offset:0 atIndex:8];
    [enc setBuffer:slot.indirect_args offset:0 atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    barrier();
    end_stage(&StageTimings::ccl_ms);

    // Dispatch 4 (S3): <= 16 KB SRAM crop quad-fit + full-res Stage 5 refine + Stage 6 decode (MTLMathModeSafe)
    [enc setComputePipelineState:pso.sram_crop];
    [enc setBytes:&params length:sizeof(params) atIndex:0];
    [enc setBuffer:full_gray_buf offset:0 atIndex:1];
    [enc setBuffer:slot.sparse_crops offset:0 atIndex:2];
    [enc setBuffer:family_buffers.family_descs offset:0 atIndex:3];
    [enc setBuffer:family_buffers.family_codes offset:0 atIndex:4];
    [enc setBuffer:slot.detections offset:0 atIndex:5];
    [enc setBuffer:slot.counters offset:0 atIndex:6];
    [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                           indirectBufferOffset:kOffCrops
                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    barrier();
    end_stage(&StageTimings::refine_edges_ms);

    // Dispatch 5 (S4): GPU NMS deduplication + photometric_tg indirect args (1 TG of 64 threads)
    [enc setComputePipelineState:pso.nms];
    [enc setBytes:&params length:sizeof(params) atIndex:0];
    [enc setBuffer:slot.detections offset:0 atIndex:1];
    [enc setBuffer:slot.counters offset:0 atIndex:2];
    [enc setBuffer:slot.indirect_args offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    // Optional Stage 6.5: Single-CB Direct Interior-Edge Photometric Refinement
    if (config.refine_photometric_interior) {
      barrier();
      end_stage(&StageTimings::decode_and_nms_ms);
      [enc setComputePipelineState:pso.photometric];
      [enc setBytes:&params length:sizeof(params) atIndex:0];
      [enc setBuffer:full_gray_buf offset:0 atIndex:1];
      [enc setBuffer:family_buffers.family_descs offset:0 atIndex:2];
      [enc setBuffer:family_buffers.family_codes offset:0 atIndex:3];
      [enc setBuffer:slot.detections offset:0 atIndex:4];
      [enc setBuffer:slot.counters offset:0 atIndex:5];
      [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                             indirectBufferOffset:kOffPhotometric
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    [enc endEncoding];
    [cb commit];

    Submission sub{};
    sub.frame_id = fid;
    sub.slot_idx = slot_idx;
    sub.full_w = full_w;
    sub.full_h = full_h;
    sub.full_stride = full_stride;
    sub.tiles_x = sp.lvl_tile_w[0];
    sub.tiles_y = sp.lvl_tile_h[0];
    sub.work_w = full_w;
    sub.work_h = full_h;
    sub.profiled = profiling;
    sub.stage_timings = stage_timings;
    sub.upload_ms = upload_ms;
    sub.submit_wall_time = wall_start;
    sub.cmd_buf = cb;
    sub.retained_input = full_gray_buf;
    return sub;
  }

  Submission submit_frame(id<MTLBuffer> full_gray_buf,
                          uint32_t full_w,
                          uint32_t full_h,
                          uint32_t full_stride,
                          uint32_t slot_idx,
                          double upload_ms,
                          std::span<const RoiRect> external_rois,
                          bool force_full = false,
                          uint64_t override_fid = UINT64_MAX) {
    require_pipeline_ready();

    auto& slot = get_slot(slot_idx);
    const uint32_t work_w = std::max(1u, static_cast<uint32_t>(std::floor(full_w / config.quad_decimate)));
    const uint32_t work_h = std::max(1u, static_cast<uint32_t>(std::floor(full_h / config.quad_decimate)));
    const uint32_t ts = config.roi.tile_size;
    const uint32_t tiles_x = (work_w + ts - 1u) / ts;
    const uint32_t tiles_y = (work_h + ts - 1u) / ts;
    const uint32_t total_tiles = tiles_x * tiles_y;
    const uint64_t fid =
        (override_fid != UINT64_MAX) ? override_fid : next_frame_id.fetch_add(1u, std::memory_order_relaxed);

    // Fast 1-kernel Direct ESM Tracking path (composes with BOTH DenseAprilTag3 and SparseMegakernel keyframes!)
    if (!force_full && config.roi.mode == RoiMode::DirectEsmTracking &&
        external_rois.empty() && !config.capture_debug_buffers) {
      if (!slot.esm_inputs || !slot.detections || !slot.counters) {
        if (config.pipeline_mode == PipelineMode::SparseMegakernel) {
          uint32_t num_pols = 1u;
          size_t pyr_bytes = 0u;
          uint32_t total_tmm = 0u;
          const GpuSparseParams sp = build_sparse_params(full_w, full_h, slot, num_pols, pyr_bytes, total_tmm);
          slot.ensure_sparse_capacity(ctx.device(), sp, num_pols, pyr_bytes, total_tmm);
        } else {
          slot.ensure_capacity(ctx.device(), full_w, full_h, work_w, work_h, ts);
        }
      }
      const uint32_t num_tracks = try_prepare_esm_tracks(slot, fid, full_w, full_h);
      if (num_tracks > 0u) {
        const GpuFrameParams params = build_frame_params(
            slot, full_w, full_h, full_stride, work_w, work_h, full_stride,
            tiles_x, tiles_y, GPU_APRILTAG_ROI_MODE_DIRECT_ESM, 0u, fid, config.camera);

        const auto wall_start = std::chrono::steady_clock::now();
        std::memset(slot.counters.contents, 0, sizeof(GpuPipelineCounters));

        id<MTLCommandBuffer> cb = [ctx.queue() commandBufferWithUnretainedReferences];
        if (!cb) cb = [ctx.queue() commandBuffer];
        cb.label = @"gpu_apriltags_esm_track";
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        enc.label = @"esm_track_1kernel";
        id<MTLComputePipelineState> esm_pso =
            (config.camera.model == DistortionModel::None)
                ? (pso.esm_track_pinhole ? pso.esm_track_pinhole : ctx.require_pso(detail::KernelNames::kEsmTrackTagsPinhole))
                : (pso.esm_track ? pso.esm_track : ctx.require_pso(detail::KernelNames::kEsmTrackTags));
        [enc setComputePipelineState:esm_pso];
        [enc setBytes:&params length:sizeof(params) atIndex:0];
        [enc setBuffer:full_gray_buf offset:0 atIndex:1];
        [enc setBuffer:slot.esm_inputs offset:0 atIndex:2];
        [enc setBuffer:family_buffers.family_descs offset:0 atIndex:3];
        [enc setBuffer:slot.detections offset:0 atIndex:4];
        [enc setBuffer:slot.counters offset:0 atIndex:5];
        [enc setBytes:&num_tracks length:sizeof(num_tracks) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(num_tracks, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];

        Submission sub{};
        sub.frame_id = fid;
        sub.slot_idx = slot_idx;
        sub.full_w = full_w;
        sub.full_h = full_h;
        sub.full_stride = full_stride;
        sub.tiles_x = tiles_x;
        sub.tiles_y = tiles_y;
        sub.work_w = work_w;
        sub.work_h = work_h;
        sub.is_esm_track = true;
        sub.expected_esm_tracks = num_tracks;
        sub.upload_ms = upload_ms;
        sub.submit_wall_time = wall_start;
        sub.cmd_buf = cb;
        sub.retained_input = full_gray_buf;
        return sub;
      }
    }

    if (config.pipeline_mode == PipelineMode::SparseMegakernel && external_rois.empty() &&
        !config.capture_debug_buffers) {
      return submit_frame_sparse(full_gray_buf, full_w, full_h, full_stride, slot_idx, upload_ms, fid);
    }

    slot.ensure_capacity(ctx.device(), full_w, full_h, work_w, work_h, ts);

    uint32_t effective_roi_mode = 0;
    const uint32_t num_hints = build_roi_hints(slot, full_w, full_h, tiles_x, tiles_y, external_rois, effective_roi_mode);

    const bool need_work_copy = (config.quad_decimate > 1.0f) || (config.quad_sigma != 0.0f);
    const uint32_t work_stride = need_work_copy ? work_w : full_stride;

    const GpuFrameParams params = build_frame_params(
        slot, full_w, full_h, full_stride, work_w, work_h, work_stride,
        tiles_x, tiles_y, effective_roi_mode, num_hints, fid, config.camera);

    const auto wall_start = std::chrono::steady_clock::now();

    id<MTLCommandBuffer> cb = [ctx.queue() commandBuffer];
    cb.label = @"gpu_apriltags_frame";

    // -----------------------------------------------------------------------
    // Pre-Stage Blit Clear (zeros counters & indirect args ONLY on fast path;
    // tile_mask gating eliminates full-frame thresh_img/uf_parent clears unless
    // capture_debug_buffers needs clean inactive-tile visualization readback).
    // -----------------------------------------------------------------------
    {
      id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
      blit.label = @"pre_stage_clear";
      [blit fillBuffer:slot.counters range:NSMakeRange(0, sizeof(GpuPipelineCounters)) value:0];
      [blit fillBuffer:slot.indirect_args range:NSMakeRange(0, sizeof(GpuIndirectArgTable)) value:0];
      if (config.capture_debug_buffers) {
        const size_t work_px = static_cast<size_t>(work_w) * static_cast<size_t>(work_h);
        [blit fillBuffer:slot.thresh_img range:NSMakeRange(0, work_px) value:127];
        [blit fillBuffer:slot.uf_parent range:NSMakeRange(0, work_px * sizeof(uint32_t)) value:0xFF];
      }
      [blit endEncoding];
    }

    // -----------------------------------------------------------------------
    // Single Compute Command Encoder for Stages 0–7 (zero CPU roundtrips)
    // -----------------------------------------------------------------------
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    enc.label = @"apriltag_pipeline_0_to_7";

    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

    // Profiling mode: close the command buffer at each stage boundary, wait for
    // it, and record its GPU execution time. Normal mode keeps one command buffer.
    const bool profiling = config.enable_profiling;
    StageTimings stage_timings{};
    auto end_stage = [&](double StageTimings::* field) {
      if (!profiling) return;
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status == MTLCommandBufferStatusError) {
        std::string msg = cb.error ? std::string(cb.error.localizedDescription.UTF8String)
                                   : "unknown Metal execution error";
        throw std::runtime_error("Metal command buffer failed: " + msg);
      }
      if (cb.GPUEndTime > cb.GPUStartTime) {
        stage_timings.*field += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
      }
      cb = [ctx.queue() commandBuffer];
      cb.label = @"gpu_apriltags_frame_stage";
      enc = [cb computeCommandEncoder];
    };

    // Stage 0a: Optional decimate / blur (or unsharp mask if quad_sigma < 0).
    // Padded full_stride is read directly by Stage 0/1/5/6 with zero repack copy.
    id<MTLBuffer> work_gray_buf = full_gray_buf;
    if (need_work_copy) {
      [enc setComputePipelineState:ctx.require_pso(detail::KernelNames::kDecimateAndBlur)];
      [enc setBytes:&params length:sizeof(params) atIndex:0];
      [enc setBuffer:full_gray_buf offset:0 atIndex:1];
      [enc setBuffer:slot.work_gray offset:0 atIndex:2];
      [enc dispatchThreads:MTLSizeMake(work_w, work_h, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
      barrier();
      work_gray_buf = slot.work_gray;
    }

    // Stage 0b: Feasible-region tile scorer (Normalized Multi-Scale Macro Structure Tensor)
    if (effective_roi_mode == GPU_APRILTAG_ROI_MODE_AUTO_TILE) {
      const bool use_pyr2x = (config.quad_decimate <= 1.0f) && (work_w >= 1280u) &&
                             ((work_w % 4u) == 0u) && ((work_h % 4u) == 0u) && ((work_stride % 4u) == 0u);
      if (use_pyr2x) {
        [enc setComputePipelineState:ctx.require_pso(detail::KernelNames::kRoiPyr2xDownsample)];
        [enc setBytes:&params length:sizeof(params) atIndex:0];
        [enc setBuffer:work_gray_buf offset:0 atIndex:1];
        [enc setBuffer:slot.roi_half_gray offset:0 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(work_w / 4u, work_h / 4u, 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        barrier();

        [enc setComputePipelineState:ctx.require_pso(detail::KernelNames::kRoiScoreTilesPyr2x)];
        [enc setBytes:&params length:sizeof(params) atIndex:0];
        [enc setBuffer:slot.roi_half_gray offset:0 atIndex:1];
        [enc setBuffer:slot.tile_mask_raw offset:0 atIndex:2];
        [enc setBuffer:slot.roi_tensor_a offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(tiles_x, tiles_y, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        barrier();
      } else {
        [enc setComputePipelineState:ctx.require_pso(detail::KernelNames::kRoiScoreTiles)];
        [enc setBytes:&params length:sizeof(params) atIndex:0];
        [enc setBuffer:work_gray_buf offset:0 atIndex:1];
        [enc setBuffer:slot.tile_mask_raw offset:0 atIndex:2];
        [enc setBuffer:slot.roi_tensor_a offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(tiles_x, tiles_y, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        barrier();
      }

      [enc setComputePipelineState:ctx.require_pso(detail::KernelNames::kRoiTensorPoolH)];
      [enc setBytes:&params length:sizeof(params) atIndex:0];
      [enc setBuffer:slot.roi_tensor_a offset:0 atIndex:1];
      [enc setBuffer:slot.roi_tensor_b offset:0 atIndex:2];
      [enc dispatchThreads:MTLSizeMake(tiles_x, tiles_y, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
      barrier();

      [enc setComputePipelineState:ctx.require_pso(detail::KernelNames::kRoiTensorPoolVGate)];
      [enc setBytes:&params length:sizeof(params) atIndex:0];
      [enc setBuffer:slot.roi_tensor_b offset:0 atIndex:1];
      [enc setBuffer:slot.tile_mask_raw offset:0 atIndex:2];
      [enc dispatchThreads:MTLSizeMake(tiles_x, tiles_y, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
      barrier();
    } else {
      // Disabled, TemporalTracking, or ExternalMask (zero image reads)
      [enc setComputePipelineState:ctx.require_pso(detail::KernelNames::kRoiRasterMask)];
      [enc setBytes:&params length:sizeof(params) atIndex:0];
      [enc setBuffer:slot.roi_hints offset:0 atIndex:1];
      [enc setBuffer:slot.tile_mask_raw offset:0 atIndex:2];
      [enc dispatchThreads:MTLSizeMake(tiles_x, tiles_y, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
      barrier();
    }

    // Stage 0c: Halo dilation & SIMD compaction
    [enc setComputePipelineState:ctx.require_pso(detail::KernelNames::kRoiDilateAndCompact)];
    [enc setBytes:&params length:sizeof(params) atIndex:0];
    [enc setBuffer:slot.tile_mask_raw offset:0 atIndex:1];
    [enc setBuffer:slot.tile_mask offset:0 atIndex:2];
    [enc setBuffer:slot.active_tile_list offset:0 atIndex:3];
    [enc setBuffer:slot.counters offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((total_tiles + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    barrier();

    // Stage 0d: Write active_tiles_tg indirect args (offset 0)
    [enc setComputePipelineState:ctx.require_pso(detail::KernelNames::kRoiWriteIndirectArgs)];
    [enc setBytes:&params length:sizeof(params) atIndex:0];
    [enc setBuffer:slot.counters offset:0 atIndex:1];
    [enc setBuffer:slot.indirect_args offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    barrier();
    end_stage(&StageTimings::roi_prefilter_ms);

    constexpr NSUInteger kOffActiveTiles = offsetof(GpuIndirectArgTable, active_tiles_tg);
    constexpr NSUInteger kOffEdgeSort = offsetof(GpuIndirectArgTable, edge_sort_tg);
    constexpr NSUInteger kOffEdgeScanB = offsetof(GpuIndirectArgTable, edge_scan_b_tg);
    constexpr NSUInteger kOffEdgeScanT = offsetof(GpuIndirectArgTable, edge_scan_t_tg);
    constexpr NSUInteger kOffEdgeSortHi = offsetof(GpuIndirectArgTable, edge_sort_hi_tg);
    constexpr NSUInteger kOffEdgeScanHiB = offsetof(GpuIndirectArgTable, edge_scan_hi_b_tg);
    constexpr NSUInteger kOffEdgeScanHiT = offsetof(GpuIndirectArgTable, edge_scan_hi_t_tg);
    constexpr NSUInteger kOffClusters = offsetof(GpuIndirectArgTable, clusters_tg);
    constexpr NSUInteger kOffQuads = offsetof(GpuIndirectArgTable, quads_tg);
    constexpr NSUInteger kOffNms = offsetof(GpuIndirectArgTable, nms_tg);
    constexpr NSUInteger kOffPhotometric = offsetof(GpuIndirectArgTable, photometric_tg);

    // Stage 1 + 2a (Fused): 16x16 adaptive threshold + tile-local SRAM Union-Find
    [enc setComputePipelineState:ctx.require_pso(detail::KernelNames::kThresholdAndCclTileLocalUf)];
    [enc setBytes:&params length:sizeof(params) atIndex:0];
    [enc setBuffer:work_gray_buf offset:0 atIndex:1];
    [enc setBuffer:slot.active_tile_list offset:0 atIndex:2];
    [enc setBuffer:slot.thresh_img offset:0 atIndex:3];
    [enc setBuffer:slot.uf_parent offset:0 atIndex:4];
    [enc setBuffer:slot.uf_size offset:0 atIndex:5];
    [enc setBuffer:slot.root_to_blob offset:0 atIndex:6];
    [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                           indirectBufferOffset:kOffActiveTiles
                          threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    barrier();
    end_stage(&StageTimings::threshold_ms);

    // Stage 2b: Tile-seam atomic_min stitch (tile_mask gated)
    [enc setComputePipelineState:ctx.require_pso(detail::KernelNames::kCclSeamStitch)];
    [enc setBytes:&params length:sizeof(params) atIndex:0];
    [enc setBuffer:slot.thresh_img offset:0 atIndex:1];
    [enc setBuffer:slot.active_tile_list offset:0 atIndex:2];
    [enc setBuffer:slot.uf_parent offset:0 atIndex:3];
    [enc setBuffer:slot.tile_mask offset:0 atIndex:4];
    [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                           indirectBufferOffset:kOffActiveTiles
                          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    barrier();

    // Stage 2c: Path compression & SIMD-coalesced root counting
    [enc setComputePipelineState:ctx.require_pso(detail::KernelNames::kCclFlattenAndCount)];
    [enc setBytes:&params length:sizeof(params) atIndex:0];
    [enc setBuffer:slot.active_tile_list offset:0 atIndex:1];
    [enc setBuffer:slot.uf_parent offset:0 atIndex:2];
    [enc setBuffer:slot.uf_size offset:0 atIndex:3];
    [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                           indirectBufferOffset:kOffActiveTiles
                          threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    barrier();

    // Stage 2d: Blob filtering & dense 16-bit ID compaction
    [enc setComputePipelineState:ctx.require_pso(detail::KernelNames::kCclCompactBlobs)];
    [enc setBytes:&params length:sizeof(params) atIndex:0];
    [enc setBuffer:slot.active_tile_list offset:0 atIndex:1];
    [enc setBuffer:slot.uf_parent offset:0 atIndex:2];
    [enc setBuffer:slot.uf_size offset:0 atIndex:3];
    [enc setBuffer:slot.root_to_blob offset:0 atIndex:4];
    [enc setBuffer:slot.counters offset:0 atIndex:5];
    [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                           indirectBufferOffset:kOffActiveTiles
                          threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    barrier();
    end_stage(&StageTimings::ccl_ms);

    // Stage 3a: Boundary edge extraction (tile_mask gated)
    [enc setComputePipelineState:ctx.require_pso(detail::KernelNames::kExtractBoundaryEdges)];
    [enc setBytes:&params length:sizeof(params) atIndex:0];
    [enc setBuffer:slot.thresh_img offset:0 atIndex:1];
    [enc setBuffer:slot.active_tile_list offset:0 atIndex:2];
    [enc setBuffer:slot.uf_parent offset:0 atIndex:3];
    [enc setBuffer:slot.root_to_blob offset:0 atIndex:4];
    [enc setBuffer:slot.edge_points offset:0 atIndex:5];
    [enc setBuffer:slot.sort_keys_a offset:0 atIndex:6];
    [enc setBuffer:slot.sort_vals_a offset:0 atIndex:7];
    [enc setBuffer:slot.counters offset:0 atIndex:8];
    [enc setBuffer:slot.tile_mask offset:0 atIndex:9];
    [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                           indirectBufferOffset:kOffActiveTiles
                          threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    barrier();

    // Stage 3b-0: Write adaptive edge_sort indirect args
    [enc setComputePipelineState:ctx.require_pso(detail::KernelNames::kWriteEdgeSortIndirectArgs)];
    [enc setBytes:&params length:sizeof(params) atIndex:0];
    [enc setBuffer:slot.counters offset:0 atIndex:1];
    [enc setBuffer:slot.indirect_args offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    barrier();

    // Stage 3b: Adaptive 8-bit GPU Radix Sort (shifts 0, 16, 8, 24).
    // Passes 0 & 1 sort the low bytes of bmax & bmin (ping-pong a->b->a).
    // Passes 2 & 3 sort the high bytes of bmax & bmin and launch 0 TGs whenever valid_blob_count <= 255!
    id<MTLComputePipelineState> pso_hist = ctx.require_pso(detail::KernelNames::kRadixSortHistogram);
    id<MTLComputePipelineState> pso_scan_b = ctx.require_pso(detail::KernelNames::kRadixSortScanBuckets);
    id<MTLComputePipelineState> pso_scan_t = ctx.require_pso(detail::KernelNames::kRadixSortScanTotals);
    id<MTLComputePipelineState> pso_scat = ctx.require_pso(detail::KernelNames::kRadixSortScatter);

    constexpr uint32_t kPassShifts[4] = {0u, 16u, 8u, 24u};
    for (uint32_t pass = 0u; pass < 4u; ++pass) {
      const uint32_t shift = kPassShifts[pass];
      const bool even = (pass % 2u) == 0u;
      const bool is_hi_pass = (pass >= 2u);
      const NSUInteger off_blocks = is_hi_pass ? kOffEdgeSortHi : kOffEdgeSort;
      const NSUInteger off_scan_b = is_hi_pass ? kOffEdgeScanHiB : kOffEdgeScanB;
      const NSUInteger off_scan_t = is_hi_pass ? kOffEdgeScanHiT : kOffEdgeScanT;
      id<MTLBuffer> keys_in = even ? slot.sort_keys_a : slot.sort_keys_b;
      id<MTLBuffer> vals_in = even ? slot.sort_vals_a : slot.sort_vals_b;
      id<MTLBuffer> keys_out = even ? slot.sort_keys_b : slot.sort_keys_a;
      id<MTLBuffer> vals_out = even ? slot.sort_vals_b : slot.sort_vals_a;

      [enc setComputePipelineState:pso_hist];
      [enc setBytes:&params length:sizeof(params) atIndex:0];
      [enc setBytes:&shift length:sizeof(shift) atIndex:1];
      [enc setBuffer:slot.counters offset:0 atIndex:2];
      [enc setBuffer:keys_in offset:0 atIndex:3];
      [enc setBuffer:slot.radix_hist offset:0 atIndex:4];
      [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                             indirectBufferOffset:off_blocks
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      barrier();

      [enc setComputePipelineState:pso_scan_b];
      [enc setBytes:&params length:sizeof(params) atIndex:0];
      [enc setBuffer:slot.counters offset:0 atIndex:1];
      [enc setBuffer:slot.radix_hist offset:0 atIndex:2];
      [enc setBuffer:slot.radix_bucket_totals offset:0 atIndex:3];
      [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                             indirectBufferOffset:off_scan_b
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      barrier();

      [enc setComputePipelineState:pso_scan_t];
      [enc setBytes:&params length:sizeof(params) atIndex:0];
      [enc setBuffer:slot.counters offset:0 atIndex:1];
      [enc setBuffer:slot.radix_bucket_totals offset:0 atIndex:2];
      [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                             indirectBufferOffset:off_scan_t
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      barrier();

      [enc setComputePipelineState:pso_scat];
      [enc setBytes:&params length:sizeof(params) atIndex:0];
      [enc setBytes:&shift length:sizeof(shift) atIndex:1];
      [enc setBuffer:slot.counters offset:0 atIndex:2];
      [enc setBuffer:keys_in offset:0 atIndex:3];
      [enc setBuffer:vals_in offset:0 atIndex:4];
      [enc setBuffer:slot.radix_hist offset:0 atIndex:5];
      [enc setBuffer:slot.radix_bucket_totals offset:0 atIndex:6];
      [enc setBuffer:keys_out offset:0 atIndex:7];
      [enc setBuffer:vals_out offset:0 atIndex:8];
      [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                             indirectBufferOffset:off_blocks
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      barrier();
    }

    // Stage 3c-1..5: Run-length cluster span detection & compaction
    [enc setComputePipelineState:ctx.require_pso(detail::KernelNames::kClusterCountBlockRuns)];
    [enc setBytes:&params length:sizeof(params) atIndex:0];
    [enc setBuffer:slot.counters offset:0 atIndex:1];
    [enc setBuffer:slot.sort_keys_a offset:0 atIndex:2];
    [enc setBuffer:slot.radix_hist offset:0 atIndex:3];
    [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                           indirectBufferOffset:kOffEdgeSort
                          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    barrier();

    [enc setComputePipelineState:ctx.require_pso(detail::KernelNames::kClusterScanBlockRuns)];
    [enc setBytes:&params length:sizeof(params) atIndex:0];
    [enc setBuffer:slot.counters offset:0 atIndex:1];
    [enc setBuffer:slot.radix_hist offset:0 atIndex:2];
    [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                           indirectBufferOffset:kOffEdgeScanT
                          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    barrier();

    [enc setComputePipelineState:ctx.require_pso(detail::KernelNames::kClusterWriteRunBounds)];
    [enc setBytes:&params length:sizeof(params) atIndex:0];
    [enc setBuffer:slot.counters offset:0 atIndex:1];
    [enc setBuffer:slot.sort_keys_a offset:0 atIndex:2];
    [enc setBuffer:slot.radix_hist offset:0 atIndex:3];
    [enc setBuffer:slot.sort_keys_b offset:0 atIndex:4];
    [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                           indirectBufferOffset:kOffEdgeSort
                          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    barrier();

    [enc setComputePipelineState:ctx.require_pso(detail::KernelNames::kClusterFilterAndCompact)];
    [enc setBytes:&params length:sizeof(params) atIndex:0];
    [enc setBuffer:slot.sort_keys_a offset:0 atIndex:1];
    [enc setBuffer:slot.radix_hist offset:0 atIndex:2];
    [enc setBuffer:slot.sort_keys_b offset:0 atIndex:3];
    [enc setBuffer:slot.cluster_spans offset:0 atIndex:4];
    [enc setBuffer:slot.counters offset:0 atIndex:5];
    [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                           indirectBufferOffset:kOffEdgeSort
                          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    barrier();

    [enc setComputePipelineState:ctx.require_pso(detail::KernelNames::kWriteClustersIndirectArgs)];
    [enc setBytes:&params length:sizeof(params) atIndex:0];
    [enc setBuffer:slot.counters offset:0 atIndex:1];
    [enc setBuffer:slot.indirect_args offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    barrier();
    end_stage(&StageTimings::edge_extract_and_sort_ms);

    // Stage 4a: Line fitting & quad extraction (1 TG per valid cluster)
    [enc setComputePipelineState:ctx.require_pso(detail::KernelNames::kFitQuadsPerCluster)];
    [enc setBytes:&params length:sizeof(params) atIndex:0];
    [enc setBuffer:slot.cluster_spans offset:0 atIndex:1];
    [enc setBuffer:slot.sort_vals_a offset:0 atIndex:2];
    [enc setBuffer:slot.edge_points offset:0 atIndex:3];
    [enc setBuffer:slot.candidate_quads offset:0 atIndex:4];
    [enc setBuffer:slot.counters offset:0 atIndex:5];
    [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                           indirectBufferOffset:kOffClusters
                          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    barrier();

    // Stage 4b: Write quads_tg indirect args (offset 48)
    [enc setComputePipelineState:ctx.require_pso(detail::KernelNames::kWriteQuadsIndirectArgs)];
    [enc setBytes:&params length:sizeof(params) atIndex:0];
    [enc setBuffer:slot.counters offset:0 atIndex:1];
    [enc setBuffer:slot.indirect_args offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    barrier();
    end_stage(&StageTimings::quad_fit_ms);

    // Stage 5: Optional full-res subpixel gradient edge refinement
    if (params.refine_edges != 0u) {
      [enc setComputePipelineState:ctx.require_pso(detail::KernelNames::kRefineQuadEdges)];
      [enc setBytes:&params length:sizeof(params) atIndex:0];
      [enc setBuffer:full_gray_buf offset:0 atIndex:1];
      [enc setBuffer:slot.candidate_quads offset:0 atIndex:2];
      [enc setBuffer:slot.counters offset:0 atIndex:3];
      [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                             indirectBufferOffset:kOffQuads
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      barrier();
      end_stage(&StageTimings::refine_edges_ms);
    }

    // Stage 6a: Homography, gray-model bit sampling & parallel Hamming decode
    [enc setComputePipelineState:ctx.require_pso(detail::KernelNames::kDecodeCandidateQuads)];
    [enc setBytes:&params length:sizeof(params) atIndex:0];
    [enc setBuffer:full_gray_buf offset:0 atIndex:1];
    [enc setBuffer:slot.candidate_quads offset:0 atIndex:2];
    [enc setBuffer:family_buffers.family_descs offset:0 atIndex:3];
    [enc setBuffer:family_buffers.family_codes offset:0 atIndex:4];
    [enc setBuffer:slot.detections offset:0 atIndex:5];
    [enc setBuffer:slot.counters offset:0 atIndex:6];
    [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                           indirectBufferOffset:kOffQuads
                          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    barrier();

    // Stage 6b: Write nms_tg indirect args (offset 64)
    [enc setComputePipelineState:ctx.require_pso(detail::KernelNames::kWriteNmsIndirectArgs)];
    [enc setBytes:&params length:sizeof(params) atIndex:0];
    [enc setBuffer:slot.counters offset:0 atIndex:1];
    [enc setBuffer:slot.indirect_args offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    barrier();

    // Stage 7: GPU NMS deduplication (also writes photometric_tg indirect args)
    [enc setComputePipelineState:ctx.require_pso(detail::KernelNames::kNmsDeduplicateDetections)];
    [enc setBytes:&params length:sizeof(params) atIndex:0];
    [enc setBuffer:slot.detections offset:0 atIndex:1];
    [enc setBuffer:slot.counters offset:0 atIndex:2];
    [enc setBuffer:slot.indirect_args offset:0 atIndex:3];
    [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                           indirectBufferOffset:kOffNms
                          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    // Stage 6.5 (optional): Single-CB Direct Interior-Edge Photometric Refinement
    if (params.refine_photometric_interior != 0u) {
      barrier();
      end_stage(&StageTimings::decode_and_nms_ms);
      [enc setComputePipelineState:ctx.require_pso(detail::KernelNames::kPhotometricRefineDetections)];
      [enc setBytes:&params length:sizeof(params) atIndex:0];
      [enc setBuffer:full_gray_buf offset:0 atIndex:1];
      [enc setBuffer:family_buffers.family_descs offset:0 atIndex:2];
      [enc setBuffer:family_buffers.family_codes offset:0 atIndex:3];
      [enc setBuffer:slot.detections offset:0 atIndex:4];
      [enc setBuffer:slot.counters offset:0 atIndex:5];
      [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                             indirectBufferOffset:kOffPhotometric
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    [enc endEncoding];
    [cb commit];

    Submission sub{};
    sub.frame_id = fid;
    sub.slot_idx = slot_idx;
    sub.full_w = full_w;
    sub.full_h = full_h;
    sub.full_stride = full_stride;
    sub.tiles_x = tiles_x;
    sub.tiles_y = tiles_y;
    sub.work_w = work_w;
    sub.work_h = work_h;
    sub.profiled = profiling;
    sub.stage_timings = stage_timings;
    sub.upload_ms = upload_ms;
    sub.submit_wall_time = wall_start;
    sub.cmd_buf = cb;
    sub.retained_input = full_gray_buf;
    return sub;
  }

  // Blit the private intermediate buffers of a finished frame into shared memory
  // and copy them out (capture_debug_buffers only; not on the fast path).
  std::shared_ptr<const DebugCapture> capture_debug(const detail::GpuFrameSlot& slot,
                                                    const Submission& sub,
                                                    const GpuPipelineCounters& c) {
    auto cap = std::make_shared<DebugCapture>();
    cap->work_width = sub.work_w;
    cap->work_height = sub.work_h;
    cap->tiles_x = sub.tiles_x;
    cap->tiles_y = sub.tiles_y;
    cap->tile_size = config.roi.tile_size;

    const size_t work_px = static_cast<size_t>(sub.work_w) * sub.work_h;
    const size_t n_tiles = static_cast<size_t>(sub.tiles_x) * sub.tiles_y;
    const size_t n_edges = std::min(c.edge_point_count, slot.max_edge_points);
    const size_t n_quads = std::min(c.candidate_quad_count, slot.max_quads);

    struct Copy {
      id<MTLBuffer> src;
      size_t bytes;
      id<MTLBuffer> dst;
    };
    std::vector<Copy> copies = {
        {slot.tile_mask, n_tiles, nil},
        {slot.thresh_img, work_px, nil},
        {slot.uf_parent, work_px * sizeof(uint32_t), nil},
        {slot.edge_points, n_edges * sizeof(GpuEdgePoint), nil},
        {slot.candidate_quads, n_quads * sizeof(GpuCandidateQuad), nil},
    };

    id<MTLCommandBuffer> cb = [ctx.queue() commandBuffer];
    cb.label = @"gpu_apriltags_debug_capture";
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    for (auto& cp : copies) {
      if (cp.bytes == 0) continue;
      cp.dst = [ctx.device() newBufferWithLength:cp.bytes options:MTLResourceStorageModeShared];
      if (cp.dst == nil) throw std::runtime_error("debug capture: failed to allocate readback buffer");
      [blit copyFromBuffer:cp.src sourceOffset:0 toBuffer:cp.dst destinationOffset:0 size:cp.bytes];
    }
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    auto bytes_of = [&](size_t i) -> const uint8_t* {
      return copies[i].dst ? static_cast<const uint8_t*>(copies[i].dst.contents) : nullptr;
    };
    if (const uint8_t* p = bytes_of(0)) cap->tile_mask.assign(p, p + n_tiles);
    if (const uint8_t* p = bytes_of(1)) cap->threshold.assign(p, p + work_px);
    if (const uint8_t* p = bytes_of(2)) {
      cap->labels.resize(work_px);
      std::memcpy(cap->labels.data(), p, work_px * sizeof(uint32_t));
    }
    if (const uint8_t* p = bytes_of(3)) {
      const auto* e = reinterpret_cast<const GpuEdgePoint*>(p);
      cap->edge_points.reserve(n_edges);
      for (size_t i = 0; i < n_edges; ++i) {
        cap->edge_points.push_back({0.5f * static_cast<float>(e[i].x2), 0.5f * static_cast<float>(e[i].y2)});
      }
    }
    if (const uint8_t* p = bytes_of(4)) {
      const auto* q = reinterpret_cast<const GpuCandidateQuad*>(p);
      cap->candidate_quads.reserve(n_quads);
      for (size_t i = 0; i < n_quads; ++i) {
        std::array<float, 8> corners{};
        std::memcpy(corners.data(), q[i].corners, sizeof(float) * 8);
        cap->candidate_quads.push_back(corners);
      }
    }
    return cap;
  }

  DetectionResult collect_submission(const Submission& sub) {
    [sub.cmd_buf waitUntilCompleted];
    const auto wall_end = std::chrono::steady_clock::now();

    if (sub.cmd_buf.status == MTLCommandBufferStatusError) {
      std::string msg = sub.cmd_buf.error ? std::string(sub.cmd_buf.error.localizedDescription.UTF8String)
                                          : "unknown Metal execution error";
      throw std::runtime_error("Metal command buffer failed: " + msg);
    }

    const auto& slot = get_slot(sub.slot_idx);
    const auto* c = static_cast<const GpuPipelineCounters*>(slot.counters.contents);
    const auto* gpu_dets = static_cast<const GpuTagDetection*>(slot.detections.contents);

    const double wall_ms_this =
        std::chrono::duration<double, std::milli>(wall_end - sub.submit_wall_time).count();
    const double last_gpu_ms = (sub.cmd_buf.GPUEndTime > sub.cmd_buf.GPUStartTime)
                                   ? (sub.cmd_buf.GPUEndTime - sub.cmd_buf.GPUStartTime) * 1000.0
                                   : 0.0;

    // Automatic full-detection fallback if any tracked tag lost lock in DirectEsmTracking!
    if (sub.is_esm_track && c->final_detection_count < sub.expected_esm_tracks) {
      auto fb_sub = submit_frame(sub.retained_input, sub.full_w, sub.full_h, sub.full_stride,
                                 sub.slot_idx, 0.0, std::span<const RoiRect>{},
                                 /*force_full=*/true, sub.frame_id);
      DetectionResult fb = collect_submission(fb_sub);
      fb.stats.timings.upload_ms = sub.upload_ms;
      fb.stats.timings.total_wall_ms += wall_ms_this + sub.upload_ms;
      fb.stats.timings.total_gpu_ms += last_gpu_ms;
      return fb;
    }

    DetectionResult res{};
    res.stats.total_tiles = c->total_tiles;
    res.stats.active_tiles = c->active_tile_count;
    res.stats.valid_blobs = c->valid_blob_count;
    res.stats.edge_points = c->edge_point_count;
    res.stats.clusters = c->cluster_count;
    res.stats.candidate_quads = c->candidate_quad_count;
    res.stats.raw_detections = c->raw_detection_count;
    res.stats.final_detections = c->final_detection_count;
    res.stats.overflow_flags = c->overflow_flags;
    res.stats.timings.upload_ms = sub.upload_ms;
    res.stats.timings.total_wall_ms = wall_ms_this + sub.upload_ms;

    if (sub.profiled) {
      auto& t = res.stats.timings;
      const StageTimings& st = sub.stage_timings;
      t.roi_prefilter_ms = st.roi_prefilter_ms;
      t.threshold_ms = st.threshold_ms;
      t.ccl_ms = st.ccl_ms;
      t.edge_extract_and_sort_ms = st.edge_extract_and_sort_ms;
      t.quad_fit_ms = st.quad_fit_ms;
      t.refine_edges_ms = st.refine_edges_ms;
      if (config.refine_photometric_interior) {
        t.decode_and_nms_ms = st.decode_and_nms_ms;
        t.photometric_refine_ms = last_gpu_ms;
      } else {
        t.decode_and_nms_ms = last_gpu_ms;
      }
      t.total_gpu_ms = t.roi_prefilter_ms + t.threshold_ms + t.ccl_ms + t.edge_extract_and_sort_ms +
                       t.quad_fit_ms + t.refine_edges_ms + t.decode_and_nms_ms + t.photometric_refine_ms;
    } else if (last_gpu_ms > 0.0) {
      res.stats.timings.total_gpu_ms = last_gpu_ms;
    }

    if (config.capture_debug_buffers && !sub.is_esm_track) {
      res.debug = capture_debug(slot, sub, *c);
    }

    const uint32_t max_count = sub.is_esm_track
                                   ? std::min(sub.expected_esm_tracks, slot.max_detections)
                                   : std::min(c->final_detection_count, slot.max_detections);
    read_detections_from_slot(max_count, gpu_dets, res);
    if (config.roi.mode == RoiMode::DirectEsmTracking) {
      update_esm_tracks_from_result(res, sub.frame_id, sub.full_w, sub.full_h, sub.is_esm_track);
    } else {
      update_temporal_hints_from_result(res, sub.tiles_x, sub.tiles_y);
    }
    return res;
  }

  void read_detections_from_slot(uint32_t count,
                                 const GpuTagDetection* gpu_dets,
                                 DetectionResult& res) const {
    res.detections.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
      const auto& gd = gpu_dets[i];
      if (gd.valid == 0u) continue;
      TagDetection d{};
      d.family = static_cast<TagFamilyId>(gd.family_id);
      d.id = gd.tag_id;
      d.hamming = static_cast<int32_t>(gd.hamming);
      d.rotation = static_cast<int32_t>(gd.rotation);
      d.decision_margin = gd.decision_margin;
      d.center = {gd.center[0], gd.center[1]};
      for (int k = 0; k < 4; ++k) {
        d.corners[k] = {gd.corners[2 * k], gd.corners[2 * k + 1]};
      }
      for (int k = 0; k < 9; ++k) {
        d.homography[k] = gd.homography[k];
      }
      d.has_corner_cov = (gd.cov_valid != 0u);
      if (d.has_corner_cov) {
        for (int k = 0; k < 4; ++k) {
          d.corner_cov[k] = {gd.corner_cov[3 * k + 0], gd.corner_cov[3 * k + 1], gd.corner_cov[3 * k + 2]};
        }
      }
      res.detections.push_back(d);
    }
  }

  struct BatchInputDesc {
    id<MTLBuffer> full_gray_buf = nil;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t stride = 0;
    double upload_ms = 0.0;
    CameraIntrinsics camera{};
  };

  // Single-command-buffer, stage-interleaved concurrent multi-camera execution for SparseMegakernel.
  std::vector<DetectionResult> execute_batch_sparse(const std::vector<BatchInputDesc>& inputs,
                                                    const std::vector<uint32_t>& slot_idxs) {
    require_pipeline_ready();
    const size_t K = inputs.size();
    if (K == 0) return {};

    struct PreparedSparse {
      detail::GpuFrameSlot* slot = nullptr;
      id<MTLBuffer> full_gray_buf = nil;
      GpuSparseParams sp{};
      GpuFrameParams params{};
      uint32_t num_pols = 1u;
      double upload_ms = 0.0;
    };

    std::vector<PreparedSparse> prep(K);
    for (size_t k = 0; k < K; ++k) {
      auto& p = prep[k];
      p.slot = &get_slot(slot_idxs[k]);
      p.full_gray_buf = inputs[k].full_gray_buf;
      p.upload_ms = inputs[k].upload_ms;

      size_t pyr_bytes = 0u;
      uint32_t total_tmm = 0u;
      p.sp = build_sparse_params(inputs[k].width, inputs[k].height, *p.slot, p.num_pols, pyr_bytes, total_tmm);
      p.slot->ensure_sparse_capacity(ctx.device(), p.sp, p.num_pols, pyr_bytes, total_tmm);
      const uint64_t fid = next_frame_id.fetch_add(1u, std::memory_order_relaxed);
      p.params = build_sparse_frame_params(
          *p.slot, p.sp, inputs[k].width, inputs[k].height, inputs[k].stride, fid, inputs[k].camera);
      std::memset(p.slot->counters.contents, 0, sizeof(GpuPipelineCounters));
    }

    const auto wall_start = std::chrono::steady_clock::now();

    id<MTLCommandBuffer> cb = [ctx.queue() commandBufferWithUnretainedReferences];
    if (!cb) cb = [ctx.queue() commandBuffer];
    cb.label = @"gpu_apriltags_sparse_batch";

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    if (!enc) enc = [cb computeCommandEncoder];
    enc.label = @"apriltag_sparse_batch_concurrent";

    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    constexpr NSUInteger kOffCrops = offsetof(GpuIndirectArgTable, crops_tg);
    constexpr NSUInteger kOffPhotometric = offsetof(GpuIndirectArgTable, photometric_tg);

    // S1: Sparse pyramid + tile gate across all K views concurrently
    [enc setComputePipelineState:pso.sparse_pyr];
    for (size_t k = 0; k < K; ++k) {
      auto& p = prep[k];
      auto& slot = *p.slot;
      [enc setBytes:&p.params length:sizeof(GpuFrameParams) atIndex:0];
      [enc setBytes:&p.sp length:sizeof(GpuSparseParams) atIndex:1];
      [enc setBuffer:p.full_gray_buf offset:0 atIndex:2];
      [enc setBuffer:slot.sparse_pyr offset:0 atIndex:3];
      [enc setBuffer:slot.sparse_tile_mm offset:0 atIndex:4];
      [enc setBuffer:slot.sparse_region_noise offset:0 atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake(p.sp.lvl_blk_w[0], p.sp.lvl_blk_h[0], 1)
          threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    }
    barrier();

    // S2a: HA4 block CCL across all K views concurrently
    [enc setComputePipelineState:pso.sparse_ccl];
    for (size_t k = 0; k < K; ++k) {
      auto& p = prep[k];
      auto& slot = *p.slot;
      [enc setBytes:&p.params length:sizeof(GpuFrameParams) atIndex:0];
      [enc setBytes:&p.sp length:sizeof(GpuSparseParams) atIndex:1];
      [enc setBuffer:p.full_gray_buf offset:0 atIndex:2];
      [enc setBuffer:slot.sparse_pyr offset:0 atIndex:3];
      [enc setBuffer:slot.sparse_tile_mm offset:0 atIndex:4];
      [enc setBuffer:slot.sparse_region_noise offset:0 atIndex:5];
      [enc setBuffer:slot.sparse_block_active offset:0 atIndex:6];
      [enc setBuffer:slot.sparse_border_blocks offset:0 atIndex:7];
      [enc setBuffer:slot.sparse_border_ids offset:0 atIndex:8];
      [enc setBuffer:slot.sparse_blobs offset:0 atIndex:9];
      [enc setBuffer:slot.sparse_raw_crops offset:0 atIndex:10];
      [enc setBuffer:slot.counters offset:0 atIndex:11];
      [enc dispatchThreadgroups:MTLSizeMake(p.sp.total_blocks_per_pol, 1, p.num_pols)
          threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    }
    barrier();

    // S2b: Seam stitch & crop proposal across all K views concurrently
    [enc setComputePipelineState:pso.sparse_stitch];
    for (size_t k = 0; k < K; ++k) {
      auto& p = prep[k];
      auto& slot = *p.slot;
      [enc setBytes:&p.params length:sizeof(GpuFrameParams) atIndex:0];
      [enc setBytes:&p.sp length:sizeof(GpuSparseParams) atIndex:1];
      [enc setBuffer:slot.sparse_block_active offset:0 atIndex:2];
      [enc setBuffer:slot.sparse_border_blocks offset:0 atIndex:3];
      [enc setBuffer:slot.sparse_border_ids offset:0 atIndex:4];
      [enc setBuffer:slot.sparse_blobs offset:0 atIndex:5];
      [enc setBuffer:slot.sparse_raw_crops offset:0 atIndex:6];
      [enc setBuffer:slot.sparse_crops offset:0 atIndex:7];
      [enc setBuffer:slot.counters offset:0 atIndex:8];
      [enc setBuffer:slot.indirect_args offset:0 atIndex:9];
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    }
    barrier();

    // S3: SRAM crop quad-fit + Stage 5 refine + Stage 6 decode across all K views concurrently
    [enc setComputePipelineState:pso.sram_crop];
    [enc setBuffer:family_buffers.family_descs offset:0 atIndex:3];
    [enc setBuffer:family_buffers.family_codes offset:0 atIndex:4];
    for (size_t k = 0; k < K; ++k) {
      auto& p = prep[k];
      auto& slot = *p.slot;
      [enc setBytes:&p.params length:sizeof(GpuFrameParams) atIndex:0];
      [enc setBuffer:p.full_gray_buf offset:0 atIndex:1];
      [enc setBuffer:slot.sparse_crops offset:0 atIndex:2];
      [enc setBuffer:slot.detections offset:0 atIndex:5];
      [enc setBuffer:slot.counters offset:0 atIndex:6];
      [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                             indirectBufferOffset:kOffCrops
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    barrier();

    // S4: GPU NMS deduplication across all K views concurrently
    [enc setComputePipelineState:pso.nms];
    for (size_t k = 0; k < K; ++k) {
      auto& p = prep[k];
      auto& slot = *p.slot;
      [enc setBytes:&p.params length:sizeof(GpuFrameParams) atIndex:0];
      [enc setBuffer:slot.detections offset:0 atIndex:1];
      [enc setBuffer:slot.counters offset:0 atIndex:2];
      [enc setBuffer:slot.indirect_args offset:0 atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }

    // Optional Stage 6.5: Photometric interior-edge refinement across all K views concurrently
    if (config.refine_photometric_interior) {
      barrier();
      [enc setComputePipelineState:pso.photometric];
      [enc setBuffer:family_buffers.family_descs offset:0 atIndex:2];
      [enc setBuffer:family_buffers.family_codes offset:0 atIndex:3];
      for (size_t k = 0; k < K; ++k) {
        auto& p = prep[k];
        auto& slot = *p.slot;
        [enc setBytes:&p.params length:sizeof(GpuFrameParams) atIndex:0];
        [enc setBuffer:p.full_gray_buf offset:0 atIndex:1];
        [enc setBuffer:slot.detections offset:0 atIndex:4];
        [enc setBuffer:slot.counters offset:0 atIndex:5];
        [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                               indirectBufferOffset:kOffPhotometric
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
    }

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    const auto wall_end = std::chrono::steady_clock::now();

    if (cb.status == MTLCommandBufferStatusError) {
      std::string msg = cb.error ? std::string(cb.error.localizedDescription.UTF8String)
                                 : "unknown Metal execution error";
      throw std::runtime_error("Metal batch command buffer failed: " + msg);
    }

    const double batch_wall_ms = std::chrono::duration<double, std::milli>(wall_end - wall_start).count();
    const double batch_gpu_ms =
        (cb.GPUEndTime > cb.GPUStartTime) ? (cb.GPUEndTime - cb.GPUStartTime) * 1000.0 : 0.0;
    const double inv_k = 1.0 / static_cast<double>(K);

    std::vector<DetectionResult> results(K);
    for (size_t k = 0; k < K; ++k) {
      const auto& slot = *prep[k].slot;
      const auto* c = static_cast<const GpuPipelineCounters*>(slot.counters.contents);
      const auto* gpu_dets = static_cast<const GpuTagDetection*>(slot.detections.contents);

      auto& res = results[k];
      res.stats.total_tiles = c->total_tiles;
      res.stats.active_tiles = c->active_tile_count;
      res.stats.valid_blobs = c->valid_blob_count;
      res.stats.edge_points = c->edge_point_count;
      res.stats.clusters = c->cluster_count;
      res.stats.candidate_quads = c->candidate_quad_count;
      res.stats.raw_detections = c->raw_detection_count;
      res.stats.final_detections = c->final_detection_count;
      res.stats.overflow_flags = c->overflow_flags;
      res.stats.timings.upload_ms = prep[k].upload_ms;
      res.stats.timings.total_wall_ms = batch_wall_ms * inv_k + prep[k].upload_ms;
      res.stats.timings.total_gpu_ms = batch_gpu_ms * inv_k;

      read_detections_from_slot(std::min(c->final_detection_count, slot.max_detections), gpu_dets, res);
    }
    return results;
  }

  // Single-command-buffer, stage-interleaved concurrent multi-camera execution.
  // All K views use disjoint GpuFrameSlot buffers and execute in ONE MTLCommandBuffer
  // with ONE commit and ONE waitUntilCompleted, minimizing Metal sync floor & GPU barriers.
  std::vector<DetectionResult> execute_batch(const std::vector<BatchInputDesc>& inputs,
                                             const std::vector<uint32_t>& slot_idxs) {
    if (config.pipeline_mode == PipelineMode::SparseMegakernel && !config.capture_debug_buffers) {
      return execute_batch_sparse(inputs, slot_idxs);
    }
    require_pipeline_ready();
    const size_t K = inputs.size();
    if (K == 0) return {};

    struct Prepared {
      detail::GpuFrameSlot* slot = nullptr;
      id<MTLBuffer> full_gray_buf = nil;
      id<MTLBuffer> work_gray_buf = nil;
      uint32_t work_w = 0;
      uint32_t work_h = 0;
      uint32_t tiles_x = 0;
      uint32_t tiles_y = 0;
      uint32_t total_tiles = 0;
      bool need_work_copy = false;
      bool use_pyr2x = false;
      uint32_t effective_roi_mode = 0;
      GpuFrameParams params{};
      double upload_ms = 0.0;
    };

    std::vector<Prepared> prep(K);
    const uint32_t ts = config.roi.tile_size;
    const bool need_work_copy = (config.quad_decimate > 1.0f) || (config.quad_sigma != 0.0f);

    bool any_need_work_copy = false;
    bool any_auto_tile = false;
    bool any_pyr2x = false;
    bool any_non_pyr2x_auto = false;
    bool any_raster_mask = false;

    for (size_t k = 0; k < K; ++k) {
      auto& p = prep[k];
      p.slot = &get_slot(slot_idxs[k]);
      p.full_gray_buf = inputs[k].full_gray_buf;
      p.upload_ms = inputs[k].upload_ms;
      p.work_w = std::max(1u, static_cast<uint32_t>(std::floor(inputs[k].width / config.quad_decimate)));
      p.work_h = std::max(1u, static_cast<uint32_t>(std::floor(inputs[k].height / config.quad_decimate)));
      p.tiles_x = (p.work_w + ts - 1u) / ts;
      p.tiles_y = (p.work_h + ts - 1u) / ts;
      p.total_tiles = p.tiles_x * p.tiles_y;
      p.slot->ensure_capacity(ctx.device(), inputs[k].width, inputs[k].height, p.work_w, p.work_h, ts);

      uint32_t num_hints = 0;
      if (K == 1u) {
        num_hints = build_roi_hints(*p.slot, inputs[k].width, inputs[k].height, p.tiles_x, p.tiles_y,
                                    std::span<const RoiRect>{}, p.effective_roi_mode);
      } else {
        // Multi-camera batch: avoid cross-camera temporal/ESM/external hint contamination.
        // Only Disabled preserves full-frame evaluation; all other modes use AutoTileFilter.
        p.effective_roi_mode = (config.roi.mode == RoiMode::Disabled)
                                   ? GPU_APRILTAG_ROI_MODE_DISABLED
                                   : GPU_APRILTAG_ROI_MODE_AUTO_TILE;
      }

      p.need_work_copy = need_work_copy;
      const uint32_t work_stride = need_work_copy ? p.work_w : inputs[k].stride;
      p.work_gray_buf = need_work_copy ? p.slot->work_gray : p.full_gray_buf;
      p.use_pyr2x = (p.effective_roi_mode == GPU_APRILTAG_ROI_MODE_AUTO_TILE) &&
                    (config.quad_decimate <= 1.0f) && (p.work_w >= 1280u) &&
                    ((p.work_w % 4u) == 0u) && ((p.work_h % 4u) == 0u) && ((work_stride % 4u) == 0u);

      const uint64_t fid = next_frame_id.fetch_add(1u, std::memory_order_relaxed);
      p.params = build_frame_params(
          *p.slot, inputs[k].width, inputs[k].height, inputs[k].stride,
          p.work_w, p.work_h, work_stride, p.tiles_x, p.tiles_y,
          p.effective_roi_mode, num_hints, fid, inputs[k].camera);

      any_need_work_copy |= p.need_work_copy;
      if (p.effective_roi_mode == GPU_APRILTAG_ROI_MODE_AUTO_TILE) {
        any_auto_tile = true;
        if (p.use_pyr2x) any_pyr2x = true;
        else any_non_pyr2x_auto = true;
      } else {
        any_raster_mask = true;
      }
    }

    const auto wall_start = std::chrono::steady_clock::now();

    id<MTLCommandBuffer> cb = [ctx.queue() commandBuffer];
    cb.label = @"gpu_apriltags_batch";

    // Zero shared GpuPipelineCounters directly in unified memory (10 ns, eliminates
    // Blit->Compute encoder switch on the fast path; all indirect_args slots are
    // unconditionally overwritten by their write_*_indirect_args kernels).
    for (size_t k = 0; k < K; ++k) {
      std::memset(prep[k].slot->counters.contents, 0, sizeof(GpuPipelineCounters));
    }
    if (config.capture_debug_buffers) {
      id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
      blit.label = @"batch_debug_clear";
      for (size_t k = 0; k < K; ++k) {
        auto& slot = *prep[k].slot;
        const size_t work_px = static_cast<size_t>(prep[k].work_w) * static_cast<size_t>(prep[k].work_h);
        [blit fillBuffer:slot.thresh_img range:NSMakeRange(0, work_px) value:127];
        [blit fillBuffer:slot.uf_parent range:NSMakeRange(0, work_px * sizeof(uint32_t)) value:0xFF];
      }
      [blit endEncoding];
    }

    // Single Concurrent Compute Encoder: stage-interleaved across all K cameras.
    // Disjoint-slot dispatches for each stage overlap across all GPU cores, with
    // Kx fewer barriers & PSO switches and ONE commit + ONE waitUntilCompleted.
    id<MTLComputeCommandEncoder> enc =
        [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    enc.label = @"apriltag_batch_pipeline";

    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

    constexpr NSUInteger kOffActiveTiles = offsetof(GpuIndirectArgTable, active_tiles_tg);
    constexpr NSUInteger kOffEdgeSort = offsetof(GpuIndirectArgTable, edge_sort_tg);
    constexpr NSUInteger kOffEdgeScanB = offsetof(GpuIndirectArgTable, edge_scan_b_tg);
    constexpr NSUInteger kOffEdgeScanT = offsetof(GpuIndirectArgTable, edge_scan_t_tg);
    constexpr NSUInteger kOffEdgeSortHi = offsetof(GpuIndirectArgTable, edge_sort_hi_tg);
    constexpr NSUInteger kOffEdgeScanHiB = offsetof(GpuIndirectArgTable, edge_scan_hi_b_tg);
    constexpr NSUInteger kOffEdgeScanHiT = offsetof(GpuIndirectArgTable, edge_scan_hi_t_tg);
    constexpr NSUInteger kOffClusters = offsetof(GpuIndirectArgTable, clusters_tg);
    constexpr NSUInteger kOffQuads = offsetof(GpuIndirectArgTable, quads_tg);
    constexpr NSUInteger kOffNms = offsetof(GpuIndirectArgTable, nms_tg);
    constexpr NSUInteger kOffPhotometric = offsetof(GpuIndirectArgTable, photometric_tg);

    // Stage 0a: Optional decimate / blur
    if (any_need_work_copy) {
      [enc setComputePipelineState:pso.decimate];
      for (size_t k = 0; k < K; ++k) {
        if (!prep[k].need_work_copy) continue;
        [enc setBytes:&prep[k].params length:sizeof(GpuFrameParams) atIndex:0];
        [enc setBuffer:prep[k].full_gray_buf offset:0 atIndex:1];
        [enc setBuffer:prep[k].slot->work_gray offset:0 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(prep[k].work_w, prep[k].work_h, 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
      }
      barrier();
    }

    // Stage 0b: Feasible-region ROI scorer
    if (any_pyr2x) {
      [enc setComputePipelineState:pso.roi_pyr2x];
      for (size_t k = 0; k < K; ++k) {
        if (!prep[k].use_pyr2x) continue;
        [enc setBytes:&prep[k].params length:sizeof(GpuFrameParams) atIndex:0];
        [enc setBuffer:prep[k].work_gray_buf offset:0 atIndex:1];
        [enc setBuffer:prep[k].slot->roi_half_gray offset:0 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(prep[k].work_w / 4u, prep[k].work_h / 4u, 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
      }
      barrier();

      [enc setComputePipelineState:pso.roi_score_pyr2x];
      for (size_t k = 0; k < K; ++k) {
        if (!prep[k].use_pyr2x) continue;
        [enc setBytes:&prep[k].params length:sizeof(GpuFrameParams) atIndex:0];
        [enc setBuffer:prep[k].slot->roi_half_gray offset:0 atIndex:1];
        [enc setBuffer:prep[k].slot->tile_mask_raw offset:0 atIndex:2];
        [enc setBuffer:prep[k].slot->roi_tensor_a offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(prep[k].tiles_x, prep[k].tiles_y, 1)
            threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
      }
    }
    if (any_non_pyr2x_auto) {
      [enc setComputePipelineState:pso.roi_score];
      for (size_t k = 0; k < K; ++k) {
        if (prep[k].effective_roi_mode != GPU_APRILTAG_ROI_MODE_AUTO_TILE || prep[k].use_pyr2x) continue;
        [enc setBytes:&prep[k].params length:sizeof(GpuFrameParams) atIndex:0];
        [enc setBuffer:prep[k].work_gray_buf offset:0 atIndex:1];
        [enc setBuffer:prep[k].slot->tile_mask_raw offset:0 atIndex:2];
        [enc setBuffer:prep[k].slot->roi_tensor_a offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(prep[k].tiles_x, prep[k].tiles_y, 1)
            threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
      }
    }
    if (any_raster_mask) {
      [enc setComputePipelineState:pso.roi_raster];
      for (size_t k = 0; k < K; ++k) {
        if (prep[k].effective_roi_mode == GPU_APRILTAG_ROI_MODE_AUTO_TILE) continue;
        [enc setBytes:&prep[k].params length:sizeof(GpuFrameParams) atIndex:0];
        [enc setBuffer:prep[k].slot->roi_hints offset:0 atIndex:1];
        [enc setBuffer:prep[k].slot->tile_mask_raw offset:0 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(prep[k].tiles_x, prep[k].tiles_y, 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
      }
    }
    barrier();

    if (any_auto_tile) {
      [enc setComputePipelineState:pso.roi_pool_h];
      for (size_t k = 0; k < K; ++k) {
        if (prep[k].effective_roi_mode != GPU_APRILTAG_ROI_MODE_AUTO_TILE) continue;
        [enc setBytes:&prep[k].params length:sizeof(GpuFrameParams) atIndex:0];
        [enc setBuffer:prep[k].slot->roi_tensor_a offset:0 atIndex:1];
        [enc setBuffer:prep[k].slot->roi_tensor_b offset:0 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(prep[k].tiles_x, prep[k].tiles_y, 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
      }
      barrier();

      [enc setComputePipelineState:pso.roi_pool_v];
      for (size_t k = 0; k < K; ++k) {
        if (prep[k].effective_roi_mode != GPU_APRILTAG_ROI_MODE_AUTO_TILE) continue;
        [enc setBytes:&prep[k].params length:sizeof(GpuFrameParams) atIndex:0];
        [enc setBuffer:prep[k].slot->roi_tensor_b offset:0 atIndex:1];
        [enc setBuffer:prep[k].slot->tile_mask_raw offset:0 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(prep[k].tiles_x, prep[k].tiles_y, 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
      }
      barrier();
    }

    // Stage 0c: Halo dilation & SIMD compaction
    [enc setComputePipelineState:pso.roi_dilate];
    for (size_t k = 0; k < K; ++k) {
      auto& slot = *prep[k].slot;
      [enc setBytes:&prep[k].params length:sizeof(GpuFrameParams) atIndex:0];
      [enc setBuffer:slot.tile_mask_raw offset:0 atIndex:1];
      [enc setBuffer:slot.tile_mask offset:0 atIndex:2];
      [enc setBuffer:slot.active_tile_list offset:0 atIndex:3];
      [enc setBuffer:slot.counters offset:0 atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake((prep[k].total_tiles + 255u) / 256u, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    barrier();

    // Stage 0d: Write active_tiles_tg indirect args
    [enc setComputePipelineState:pso.roi_args];
    for (size_t k = 0; k < K; ++k) {
      auto& slot = *prep[k].slot;
      [enc setBytes:&prep[k].params length:sizeof(GpuFrameParams) atIndex:0];
      [enc setBuffer:slot.counters offset:0 atIndex:1];
      [enc setBuffer:slot.indirect_args offset:0 atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }
    barrier();

    // Stage 1 + 2a (Fused): Adaptive threshold + tile-local SRAM Union-Find
    [enc setComputePipelineState:pso.thresh_ccl];
    for (size_t k = 0; k < K; ++k) {
      auto& slot = *prep[k].slot;
      [enc setBytes:&prep[k].params length:sizeof(GpuFrameParams) atIndex:0];
      [enc setBuffer:prep[k].work_gray_buf offset:0 atIndex:1];
      [enc setBuffer:slot.active_tile_list offset:0 atIndex:2];
      [enc setBuffer:slot.thresh_img offset:0 atIndex:3];
      [enc setBuffer:slot.uf_parent offset:0 atIndex:4];
      [enc setBuffer:slot.uf_size offset:0 atIndex:5];
      [enc setBuffer:slot.root_to_blob offset:0 atIndex:6];
      [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                             indirectBufferOffset:kOffActiveTiles
                            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    }
    barrier();

    // Stage 2b: Tile-seam stitch
    [enc setComputePipelineState:pso.ccl_seam];
    for (size_t k = 0; k < K; ++k) {
      auto& slot = *prep[k].slot;
      [enc setBytes:&prep[k].params length:sizeof(GpuFrameParams) atIndex:0];
      [enc setBuffer:slot.thresh_img offset:0 atIndex:1];
      [enc setBuffer:slot.active_tile_list offset:0 atIndex:2];
      [enc setBuffer:slot.uf_parent offset:0 atIndex:3];
      [enc setBuffer:slot.tile_mask offset:0 atIndex:4];
      [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                             indirectBufferOffset:kOffActiveTiles
                            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
    barrier();

    // Stage 2c: Path compression & root counting
    [enc setComputePipelineState:pso.ccl_flatten];
    for (size_t k = 0; k < K; ++k) {
      auto& slot = *prep[k].slot;
      [enc setBytes:&prep[k].params length:sizeof(GpuFrameParams) atIndex:0];
      [enc setBuffer:slot.active_tile_list offset:0 atIndex:1];
      [enc setBuffer:slot.uf_parent offset:0 atIndex:2];
      [enc setBuffer:slot.uf_size offset:0 atIndex:3];
      [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                             indirectBufferOffset:kOffActiveTiles
                            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    }
    barrier();

    // Stage 2d: Blob filtering & compaction
    [enc setComputePipelineState:pso.ccl_compact];
    for (size_t k = 0; k < K; ++k) {
      auto& slot = *prep[k].slot;
      [enc setBytes:&prep[k].params length:sizeof(GpuFrameParams) atIndex:0];
      [enc setBuffer:slot.active_tile_list offset:0 atIndex:1];
      [enc setBuffer:slot.uf_parent offset:0 atIndex:2];
      [enc setBuffer:slot.uf_size offset:0 atIndex:3];
      [enc setBuffer:slot.root_to_blob offset:0 atIndex:4];
      [enc setBuffer:slot.counters offset:0 atIndex:5];
      [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                             indirectBufferOffset:kOffActiveTiles
                            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    }
    barrier();

    // Stage 3a: Boundary edge extraction
    [enc setComputePipelineState:pso.extract_edges];
    for (size_t k = 0; k < K; ++k) {
      auto& slot = *prep[k].slot;
      [enc setBytes:&prep[k].params length:sizeof(GpuFrameParams) atIndex:0];
      [enc setBuffer:slot.thresh_img offset:0 atIndex:1];
      [enc setBuffer:slot.active_tile_list offset:0 atIndex:2];
      [enc setBuffer:slot.uf_parent offset:0 atIndex:3];
      [enc setBuffer:slot.root_to_blob offset:0 atIndex:4];
      [enc setBuffer:slot.edge_points offset:0 atIndex:5];
      [enc setBuffer:slot.sort_keys_a offset:0 atIndex:6];
      [enc setBuffer:slot.sort_vals_a offset:0 atIndex:7];
      [enc setBuffer:slot.counters offset:0 atIndex:8];
      [enc setBuffer:slot.tile_mask offset:0 atIndex:9];
      [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                             indirectBufferOffset:kOffActiveTiles
                            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    }
    barrier();

    // Stage 3b-0: Write adaptive edge_sort indirect args
    [enc setComputePipelineState:pso.edge_args];
    for (size_t k = 0; k < K; ++k) {
      auto& slot = *prep[k].slot;
      [enc setBytes:&prep[k].params length:sizeof(GpuFrameParams) atIndex:0];
      [enc setBuffer:slot.counters offset:0 atIndex:1];
      [enc setBuffer:slot.indirect_args offset:0 atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }
    barrier();

    // Stage 3b: Adaptive 8-bit GPU Radix Sort (4 passes)
    constexpr uint32_t kPassShifts[4] = {0u, 16u, 8u, 24u};
    for (uint32_t pass = 0u; pass < 4u; ++pass) {
      const uint32_t shift = kPassShifts[pass];
      const bool even = (pass % 2u) == 0u;
      const bool is_hi_pass = (pass >= 2u);
      const NSUInteger off_blocks = is_hi_pass ? kOffEdgeSortHi : kOffEdgeSort;
      const NSUInteger off_scan_b = is_hi_pass ? kOffEdgeScanHiB : kOffEdgeScanB;
      const NSUInteger off_scan_t = is_hi_pass ? kOffEdgeScanHiT : kOffEdgeScanT;

      [enc setComputePipelineState:pso.radix_hist];
      [enc setBytes:&shift length:sizeof(shift) atIndex:1];
      for (size_t k = 0; k < K; ++k) {
        auto& slot = *prep[k].slot;
        id<MTLBuffer> keys_in = even ? slot.sort_keys_a : slot.sort_keys_b;
        [enc setBytes:&prep[k].params length:sizeof(GpuFrameParams) atIndex:0];
        [enc setBuffer:slot.counters offset:0 atIndex:2];
        [enc setBuffer:keys_in offset:0 atIndex:3];
        [enc setBuffer:slot.radix_hist offset:0 atIndex:4];
        [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                               indirectBufferOffset:off_blocks
                              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
      barrier();

      [enc setComputePipelineState:pso.radix_scan_b];
      for (size_t k = 0; k < K; ++k) {
        auto& slot = *prep[k].slot;
        [enc setBytes:&prep[k].params length:sizeof(GpuFrameParams) atIndex:0];
        [enc setBuffer:slot.counters offset:0 atIndex:1];
        [enc setBuffer:slot.radix_hist offset:0 atIndex:2];
        [enc setBuffer:slot.radix_bucket_totals offset:0 atIndex:3];
        [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                               indirectBufferOffset:off_scan_b
                              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
      barrier();

      [enc setComputePipelineState:pso.radix_scan_t];
      for (size_t k = 0; k < K; ++k) {
        auto& slot = *prep[k].slot;
        [enc setBytes:&prep[k].params length:sizeof(GpuFrameParams) atIndex:0];
        [enc setBuffer:slot.counters offset:0 atIndex:1];
        [enc setBuffer:slot.radix_bucket_totals offset:0 atIndex:2];
        [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                               indirectBufferOffset:off_scan_t
                              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
      barrier();

      [enc setComputePipelineState:pso.radix_scat];
      [enc setBytes:&shift length:sizeof(shift) atIndex:1];
      for (size_t k = 0; k < K; ++k) {
        auto& slot = *prep[k].slot;
        id<MTLBuffer> keys_in = even ? slot.sort_keys_a : slot.sort_keys_b;
        id<MTLBuffer> vals_in = even ? slot.sort_vals_a : slot.sort_vals_b;
        id<MTLBuffer> keys_out = even ? slot.sort_keys_b : slot.sort_keys_a;
        id<MTLBuffer> vals_out = even ? slot.sort_vals_b : slot.sort_vals_a;
        [enc setBytes:&prep[k].params length:sizeof(GpuFrameParams) atIndex:0];
        [enc setBuffer:slot.counters offset:0 atIndex:2];
        [enc setBuffer:keys_in offset:0 atIndex:3];
        [enc setBuffer:vals_in offset:0 atIndex:4];
        [enc setBuffer:slot.radix_hist offset:0 atIndex:5];
        [enc setBuffer:slot.radix_bucket_totals offset:0 atIndex:6];
        [enc setBuffer:keys_out offset:0 atIndex:7];
        [enc setBuffer:vals_out offset:0 atIndex:8];
        [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                               indirectBufferOffset:off_blocks
                              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
      barrier();
    }

    // Stage 3c-1..5: Run-length cluster span detection & compaction
    [enc setComputePipelineState:pso.cluster_cnt];
    for (size_t k = 0; k < K; ++k) {
      auto& slot = *prep[k].slot;
      [enc setBytes:&prep[k].params length:sizeof(GpuFrameParams) atIndex:0];
      [enc setBuffer:slot.counters offset:0 atIndex:1];
      [enc setBuffer:slot.sort_keys_a offset:0 atIndex:2];
      [enc setBuffer:slot.radix_hist offset:0 atIndex:3];
      [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                             indirectBufferOffset:kOffEdgeSort
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    barrier();

    [enc setComputePipelineState:pso.cluster_scan];
    for (size_t k = 0; k < K; ++k) {
      auto& slot = *prep[k].slot;
      [enc setBytes:&prep[k].params length:sizeof(GpuFrameParams) atIndex:0];
      [enc setBuffer:slot.counters offset:0 atIndex:1];
      [enc setBuffer:slot.radix_hist offset:0 atIndex:2];
      [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                             indirectBufferOffset:kOffEdgeScanT
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    barrier();

    [enc setComputePipelineState:pso.cluster_bounds];
    for (size_t k = 0; k < K; ++k) {
      auto& slot = *prep[k].slot;
      [enc setBytes:&prep[k].params length:sizeof(GpuFrameParams) atIndex:0];
      [enc setBuffer:slot.counters offset:0 atIndex:1];
      [enc setBuffer:slot.sort_keys_a offset:0 atIndex:2];
      [enc setBuffer:slot.radix_hist offset:0 atIndex:3];
      [enc setBuffer:slot.sort_keys_b offset:0 atIndex:4];
      [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                             indirectBufferOffset:kOffEdgeSort
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    barrier();

    [enc setComputePipelineState:pso.cluster_flt];
    for (size_t k = 0; k < K; ++k) {
      auto& slot = *prep[k].slot;
      [enc setBytes:&prep[k].params length:sizeof(GpuFrameParams) atIndex:0];
      [enc setBuffer:slot.sort_keys_a offset:0 atIndex:1];
      [enc setBuffer:slot.radix_hist offset:0 atIndex:2];
      [enc setBuffer:slot.sort_keys_b offset:0 atIndex:3];
      [enc setBuffer:slot.cluster_spans offset:0 atIndex:4];
      [enc setBuffer:slot.counters offset:0 atIndex:5];
      [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                             indirectBufferOffset:kOffEdgeSort
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    barrier();

    [enc setComputePipelineState:pso.cluster_args];
    for (size_t k = 0; k < K; ++k) {
      auto& slot = *prep[k].slot;
      [enc setBytes:&prep[k].params length:sizeof(GpuFrameParams) atIndex:0];
      [enc setBuffer:slot.counters offset:0 atIndex:1];
      [enc setBuffer:slot.indirect_args offset:0 atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }
    barrier();

    // Stage 4a: Line fitting & quad extraction
    [enc setComputePipelineState:pso.fit_quads];
    for (size_t k = 0; k < K; ++k) {
      auto& slot = *prep[k].slot;
      [enc setBytes:&prep[k].params length:sizeof(GpuFrameParams) atIndex:0];
      [enc setBuffer:slot.cluster_spans offset:0 atIndex:1];
      [enc setBuffer:slot.sort_vals_a offset:0 atIndex:2];
      [enc setBuffer:slot.edge_points offset:0 atIndex:3];
      [enc setBuffer:slot.candidate_quads offset:0 atIndex:4];
      [enc setBuffer:slot.counters offset:0 atIndex:5];
      [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                             indirectBufferOffset:kOffClusters
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    barrier();

    // Stage 4b: Write quads_tg indirect args
    [enc setComputePipelineState:pso.quad_args];
    for (size_t k = 0; k < K; ++k) {
      auto& slot = *prep[k].slot;
      [enc setBytes:&prep[k].params length:sizeof(GpuFrameParams) atIndex:0];
      [enc setBuffer:slot.counters offset:0 atIndex:1];
      [enc setBuffer:slot.indirect_args offset:0 atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }
    barrier();

    // Stage 5: Optional full-res subpixel gradient edge refinement
    if (config.refine_edges) {
      [enc setComputePipelineState:pso.refine_edges];
      for (size_t k = 0; k < K; ++k) {
        auto& slot = *prep[k].slot;
        [enc setBytes:&prep[k].params length:sizeof(GpuFrameParams) atIndex:0];
        [enc setBuffer:prep[k].full_gray_buf offset:0 atIndex:1];
        [enc setBuffer:slot.candidate_quads offset:0 atIndex:2];
        [enc setBuffer:slot.counters offset:0 atIndex:3];
        [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                               indirectBufferOffset:kOffQuads
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
      barrier();
    }

    // Stage 6a: Homography, gray-model bit sampling & parallel Hamming decode
    [enc setComputePipelineState:pso.decode];
    [enc setBuffer:family_buffers.family_descs offset:0 atIndex:3];
    [enc setBuffer:family_buffers.family_codes offset:0 atIndex:4];
    for (size_t k = 0; k < K; ++k) {
      auto& slot = *prep[k].slot;
      [enc setBytes:&prep[k].params length:sizeof(GpuFrameParams) atIndex:0];
      [enc setBuffer:prep[k].full_gray_buf offset:0 atIndex:1];
      [enc setBuffer:slot.candidate_quads offset:0 atIndex:2];
      [enc setBuffer:slot.detections offset:0 atIndex:5];
      [enc setBuffer:slot.counters offset:0 atIndex:6];
      [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                             indirectBufferOffset:kOffQuads
                            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
    barrier();

    // Stage 6b: Write nms_tg indirect args
    [enc setComputePipelineState:pso.nms_args];
    for (size_t k = 0; k < K; ++k) {
      auto& slot = *prep[k].slot;
      [enc setBytes:&prep[k].params length:sizeof(GpuFrameParams) atIndex:0];
      [enc setBuffer:slot.counters offset:0 atIndex:1];
      [enc setBuffer:slot.indirect_args offset:0 atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }
    barrier();

    // Stage 7: GPU NMS deduplication (also writes photometric_tg indirect args)
    [enc setComputePipelineState:pso.nms];
    for (size_t k = 0; k < K; ++k) {
      auto& slot = *prep[k].slot;
      [enc setBytes:&prep[k].params length:sizeof(GpuFrameParams) atIndex:0];
      [enc setBuffer:slot.detections offset:0 atIndex:1];
      [enc setBuffer:slot.counters offset:0 atIndex:2];
      [enc setBuffer:slot.indirect_args offset:0 atIndex:3];
      [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                             indirectBufferOffset:kOffNms
                            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }

    // Stage 6.5 (optional): Single-CB Direct Interior-Edge Photometric Refinement
    if (config.refine_photometric_interior) {
      barrier();
      [enc setComputePipelineState:pso.photometric];
      [enc setBuffer:family_buffers.family_descs offset:0 atIndex:2];
      [enc setBuffer:family_buffers.family_codes offset:0 atIndex:3];
      for (size_t k = 0; k < K; ++k) {
        auto& slot = *prep[k].slot;
        [enc setBytes:&prep[k].params length:sizeof(GpuFrameParams) atIndex:0];
        [enc setBuffer:prep[k].full_gray_buf offset:0 atIndex:1];
        [enc setBuffer:slot.detections offset:0 atIndex:4];
        [enc setBuffer:slot.counters offset:0 atIndex:5];
        [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                               indirectBufferOffset:kOffPhotometric
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
    }

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    const auto wall_end = std::chrono::steady_clock::now();

    if (cb.status == MTLCommandBufferStatusError) {
      std::string msg = cb.error ? std::string(cb.error.localizedDescription.UTF8String)
                                 : "unknown Metal execution error";
      throw std::runtime_error("Metal batch command buffer failed: " + msg);
    }

    const double batch_wall_ms = std::chrono::duration<double, std::milli>(wall_end - wall_start).count();
    const double batch_gpu_ms = (cb.GPUEndTime > cb.GPUStartTime)
                                    ? (cb.GPUEndTime - cb.GPUStartTime) * 1000.0
                                    : 0.0;
    const double inv_k = 1.0 / static_cast<double>(K);

    std::vector<DetectionResult> results(K);
    for (size_t k = 0; k < K; ++k) {
      const auto& slot = *prep[k].slot;
      const auto* c = static_cast<const GpuPipelineCounters*>(slot.counters.contents);
      const auto* gpu_dets = static_cast<const GpuTagDetection*>(slot.detections.contents);

      auto& res = results[k];
      res.stats.total_tiles = c->total_tiles;
      res.stats.active_tiles = c->active_tile_count;
      res.stats.valid_blobs = c->valid_blob_count;
      res.stats.edge_points = c->edge_point_count;
      res.stats.clusters = c->cluster_count;
      res.stats.candidate_quads = c->candidate_quad_count;
      res.stats.raw_detections = c->raw_detection_count;
      res.stats.final_detections = c->final_detection_count;
      res.stats.overflow_flags = c->overflow_flags;
      res.stats.timings.upload_ms = prep[k].upload_ms;
      res.stats.timings.total_wall_ms = batch_wall_ms * inv_k + prep[k].upload_ms;
      res.stats.timings.total_gpu_ms = batch_gpu_ms * inv_k;

      if (config.capture_debug_buffers) {
        Submission fake_sub{};
        fake_sub.slot_idx = slot_idxs[k];
        fake_sub.tiles_x = prep[k].tiles_x;
        fake_sub.tiles_y = prep[k].tiles_y;
        fake_sub.work_w = prep[k].work_w;
        fake_sub.work_h = prep[k].work_h;
        res.debug = capture_debug(slot, fake_sub, *c);
      }

      read_detections_from_slot(std::min(c->final_detection_count, slot.max_detections), gpu_dets, res);
      if (K == 1u) {
        update_temporal_hints_from_result(res, prep[k].tiles_x, prep[k].tiles_y);
      }
    }
    return results;
  }
};

// ---------------------------------------------------------------------------
// AsyncTicket
// ---------------------------------------------------------------------------
struct AsyncTicket::Impl {
  GpuAprilTagDetector::Impl* owner = nullptr;
  GpuAprilTagDetector::Impl::Submission sub{};
  bool consumed = false;
  bool slot_released = false;

  void release_once() noexcept {
    if (!slot_released && owner) {
      slot_released = true;
      owner->release_slot(sub.slot_idx);
    }
  }

  ~Impl() {
    if (!consumed && sub.cmd_buf) {
      [sub.cmd_buf waitUntilCompleted];
    }
    release_once();
  }
};

AsyncTicket::AsyncTicket() noexcept = default;

AsyncTicket::AsyncTicket(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

AsyncTicket::~AsyncTicket() = default;

AsyncTicket::AsyncTicket(AsyncTicket&& other) noexcept = default;
AsyncTicket& AsyncTicket::operator=(AsyncTicket&& other) noexcept = default;

uint64_t AsyncTicket::frame_id() const noexcept { return impl_ ? impl_->sub.frame_id : 0u; }

bool AsyncTicket::is_ready() const {
  if (!impl_ || !impl_->sub.cmd_buf) return true;
  return impl_->sub.cmd_buf.status == MTLCommandBufferStatusCompleted ||
         impl_->sub.cmd_buf.status == MTLCommandBufferStatusError;
}

DetectionResult AsyncTicket::wait() {
  if (!impl_ || impl_->consumed || !impl_->owner) {
    throw std::logic_error("AsyncTicket::wait() called on empty or already-consumed ticket");
  }
  impl_->consumed = true;
  struct ReleaseGuard {
    AsyncTicket::Impl* p;
    ~ReleaseGuard() { p->release_once(); }
  } guard{impl_.get()};
  return impl_->owner->collect_submission(impl_->sub);
}

// ---------------------------------------------------------------------------
// GpuAprilTagDetector Public Methods
// ---------------------------------------------------------------------------
GpuAprilTagDetector::GpuAprilTagDetector(const DetectorConfig& config)
    : impl_(std::make_unique<Impl>(config)) {}

GpuAprilTagDetector::~GpuAprilTagDetector() = default;
GpuAprilTagDetector::GpuAprilTagDetector(GpuAprilTagDetector&& other) noexcept = default;
GpuAprilTagDetector& GpuAprilTagDetector::operator=(GpuAprilTagDetector&& other) noexcept = default;

bool GpuAprilTagDetector::is_metal_available() { return detail::MetalContext::is_metal_available(); }

DeviceInfo GpuAprilTagDetector::query_device_info() { return detail::MetalContext::query_device_info(); }

SharedImageBuffer GpuAprilTagDetector::allocate_shared_image(uint32_t width,
                                                             uint32_t height,
                                                             uint32_t row_alignment) {
  if (width == 0 || height == 0) {
    throw std::invalid_argument("SharedImageBuffer dimensions must be non-zero");
  }
  const uint32_t align = std::max(1u, row_alignment);
  const uint32_t stride = ((width + align - 1u) / align) * align;
  const size_t bytes = static_cast<size_t>(stride) * static_cast<size_t>(height);

  @autoreleasepool {
    id<MTLBuffer> buf = [impl_->ctx.device() newBufferWithLength:std::max<size_t>(bytes, 16u)
                                                         options:MTLResourceStorageModeShared];
    if (!buf) {
      throw std::runtime_error("Failed to allocate MTLResourceStorageModeShared image buffer");
    }
    buf.label = @"shared_image_buffer";
    auto buf_impl = std::make_unique<SharedImageBuffer::Impl>();
    buf_impl->buffer = buf;
    buf_impl->width = width;
    buf_impl->height = height;
    buf_impl->stride = stride;
    buf_impl->size_bytes = bytes;
    return SharedImageBuffer(std::move(buf_impl));
  }
}

void GpuAprilTagDetector::warmup(uint32_t width, uint32_t height) {
  if (width == 0 || height == 0) return;
  {
    auto idle_lock = impl_->lock_all_slots_idle();
    if (impl_->config.pipeline_mode == PipelineMode::SparseMegakernel) {
      uint32_t num_pols = 1u;
      size_t pyr_bytes = 0u;
      uint32_t total_tmm = 0u;
      const GpuSparseParams sp =
          impl_->build_sparse_params(width, height, *impl_->slots[0], num_pols, pyr_bytes, total_tmm);
      for (auto& slot : impl_->slots) {
        slot->ensure_sparse_capacity(impl_->ctx.device(), sp, num_pols, pyr_bytes, total_tmm);
      }
    } else {
      const uint32_t work_w =
          std::max(1u, static_cast<uint32_t>(std::floor(width / impl_->config.quad_decimate)));
      const uint32_t work_h =
          std::max(1u, static_cast<uint32_t>(std::floor(height / impl_->config.quad_decimate)));
      for (auto& slot : impl_->slots) {
        slot->ensure_capacity(impl_->ctx.device(), width, height, work_w, work_h, impl_->config.roi.tile_size);
      }
    }
  }
  auto dummy = allocate_shared_image(width, height, 64);
  std::memset(dummy.data(), 128, dummy.size_bytes());
  if (impl_->ctx.all_pipeline_kernels_ready()) {
    (void)detect(dummy);
    reset_temporal_roi();
  }
}

DetectionResult GpuAprilTagDetector::detect(const ImageView& image) {
  return detect(image, std::span<const RoiRect>{});
}

DetectionResult GpuAprilTagDetector::detect(const ImageView& image,
                                            std::span<const RoiRect> external_rois) {
  if (image.empty()) {
    throw std::invalid_argument("GpuAprilTagDetector::detect received empty ImageView");
  }
  @autoreleasepool {
    const uint32_t slot_idx = impl_->acquire_slot();
    struct SlotGuard {
      Impl* owner;
      uint32_t idx;
      ~SlotGuard() { owner->release_slot(idx); }
    } guard{impl_.get(), slot_idx};

    auto& slot = impl_->get_slot(slot_idx);
    if (impl_->config.pipeline_mode != PipelineMode::SparseMegakernel || !external_rois.empty() ||
        impl_->config.capture_debug_buffers) {
      const uint32_t work_w =
          std::max(1u, static_cast<uint32_t>(std::floor(image.width / impl_->config.quad_decimate)));
      const uint32_t work_h =
          std::max(1u, static_cast<uint32_t>(std::floor(image.height / impl_->config.quad_decimate)));
      slot.ensure_capacity(impl_->ctx.device(), image.width, image.height, work_w, work_h,
                           impl_->config.roi.tile_size);
    }

    uint32_t stride = 0;
    double upload_ms = 0.0;
    id<MTLBuffer> in_buf = slot.prepare_input_buffer(impl_->ctx.device(), image, stride, upload_ms);
    auto sub =
        impl_->submit_frame(in_buf, image.width, image.height, stride, slot_idx, upload_ms, external_rois);
    return impl_->collect_submission(sub);
  }
}

DetectionResult GpuAprilTagDetector::detect(const SharedImageBuffer& image) {
  return detect(image, std::span<const RoiRect>{});
}

DetectionResult GpuAprilTagDetector::detect(const SharedImageBuffer& image,
                                            std::span<const RoiRect> external_rois) {
  if (!image.valid()) {
    throw std::invalid_argument("GpuAprilTagDetector::detect received invalid SharedImageBuffer");
  }
  @autoreleasepool {
    const uint32_t slot_idx = impl_->acquire_slot();
    struct SlotGuard {
      Impl* owner;
      uint32_t idx;
      ~SlotGuard() { owner->release_slot(idx); }
    } guard{impl_.get(), slot_idx};

    auto sub = impl_->submit_frame(image.impl_->buffer, image.impl_->width, image.impl_->height,
                                   image.impl_->stride, slot_idx, 0.0, external_rois);
    return impl_->collect_submission(sub);
  }
}

AsyncTicket GpuAprilTagDetector::detect_async(const SharedImageBuffer& image) {
  return detect_async(image, std::span<const RoiRect>{});
}

AsyncTicket GpuAprilTagDetector::detect_async(const SharedImageBuffer& image,
                                              std::span<const RoiRect> external_rois) {
  if (!image.valid()) {
    throw std::invalid_argument("GpuAprilTagDetector::detect_async received invalid SharedImageBuffer");
  }
  @autoreleasepool {
    const uint32_t slot_idx = impl_->acquire_slot();
    try {
      auto sub = impl_->submit_frame(image.impl_->buffer, image.impl_->width, image.impl_->height,
                                     image.impl_->stride, slot_idx, 0.0, external_rois);
      auto ticket_impl = std::make_unique<AsyncTicket::Impl>();
      ticket_impl->owner = impl_.get();
      ticket_impl->sub = std::move(sub);
      return AsyncTicket(std::move(ticket_impl));
    } catch (...) {
      impl_->release_slot(slot_idx);
      throw;
    }
  }
}

std::vector<DetectionResult> GpuAprilTagDetector::detect_batch(
    const std::vector<ImageView>& views) {
  return detect_batch(views, std::span<const CameraIntrinsics>{});
}

std::vector<DetectionResult> GpuAprilTagDetector::detect_batch(
    const std::vector<ImageView>& views,
    std::span<const CameraIntrinsics> per_cam_intrinsics) {
  if (views.empty()) {
    return {};
  }
  if (!per_cam_intrinsics.empty() && per_cam_intrinsics.size() != views.size()) {
    throw std::invalid_argument(
        "GpuAprilTagDetector::detect_batch per_cam_intrinsics size must be empty or match views.size()");
  }
  for (size_t i = 0; i < views.size(); ++i) {
    if (views[i].empty()) {
      throw std::invalid_argument("GpuAprilTagDetector::detect_batch received empty ImageView at index " +
                                  std::to_string(i));
    }
  }

  @autoreleasepool {
    auto slot_idxs = impl_->acquire_slots(views.size());
    struct SlotsGuard {
      Impl* owner;
      const std::vector<uint32_t>* idxs;
      ~SlotsGuard() { owner->release_slots(*idxs); }
    } guard{impl_.get(), &slot_idxs};

    std::vector<Impl::BatchInputDesc> inputs(views.size());
    for (size_t k = 0; k < views.size(); ++k) {
      auto& slot = impl_->get_slot(slot_idxs[k]);
      if (impl_->config.pipeline_mode != PipelineMode::SparseMegakernel ||
          impl_->config.capture_debug_buffers) {
        const uint32_t work_w =
            std::max(1u, static_cast<uint32_t>(std::floor(views[k].width / impl_->config.quad_decimate)));
        const uint32_t work_h =
            std::max(1u, static_cast<uint32_t>(std::floor(views[k].height / impl_->config.quad_decimate)));
        slot.ensure_capacity(impl_->ctx.device(), views[k].width, views[k].height, work_w, work_h,
                             impl_->config.roi.tile_size);
      }

      uint32_t stride = 0;
      double upload_ms = 0.0;
      inputs[k].full_gray_buf = slot.prepare_input_buffer(impl_->ctx.device(), views[k], stride, upload_ms);
      inputs[k].width = views[k].width;
      inputs[k].height = views[k].height;
      inputs[k].stride = stride;
      inputs[k].upload_ms = upload_ms;
      inputs[k].camera = per_cam_intrinsics.empty() ? impl_->config.camera : per_cam_intrinsics[k];
    }
    return impl_->execute_batch(inputs, slot_idxs);
  }
}

std::vector<DetectionResult> GpuAprilTagDetector::detect_batch(
    const std::vector<const SharedImageBuffer*>& views) {
  return detect_batch(views, std::span<const CameraIntrinsics>{});
}

std::vector<DetectionResult> GpuAprilTagDetector::detect_batch(
    const std::vector<const SharedImageBuffer*>& views,
    std::span<const CameraIntrinsics> per_cam_intrinsics) {
  if (views.empty()) {
    return {};
  }
  if (!per_cam_intrinsics.empty() && per_cam_intrinsics.size() != views.size()) {
    throw std::invalid_argument(
        "GpuAprilTagDetector::detect_batch per_cam_intrinsics size must be empty or match views.size()");
  }
  for (size_t i = 0; i < views.size(); ++i) {
    if (views[i] == nullptr || !views[i]->valid()) {
      throw std::invalid_argument(
          "GpuAprilTagDetector::detect_batch received null or invalid SharedImageBuffer at index " +
          std::to_string(i));
    }
  }

  @autoreleasepool {
    auto slot_idxs = impl_->acquire_slots(views.size());
    struct SlotsGuard {
      Impl* owner;
      const std::vector<uint32_t>* idxs;
      ~SlotsGuard() { owner->release_slots(*idxs); }
    } guard{impl_.get(), &slot_idxs};

    std::vector<Impl::BatchInputDesc> inputs(views.size());
    for (size_t k = 0; k < views.size(); ++k) {
      const auto* sb = views[k];
      inputs[k].full_gray_buf = sb->impl_->buffer;
      inputs[k].width = sb->impl_->width;
      inputs[k].height = sb->impl_->height;
      inputs[k].stride = sb->impl_->stride;
      inputs[k].upload_ms = 0.0;
      inputs[k].camera = per_cam_intrinsics.empty() ? impl_->config.camera : per_cam_intrinsics[k];
    }
    return impl_->execute_batch(inputs, slot_idxs);
  }
}

const DetectorConfig& GpuAprilTagDetector::config() const noexcept { return impl_->config; }

void GpuAprilTagDetector::set_roi_config(const RoiConfig& roi_config) {
  auto idle_lock = impl_->lock_all_slots_idle();
  impl_->config.roi = roi_config;
  if (impl_->config.roi.tile_size == 0) {
    impl_->config.roi.tile_size = GPU_APRILTAG_ROI_TILE_SIZE;
  }
  reset_temporal_roi();
}

void GpuAprilTagDetector::reset_temporal_roi() {
  std::lock_guard<std::mutex> lock(impl_->temporal_mutex);
  impl_->last_temporal_hints.clear();
  impl_->temporal_frames_since_refresh = 0;
  impl_->esm_tracks.clear();
  impl_->esm_frames_since_refresh = 0;
  impl_->esm_last_full_w = 0;
  impl_->esm_last_full_h = 0;
}

void GpuAprilTagDetector::add_custom_family(const TagFamilySpec& spec) {
  auto idle_lock = impl_->lock_all_slots_idle();
  impl_->active_families.push_back(spec);
  impl_->rebuild_family_buffers();
}

}  // namespace gpu_apriltags
