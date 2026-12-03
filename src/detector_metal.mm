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

  std::vector<detail::GpuFrameSlot> slots;
  std::mutex slot_mutex;
  std::condition_variable slot_cv;
  std::vector<uint32_t> free_slots;
  uint64_t next_frame_id = 0;

  // Temporal ROI feedback state (protected by temporal_mutex for async safety)
  std::mutex temporal_mutex;
  std::vector<GpuRoiHintRect> last_temporal_hints;
  uint32_t temporal_frames_since_refresh = 0;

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
    slot_cv.notify_one();
  }

  explicit Impl(const DetectorConfig& cfg) : config(cfg), ctx(cfg.shader_dir) {
    if (config.quad_decimate < 1.0f) {
      config.quad_decimate = 1.0f;
    }
    if (config.roi.tile_size == 0) {
      config.roi.tile_size = GPU_APRILTAG_ROI_TILE_SIZE;
    }
    const uint32_t ring_depth = std::clamp(config.inflight_frames, 1u, 3u);
    config.inflight_frames = ring_depth;
    slots.resize(ring_depth);
    free_slots.reserve(ring_depth);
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
      const uint32_t work_w = std::max(1u, static_cast<uint32_t>(std::floor(config.max_width / config.quad_decimate)));
      const uint32_t work_h = std::max(1u, static_cast<uint32_t>(std::floor(config.max_height / config.quad_decimate)));
      for (auto& slot : slots) {
        slot.ensure_capacity(ctx.device(), config.max_width, config.max_height, work_w, work_h, config.roi.tile_size);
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

    out_effective_mode = static_cast<uint32_t>(config.roi.mode);
    return 0;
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
    uint32_t tiles_x = 0;
    uint32_t tiles_y = 0;
    uint32_t work_w = 0;
    uint32_t work_h = 0;
    double upload_ms = 0.0;
    // Per-stage GPU times of the stages already completed (enable_profiling only).
    bool profiled = false;
    StageTimings stage_timings{};
    std::chrono::steady_clock::time_point submit_wall_time;
    id<MTLCommandBuffer> cmd_buf = nil;
    // Keep input buffer alive until GPU finishes (for zero-copy SharedImageBuffer / NoCopy)
    id<MTLBuffer> retained_input = nil;
  };

  Submission submit_frame(id<MTLBuffer> full_gray_buf,
                          uint32_t full_w,
                          uint32_t full_h,
                          uint32_t full_stride,
                          uint32_t slot_idx,
                          double upload_ms,
                          std::span<const RoiRect> external_rois) {
    require_pipeline_ready();

    auto& slot = slots[slot_idx];
    const uint32_t work_w = std::max(1u, static_cast<uint32_t>(std::floor(full_w / config.quad_decimate)));
    const uint32_t work_h = std::max(1u, static_cast<uint32_t>(std::floor(full_h / config.quad_decimate)));
    const uint32_t ts = config.roi.tile_size;
    const uint32_t tiles_x = (work_w + ts - 1u) / ts;
    const uint32_t tiles_y = (work_h + ts - 1u) / ts;
    const uint32_t total_tiles = tiles_x * tiles_y;

    slot.ensure_capacity(ctx.device(), full_w, full_h, work_w, work_h, ts);

    uint32_t effective_roi_mode = 0;
    const uint32_t num_hints = build_roi_hints(slot, full_w, full_h, tiles_x, tiles_y, external_rois, effective_roi_mode);

    const bool need_work_copy = (config.quad_decimate > 1.0f) || (config.quad_sigma != 0.0f);
    const uint32_t work_stride = need_work_copy ? work_w : full_stride;

    const uint64_t fid = next_frame_id++;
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
    params.roi_tile_size = ts;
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
    params.distortion_model = static_cast<uint32_t>(config.camera.model);
    params.cam_fx = config.camera.fx;
    params.cam_fy = config.camera.fy;
    params.cam_cx = config.camera.cx;
    params.cam_cy = config.camera.cy;
    params.cam_k1 = config.camera.k1;
    params.cam_k2 = config.camera.k2;
    params.cam_p1 = config.camera.p1;
    params.cam_p2 = config.camera.p2;
    params.cam_k3 = config.camera.k3;
    params.cam_k4 = config.camera.k4;
    params.cam_k5 = config.camera.k5;
    params.cam_k6 = config.camera.k6;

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

    // Stage 7: GPU NMS deduplication
    [enc setComputePipelineState:ctx.require_pso(detail::KernelNames::kNmsDeduplicateDetections)];
    [enc setBytes:&params length:sizeof(params) atIndex:0];
    [enc setBuffer:slot.detections offset:0 atIndex:1];
    [enc setBuffer:slot.counters offset:0 atIndex:2];
    [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                           indirectBufferOffset:kOffNms
                          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    [enc endEncoding];
    [cb commit];

    Submission sub{};
    sub.frame_id = fid;
    sub.slot_idx = slot_idx;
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

    const auto& slot = slots[sub.slot_idx];
    const auto* c = static_cast<const GpuPipelineCounters*>(slot.counters.contents);
    const auto* gpu_dets = static_cast<const GpuTagDetection*>(slot.detections.contents);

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
    res.stats.timings.total_wall_ms =
        std::chrono::duration<double, std::milli>(wall_end - sub.submit_wall_time).count() + sub.upload_ms;

    const double last_gpu_ms = (sub.cmd_buf.GPUEndTime > sub.cmd_buf.GPUStartTime)
                                   ? (sub.cmd_buf.GPUEndTime - sub.cmd_buf.GPUStartTime) * 1000.0
                                   : 0.0;
    if (sub.profiled) {
      // The last command buffer holds decode + NMS; earlier stages were timed at submit.
      auto& t = res.stats.timings;
      const StageTimings& st = sub.stage_timings;
      t.roi_prefilter_ms = st.roi_prefilter_ms;
      t.threshold_ms = st.threshold_ms;
      t.ccl_ms = st.ccl_ms;
      t.edge_extract_and_sort_ms = st.edge_extract_and_sort_ms;
      t.quad_fit_ms = st.quad_fit_ms;
      t.refine_edges_ms = st.refine_edges_ms;
      t.decode_and_nms_ms = last_gpu_ms;
      t.total_gpu_ms = t.roi_prefilter_ms + t.threshold_ms + t.ccl_ms + t.edge_extract_and_sort_ms +
                       t.quad_fit_ms + t.refine_edges_ms + t.decode_and_nms_ms;
    } else if (last_gpu_ms > 0.0) {
      res.stats.timings.total_gpu_ms = last_gpu_ms;
    }

    if (config.capture_debug_buffers) {
      res.debug = capture_debug(slot, sub, *c);
    }

    const uint32_t count = std::min(c->final_detection_count, slot.max_detections);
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

    update_temporal_hints_from_result(res, sub.tiles_x, sub.tiles_y);
    return res;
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
  auto dummy = allocate_shared_image(width, height, 64);
  std::memset(dummy.data(), 128, dummy.size_bytes());
  if (impl_->ctx.all_pipeline_kernels_ready()) {
    (void)detect(dummy);
    reset_temporal_roi();
  } else {
    const uint32_t work_w =
        std::max(1u, static_cast<uint32_t>(std::floor(width / impl_->config.quad_decimate)));
    const uint32_t work_h =
        std::max(1u, static_cast<uint32_t>(std::floor(height / impl_->config.quad_decimate)));
    for (auto& slot : impl_->slots) {
      slot.ensure_capacity(impl_->ctx.device(), width, height, work_w, work_h, impl_->config.roi.tile_size);
    }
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

    auto& slot = impl_->slots[slot_idx];
    const uint32_t work_w =
        std::max(1u, static_cast<uint32_t>(std::floor(image.width / impl_->config.quad_decimate)));
    const uint32_t work_h =
        std::max(1u, static_cast<uint32_t>(std::floor(image.height / impl_->config.quad_decimate)));
    slot.ensure_capacity(impl_->ctx.device(), image.width, image.height, work_w, work_h,
                         impl_->config.roi.tile_size);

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
  return detect_async(image, external_rois).wait();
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

const DetectorConfig& GpuAprilTagDetector::config() const noexcept { return impl_->config; }

void GpuAprilTagDetector::set_roi_config(const RoiConfig& roi_config) {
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
}

void GpuAprilTagDetector::add_custom_family(const TagFamilySpec& spec) {
  impl_->active_families.push_back(spec);
  impl_->rebuild_family_buffers();
}

}  // namespace gpu_apriltags
