#include "gpu_apriltags/detector.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

#include "gpu_apriltags/gpu_types.h"
#include "gpu_apriltags/tag_families.hpp"
#include "gpu_workspace.hpp"
#include "metal_context.hpp"

namespace gpu_apriltags {

namespace {

constexpr NSUInteger kZeroOffsets[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

// Stack-backed small vector for K <= 8 (zero heap allocations in detect_batch for typical robotics rigs).
template <typename T, size_t InlineCap = 8>
class SmallBuf {
 public:
  explicit SmallBuf(size_t n = 0) : size_(n) {
    if (n > InlineCap) heap_.resize(n);
  }
  size_t size() const noexcept { return size_; }
  bool empty() const noexcept { return size_ == 0; }
  T* data() noexcept { return (size_ <= InlineCap) ? inline_.data() : heap_.data(); }
  const T* data() const noexcept { return (size_ <= InlineCap) ? inline_.data() : heap_.data(); }
  T& operator[](size_t i) noexcept { return data()[i]; }
  const T& operator[](size_t i) const noexcept { return data()[i]; }
  T* begin() noexcept { return data(); }
  T* end() noexcept { return data() + size_; }
  const T* begin() const noexcept { return data(); }
  const T* end() const noexcept { return data() + size_; }

 private:
  size_t size_ = 0;
  std::array<T, InlineCap> inline_{};
  std::vector<T> heap_;
};

}  // namespace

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
  uint32_t allowed_polarity_mask = 1u;
  bool pipeline_ready = false;

  std::vector<std::unique_ptr<detail::GpuFrameSlot>> slots;
  std::vector<id<MTLCommandQueue>> batch_queues;
  std::mutex slot_mutex;
  std::condition_variable slot_cv;
  std::deque<uint32_t> free_slots;  // FIFO ring for safe HybridSpin CB retirement
  uint32_t slot_waiters = 0;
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
    std::array<std::array<float, 2>, 4> corner_vel{};
    bool has_velocity = false;
    uint64_t last_frame_id = 0;
  };

  struct CameraEsmState {
    std::vector<TrackedTagState> tracks;
    uint32_t frames_since_refresh = 0;
    uint32_t last_full_w = 0;
    uint32_t last_full_h = 0;
  };

  std::mutex temporal_mutex;
  std::vector<GpuRoiHintRect> last_temporal_hints;
  uint32_t temporal_frames_since_refresh = 0;
  CameraEsmState single_esm;
  std::vector<CameraEsmState> batch_esm;
  // Reusable host scratch buffers for update_esm_tracks_from_result (zero per-frame heap allocs)
  std::vector<uint8_t> esm_prev_used_scratch;
  std::vector<TrackedTagState> esm_next_tracks_scratch;

  struct AcquiredSlot {
    uint32_t idx = 0;
    detail::GpuFrameSlot* ptr = nullptr;
  };

  static void retire_slot_if_needed(detail::GpuFrameSlot& slot) noexcept {
    if (slot.last_cmd_buf) {
      if (slot.last_cmd_buf.status < MTLCommandBufferStatusCompleted) {
        [slot.last_cmd_buf waitUntilCompleted];
      }
      slot.last_cmd_buf = nil;
    }
    slot.last_retained_input = nil;
  }

  AcquiredSlot acquire_slot() {
    AcquiredSlot out{};
    {
      std::unique_lock<std::mutex> lock(slot_mutex);
      if (free_slots.empty()) {
        ++slot_waiters;
        slot_cv.wait(lock, [&]() { return !free_slots.empty(); });
        --slot_waiters;
      }
      out.idx = free_slots.front();
      free_slots.pop_front();
      out.ptr = slots[out.idx].get();
    }
    retire_slot_if_needed(*out.ptr);
    return out;
  }

  void release_slot(uint32_t idx) noexcept {
    bool wake = false;
    {
      std::lock_guard<std::mutex> lock(slot_mutex);
      free_slots.push_back(idx);
      wake = (slot_waiters > 0u);
    }
    if (wake) {
      slot_cv.notify_all();
    }
  }

  id<MTLCommandQueue> batch_queue_for(size_t k) {
    if (k == 0) return ctx.queue();
    std::lock_guard<std::mutex> lock(slot_mutex);
    if (batch_queues.empty()) {
      batch_queues.push_back(ctx.queue());
    }
    while (batch_queues.size() <= k) {
      id<MTLCommandQueue> q = [ctx.device() newCommandQueue];
      batch_queues.push_back(q ? q : ctx.queue());
    }
    return batch_queues[k];
  }

  SmallBuf<AcquiredSlot> acquire_slots(size_t count) {
    SmallBuf<AcquiredSlot> acquired(count);
    const size_t min_pool =
        (use_hybrid_spin() && count <= 4u &&
         (config.pipeline_mode == PipelineMode::SparseMegakernel ||
          config.roi.mode == RoiMode::DirectEsmTracking))
            ? (count * 2u)
            : count;
    {
      std::unique_lock<std::mutex> lock(slot_mutex);
      if (slots.size() < min_pool) {
        const size_t old_n = slots.size();
        slots.reserve(min_pool);
        for (size_t i = old_n; i < min_pool; ++i) {
          slots.push_back(std::make_unique<detail::GpuFrameSlot>());
          free_slots.push_back(static_cast<uint32_t>(i));
        }
      }
      if (free_slots.size() < count) {
        ++slot_waiters;
        slot_cv.wait(lock, [&]() { return free_slots.size() >= count; });
        --slot_waiters;
      }
      for (size_t i = 0; i < count; ++i) {
        const uint32_t idx = free_slots.front();
        free_slots.pop_front();
        acquired[i] = AcquiredSlot{idx, slots[idx].get()};
      }
    }
    for (size_t i = 0; i < count; ++i) {
      retire_slot_if_needed(*acquired[i].ptr);
    }
    return acquired;
  }

  void release_slots(const SmallBuf<AcquiredSlot>& acquired) noexcept {
    bool wake = false;
    {
      std::lock_guard<std::mutex> lock(slot_mutex);
      for (const auto& s : acquired) {
        free_slots.push_back(s.idx);
      }
      wake = (slot_waiters > 0u);
    }
    if (wake) {
      slot_cv.notify_all();
    }
  }

  // Wait until all in-flight slots are idle, retire any pending HybridSpin CBs, and hold slot_mutex.
  std::unique_lock<std::mutex> lock_all_slots_idle() {
    std::unique_lock<std::mutex> lock(slot_mutex);
    if (free_slots.size() != slots.size()) {
      ++slot_waiters;
      slot_cv.wait(lock, [&]() { return free_slots.size() == slots.size(); });
      --slot_waiters;
    }
    for (auto& s : slots) {
      retire_slot_if_needed(*s);
    }
    return lock;
  }

  bool use_hybrid_spin() const noexcept {
    return config.sync_wait_mode == SyncWaitMode::HybridSpin &&
           !config.enable_profiling &&
           !config.capture_debug_buffers;
  }

  // Encode Metal-spec-coherent GPU->CPU completion signal via per-slot MTLSharedEvent.
  // Metal guarantees all prior GPU writes to shared buffers are flushed to CPU-coherent
  // memory before sync_event.signaledValue becomes visible as >= returned target.
  uint64_t encode_hybrid_spin_signal(detail::GpuFrameSlot& slot, id<MTLCommandBuffer> cb) {
    slot.ensure_sync_event(ctx.device());
    const uint64_t target = ++slot.sync_event_value;
    [cb encodeSignalEvent:slot.sync_event value:target];
    return target;
  }

  // Bounded spin wait on per-slot MTLSharedEvent (>= target); falls back to blocking wait
  // after 2 ms or on command buffer error. Returns true if spin completed before CB teardown.
  static bool wait_hybrid_spin(detail::GpuFrameSlot& slot,
                               uint64_t target,
                               id<MTLCommandBuffer> cb,
                               id<MTLBuffer> retained_input) {
    id<MTLSharedEvent> ev = slot.sync_event;
    if (!ev) {
      [cb waitUntilCompleted];
      slot.last_cmd_buf = nil;
      slot.last_retained_input = nil;
      return false;
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(2);
    uint32_t spins = 0u;
    while (ev.signaledValue < target) {
      if ((++spins & 0x3FFu) == 0u) {
        if (cb.status >= MTLCommandBufferStatusCompleted ||
            std::chrono::steady_clock::now() >= deadline) {
          [cb waitUntilCompleted];
          slot.last_cmd_buf = nil;
          slot.last_retained_input = nil;
          return false;
        }
      }
#if defined(__aarch64__)
      __builtin_arm_yield();
#endif
    }
    if (cb.status < MTLCommandBufferStatusCompleted) {
      slot.last_cmd_buf = cb;
      slot.last_retained_input = retained_input;
      return true;
    }
    slot.last_cmd_buf = nil;
    slot.last_retained_input = nil;
    return false;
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
    pso.nms = ctx.pso(K::kNmsDeduplicateDetections);
    pso.photometric = ctx.pso(K::kPhotometricRefineDetections);
    pso.esm_track = ctx.pso(K::kEsmTrackTags);
    pso.esm_track_pinhole = ctx.pso(K::kEsmTrackTagsPinhole);
    pso.sparse_pyr = ctx.pso(K::kSparsePyramidAndTileGate);
    pso.sparse_ccl = ctx.pso(K::kSparseHa4BlockCcl);
    pso.sparse_stitch = ctx.pso(K::kSparseStitchAndPropose);
    pso.sram_crop = ctx.pso(K::kSramCropRefineAndDecode);
    pipeline_ready = ctx.all_pipeline_kernels_ready();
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
    // HybridSpin rotates >= 2 internal slots FIFO so CB teardown overlaps next frame.
    const uint32_t initial_slots =
        (config.sync_wait_mode == SyncWaitMode::HybridSpin) ? std::max(ring_depth, 2u) : ring_depth;
    slots.reserve(initial_slots);
    for (uint32_t i = 0; i < initial_slots; ++i) {
      slots.push_back(std::make_unique<detail::GpuFrameSlot>());
      free_slots.push_back(i);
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
        const bool need_work_copy = (config.quad_decimate > 1.0f) || (config.quad_sigma != 0.0f);
        const bool need_pyr2x = (config.roi.mode != RoiMode::Disabled) &&
                                (config.quad_decimate <= 1.0f) && (work_w >= 1280u);
        for (auto& slot : slots) {
          slot->ensure_capacity(ctx.device(), config.max_width, config.max_height, work_w, work_h,
                                config.roi.tile_size, need_work_copy, need_pyr2x);
        }
      }
    }
  }

  ~Impl() {
    for (auto& s : slots) {
      retire_slot_if_needed(*s);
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
    uint32_t pol_mask = 0u;
    for (const auto& fam : active_families) {
      const uint32_t offset = static_cast<uint32_t>(flat_codes.size());
      descs.push_back(fam.to_gpu_desc(offset));
      flat_codes.insert(flat_codes.end(), fam.codes.begin(), fam.codes.end());
      pol_mask |= fam.reversed_border ? 2u : 1u;
    }
    allowed_polarity_mask = (pol_mask != 0u) ? pol_mask : 1u;
    family_buffers.upload(ctx.device(), descs, flat_codes);
  }

  void require_pipeline_ready() const {
    if (__builtin_expect(!pipeline_ready, 0)) {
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

  uint32_t pack_esm_tracks_locked(CameraEsmState& state,
                                  detail::GpuFrameSlot& slot,
                                  uint64_t fid,
                                  uint32_t full_w,
                                  uint32_t full_h) const {
    const bool need_keyframe =
        state.tracks.empty() ||
        (state.frames_since_refresh == 0u) ||
        (config.roi.temporal_refresh_interval > 0u &&
         state.frames_since_refresh >= config.roi.temporal_refresh_interval) ||
        (full_w != state.last_full_w) ||
        (full_h != state.last_full_h);
    if (need_keyframe) {
      state.frames_since_refresh = 1u;
      return 0u;
    }

    ++state.frames_since_refresh;
    const uint32_t count = static_cast<uint32_t>(
        std::min<size_t>(state.tracks.size(), std::min<size_t>(slot.max_esm_tracks, slot.max_detections)));
    auto* dst = static_cast<GpuEsmTrackInput*>(slot.esm_inputs.contents);
    for (uint32_t i = 0u; i < count; ++i) {
      const auto& tr = state.tracks[i];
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
      // Note: stage_esm_track.metal computes homography directly from corners; skip copying unused homography[9].
      dst[i] = inp;
    }
    return count;
  }

  uint32_t try_prepare_esm_tracks(detail::GpuFrameSlot& slot,
                                  uint64_t fid,
                                  uint32_t full_w,
                                  uint32_t full_h) {
    std::lock_guard<std::mutex> lock(temporal_mutex);
    return pack_esm_tracks_locked(single_esm, slot, fid, full_w, full_h);
  }

  void update_esm_state_locked(CameraEsmState& state,
                               const DetectionResult& res,
                               uint64_t fid,
                               uint32_t full_w,
                               uint32_t full_h,
                               bool was_esm) {
    if (was_esm && !state.tracks.empty() && fid < state.tracks.front().last_frame_id) {
      return;
    }

    const float max_match_dist = std::max(120.0f, 2.5f * config.roi.esm_max_corner_shift_px);
    const float max_match_dist_sq = max_match_dist * max_match_dist;
    esm_prev_used_scratch.assign(state.tracks.size(), 0u);
    esm_next_tracks_scratch.clear();
    if (esm_next_tracks_scratch.capacity() < res.detections.size()) {
      esm_next_tracks_scratch.reserve(res.detections.size());
    }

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
      st.last_frame_id = fid;

      // Match against previous track for constant-velocity corner prediction
      size_t best_j = state.tracks.size();
      float best_dist_sq = max_match_dist_sq;
      for (size_t j = 0; j < state.tracks.size(); ++j) {
        if (esm_prev_used_scratch[j] != 0u) continue;
        const auto& prev = state.tracks[j];
        if (prev.tag_id != st.tag_id || prev.family_id != st.family_id) continue;
        const float pcx = 0.25f * (prev.corners[0][0] + prev.corners[1][0] +
                                   prev.corners[2][0] + prev.corners[3][0]);
        const float pcy = 0.25f * (prev.corners[0][1] + prev.corners[1][1] +
                                   prev.corners[2][1] + prev.corners[3][1]);
        const float dx = d.center[0] - pcx;
        const float dy = d.center[1] - pcy;
        const float dist_sq = dx * dx + dy * dy;
        if (dist_sq < best_dist_sq) {
          best_dist_sq = dist_sq;
          best_j = j;
        }
      }

      if (best_j < state.tracks.size()) {
        esm_prev_used_scratch[best_j] = 1u;
        const auto& prev = state.tracks[best_j];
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

      esm_next_tracks_scratch.push_back(st);
    }

    state.tracks.swap(esm_next_tracks_scratch);
    state.last_full_w = full_w;
    state.last_full_h = full_h;
    if (!was_esm) {
      state.frames_since_refresh = state.tracks.empty() ? 0u : 1u;
    }
  }

  void update_esm_tracks_from_result(const DetectionResult& res,
                                     uint64_t fid,
                                     uint32_t full_w,
                                     uint32_t full_h,
                                     bool was_esm) {
    if (config.roi.mode != RoiMode::DirectEsmTracking) return;
    std::lock_guard<std::mutex> lock(temporal_mutex);
    update_esm_state_locked(single_esm, res, fid, full_w, full_h, was_esm);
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
    detail::GpuFrameSlot* slot = nullptr;
    uint32_t full_w = 0;
    uint32_t full_h = 0;
    uint32_t full_stride = 0;
    uint32_t tiles_x = 0;
    uint32_t tiles_y = 0;
    uint32_t work_w = 0;
    uint32_t work_h = 0;
    bool is_esm_track = false;
    bool allow_spin = true;
    uint32_t expected_esm_tracks = 0;
    uint64_t spin_target = 0;  // > 0 when HybridSpin MTLSharedEvent signal was encoded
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
    // Official AprilTag 3 uses 2*(2*w + 2*h) = 4*(w + h) because 4+8-conn boundary extraction
    // emits 2-3 edges/pixel along diagonal/large-tag borders.
    params.max_cluster_pixels = std::min(slot.max_edge_points, 4u * (work_w + work_h));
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
    // Wave A interface contract: allowed_polarity_mask in _pad_params[0]
    // (bit 0 = standard black-border family enabled, bit 1 = reversed white-border family enabled).
    params._pad_params[0] = allowed_polarity_mask;
    params._pad_params[1] = 0u;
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

  // Encode all DenseAprilTag3 stages (0-7 + optional 6.5) for ONE camera view onto an active
  // MTLDispatchTypeSerial compute command encoder.
  // Binds slot.frame_params ONCE at buffer(0), uses cached pso.* pointers, emits zero redundant
  // memoryBarrierWithScope calls on tracked serial buffers, and launches NMS directly as (1,1,1).
  void encode_dense_view(id<MTLComputeCommandEncoder> __strong & enc,
                         id<MTLCommandBuffer> __strong & cb,
                         detail::GpuFrameSlot& slot,
                         id<MTLBuffer> full_gray_buf,
                         const GpuFrameParams& params,
                         uint32_t work_w,
                         uint32_t work_h,
                         uint32_t tiles_x,
                         uint32_t tiles_y,
                         uint32_t effective_roi_mode,
                         bool need_work_copy,
                         bool use_pyr2x,
                         bool profiling,
                         StageTimings* stage_timings) const {
    const uint32_t total_tiles = tiles_x * tiles_y;
    std::memcpy(slot.frame_params.contents, &params, sizeof(GpuFrameParams));

    // Bind buffer(0) ONCE for the entire camera pipeline!
    [enc setBuffer:slot.frame_params offset:0 atIndex:0];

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
      if (stage_timings && cb.GPUEndTime > cb.GPUStartTime) {
        stage_timings->*field += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
      }
      cb = [ctx.queue() commandBufferWithUnretainedReferences];
      if (!cb) cb = [ctx.queue() commandBuffer];
      enc = [cb computeCommandEncoder];
      [enc setBuffer:slot.frame_params offset:0 atIndex:0];
    };

    // Stage 0a: Optional decimate / blur (or unsharp mask if quad_sigma < 0).
    id<MTLBuffer> work_gray_buf = full_gray_buf;
    if (need_work_copy) {
      [enc setComputePipelineState:pso.decimate];
      id<MTLBuffer> b[] = {full_gray_buf, slot.work_gray};
      [enc setBuffers:b offsets:kZeroOffsets withRange:NSMakeRange(1, 2)];
      [enc dispatchThreads:MTLSizeMake(work_w, work_h, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
      work_gray_buf = slot.work_gray;
    }

    // Stage 0b: Feasible-region tile scorer (Normalized Multi-Scale Macro Structure Tensor)
    if (effective_roi_mode == GPU_APRILTAG_ROI_MODE_AUTO_TILE) {
      if (use_pyr2x) {
        [enc setComputePipelineState:pso.roi_pyr2x];
        id<MTLBuffer> b1[] = {work_gray_buf, slot.roi_half_gray};
        [enc setBuffers:b1 offsets:kZeroOffsets withRange:NSMakeRange(1, 2)];
        [enc dispatchThreads:MTLSizeMake(work_w / 4u, work_h / 4u, 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

        [enc setComputePipelineState:pso.roi_score_pyr2x];
        id<MTLBuffer> b2[] = {slot.roi_half_gray, slot.tile_mask_raw, slot.roi_tensor_a};
        [enc setBuffers:b2 offsets:kZeroOffsets withRange:NSMakeRange(1, 3)];
        [enc dispatchThreadgroups:MTLSizeMake(tiles_x, tiles_y, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
      } else {
        [enc setComputePipelineState:pso.roi_score];
        id<MTLBuffer> b[] = {work_gray_buf, slot.tile_mask_raw, slot.roi_tensor_a};
        [enc setBuffers:b offsets:kZeroOffsets withRange:NSMakeRange(1, 3)];
        [enc dispatchThreadgroups:MTLSizeMake(tiles_x, tiles_y, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
      }

      [enc setComputePipelineState:pso.roi_pool_h];
      id<MTLBuffer> bh[] = {slot.roi_tensor_a, slot.roi_tensor_b};
      [enc setBuffers:bh offsets:kZeroOffsets withRange:NSMakeRange(1, 2)];
      [enc dispatchThreads:MTLSizeMake(tiles_x, tiles_y, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

      [enc setComputePipelineState:pso.roi_pool_v];
      id<MTLBuffer> bv[] = {slot.roi_tensor_b, slot.tile_mask_raw};
      [enc setBuffers:bv offsets:kZeroOffsets withRange:NSMakeRange(1, 2)];
      [enc dispatchThreads:MTLSizeMake(tiles_x, tiles_y, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    } else {
      // Disabled, TemporalTracking, or ExternalMask (zero image reads)
      [enc setComputePipelineState:pso.roi_raster];
      id<MTLBuffer> br[] = {slot.roi_hints, slot.tile_mask_raw};
      [enc setBuffers:br offsets:kZeroOffsets withRange:NSMakeRange(1, 2)];
      [enc dispatchThreads:MTLSizeMake(tiles_x, tiles_y, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    }

    // Stage 0c: Halo dilation & SIMD compaction
    [enc setComputePipelineState:pso.roi_dilate];
    {
      id<MTLBuffer> b[] = {slot.tile_mask_raw, slot.tile_mask, slot.active_tile_list, slot.counters};
      [enc setBuffers:b offsets:kZeroOffsets withRange:NSMakeRange(1, 4)];
    }
    [enc dispatchThreadgroups:MTLSizeMake((total_tiles + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    // Stage 0d: Write active_tiles_tg indirect args (offset 0)
    [enc setComputePipelineState:pso.roi_args];
    {
      id<MTLBuffer> b[] = {slot.counters, slot.indirect_args};
      [enc setBuffers:b offsets:kZeroOffsets withRange:NSMakeRange(1, 2)];
    }
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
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
    constexpr NSUInteger kOffPhotometric = offsetof(GpuIndirectArgTable, photometric_tg);

    // Stage 1 + 2a (Fused): 16x16 adaptive threshold + tile-local SRAM Union-Find
    [enc setComputePipelineState:pso.thresh_ccl];
    {
      id<MTLBuffer> b[] = {work_gray_buf, slot.active_tile_list, slot.thresh_img,
                           slot.uf_parent, slot.uf_size, slot.root_to_blob};
      [enc setBuffers:b offsets:kZeroOffsets withRange:NSMakeRange(1, 6)];
    }
    [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                           indirectBufferOffset:kOffActiveTiles
                          threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    end_stage(&StageTimings::threshold_ms);

    // Stage 2b: Tile-seam atomic_min stitch (tile_mask gated)
    [enc setComputePipelineState:pso.ccl_seam];
    {
      id<MTLBuffer> b[] = {slot.thresh_img, slot.active_tile_list, slot.uf_parent, slot.tile_mask};
      [enc setBuffers:b offsets:kZeroOffsets withRange:NSMakeRange(1, 4)];
    }
    [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                           indirectBufferOffset:kOffActiveTiles
                          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    // Stage 2c: Path compression & SIMD-coalesced root counting
    [enc setComputePipelineState:pso.ccl_flatten];
    {
      id<MTLBuffer> b[] = {slot.active_tile_list, slot.uf_parent, slot.uf_size};
      [enc setBuffers:b offsets:kZeroOffsets withRange:NSMakeRange(1, 3)];
    }
    [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                           indirectBufferOffset:kOffActiveTiles
                          threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

    // Stage 2d: Blob filtering & dense 16-bit ID compaction
    [enc setComputePipelineState:pso.ccl_compact];
    {
      id<MTLBuffer> b[] = {slot.active_tile_list, slot.uf_parent, slot.uf_size,
                           slot.root_to_blob, slot.counters};
      [enc setBuffers:b offsets:kZeroOffsets withRange:NSMakeRange(1, 5)];
    }
    [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                           indirectBufferOffset:kOffActiveTiles
                          threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    end_stage(&StageTimings::ccl_ms);

    // Stage 3a: Boundary edge extraction (tile_mask gated)
    [enc setComputePipelineState:pso.extract_edges];
    {
      id<MTLBuffer> b[] = {slot.thresh_img, slot.active_tile_list, slot.uf_parent, slot.root_to_blob,
                           slot.edge_points, slot.sort_keys_a, slot.sort_vals_a, slot.counters, slot.tile_mask};
      [enc setBuffers:b offsets:kZeroOffsets withRange:NSMakeRange(1, 9)];
    }
    [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                           indirectBufferOffset:kOffActiveTiles
                          threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

    // Stage 3b-0: Write adaptive edge_sort indirect args
    [enc setComputePipelineState:pso.edge_args];
    {
      id<MTLBuffer> b[] = {slot.counters, slot.indirect_args};
      [enc setBuffers:b offsets:kZeroOffsets withRange:NSMakeRange(1, 2)];
    }
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

    // Stage 3b: Adaptive 8-bit GPU Radix Sort (shifts 0, 16, 8, 24).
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

      [enc setComputePipelineState:pso.radix_hist];
      [enc setBytes:&shift length:sizeof(shift) atIndex:1];
      {
        id<MTLBuffer> b[] = {slot.counters, keys_in, slot.radix_hist};
        [enc setBuffers:b offsets:kZeroOffsets withRange:NSMakeRange(2, 3)];
      }
      [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                             indirectBufferOffset:off_blocks
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      [enc setComputePipelineState:pso.radix_scan_b];
      {
        id<MTLBuffer> b[] = {slot.counters, slot.radix_hist, slot.radix_bucket_totals};
        [enc setBuffers:b offsets:kZeroOffsets withRange:NSMakeRange(1, 3)];
      }
      [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                             indirectBufferOffset:off_scan_b
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      [enc setComputePipelineState:pso.radix_scan_t];
      // counters already at index 1; bind radix_bucket_totals at index 2.
      [enc setBuffer:slot.radix_bucket_totals offset:0 atIndex:2];
      [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                             indirectBufferOffset:off_scan_t
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      [enc setComputePipelineState:pso.radix_scat];
      [enc setBytes:&shift length:sizeof(shift) atIndex:1];
      {
        id<MTLBuffer> b[] = {slot.counters, keys_in, vals_in, slot.radix_hist,
                             slot.radix_bucket_totals, keys_out, vals_out};
        [enc setBuffers:b offsets:kZeroOffsets withRange:NSMakeRange(2, 7)];
      }
      [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                             indirectBufferOffset:off_blocks
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // Stage 3c-1..5: Run-length cluster span detection & compaction
    [enc setComputePipelineState:pso.cluster_cnt];
    {
      id<MTLBuffer> b[] = {slot.counters, slot.sort_keys_a, slot.radix_hist};
      [enc setBuffers:b offsets:kZeroOffsets withRange:NSMakeRange(1, 3)];
    }
    [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                           indirectBufferOffset:kOffEdgeSort
                          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:pso.cluster_scan];
    // counters already at index 1; bind radix_hist at index 2.
    [enc setBuffer:slot.radix_hist offset:0 atIndex:2];
    [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                           indirectBufferOffset:kOffEdgeScanT
                          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:pso.cluster_bounds];
    {
      id<MTLBuffer> b[] = {slot.sort_keys_a, slot.radix_hist, slot.sort_keys_b};
      [enc setBuffers:b offsets:kZeroOffsets withRange:NSMakeRange(2, 3)];
    }
    [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                           indirectBufferOffset:kOffEdgeSort
                          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:pso.cluster_flt];
    {
      id<MTLBuffer> b[] = {slot.sort_keys_a, slot.radix_hist, slot.sort_keys_b,
                           slot.cluster_spans, slot.counters};
      [enc setBuffers:b offsets:kZeroOffsets withRange:NSMakeRange(1, 5)];
    }
    [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                           indirectBufferOffset:kOffEdgeSort
                          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:pso.cluster_args];
    {
      id<MTLBuffer> b[] = {slot.counters, slot.indirect_args};
      [enc setBuffers:b offsets:kZeroOffsets withRange:NSMakeRange(1, 2)];
    }
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    end_stage(&StageTimings::edge_extract_and_sort_ms);

    // Stage 4a: Line fitting & quad extraction (1 TG per valid cluster)
    [enc setComputePipelineState:pso.fit_quads];
    {
      id<MTLBuffer> b[] = {slot.cluster_spans, slot.sort_vals_a, slot.edge_points,
                           slot.candidate_quads, slot.counters};
      [enc setBuffers:b offsets:kZeroOffsets withRange:NSMakeRange(1, 5)];
    }
    [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                           indirectBufferOffset:kOffClusters
                          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    // Stage 4b: Write quads_tg indirect args
    [enc setComputePipelineState:pso.quad_args];
    {
      id<MTLBuffer> b[] = {slot.counters, slot.indirect_args};
      [enc setBuffers:b offsets:kZeroOffsets withRange:NSMakeRange(1, 2)];
    }
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    end_stage(&StageTimings::quad_fit_ms);

    // Stage 5: Optional full-res subpixel gradient edge refinement
    if (params.refine_edges != 0u) {
      [enc setComputePipelineState:pso.refine_edges];
      {
        id<MTLBuffer> b[] = {full_gray_buf, slot.candidate_quads, slot.counters};
        [enc setBuffers:b offsets:kZeroOffsets withRange:NSMakeRange(1, 3)];
      }
      [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                             indirectBufferOffset:kOffQuads
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      end_stage(&StageTimings::refine_edges_ms);
    }

    // Stage 6a: Homography, gray-model bit sampling & parallel Hamming decode
    [enc setComputePipelineState:pso.decode];
    {
      id<MTLBuffer> b[] = {full_gray_buf, slot.candidate_quads, family_buffers.family_descs,
                           family_buffers.family_codes, slot.detections, slot.counters};
      [enc setBuffers:b offsets:kZeroOffsets withRange:NSMakeRange(1, 6)];
    }
    [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                           indirectBufferOffset:kOffQuads
                          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    // Stage 7: GPU NMS deduplication launched directly (1 TG of 64 threads, matching Sparse;
    // eliminates write_nms_indirect_args dispatch and unconditionally populates photometric_tg).
    [enc setComputePipelineState:pso.nms];
    {
      id<MTLBuffer> b[] = {slot.detections, slot.counters, slot.indirect_args};
      [enc setBuffers:b offsets:kZeroOffsets withRange:NSMakeRange(1, 3)];
    }
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    // Stage 6.5 (optional): Single-CB Direct Interior-Edge Photometric Refinement
    if (params.refine_photometric_interior != 0u) {
      end_stage(&StageTimings::decode_and_nms_ms);
      [enc setComputePipelineState:pso.photometric];
      {
        id<MTLBuffer> b[] = {full_gray_buf, family_buffers.family_descs, family_buffers.family_codes,
                             slot.detections, slot.counters};
        [enc setBuffers:b offsets:kZeroOffsets withRange:NSMakeRange(1, 5)];
      }
      [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                             indirectBufferOffset:kOffPhotometric
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
  }

  Submission submit_frame_sparse(id<MTLBuffer> full_gray_buf,
                                 uint32_t full_w,
                                 uint32_t full_h,
                                 uint32_t full_stride,
                                 const AcquiredSlot& acq,
                                 double upload_ms,
                                 uint64_t fid,
                                 bool allow_spin = true) {
    require_pipeline_ready();

    auto& slot = *acq.ptr;
    uint32_t num_pols = 1u;
    size_t pyr_bytes = 0u;
    uint32_t total_tmm = 0u;
    const GpuSparseParams sp = build_sparse_params(full_w, full_h, slot, num_pols, pyr_bytes, total_tmm);
    slot.ensure_sparse_capacity(ctx.device(), sp, num_pols, pyr_bytes, total_tmm);

    const GpuFrameParams params =
        build_sparse_frame_params(slot, sp, full_w, full_h, full_stride, fid, config.camera);

    const auto wall_start = std::chrono::steady_clock::now();

    std::memset(slot.counters.contents, 0, sizeof(GpuPipelineCounters));
    std::memcpy(slot.frame_params.contents, &params, sizeof(GpuFrameParams));
    std::memcpy(static_cast<uint8_t*>(slot.frame_params.contents) + detail::GpuFrameSlot::kSparseParamsOffset,
                &sp, sizeof(GpuSparseParams));

    id<MTLCommandBuffer> cb = [ctx.queue() commandBufferWithUnretainedReferences];
    if (!cb) cb = [ctx.queue() commandBuffer];
    const bool profiling = config.enable_profiling;
    if (profiling) cb.label = @"gpu_apriltags_sparse_frame";

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (profiling) enc.label = @"apriltag_sparse_megakernel";

    // Hoist buffer(0) = GpuFrameParams and buffer(1) = GpuSparseParams once across S1..S2b!
    [enc setBuffer:slot.frame_params offset:0 atIndex:0];
    [enc setBuffer:slot.frame_params offset:detail::GpuFrameSlot::kSparseParamsOffset atIndex:1];

    StageTimings stage_timings{};
    auto end_stage = [&](double StageTimings::* field, bool rebind_sp) {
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
      cb = [ctx.queue() commandBufferWithUnretainedReferences];
      if (!cb) cb = [ctx.queue() commandBuffer];
      enc = [cb computeCommandEncoder];
      [enc setBuffer:slot.frame_params offset:0 atIndex:0];
      if (rebind_sp) {
        [enc setBuffer:slot.frame_params offset:detail::GpuFrameSlot::kSparseParamsOffset atIndex:1];
      }
    };

    constexpr NSUInteger kOffCrops = offsetof(GpuIndirectArgTable, crops_tg);
    constexpr NSUInteger kOffPhotometric = offsetof(GpuIndirectArgTable, photometric_tg);

    // Dispatch 1 (S1): Sparse multi-scale pyramid L0..L3 + regional noise + 4x4 tile min/max
    [enc setComputePipelineState:pso.sparse_pyr];
    {
      id<MTLBuffer> b[] = {full_gray_buf, slot.sparse_pyr, slot.sparse_tile_mm, slot.sparse_region_noise};
      [enc setBuffers:b offsets:kZeroOffsets withRange:NSMakeRange(2, 4)];
    }
    [enc dispatchThreadgroups:MTLSizeMake(sp.lvl_blk_w[0], sp.lvl_blk_h[0], 1)
        threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    end_stage(&StageTimings::roi_prefilter_ms, true);

    // Dispatch 2 (S2a): HA4 warp-run-length CCL per 32x32 block across L0..L3
    // Buffers 0..5 already bound (unless profiling restarted encoder).
    [enc setComputePipelineState:pso.sparse_ccl];
    if (profiling) {
      id<MTLBuffer> b[] = {full_gray_buf, slot.sparse_pyr, slot.sparse_tile_mm, slot.sparse_region_noise};
      [enc setBuffers:b offsets:kZeroOffsets withRange:NSMakeRange(2, 4)];
    }
    {
      id<MTLBuffer> b[] = {slot.sparse_block_active, slot.sparse_border_blocks, slot.sparse_border_ids,
                           slot.sparse_blobs, slot.sparse_raw_crops, slot.counters};
      [enc setBuffers:b offsets:kZeroOffsets withRange:NSMakeRange(6, 6)];
    }
    [enc dispatchThreadgroups:MTLSizeMake(sp.total_blocks_per_pol, 1, num_pols)
        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    end_stage(&StageTimings::threshold_ms, true);

    // Dispatch 3 (S2b): Seam stitching + bbox merge + cross-scale dedup + crops_tg indirect args
    [enc setComputePipelineState:pso.sparse_stitch];
    {
      id<MTLBuffer> b[] = {slot.sparse_block_active, slot.sparse_border_blocks, slot.sparse_border_ids,
                           slot.sparse_blobs, slot.sparse_raw_crops, slot.sparse_crops,
                           slot.counters, slot.indirect_args};
      [enc setBuffers:b offsets:kZeroOffsets withRange:NSMakeRange(2, 8)];
    }
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    end_stage(&StageTimings::ccl_ms, false);

    // Dispatch 4 (S3): <= 16 KB SRAM crop quad-fit + full-res Stage 5 refine + Stage 6 decode
    [enc setComputePipelineState:pso.sram_crop];
    {
      id<MTLBuffer> b[] = {full_gray_buf, slot.sparse_crops, family_buffers.family_descs,
                           family_buffers.family_codes, slot.detections, slot.counters};
      [enc setBuffers:b offsets:kZeroOffsets withRange:NSMakeRange(1, 6)];
    }
    [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                           indirectBufferOffset:kOffCrops
                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    end_stage(&StageTimings::refine_edges_ms, false);

    // Dispatch 5 (S4): GPU NMS deduplication + photometric_tg indirect args (1 TG of 64 threads)
    [enc setComputePipelineState:pso.nms];
    {
      id<MTLBuffer> b[] = {slot.detections, slot.counters, slot.indirect_args};
      [enc setBuffers:b offsets:kZeroOffsets withRange:NSMakeRange(1, 3)];
    }
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    // Optional Stage 6.5: Single-CB Direct Interior-Edge Photometric Refinement
    if (config.refine_photometric_interior) {
      end_stage(&StageTimings::decode_and_nms_ms, false);
      [enc setComputePipelineState:pso.photometric];
      {
        id<MTLBuffer> b[] = {full_gray_buf, family_buffers.family_descs, family_buffers.family_codes,
                             slot.detections, slot.counters};
        [enc setBuffers:b offsets:kZeroOffsets withRange:NSMakeRange(1, 5)];
      }
      [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                             indirectBufferOffset:kOffPhotometric
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    [enc endEncoding];
    const bool spin = allow_spin && use_hybrid_spin();
    const uint64_t spin_target = spin ? encode_hybrid_spin_signal(slot, cb) : 0u;
    [cb commit];

    Submission sub{};
    sub.frame_id = fid;
    sub.slot_idx = acq.idx;
    sub.slot = acq.ptr;
    sub.full_w = full_w;
    sub.full_h = full_h;
    sub.full_stride = full_stride;
    sub.tiles_x = sp.lvl_tile_w[0];
    sub.tiles_y = sp.lvl_tile_h[0];
    sub.work_w = full_w;
    sub.work_h = full_h;
    sub.allow_spin = allow_spin;
    sub.spin_target = spin_target;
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
                          const AcquiredSlot& acq,
                          double upload_ms,
                          std::span<const RoiRect> external_rois,
                          bool force_full = false,
                          uint64_t override_fid = UINT64_MAX,
                          bool allow_spin = true) {
    require_pipeline_ready();

    auto& slot = *acq.ptr;
    const uint32_t work_w = std::max(1u, static_cast<uint32_t>(std::floor(full_w / config.quad_decimate)));
    const uint32_t work_h = std::max(1u, static_cast<uint32_t>(std::floor(full_h / config.quad_decimate)));
    const uint32_t ts = config.roi.tile_size;
    const uint32_t tiles_x = (work_w + ts - 1u) / ts;
    const uint32_t tiles_y = (work_h + ts - 1u) / ts;
    const uint64_t fid =
        (override_fid != UINT64_MAX) ? override_fid : next_frame_id.fetch_add(1u, std::memory_order_relaxed);

    // Fast 1-kernel Direct ESM Tracking path (composes with BOTH DenseAprilTag3 and SparseMegakernel keyframes!)
    if (!force_full && config.roi.mode == RoiMode::DirectEsmTracking &&
        external_rois.empty() && !config.capture_debug_buffers) {
      slot.ensure_esm_capacity(ctx.device());
      const uint32_t num_tracks = try_prepare_esm_tracks(slot, fid, full_w, full_h);
      if (num_tracks > 0u) {
        const GpuFrameParams params = build_frame_params(
            slot, full_w, full_h, full_stride, work_w, work_h, full_stride,
            tiles_x, tiles_y, GPU_APRILTAG_ROI_MODE_DIRECT_ESM, 0u, fid, config.camera);

        const auto wall_start = std::chrono::steady_clock::now();
        std::memset(slot.counters.contents, 0, sizeof(GpuPipelineCounters));
        std::memcpy(slot.frame_params.contents, &params, sizeof(GpuFrameParams));

        id<MTLCommandBuffer> cb = [ctx.queue() commandBufferWithUnretainedReferences];
        if (!cb) cb = [ctx.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        id<MTLComputePipelineState> esm_pso =
            (config.camera.model == DistortionModel::None) ? pso.esm_track_pinhole : pso.esm_track;
        [enc setComputePipelineState:esm_pso];
        {
          id<MTLBuffer> b[] = {slot.frame_params, full_gray_buf, slot.esm_inputs,
                               family_buffers.family_descs, slot.detections, slot.counters};
          [enc setBuffers:b offsets:kZeroOffsets withRange:NSMakeRange(0, 6)];
        }
        [enc setBytes:&num_tracks length:sizeof(num_tracks) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(num_tracks, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        const bool spin = allow_spin && use_hybrid_spin();
        const uint64_t spin_target = spin ? encode_hybrid_spin_signal(slot, cb) : 0u;
        [cb commit];

        Submission sub{};
        sub.frame_id = fid;
        sub.slot_idx = acq.idx;
        sub.slot = acq.ptr;
        sub.full_w = full_w;
        sub.full_h = full_h;
        sub.full_stride = full_stride;
        sub.tiles_x = tiles_x;
        sub.tiles_y = tiles_y;
        sub.work_w = work_w;
        sub.work_h = work_h;
        sub.is_esm_track = true;
        sub.allow_spin = allow_spin;
        sub.expected_esm_tracks = num_tracks;
        sub.spin_target = spin_target;
        sub.upload_ms = upload_ms;
        sub.submit_wall_time = wall_start;
        sub.cmd_buf = cb;
        sub.retained_input = full_gray_buf;
        return sub;
      }
    }

    if (config.pipeline_mode == PipelineMode::SparseMegakernel && external_rois.empty() &&
        !config.capture_debug_buffers) {
      return submit_frame_sparse(full_gray_buf, full_w, full_h, full_stride, acq, upload_ms, fid, allow_spin);
    }

    const bool need_work_copy = (config.quad_decimate > 1.0f) || (config.quad_sigma != 0.0f);
    const uint32_t work_stride = need_work_copy ? work_w : full_stride;

    // Ensure baseline dense buffers (with lazy work_gray only when needed).
    slot.ensure_capacity(ctx.device(), full_w, full_h, work_w, work_h, ts, need_work_copy, false);

    uint32_t effective_roi_mode = 0;
    const uint32_t num_hints = build_roi_hints(slot, full_w, full_h, tiles_x, tiles_y, external_rois, effective_roi_mode);

    const bool use_pyr2x = (effective_roi_mode == GPU_APRILTAG_ROI_MODE_AUTO_TILE) &&
                           (config.quad_decimate <= 1.0f) && (work_w >= 1280u) &&
                           ((work_w % 4u) == 0u) && ((work_h % 4u) == 0u) && ((work_stride % 4u) == 0u);
    if (use_pyr2x) {
      slot.ensure_roi_half_gray(ctx.device(), work_w, work_h);
    }

    const GpuFrameParams params = build_frame_params(
        slot, full_w, full_h, full_stride, work_w, work_h, work_stride,
        tiles_x, tiles_y, effective_roi_mode, num_hints, fid, config.camera);

    const auto wall_start = std::chrono::steady_clock::now();

    // Zero shared counters directly in unified memory (10 ns; eliminates Blit->Compute switch on fast path).
    std::memset(slot.counters.contents, 0, sizeof(GpuPipelineCounters));

    id<MTLCommandBuffer> cb = [ctx.queue() commandBufferWithUnretainedReferences];
    if (!cb) cb = [ctx.queue() commandBuffer];
    const bool profiling = config.enable_profiling;
    if (profiling) cb.label = @"gpu_apriltags_frame";

    if (config.capture_debug_buffers) {
      id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
      blit.label = @"pre_stage_debug_clear";
      const size_t work_px = static_cast<size_t>(work_w) * static_cast<size_t>(work_h);
      [blit fillBuffer:slot.thresh_img range:NSMakeRange(0, work_px) value:127];
      [blit fillBuffer:slot.uf_parent range:NSMakeRange(0, work_px * sizeof(uint32_t)) value:0xFF];
      [blit endEncoding];
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (profiling) enc.label = @"apriltag_pipeline_0_to_7";

    StageTimings stage_timings{};
    encode_dense_view(enc, cb, slot, full_gray_buf, params, work_w, work_h, tiles_x, tiles_y,
                      effective_roi_mode, need_work_copy, use_pyr2x, profiling, &stage_timings);

    [enc endEncoding];
    const bool spin = allow_spin && use_hybrid_spin();
    const uint64_t spin_target = spin ? encode_hybrid_spin_signal(slot, cb) : 0u;
    [cb commit];

    Submission sub{};
    sub.frame_id = fid;
    sub.slot_idx = acq.idx;
    sub.slot = acq.ptr;
    sub.full_w = full_w;
    sub.full_h = full_h;
    sub.full_stride = full_stride;
    sub.tiles_x = tiles_x;
    sub.tiles_y = tiles_y;
    sub.work_w = work_w;
    sub.work_h = work_h;
    sub.allow_spin = allow_spin;
    sub.spin_target = spin_target;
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
    auto& slot = *sub.slot;
    bool spun_early = false;
    if (sub.spin_target > 0u) {
      spun_early = wait_hybrid_spin(slot, sub.spin_target, sub.cmd_buf, sub.retained_input);
    } else {
      [sub.cmd_buf waitUntilCompleted];
    }
    const auto wall_end = std::chrono::steady_clock::now();

    if (!spun_early && sub.cmd_buf.status == MTLCommandBufferStatusError) {
      std::string msg = sub.cmd_buf.error ? std::string(sub.cmd_buf.error.localizedDescription.UTF8String)
                                          : "unknown Metal execution error";
      throw std::runtime_error("Metal command buffer failed: " + msg);
    }

    const auto* c = static_cast<const GpuPipelineCounters*>(slot.counters.contents);
    const auto* gpu_dets = static_cast<const GpuTagDetection*>(slot.detections.contents);

    const double wall_ms_this =
        std::chrono::duration<double, std::milli>(wall_end - sub.submit_wall_time).count();
    const double last_gpu_ms = (!spun_early && sub.cmd_buf.GPUEndTime > sub.cmd_buf.GPUStartTime)
                                   ? (sub.cmd_buf.GPUEndTime - sub.cmd_buf.GPUStartTime) * 1000.0
                                   : 0.0;

    // Automatic full-detection fallback if any tracked tag lost lock in DirectEsmTracking!
    if (sub.is_esm_track && c->final_detection_count < sub.expected_esm_tracks) {
      retire_slot_if_needed(slot);
      auto fb_sub = submit_frame(sub.retained_input, sub.full_w, sub.full_h, sub.full_stride,
                                 AcquiredSlot{sub.slot_idx, sub.slot}, 0.0, std::span<const RoiRect>{},
                                 /*force_full=*/true, sub.frame_id, sub.allow_spin);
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
    res.stats.raw_detections = std::min(c->raw_detection_count, slot.max_detections);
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
    bool is_external_nocopy = false;
    CameraIntrinsics camera{};
  };

  // Single-CB concurrent multi-camera Direct ESM tracking (all K cameras in 1 command buffer!).
  // Returns true + populates `out_results` when all K cameras ran via ESM (with automatic per-cam fallback on miss).
  bool try_execute_batch_esm(const SmallBuf<BatchInputDesc>& inputs,
                             const SmallBuf<AcquiredSlot>& acqs,
                             std::vector<DetectionResult>& out_results) {
    const size_t K = inputs.size();
    if (K == 0 || config.roi.mode != RoiMode::DirectEsmTracking || config.capture_debug_buffers) {
      return false;
    }

    SmallBuf<uint32_t> expected_tracks(K);
    SmallBuf<uint64_t> fids(K);
    bool all_ready = true;
    {
      std::lock_guard<std::mutex> lock(temporal_mutex);
      if (batch_esm.size() != K) {
        return false;
      }
      for (size_t k = 0; k < K; ++k) {
        const auto& st = batch_esm[k];
        if (st.tracks.empty() ||
            st.frames_since_refresh == 0u ||
            (config.roi.temporal_refresh_interval > 0u &&
             st.frames_since_refresh >= config.roi.temporal_refresh_interval) ||
            inputs[k].width != st.last_full_w ||
            inputs[k].height != st.last_full_h) {
          all_ready = false;
          break;
        }
      }
      if (!all_ready) {
        for (size_t k = 0; k < K; ++k) {
          batch_esm[k].frames_since_refresh = 1u;
        }
        return false;
      }
      for (size_t k = 0; k < K; ++k) {
        acqs[k].ptr->ensure_esm_capacity(ctx.device());
        fids[k] = next_frame_id.fetch_add(1u, std::memory_order_relaxed);
        expected_tracks[k] =
            pack_esm_tracks_locked(batch_esm[k], *acqs[k].ptr, fids[k], inputs[k].width, inputs[k].height);
        if (expected_tracks[k] == 0u) {
          all_ready = false;
        }
      }
    }
    if (!all_ready) {
      return false;
    }

    require_pipeline_ready();
    const uint32_t ts = config.roi.tile_size;
    for (size_t k = 0; k < K; ++k) {
      auto& slot = *acqs[k].ptr;
      const uint32_t work_w = std::max(1u, static_cast<uint32_t>(std::floor(inputs[k].width / config.quad_decimate)));
      const uint32_t work_h = std::max(1u, static_cast<uint32_t>(std::floor(inputs[k].height / config.quad_decimate)));
      const uint32_t tiles_x = (work_w + ts - 1u) / ts;
      const uint32_t tiles_y = (work_h + ts - 1u) / ts;
      const GpuFrameParams params = build_frame_params(
          slot, inputs[k].width, inputs[k].height, inputs[k].stride, work_w, work_h, inputs[k].stride,
          tiles_x, tiles_y, GPU_APRILTAG_ROI_MODE_DIRECT_ESM, 0u, fids[k], inputs[k].camera);
      std::memset(slot.counters.contents, 0, sizeof(GpuPipelineCounters));
      std::memcpy(slot.frame_params.contents, &params, sizeof(GpuFrameParams));
    }

    const auto wall_start = std::chrono::steady_clock::now();

    id<MTLCommandBuffer> cb = [ctx.queue() commandBufferWithUnretainedReferences];
    if (!cb) cb = [ctx.queue() commandBuffer];
    id<MTLComputeCommandEncoder> enc =
        [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    if (!enc) enc = [cb computeCommandEncoder];

    id<MTLComputePipelineState> cur_pso = nil;
    for (size_t k = 0; k < K; ++k) {
      auto& slot = *acqs[k].ptr;
      id<MTLComputePipelineState> want_pso =
          (inputs[k].camera.model == DistortionModel::None) ? pso.esm_track_pinhole : pso.esm_track;
      if (want_pso != cur_pso) {
        [enc setComputePipelineState:want_pso];
        cur_pso = want_pso;
      }
      id<MTLBuffer> b[] = {slot.frame_params, inputs[k].full_gray_buf, slot.esm_inputs,
                           family_buffers.family_descs, slot.detections, slot.counters};
      [enc setBuffers:b offsets:kZeroOffsets withRange:NSMakeRange(0, 6)];
      const uint32_t ntr = expected_tracks[k];
      [enc setBytes:&ntr length:sizeof(ntr) atIndex:6];
      [enc dispatchThreadgroups:MTLSizeMake(ntr, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    [enc endEncoding];

    bool can_spin = use_hybrid_spin();
    for (size_t k = 0; k < K && can_spin; ++k) {
      if (inputs[k].is_external_nocopy) can_spin = false;
    }
    const uint64_t spin_target = can_spin ? encode_hybrid_spin_signal(*acqs[K - 1u].ptr, cb) : 0u;
    [cb commit];

    bool spun_early = false;
    if (can_spin) {
      spun_early = wait_hybrid_spin(*acqs[K - 1u].ptr, spin_target, cb, inputs[K - 1u].full_gray_buf);
      if (spun_early) {
        for (size_t k = 0; k + 1u < K; ++k) {
          acqs[k].ptr->last_cmd_buf = cb;
          acqs[k].ptr->last_retained_input = inputs[k].full_gray_buf;
        }
      }
    } else {
      [cb waitUntilCompleted];
    }
    const auto wall_end = std::chrono::steady_clock::now();

    if (!spun_early && cb.status == MTLCommandBufferStatusError) {
      std::string msg = cb.error ? std::string(cb.error.localizedDescription.UTF8String)
                                 : "unknown Metal execution error";
      throw std::runtime_error("Metal batch ESM command buffer failed: " + msg);
    }

    const double batch_wall_ms = std::chrono::duration<double, std::milli>(wall_end - wall_start).count();
    const double batch_gpu_ms =
        (!spun_early && cb.GPUEndTime > cb.GPUStartTime) ? (cb.GPUEndTime - cb.GPUStartTime) * 1000.0 : 0.0;
    const double inv_k = 1.0 / static_cast<double>(K);

    out_results.clear();
    out_results.resize(K);
    for (size_t k = 0; k < K; ++k) {
      auto& slot = *acqs[k].ptr;
      const auto* c = static_cast<const GpuPipelineCounters*>(slot.counters.contents);
      if (c->final_detection_count < expected_tracks[k]) {
        // Per-camera fallback to full detection only for cameras that lost track!
        retire_slot_if_needed(slot);
        const CameraIntrinsics saved_cam = inputs[k].camera;
        SmallBuf<BatchInputDesc> fb_in(1);
        fb_in[0] = inputs[k];
        fb_in[0].camera = saved_cam;
        SmallBuf<AcquiredSlot> fb_acq(1);
        fb_acq[0] = acqs[k];
        auto fb_res = (config.pipeline_mode == PipelineMode::SparseMegakernel)
                          ? execute_batch_sparse(fb_in, fb_acq, /*update_batch_esm=*/false)
                          : execute_batch_dense(fb_in, fb_acq, /*allow_single_temporal=*/false);
        out_results[k] = std::move(fb_res[0]);
        out_results[k].stats.timings.total_wall_ms += batch_wall_ms * inv_k;
        out_results[k].stats.timings.total_gpu_ms += batch_gpu_ms * inv_k;
        std::lock_guard<std::mutex> lock(temporal_mutex);
        if (batch_esm.size() == K) {
          update_esm_state_locked(batch_esm[k], out_results[k], fids[k], inputs[k].width, inputs[k].height,
                                  /*was_esm=*/false);
        }
        continue;
      }

      const auto* gpu_dets = static_cast<const GpuTagDetection*>(slot.detections.contents);
      auto& res = out_results[k];
      res.stats.raw_detections = std::min(c->raw_detection_count, slot.max_detections);
      res.stats.final_detections = c->final_detection_count;
      res.stats.overflow_flags = c->overflow_flags;
      res.stats.timings.upload_ms = inputs[k].upload_ms;
      res.stats.timings.total_wall_ms = batch_wall_ms * inv_k + inputs[k].upload_ms;
      res.stats.timings.total_gpu_ms = batch_gpu_ms * inv_k;
      read_detections_from_slot(std::min(expected_tracks[k], slot.max_detections), gpu_dets, res);

      std::lock_guard<std::mutex> lock(temporal_mutex);
      if (batch_esm.size() == K) {
        update_esm_state_locked(batch_esm[k], res, fids[k], inputs[k].width, inputs[k].height, /*was_esm=*/true);
      }
    }
    return true;
  }

  // Single-command-buffer, stage-interleaved concurrent multi-camera execution for SparseMegakernel.
  std::vector<DetectionResult> execute_batch_sparse(const SmallBuf<BatchInputDesc>& inputs,
                                                    const SmallBuf<AcquiredSlot>& acqs,
                                                    bool update_batch_esm = true) {
    require_pipeline_ready();
    const size_t K = inputs.size();
    if (K == 0) return {};

    struct PreparedSparse {
      detail::GpuFrameSlot* slot = nullptr;
      id<MTLBuffer> full_gray_buf = nil;
      GpuSparseParams sp{};
      GpuFrameParams params{};
      uint32_t num_pols = 1u;
      uint64_t fid = 0;
      double upload_ms = 0.0;
    };

    SmallBuf<PreparedSparse> prep(K);
    for (size_t k = 0; k < K; ++k) {
      auto& p = prep[k];
      p.slot = acqs[k].ptr;
      p.full_gray_buf = inputs[k].full_gray_buf;
      p.upload_ms = inputs[k].upload_ms;

      size_t pyr_bytes = 0u;
      uint32_t total_tmm = 0u;
      p.sp = build_sparse_params(inputs[k].width, inputs[k].height, *p.slot, p.num_pols, pyr_bytes, total_tmm);
      p.slot->ensure_sparse_capacity(ctx.device(), p.sp, p.num_pols, pyr_bytes, total_tmm);
      p.fid = next_frame_id.fetch_add(1u, std::memory_order_relaxed);
      p.params = build_sparse_frame_params(
          *p.slot, p.sp, inputs[k].width, inputs[k].height, inputs[k].stride, p.fid, inputs[k].camera);
      std::memset(p.slot->counters.contents, 0, sizeof(GpuPipelineCounters));
      std::memcpy(p.slot->frame_params.contents, &p.params, sizeof(GpuFrameParams));
      std::memcpy(static_cast<uint8_t*>(p.slot->frame_params.contents) + detail::GpuFrameSlot::kSparseParamsOffset,
                  &p.sp, sizeof(GpuSparseParams));
    }

    const auto wall_start = std::chrono::steady_clock::now();

    id<MTLCommandBuffer> cb = [ctx.queue() commandBufferWithUnretainedReferences];
    if (!cb) cb = [ctx.queue() commandBuffer];

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    if (!enc) enc = [cb computeCommandEncoder];

    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    constexpr NSUInteger kOffCrops = offsetof(GpuIndirectArgTable, crops_tg);
    constexpr NSUInteger kOffPhotometric = offsetof(GpuIndirectArgTable, photometric_tg);
    constexpr NSUInteger kParamSpOffsets[2] = {0, detail::GpuFrameSlot::kSparseParamsOffset};

    // S1: Sparse pyramid + tile gate across all K views concurrently
    [enc setComputePipelineState:pso.sparse_pyr];
    for (size_t k = 0; k < K; ++k) {
      auto& p = prep[k];
      auto& slot = *p.slot;
      id<MTLBuffer> bp[] = {slot.frame_params, slot.frame_params};
      [enc setBuffers:bp offsets:kParamSpOffsets withRange:NSMakeRange(0, 2)];
      id<MTLBuffer> b[] = {p.full_gray_buf, slot.sparse_pyr, slot.sparse_tile_mm, slot.sparse_region_noise};
      [enc setBuffers:b offsets:kZeroOffsets withRange:NSMakeRange(2, 4)];
      [enc dispatchThreadgroups:MTLSizeMake(p.sp.lvl_blk_w[0], p.sp.lvl_blk_h[0], 1)
          threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    }
    barrier();

    // S2a: HA4 block CCL across all K views concurrently
    [enc setComputePipelineState:pso.sparse_ccl];
    for (size_t k = 0; k < K; ++k) {
      auto& p = prep[k];
      auto& slot = *p.slot;
      id<MTLBuffer> bp[] = {slot.frame_params, slot.frame_params};
      [enc setBuffers:bp offsets:kParamSpOffsets withRange:NSMakeRange(0, 2)];
      id<MTLBuffer> b[] = {p.full_gray_buf, slot.sparse_pyr, slot.sparse_tile_mm, slot.sparse_region_noise,
                           slot.sparse_block_active, slot.sparse_border_blocks, slot.sparse_border_ids,
                           slot.sparse_blobs, slot.sparse_raw_crops, slot.counters};
      [enc setBuffers:b offsets:kZeroOffsets withRange:NSMakeRange(2, 10)];
      [enc dispatchThreadgroups:MTLSizeMake(p.sp.total_blocks_per_pol, 1, p.num_pols)
          threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    }
    barrier();

    // S2b: Seam stitch & crop proposal across all K views concurrently
    [enc setComputePipelineState:pso.sparse_stitch];
    for (size_t k = 0; k < K; ++k) {
      auto& p = prep[k];
      auto& slot = *p.slot;
      id<MTLBuffer> bp[] = {slot.frame_params, slot.frame_params};
      [enc setBuffers:bp offsets:kParamSpOffsets withRange:NSMakeRange(0, 2)];
      id<MTLBuffer> b[] = {slot.sparse_block_active, slot.sparse_border_blocks, slot.sparse_border_ids,
                           slot.sparse_blobs, slot.sparse_raw_crops, slot.sparse_crops,
                           slot.counters, slot.indirect_args};
      [enc setBuffers:b offsets:kZeroOffsets withRange:NSMakeRange(2, 8)];
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    }
    barrier();

    // S3: SRAM crop quad-fit + Stage 5 refine + Stage 6 decode across all K views concurrently
    [enc setComputePipelineState:pso.sram_crop];
    {
      id<MTLBuffer> bf[] = {family_buffers.family_descs, family_buffers.family_codes};
      [enc setBuffers:bf offsets:kZeroOffsets withRange:NSMakeRange(3, 2)];
    }
    for (size_t k = 0; k < K; ++k) {
      auto& p = prep[k];
      auto& slot = *p.slot;
      id<MTLBuffer> b0[] = {slot.frame_params, p.full_gray_buf, slot.sparse_crops};
      [enc setBuffers:b0 offsets:kZeroOffsets withRange:NSMakeRange(0, 3)];
      id<MTLBuffer> b5[] = {slot.detections, slot.counters};
      [enc setBuffers:b5 offsets:kZeroOffsets withRange:NSMakeRange(5, 2)];
      [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                             indirectBufferOffset:kOffCrops
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    barrier();

    // S4: GPU NMS deduplication across all K views concurrently
    [enc setComputePipelineState:pso.nms];
    for (size_t k = 0; k < K; ++k) {
      auto& slot = *prep[k].slot;
      id<MTLBuffer> b[] = {slot.frame_params, slot.detections, slot.counters, slot.indirect_args};
      [enc setBuffers:b offsets:kZeroOffsets withRange:NSMakeRange(0, 4)];
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }

    // Optional Stage 6.5: Photometric interior-edge refinement across all K views concurrently
    if (config.refine_photometric_interior) {
      barrier();
      [enc setComputePipelineState:pso.photometric];
      {
        id<MTLBuffer> bf[] = {family_buffers.family_descs, family_buffers.family_codes};
        [enc setBuffers:bf offsets:kZeroOffsets withRange:NSMakeRange(2, 2)];
      }
      for (size_t k = 0; k < K; ++k) {
        auto& p = prep[k];
        auto& slot = *p.slot;
        id<MTLBuffer> b0[] = {slot.frame_params, p.full_gray_buf};
        [enc setBuffers:b0 offsets:kZeroOffsets withRange:NSMakeRange(0, 2)];
        id<MTLBuffer> b4[] = {slot.detections, slot.counters};
        [enc setBuffers:b4 offsets:kZeroOffsets withRange:NSMakeRange(4, 2)];
        [enc dispatchThreadgroupsWithIndirectBuffer:slot.indirect_args
                               indirectBufferOffset:kOffPhotometric
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
    }

    [enc endEncoding];

    bool spin = use_hybrid_spin();
    for (size_t k = 0; k < K && spin; ++k) {
      if (inputs[k].is_external_nocopy) spin = false;
    }
    const uint64_t spin_target = spin ? encode_hybrid_spin_signal(*prep[K - 1u].slot, cb) : 0u;
    [cb commit];

    bool spun_early = false;
    if (spin) {
      spun_early = wait_hybrid_spin(*prep[K - 1u].slot, spin_target, cb, prep[K - 1u].full_gray_buf);
      if (spun_early) {
        for (size_t k = 0; k + 1u < K; ++k) {
          prep[k].slot->last_cmd_buf = cb;
          prep[k].slot->last_retained_input = prep[k].full_gray_buf;
        }
      }
    } else {
      [cb waitUntilCompleted];
    }
    const auto wall_end = std::chrono::steady_clock::now();

    if (!spun_early && cb.status == MTLCommandBufferStatusError) {
      std::string msg = cb.error ? std::string(cb.error.localizedDescription.UTF8String)
                                 : "unknown Metal execution error";
      throw std::runtime_error("Metal batch command buffer failed: " + msg);
    }

    const double batch_wall_ms = std::chrono::duration<double, std::milli>(wall_end - wall_start).count();
    const double batch_gpu_ms =
        (!spun_early && cb.GPUEndTime > cb.GPUStartTime) ? (cb.GPUEndTime - cb.GPUStartTime) * 1000.0 : 0.0;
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
      res.stats.raw_detections = std::min(c->raw_detection_count, slot.max_detections);
      res.stats.final_detections = c->final_detection_count;
      res.stats.overflow_flags = c->overflow_flags;
      res.stats.timings.upload_ms = prep[k].upload_ms;
      res.stats.timings.total_wall_ms = batch_wall_ms * inv_k + prep[k].upload_ms;
      res.stats.timings.total_gpu_ms = batch_gpu_ms * inv_k;

      read_detections_from_slot(std::min(c->final_detection_count, slot.max_detections), gpu_dets, res);
    }

    if (config.roi.mode == RoiMode::DirectEsmTracking && update_batch_esm) {
      std::lock_guard<std::mutex> lock(temporal_mutex);
      batch_esm.resize(K);
      for (size_t k = 0; k < K; ++k) {
        update_esm_state_locked(batch_esm[k], results[k], prep[k].fid,
                                inputs[k].width, inputs[k].height, /*was_esm=*/false);
      }
    }
    return results;
  }

  // Multi-camera execution for DenseAprilTag3 using K cached MTLCommandQueues with
  // unretained command buffers and per-camera serial encoders (eliminates 34 global
  // concurrent-encoder L2 barriers & 140x setBytes: copies while overlapping cameras across GPU cores).
  std::vector<DetectionResult> execute_batch_dense(const SmallBuf<BatchInputDesc>& inputs,
                                                   const SmallBuf<AcquiredSlot>& acqs,
                                                   bool allow_single_temporal = true) {
    require_pipeline_ready();
    const size_t K = inputs.size();
    if (K == 0) return {};

    struct Prepared {
      detail::GpuFrameSlot* slot = nullptr;
      id<MTLBuffer> full_gray_buf = nil;
      uint32_t work_w = 0;
      uint32_t work_h = 0;
      uint32_t tiles_x = 0;
      uint32_t tiles_y = 0;
      bool need_work_copy = false;
      bool use_pyr2x = false;
      uint32_t effective_roi_mode = 0;
      uint64_t fid = 0;
      GpuFrameParams params{};
      double upload_ms = 0.0;
    };

    SmallBuf<Prepared> prep(K);
    const uint32_t ts = config.roi.tile_size;
    const bool need_work_copy = (config.quad_decimate > 1.0f) || (config.quad_sigma != 0.0f);

    for (size_t k = 0; k < K; ++k) {
      auto& p = prep[k];
      p.slot = acqs[k].ptr;
      p.full_gray_buf = inputs[k].full_gray_buf;
      p.upload_ms = inputs[k].upload_ms;
      p.work_w = std::max(1u, static_cast<uint32_t>(std::floor(inputs[k].width / config.quad_decimate)));
      p.work_h = std::max(1u, static_cast<uint32_t>(std::floor(inputs[k].height / config.quad_decimate)));
      p.tiles_x = (p.work_w + ts - 1u) / ts;
      p.tiles_y = (p.work_h + ts - 1u) / ts;
      p.need_work_copy = need_work_copy;
      p.slot->ensure_capacity(ctx.device(), inputs[k].width, inputs[k].height, p.work_w, p.work_h, ts,
                              need_work_copy, false);

      uint32_t num_hints = 0;
      if (K == 1u && allow_single_temporal) {
        num_hints = build_roi_hints(*p.slot, inputs[k].width, inputs[k].height, p.tiles_x, p.tiles_y,
                                    std::span<const RoiRect>{}, p.effective_roi_mode);
      } else {
        p.effective_roi_mode = (config.roi.mode == RoiMode::Disabled)
                                   ? GPU_APRILTAG_ROI_MODE_DISABLED
                                   : GPU_APRILTAG_ROI_MODE_AUTO_TILE;
      }

      const uint32_t work_stride = need_work_copy ? p.work_w : inputs[k].stride;
      p.use_pyr2x = (p.effective_roi_mode == GPU_APRILTAG_ROI_MODE_AUTO_TILE) &&
                    (config.quad_decimate <= 1.0f) && (p.work_w >= 1280u) &&
                    ((p.work_w % 4u) == 0u) && ((p.work_h % 4u) == 0u) && ((work_stride % 4u) == 0u);
      if (p.use_pyr2x) {
        p.slot->ensure_roi_half_gray(ctx.device(), p.work_w, p.work_h);
      }

      p.fid = next_frame_id.fetch_add(1u, std::memory_order_relaxed);
      p.params = build_frame_params(
          *p.slot, inputs[k].width, inputs[k].height, inputs[k].stride,
          p.work_w, p.work_h, work_stride, p.tiles_x, p.tiles_y,
          p.effective_roi_mode, num_hints, p.fid, inputs[k].camera);
      std::memset(p.slot->counters.contents, 0, sizeof(GpuPipelineCounters));
    }

    const auto wall_start = std::chrono::steady_clock::now();

    SmallBuf<id<MTLCommandBuffer>> cbs(K);
    SmallBuf<uint64_t> spin_targets(K);
    bool spin = use_hybrid_spin();
    for (size_t k = 0; k < K && spin; ++k) {
      if (inputs[k].is_external_nocopy) spin = false;
    }
    for (size_t k = 0; k < K; ++k) {
      auto& p = prep[k];
      id<MTLCommandQueue> kq = batch_queue_for(k);
      id<MTLCommandBuffer> kcb = [kq commandBufferWithUnretainedReferences];
      if (!kcb) kcb = [kq commandBuffer];
      if (config.capture_debug_buffers) {
        id<MTLBlitCommandEncoder> blit = [kcb blitCommandEncoder];
        const size_t work_px = static_cast<size_t>(p.work_w) * static_cast<size_t>(p.work_h);
        [blit fillBuffer:p.slot->thresh_img range:NSMakeRange(0, work_px) value:127];
        [blit fillBuffer:p.slot->uf_parent range:NSMakeRange(0, work_px * sizeof(uint32_t)) value:0xFF];
        [blit endEncoding];
      }
      id<MTLComputeCommandEncoder> enc = [kcb computeCommandEncoder];
      encode_dense_view(enc, kcb, *p.slot, p.full_gray_buf, p.params,
                        p.work_w, p.work_h, p.tiles_x, p.tiles_y,
                        p.effective_roi_mode, p.need_work_copy, p.use_pyr2x,
                        /*profiling=*/false, nullptr);
      [enc endEncoding];
      spin_targets[k] = spin ? encode_hybrid_spin_signal(*p.slot, kcb) : 0u;
      [kcb commit];
      cbs[k] = kcb;
    }

    bool spun_early = false;
    if (spin) {
      spun_early = true;
      for (size_t k = 0; k < K; ++k) {
        if (!wait_hybrid_spin(*prep[k].slot, spin_targets[k], cbs[k], prep[k].full_gray_buf)) {
          spun_early = false;
          for (size_t j = 0; j < K; ++j) {
            if (j != k) [cbs[j] waitUntilCompleted];
          }
          for (size_t j = 0; j < K; ++j) {
            prep[j].slot->last_cmd_buf = nil;
            prep[j].slot->last_retained_input = nil;
          }
          break;
        }
      }
    } else {
      for (size_t k = 0; k < K; ++k) [cbs[k] waitUntilCompleted];
    }
    const auto wall_end = std::chrono::steady_clock::now();

    double total_gpu_ms = 0.0;
    for (size_t k = 0; k < K; ++k) {
      if (!spun_early && cbs[k].status == MTLCommandBufferStatusError) {
        std::string msg = cbs[k].error ? std::string(cbs[k].error.localizedDescription.UTF8String)
                                       : "unknown Metal execution error";
        throw std::runtime_error("Metal batch command buffer failed: " + msg);
      }
      if (!spun_early && cbs[k].GPUEndTime > cbs[k].GPUStartTime) {
        total_gpu_ms += (cbs[k].GPUEndTime - cbs[k].GPUStartTime) * 1000.0;
      }
    }

    const double batch_wall_ms = std::chrono::duration<double, std::milli>(wall_end - wall_start).count();
    const double batch_gpu_ms = total_gpu_ms;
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
      res.stats.raw_detections = std::min(c->raw_detection_count, slot.max_detections);
      res.stats.final_detections = c->final_detection_count;
      res.stats.overflow_flags = c->overflow_flags;
      res.stats.timings.upload_ms = prep[k].upload_ms;
      res.stats.timings.total_wall_ms = batch_wall_ms * inv_k + prep[k].upload_ms;
      res.stats.timings.total_gpu_ms = batch_gpu_ms * inv_k;

      if (config.capture_debug_buffers) {
        Submission fake_sub{};
        fake_sub.slot_idx = acqs[k].idx;
        fake_sub.slot = acqs[k].ptr;
        fake_sub.tiles_x = prep[k].tiles_x;
        fake_sub.tiles_y = prep[k].tiles_y;
        fake_sub.work_w = prep[k].work_w;
        fake_sub.work_h = prep[k].work_h;
        res.debug = capture_debug(slot, fake_sub, *c);
      }

      read_detections_from_slot(std::min(c->final_detection_count, slot.max_detections), gpu_dets, res);
      if (K == 1u && allow_single_temporal) {
        update_temporal_hints_from_result(res, prep[k].tiles_x, prep[k].tiles_y);
      }
    }

    if (config.roi.mode == RoiMode::DirectEsmTracking && allow_single_temporal) {
      std::lock_guard<std::mutex> lock(temporal_mutex);
      batch_esm.resize(K);
      for (size_t k = 0; k < K; ++k) {
        update_esm_state_locked(batch_esm[k], results[k], prep[k].fid,
                                inputs[k].width, inputs[k].height, /*was_esm=*/false);
      }
    }
    return results;
  }

  std::vector<DetectionResult> execute_batch(const SmallBuf<BatchInputDesc>& inputs,
                                             const SmallBuf<AcquiredSlot>& acqs) {
    if (inputs.empty()) return {};
    std::vector<DetectionResult> esm_results;
    if (try_execute_batch_esm(inputs, acqs, esm_results)) {
      return esm_results;
    }
    if (config.pipeline_mode == PipelineMode::SparseMegakernel && !config.capture_debug_buffers) {
      return execute_batch_sparse(inputs, acqs);
    }
    return execute_batch_dense(inputs, acqs, /*allow_single_temporal=*/true);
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
  if (impl_->sub.spin_target > 0u && impl_->sub.slot && impl_->sub.slot->sync_event) {
    if (impl_->sub.slot->sync_event.signaledValue >= impl_->sub.spin_target) {
      return true;
    }
  }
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
  @autoreleasepool {
    return impl_->owner->collect_submission(impl_->sub);
  }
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
      const bool need_work_copy = (impl_->config.quad_decimate > 1.0f) || (impl_->config.quad_sigma != 0.0f);
      const bool need_pyr2x = (impl_->config.roi.mode != RoiMode::Disabled) &&
                              (impl_->config.quad_decimate <= 1.0f) && (work_w >= 1280u);
      for (auto& slot : impl_->slots) {
        slot->ensure_capacity(impl_->ctx.device(), width, height, work_w, work_h, impl_->config.roi.tile_size,
                              need_work_copy, need_pyr2x);
      }
    }
  }
  auto dummy = allocate_shared_image(width, height, 64);
  std::memset(dummy.data(), 128, dummy.size_bytes());
  if (impl_->pipeline_ready) {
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
    const auto acq = impl_->acquire_slot();
    struct SlotGuard {
      Impl* owner;
      uint32_t idx;
      ~SlotGuard() { owner->release_slot(idx); }
    } guard{impl_.get(), acq.idx};

    uint32_t stride = 0;
    double upload_ms = 0.0;
    id<MTLBuffer> in_buf = acq.ptr->prepare_input_buffer(impl_->ctx.device(), image, stride, upload_ms);
    // For NoCopy wrappers over caller-owned host pointers, wait for full Metal CB retirement
    // before returning so the caller can immediately free/reuse view.data safely.
    const bool allow_spin = (in_buf == acq.ptr->input_staging);
    auto sub = impl_->submit_frame(in_buf, image.width, image.height, stride, acq, upload_ms, external_rois,
                                   /*force_full=*/false, /*override_fid=*/UINT64_MAX, allow_spin);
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
    const auto acq = impl_->acquire_slot();
    struct SlotGuard {
      Impl* owner;
      uint32_t idx;
      ~SlotGuard() { owner->release_slot(idx); }
    } guard{impl_.get(), acq.idx};

    auto sub = impl_->submit_frame(image.impl_->buffer, image.impl_->width, image.impl_->height,
                                   image.impl_->stride, acq, 0.0, external_rois);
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
    const auto acq = impl_->acquire_slot();
    try {
      auto sub = impl_->submit_frame(image.impl_->buffer, image.impl_->width, image.impl_->height,
                                     image.impl_->stride, acq, 0.0, external_rois);
      auto ticket_impl = std::make_unique<AsyncTicket::Impl>();
      ticket_impl->owner = impl_.get();
      ticket_impl->sub = std::move(sub);
      return AsyncTicket(std::move(ticket_impl));
    } catch (...) {
      impl_->release_slot(acq.idx);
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
    auto acqs = impl_->acquire_slots(views.size());
    struct SlotsGuard {
      Impl* owner;
      const SmallBuf<Impl::AcquiredSlot>* slots;
      ~SlotsGuard() { owner->release_slots(*slots); }
    } guard{impl_.get(), &acqs};

    SmallBuf<Impl::BatchInputDesc> inputs(views.size());
    for (size_t k = 0; k < views.size(); ++k) {
      uint32_t stride = 0;
      double upload_ms = 0.0;
      inputs[k].full_gray_buf = acqs[k].ptr->prepare_input_buffer(impl_->ctx.device(), views[k], stride, upload_ms);
      inputs[k].width = views[k].width;
      inputs[k].height = views[k].height;
      inputs[k].stride = stride;
      inputs[k].upload_ms = upload_ms;
      inputs[k].is_external_nocopy = (inputs[k].full_gray_buf != acqs[k].ptr->input_staging);
      inputs[k].camera = per_cam_intrinsics.empty() ? impl_->config.camera : per_cam_intrinsics[k];
    }
    return impl_->execute_batch(inputs, acqs);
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
    auto acqs = impl_->acquire_slots(views.size());
    struct SlotsGuard {
      Impl* owner;
      const SmallBuf<Impl::AcquiredSlot>* slots;
      ~SlotsGuard() { owner->release_slots(*slots); }
    } guard{impl_.get(), &acqs};

    SmallBuf<Impl::BatchInputDesc> inputs(views.size());
    for (size_t k = 0; k < views.size(); ++k) {
      const auto* sb = views[k];
      inputs[k].full_gray_buf = sb->impl_->buffer;
      inputs[k].width = sb->impl_->width;
      inputs[k].height = sb->impl_->height;
      inputs[k].stride = sb->impl_->stride;
      inputs[k].upload_ms = 0.0;
      inputs[k].camera = per_cam_intrinsics.empty() ? impl_->config.camera : per_cam_intrinsics[k];
    }
    return impl_->execute_batch(inputs, acqs);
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
  impl_->single_esm = {};
  impl_->batch_esm.clear();
}

void GpuAprilTagDetector::add_custom_family(const TagFamilySpec& spec) {
  auto idle_lock = impl_->lock_all_slots_idle();
  impl_->active_families.push_back(spec);
  impl_->rebuild_family_buffers();
}

}  // namespace gpu_apriltags
