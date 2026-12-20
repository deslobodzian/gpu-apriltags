#pragma once

#import <Metal/Metal.h>

#include <cstdint>
#include <vector>

#include "gpu_apriltags/gpu_types.h"
#include "gpu_apriltags/types.hpp"

namespace gpu_apriltags::detail {

// Resolution-scoped GPU buffer pool for one in-flight frame slot.
// Private buffers use MTLResourceStorageModePrivate for lossless compression
// and zero CPU cache snooping; Shared buffers use MTLResourceStorageModeShared
// for zero-copy CPU readback/upload on Apple Silicon Unified Memory.
struct GpuFrameSlot {
  // Capacity metadata
  uint32_t cap_full_w = 0;
  uint32_t cap_full_h = 0;
  uint32_t cap_work_w = 0;
  uint32_t cap_work_h = 0;
  size_t   cap_work_gray_bytes = 0;
  size_t   cap_roi_half_bytes = 0;
  uint32_t cap_tiles = 0;
  uint32_t max_blobs = 65534;
  uint32_t max_edge_points = 0;
  uint32_t max_sort_blocks = 0;
  uint32_t max_clusters = 65536;
  uint32_t max_quads = 8192;
  uint32_t max_detections = 512;
  uint32_t max_roi_hints = 256;
  uint32_t max_esm_tracks = 256;

  // Shared staging/I/O buffers (MTLResourceStorageModeShared)
  // frame_params holds GpuFrameParams at offset 0 (224 B) and GpuSparseParams at offset 256 (192 B).
  id<MTLBuffer> frame_params = nil;   // 512 bytes
  id<MTLBuffer> input_staging = nil;  // full_w * full_h bytes (used only if input isn't SharedImageBuffer / page-aligned)
  id<MTLBuffer> roi_hints = nil;      // max_roi_hints * sizeof(GpuRoiHintRect)
  id<MTLBuffer> esm_inputs = nil;     // max_esm_tracks * sizeof(GpuEsmTrackInput)
  id<MTLBuffer> detections = nil;     // max_detections * sizeof(GpuTagDetection)
  id<MTLBuffer> counters = nil;       // sizeof(GpuPipelineCounters)

  // Last command buffer & input buffer submitted on this slot (retired on FIFO reuse in HybridSpin mode),
  // plus per-slot MTLSharedEvent for Metal-spec-coherent GPU->CPU HybridSpin completion waits.
  id<MTLCommandBuffer> last_cmd_buf = nil;
  id<MTLBuffer> last_retained_input = nil;
  id<MTLSharedEvent> sync_event = nil;
  uint64_t sync_event_value = 0;

  // Private GPU working buffers (MTLResourceStorageModePrivate)
  id<MTLBuffer> work_gray = nil;            // work_w * work_h (lazily allocated when dec > 1 or sigma != 0)
  id<MTLBuffer> roi_half_gray = nil;        // (work_w / 2) * (work_h / 2) for Pyr2x-Macro (lazily allocated)
  id<MTLBuffer> roi_tensor_a = nil;         // cap_tiles * 8 (half4)
  id<MTLBuffer> roi_tensor_b = nil;         // cap_tiles * 8 (half4)
  id<MTLBuffer> tile_mask_raw = nil;        // cap_tiles
  id<MTLBuffer> tile_mask = nil;            // cap_tiles
  id<MTLBuffer> active_tile_list = nil;     // cap_tiles * sizeof(GpuRoiTile)
  id<MTLBuffer> thresh_img = nil;           // work_w * work_h
  id<MTLBuffer> uf_parent = nil;            // work_w * work_h * 4
  id<MTLBuffer> uf_size = nil;              // max(work_px, max_edge_points + 1) * 4 (aliased with sort_keys_b)
  id<MTLBuffer> root_to_blob = nil;         // max(work_px * 2, (256 * max_sort_blocks + 1) * 4) (aliased with radix_hist)
  id<MTLBuffer> edge_points = nil;          // max_edge_points * sizeof(GpuEdgePoint)
  id<MTLBuffer> sort_keys_a = nil;          // max_edge_points * 4
  id<MTLBuffer> sort_keys_b = nil;          // aliases uf_size (disjoint lifetimes: Stage 1-2d vs Stage 3b-3c)
  id<MTLBuffer> sort_vals_a = nil;          // max_edge_points * 4
  id<MTLBuffer> sort_vals_b = nil;          // max_edge_points * 4
  id<MTLBuffer> radix_hist = nil;           // aliases root_to_blob (disjoint lifetimes: Stage 1-3a vs Stage 3b-3c)
  id<MTLBuffer> radix_bucket_totals = nil;  // 256 * 4
  id<MTLBuffer> cluster_spans = nil;        // max_clusters * sizeof(GpuClusterSpan)
  id<MTLBuffer> candidate_quads = nil;      // max_quads * sizeof(GpuCandidateQuad)
  id<MTLBuffer> indirect_args = nil;        // sizeof(GpuIndirectArgTable)

  // Phase 3B: Lazily allocated SparseMegakernel buffers (0 bytes in DenseAprilTag3 mode!)
  size_t   cap_sparse_pyr_bytes = 0;
  uint32_t cap_sparse_tmm = 0;
  uint32_t cap_sparse_regions = 0;
  uint32_t cap_sparse_blocks = 0;
  uint32_t max_sparse_blobs = 65536;
  uint32_t max_sparse_raw_crops = 8192;
  uint32_t max_sparse_crops = 4096;

  id<MTLBuffer> sparse_pyr = nil;
  id<MTLBuffer> sparse_tile_mm = nil;
  id<MTLBuffer> sparse_region_noise = nil;
  id<MTLBuffer> sparse_block_active = nil;
  id<MTLBuffer> sparse_border_blocks = nil;
  id<MTLBuffer> sparse_border_ids = nil;
  id<MTLBuffer> sparse_blobs = nil;
  id<MTLBuffer> sparse_raw_crops = nil;
  id<MTLBuffer> sparse_crops = nil;

  static constexpr size_t kFrameParamsBytes = 512u;
  static constexpr NSUInteger kSparseParamsOffset = 256u;

  // Ensure all buffers are large enough for (full_w, full_h) and (work_w, work_h).
  void ensure_capacity(id<MTLDevice> device,
                       uint32_t full_w,
                       uint32_t full_h,
                       uint32_t work_w,
                       uint32_t work_h,
                       uint32_t tile_size,
                       bool need_work_gray = false,
                       bool need_roi_half_gray = false);

  // Lazily allocate work_gray / roi_half_gray only when actually needed.
  void ensure_work_gray(id<MTLDevice> device, uint32_t work_w, uint32_t work_h);
  void ensure_roi_half_gray(id<MTLDevice> device, uint32_t work_w, uint32_t work_h);

  // Lazily allocate only the compact SparseMegakernel workspace buffers.
  void ensure_sparse_capacity(id<MTLDevice> device,
                              const GpuSparseParams& sp,
                              uint32_t num_pols,
                              size_t pyr_bytes,
                              uint32_t total_tmm);

  // Ensure minimal shared I/O buffers needed for 1-kernel Direct ESM tracking.
  void ensure_esm_capacity(id<MTLDevice> device);

  // Lazily create per-slot MTLSharedEvent (only used in SyncWaitMode::HybridSpin).
  void ensure_sync_event(id<MTLDevice> device);

  // Wrap or stage a host ImageView into an MTLBuffer for GPU consumption.
  // Returns the MTLBuffer and outputs the effective row stride in bytes.
  id<MTLBuffer> prepare_input_buffer(id<MTLDevice> device,
                                     const ImageView& view,
                                     uint32_t& out_stride,
                                     double& out_upload_ms);
};

// Immutable GPU tables for enabled tag families.
struct GpuFamilyBuffers {
  id<MTLBuffer> family_descs = nil;  // num_families * sizeof(GpuTagFamilyDesc)
  id<MTLBuffer> family_codes = nil;  // sum(ncodes) * sizeof(uint64_t)
  uint32_t num_families = 0;

  void upload(id<MTLDevice> device, const std::vector<GpuTagFamilyDesc>& descs, const std::vector<uint64_t>& codes);
};

}  // namespace gpu_apriltags::detail
