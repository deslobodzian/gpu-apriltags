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
  id<MTLBuffer> input_staging = nil;  // full_w * full_h bytes (used only if input isn't SharedImageBuffer / page-aligned)
  id<MTLBuffer> roi_hints = nil;      // max_roi_hints * sizeof(GpuRoiHintRect)
  id<MTLBuffer> esm_inputs = nil;     // max_esm_tracks * sizeof(GpuEsmTrackInput)
  id<MTLBuffer> detections = nil;     // max_detections * sizeof(GpuTagDetection)
  id<MTLBuffer> counters = nil;       // sizeof(GpuPipelineCounters)

  // Private GPU working buffers (MTLResourceStorageModePrivate)
  id<MTLBuffer> work_gray = nil;            // work_w * work_h
  id<MTLBuffer> roi_half_gray = nil;        // (work_w / 2) * (work_h / 2) for Pyr2x-Macro
  id<MTLBuffer> roi_tensor_a = nil;         // cap_tiles * 8 (half4)
  id<MTLBuffer> roi_tensor_b = nil;         // cap_tiles * 8 (half4)
  id<MTLBuffer> tile_mask_raw = nil;        // cap_tiles
  id<MTLBuffer> tile_mask = nil;            // cap_tiles
  id<MTLBuffer> active_tile_list = nil;     // cap_tiles * sizeof(GpuRoiTile)
  id<MTLBuffer> thresh_img = nil;           // work_w * work_h
  id<MTLBuffer> uf_parent = nil;            // work_w * work_h * 4
  id<MTLBuffer> uf_size = nil;              // work_w * work_h * 4
  id<MTLBuffer> root_to_blob = nil;         // work_w * work_h * 2
  id<MTLBuffer> edge_points = nil;          // max_edge_points * sizeof(GpuEdgePoint)
  id<MTLBuffer> sort_keys_a = nil;          // max_edge_points * 4
  id<MTLBuffer> sort_keys_b = nil;          // (max_edge_points + 1) * 4 (reused as run_starts)
  id<MTLBuffer> sort_vals_a = nil;          // max_edge_points * 4
  id<MTLBuffer> sort_vals_b = nil;          // max_edge_points * 4
  id<MTLBuffer> radix_hist = nil;           // (256 * max_sort_blocks + 1) * 4 (reused as block_run_counts)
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

  // Ensure all buffers are large enough for (full_w, full_h) and (work_w, work_h).
  void ensure_capacity(id<MTLDevice> device,
                       uint32_t full_w,
                       uint32_t full_h,
                       uint32_t work_w,
                       uint32_t work_h,
                       uint32_t tile_size);

  // Lazily allocate only the compact SparseMegakernel workspace buffers.
  void ensure_sparse_capacity(id<MTLDevice> device,
                              const GpuSparseParams& sp,
                              uint32_t num_pols,
                              size_t pyr_bytes,
                              uint32_t total_tmm);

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
