#pragma once

// Shared GPU/CPU ABI header for gpu-apriltags.
// Compiles cleanly under both C++20 (host) and Metal Shading Language 3.x (device).
//
// Alignment & ABI rules:
//   - Never use `bool` or `float3` in shared structs (MSL sizeof(float3) == 16).
//   - All structs are padded to 4-, 8-, or 16-byte boundaries explicitly.
//   - Scalar fixed-width types only; host verifies exact sizes via static_assert.

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define GPU_APRILTAG_ALIGN(n) alignas(n)
#else
#include <cstddef>
#include <cstdint>
#define GPU_APRILTAG_ALIGN(n) alignas(n)
#endif

// ---------------------------------------------------------------------------
// Pipeline compile-time constants
// ---------------------------------------------------------------------------
#define GPU_APRILTAG_ROI_TILE_SIZE       16u
#define GPU_APRILTAG_THRESH_TILE_SIZE    4u
#define GPU_APRILTAG_MAX_TAG_BITS        64u
#define GPU_APRILTAG_MAX_CLUSTER_POINTS  1024u
#define GPU_APRILTAG_MAX_FAMILIES        4u
#define GPU_APRILTAG_RADIX_BITS          8u
#define GPU_APRILTAG_RADIX_BUCKETS       256u
#define GPU_APRILTAG_INVALID_PIXEL       0xFFFFFFFFu

// Overflow bitmask flags in GpuPipelineCounters::overflow_flags
#define GPU_APRILTAG_OVERFLOW_BLOBS      (1u << 0)
#define GPU_APRILTAG_OVERFLOW_EDGES      (1u << 1)
#define GPU_APRILTAG_OVERFLOW_CLUSTERS   (1u << 2)
#define GPU_APRILTAG_OVERFLOW_QUADS      (1u << 3)
#define GPU_APRILTAG_OVERFLOW_DETECTIONS (1u << 4)

// ROI mode values matching gpu_apriltags::RoiMode
#define GPU_APRILTAG_ROI_MODE_DISABLED   0u
#define GPU_APRILTAG_ROI_MODE_AUTO_TILE  1u
#define GPU_APRILTAG_ROI_MODE_TEMPORAL   2u
#define GPU_APRILTAG_ROI_MODE_EXTERNAL   3u

// Quad / cluster flags
#define GPU_APRILTAG_FLAG_REVERSED_BORDER (1u << 0)
#define GPU_APRILTAG_FLAG_REFINED         (1u << 1)
#define GPU_APRILTAG_FLAG_VALID           (1u << 2)
#define GPU_APRILTAG_FLAG_HAS_CORNER_COV  (1u << 3)

// Lens distortion models matching gpu_apriltags::DistortionModel
#define GPU_APRILTAG_DISTORTION_NONE           0u
#define GPU_APRILTAG_DISTORTION_BROWN_CONRADY  1u
#define GPU_APRILTAG_DISTORTION_KANNALA_BRANDT 2u

// ---------------------------------------------------------------------------
// Metal indirect compute dispatch arguments (matches MTLDispatchThreadgroupsIndirectArguments)
// ---------------------------------------------------------------------------
struct GpuDispatchIndirectArgs {
  uint32_t threadgroups_x;
  uint32_t threadgroups_y;
  uint32_t threadgroups_z;
};

// ---------------------------------------------------------------------------
// Per-frame uniform parameters (bound as constant buffer)
// ---------------------------------------------------------------------------
struct GPU_APRILTAG_ALIGN(16) GpuFrameParams {
  // Full-resolution input image
  uint32_t full_width;
  uint32_t full_height;
  uint32_t full_stride;
  uint32_t frame_index;

  // Working (possibly decimated) image used for ROI, thresholding, CCL, edges
  uint32_t work_width;
  uint32_t work_height;
  uint32_t tiles_x;          // ceil(work_width / roi_tile_size)
  uint32_t tiles_y;          // ceil(work_height / roi_tile_size)

  float    quad_decimate;    // >= 1.0f
  float    quad_sigma;       // 0.0f = disabled
  float    decode_sharpening;
  float    cos_critical_rad; // cos(critical_rad)

  float    max_line_fit_mse;
  float    min_side_length;  // minimum quad side length in working pixels
  float    min_decision_margin;
  float    roi_min_edge_energy;

  float    roi_min_ortho_ratio;
  uint32_t roi_mode;
  uint32_t roi_tile_size;    // default 16
  uint32_t roi_min_contrast;

  uint32_t roi_halo_tiles;
  uint32_t min_white_black_diff;
  uint32_t min_cluster_pixels;
  uint32_t max_cluster_pixels;

  uint32_t max_nmaxima;
  uint32_t max_hamming;
  uint32_t refine_edges;     // 0 or 1
  uint32_t num_families;

  // Pre-allocated device buffer capacities (for bounds-checked atomic appends)
  uint32_t max_blobs;
  uint32_t max_edge_points;
  uint32_t max_clusters;
  uint32_t max_quads;

  uint32_t max_detections;
  uint32_t num_roi_hints;
  uint32_t work_stride;           // row stride of work_gray (equals full_stride when uncopied)
  uint32_t allow_contiguous_3bit; // 0 or 1

  // Optional camera intrinsics & lens distortion for Stage 5/6
  uint32_t distortion_model;      // GPU_APRILTAG_DISTORTION_*
  float    cam_fx;
  float    cam_fy;
  float    cam_cx;

  float    cam_cy;
  float    cam_k1;
  float    cam_k2;
  float    cam_p1;

  float    cam_p2;
  float    cam_k3;
  float    cam_k4;
  float    cam_k5;

  float    cam_k6;
  uint32_t _cam_pad0;
  uint32_t _cam_pad1;
  uint32_t _cam_pad2;
};

// ---------------------------------------------------------------------------
// Stage 0: ROI / Feasible-Region Active Tile Structures
// ---------------------------------------------------------------------------
struct GpuRoiTile {
  uint16_t tile_x;
  uint16_t tile_y;
};

struct GPU_APRILTAG_ALIGN(16) GpuRoiHintRect {
  uint16_t min_tile_x;
  uint16_t min_tile_y;
  uint16_t max_tile_x;  // inclusive
  uint16_t max_tile_y;  // inclusive
  uint32_t flags;
  uint32_t _pad;
};

// ---------------------------------------------------------------------------
// Stage 2: Compacted Connected-Component Blob Extent
// ---------------------------------------------------------------------------
struct GPU_APRILTAG_ALIGN(16) GpuBlobExtent {
  uint32_t root_pixel;
  uint32_t pixel_count;
  uint16_t min_x;
  uint16_t min_y;
  uint16_t max_x;
  uint16_t max_y;
};

// ---------------------------------------------------------------------------
// Stage 3: Boundary Edge Point & Sorted Cluster Span
// ---------------------------------------------------------------------------
struct GPU_APRILTAG_ALIGN(8) GpuEdgePoint {
  uint16_t x2;          // doubled working-image x coordinate (2*x + dx)
  uint16_t y2;          // doubled working-image y coordinate (2*y + dy)
  int8_t   gx;          // signed gradient direction x (-1, 0, +1)
  int8_t   gy;          // signed gradient direction y (-1, 0, +1)
  uint8_t  flags;       // bit 0: black_is_lower_blob
  uint8_t  _pad;
};

struct GPU_APRILTAG_ALIGN(16) GpuClusterSpan {
  uint32_t start;       // starting index in sorted edge-index array
  uint32_t count;       // number of edge points in this cluster
  uint32_t cluster_key; // (blob_a << 16) | blob_b
  uint32_t flags;
};

// ---------------------------------------------------------------------------
// Stage 4 & 5: Candidate Quadrilateral (corners in full-res pixel coords, CCW)
// ---------------------------------------------------------------------------
struct GPU_APRILTAG_ALIGN(16) GpuCandidateQuad {
  float    corners[8];     // [x0, y0, x1, y1, x2, y2, x3, y3]
  float    area;
  float    line_mse;
  uint32_t cluster_idx;
  uint32_t flags;          // GPU_APRILTAG_FLAG_*
  float    corner_cov[12]; // 4 corners x [sxx, sxy, syy] in pixel^2
};

// ---------------------------------------------------------------------------
// Stage 6: Tag Family GPU Descriptor
// ---------------------------------------------------------------------------
struct GPU_APRILTAG_ALIGN(16) GpuTagFamilyDesc {
  uint32_t family_id;
  uint32_t nbits;
  uint32_t ncodes;
  uint32_t code_offset;      // offset into flat uint64_t codes buffer

  uint32_t width_at_border;
  uint32_t total_width;
  uint32_t min_hamming;
  uint32_t reversed_border;  // 0 = normal black border, 1 = white border

  int8_t   bit_x[GPU_APRILTAG_MAX_TAG_BITS];
  int8_t   bit_y[GPU_APRILTAG_MAX_TAG_BITS];
  uint8_t  rot90_perm[GPU_APRILTAG_MAX_TAG_BITS];
};

// ---------------------------------------------------------------------------
// Stage 6 & 7: Decoded Tag Detection (read directly from shared memory)
// ---------------------------------------------------------------------------
struct GPU_APRILTAG_ALIGN(16) GpuTagDetection {
  int32_t  tag_id;
  uint32_t family_id;
  uint32_t hamming;
  uint32_t rotation;

  float    decision_margin;
  float    goodness;
  float    center[2];
  float    corners[8];       // [x0, y0, x1, y1, x2, y2, x3, y3] CCW
  float    homography[9];    // row-major 3x3 H: [-1, 1]^2 -> image pixels

  uint32_t valid;            // 1 = survived NMS, 0 = suppressed
  uint32_t cov_valid;        // 1 = corner_cov populated, 0 = unavailable
  uint32_t _pad0;
  float    corner_cov[12];   // 4 corners x [sxx, sxy, syy] in pixel^2 (CCW order)
};

// ---------------------------------------------------------------------------
// Per-frame GPU Atomic Counters & Telemetry (MTLResourceStorageModeShared)
// ---------------------------------------------------------------------------
struct GPU_APRILTAG_ALIGN(16) GpuPipelineCounters {
  uint32_t active_tile_count;
  uint32_t valid_blob_count;
  uint32_t edge_point_count;
  uint32_t cluster_count;

  uint32_t candidate_quad_count;
  uint32_t raw_detection_count;
  uint32_t final_detection_count;
  uint32_t overflow_flags;

  uint32_t total_tiles;
  uint32_t _pad[7];
};

// ---------------------------------------------------------------------------
// Indirect Argument Table Layout (single shared buffer, 16-byte aligned slots)
// ---------------------------------------------------------------------------
struct GPU_APRILTAG_ALIGN(16) GpuIndirectArgTable {
  GpuDispatchIndirectArgs active_tiles_tg;    // {active_tile_count, 1, 1}
  uint32_t _pad0;
  GpuDispatchIndirectArgs edge_sort_tg;       // {num_blocks, 1, 1}
  uint32_t _pad1;
  GpuDispatchIndirectArgs edge_scan_b_tg;     // {num_blocks > 0 ? 256 : 0, 1, 1}
  uint32_t _pad2;
  GpuDispatchIndirectArgs edge_scan_t_tg;     // {num_blocks > 0 ? 1 : 0, 1, 1}
  uint32_t _pad3;
  GpuDispatchIndirectArgs edge_sort_hi_tg;    // {need_hi ? num_blocks : 0, 1, 1}
  uint32_t _pad4;
  GpuDispatchIndirectArgs edge_scan_hi_b_tg;  // {need_hi ? 256 : 0, 1, 1}
  uint32_t _pad5;
  GpuDispatchIndirectArgs edge_scan_hi_t_tg;  // {need_hi ? 1 : 0, 1, 1}
  uint32_t _pad6;
  GpuDispatchIndirectArgs clusters_tg;        // {cluster_count, 1, 1}
  uint32_t _pad7;
  GpuDispatchIndirectArgs quads_tg;           // {candidate_quad_count, 1, 1}
  uint32_t _pad8;
  GpuDispatchIndirectArgs nms_tg;             // {raw_detection_count > 0 ? 1 : 0, 1, 1}
  uint32_t _pad9;
};

#ifndef __METAL_VERSION__
static_assert(sizeof(GpuDispatchIndirectArgs) == 12, "MTLDispatchThreadgroupsIndirectArguments ABI mismatch");
static_assert(sizeof(GpuFrameParams) == 208, "GpuFrameParams size mismatch");
static_assert(sizeof(GpuRoiTile) == 4, "GpuRoiTile size mismatch");
static_assert(sizeof(GpuRoiHintRect) == 16, "GpuRoiHintRect size mismatch");
static_assert(sizeof(GpuBlobExtent) == 16, "GpuBlobExtent size mismatch");
static_assert(sizeof(GpuEdgePoint) == 8, "GpuEdgePoint size mismatch");
static_assert(sizeof(GpuClusterSpan) == 16, "GpuClusterSpan size mismatch");
static_assert(sizeof(GpuCandidateQuad) == 96, "GpuCandidateQuad size mismatch");
static_assert(sizeof(GpuTagFamilyDesc) == 224, "GpuTagFamilyDesc size mismatch");
static_assert(sizeof(GpuTagDetection) == 160, "GpuTagDetection size mismatch");
static_assert(sizeof(GpuPipelineCounters) == 64, "GpuPipelineCounters size mismatch");
static_assert(sizeof(GpuIndirectArgTable) == 160, "GpuIndirectArgTable size mismatch");
#endif
