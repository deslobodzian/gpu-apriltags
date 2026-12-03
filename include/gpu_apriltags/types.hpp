#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace gpu_apriltags {

// Built-in AprilTag families supported natively on the GPU.
enum class TagFamilyId : uint32_t {
  Tag36h11 = 0,
  Tag25h9 = 1,
  Tag16h5 = 2,
  TagStandard41h12 = 3,
  Custom = 100,
};

// Feasible-region / ROI preprocessing mode.
enum class RoiMode : uint32_t {
  // Process all tiles (no tile pruning; useful for baseline A/B benchmarking).
  Disabled = 0,
  // Always-on GPU feasible-region tile filter + compaction + indirect dispatch.
  AutoTileFilter = 1,
  // Track ROIs from previous frame's detections with periodic full-frame refresh.
  TemporalTracking = 2,
  // Restrict detection to caller-supplied RoiRect regions.
  ExternalMask = 3,
};

// Configuration for Stage 0 (GPU feasible-region / ROI tile prefilter).
struct RoiConfig {
  RoiMode mode = RoiMode::AutoTileFilter;

  // Working-image pixels per ROI tile (must be 16 for default Metal kernels).
  uint32_t tile_size = 16;

  // Minimum dynamic range (max - min intensity) required for a tile to be feasible.
  uint32_t min_contrast = 12;

  // Minimum gradient / edge energy score (hook for dual-orientation ROI filter).
  // 0.0f disables the extra gradient gate beyond contrast.
  float min_edge_energy = 0.0f;

  // Minimum orthogonal gradient balance ratio in [0, 1] (rejects 1D stripes).
  // 0.0f disables the orthogonal orientation gate.
  float min_ortho_ratio = 0.0f;

  // Tile dilation radius (1 = 3x3 neighborhood) to eliminate boundary blind spots.
  uint32_t halo_tiles = 1;

  // TemporalTracking: full-frame (or AutoTileFilter) refresh cadence in frames.
  uint32_t temporal_refresh_interval = 15;

  // TemporalTracking: extra tile margin dilated around previous detections.
  uint32_t temporal_margin_tiles = 2;
};

// Axis-aligned region of interest in full-resolution image coordinates (pixels).
struct RoiRect {
  uint32_t x = 0;
  uint32_t y = 0;
  uint32_t width = 0;
  uint32_t height = 0;
};

// Non-owning view of an 8-bit single-channel grayscale image.
struct ImageView {
  const uint8_t* data = nullptr;
  uint32_t width = 0;
  uint32_t height = 0;
  // Row stride in bytes. 0 means tightly packed (stride == width).
  uint32_t stride = 0;

  uint32_t effective_stride() const noexcept {
    return (stride == 0) ? width : stride;
  }

  bool empty() const noexcept {
    return data == nullptr || width == 0 || height == 0;
  }
};

// Detector configuration matching AprilTag 3 semantics with GPU extensions.
struct DetectorConfig {
  // Tag families to decode in a single GPU pass.
  std::vector<TagFamilyId> families = {TagFamilyId::Tag36h11};

  // Decimation factor for thresholding/CCL/quad-extraction (>= 1.0f).
  // Edge refinement and bit decoding always sample the full-resolution image.
  float quad_decimate = 1.0f;

  // Optional Gaussian blur sigma applied before thresholding (0.0f = off).
  float quad_sigma = 0.0f;

  // Subpixel gradient-based edge refinement on the full-resolution image.
  bool refine_edges = true;

  // Unsharp-mask sharpening weight during bit decoding (AprilTag 3 default 0.25).
  float decode_sharpening = 0.25f;

  // Maximum bit errors corrected during Hamming decoding.
  uint32_t max_hamming = 2;

  // Minimum white-black intensity difference in a 4x4 adaptive threshold block.
  uint32_t min_white_black_diff = 5;

  // Minimum number of pixels in a connected component / boundary cluster.
  uint32_t min_cluster_pixels = 5;

  // Maximum corner maxima considered during quad segmentation.
  uint32_t max_nmaxima = 10;

  // Reject quads with interior angles deviating too close to 0 or 180 deg (rad).
  float critical_rad = 10.0f * 3.14159265358979323846f / 180.0f;

  // Maximum allowed mean-squared line-fit error (working pixels^2).
  float max_line_fit_mse = 10.0f;

  // Minimum quad side length in working pixels.
  float min_side_length = 4.0f;

  // Minimum bit decision margin required to accept a decoded tag.
  float min_decision_margin = 15.0f;

  // Pre-allocation resolution hint (buffers grow automatically if exceeded).
  uint32_t max_width = 3840;
  uint32_t max_height = 2160;

  // Ring-buffer depth for pipelined asynchronous execution (1..3).
  uint32_t inflight_frames = 2;

  // Stage 0 feasible-region / ROI preprocessing settings.
  RoiConfig roi{};

  // Enable per-stage GPU timing & counter telemetry (adds minimal overhead).
  bool enable_profiling = false;

  // Optional path to directory containing .metal shader files.
  // Empty uses built-in embedded MSL sources (or precompiled metallib if present).
  std::string shader_dir;
};

// Decoded AprilTag detection matching official AprilTag 3 conventions.
struct TagDetection {
  TagFamilyId family = TagFamilyId::Tag36h11;
  int32_t id = -1;
  int32_t hamming = 0;
  int32_t rotation = 0;  // 0, 1, 2, or 3 quarter-turns
  float decision_margin = 0.0f;

  // Tag center (x, y) in full-resolution image pixel coordinates.
  std::array<float, 2> center{0.0f, 0.0f};

  // Four corners (x, y) in counter-clockwise order around the tag,
  // matching official apriltag_detection_t::p[4][2].
  std::array<std::array<float, 2>, 4> corners{};

  // Row-major 3x3 homography mapping canonical [-1, 1]^2 -> image pixels.
  std::array<float, 9> homography{};
};

// Detailed timing breakdown for a single frame (milliseconds).
struct StageTimings {
  double total_wall_ms = 0.0;
  double total_gpu_ms = 0.0;
  double upload_ms = 0.0;
  double roi_prefilter_ms = 0.0;
  double threshold_ms = 0.0;
  double ccl_ms = 0.0;
  double edge_extract_and_sort_ms = 0.0;
  double quad_fit_ms = 0.0;
  double refine_edges_ms = 0.0;
  double decode_and_nms_ms = 0.0;
};

// Per-frame GPU counters and diagnostics.
struct FrameStats {
  uint32_t total_tiles = 0;
  uint32_t active_tiles = 0;
  uint32_t valid_blobs = 0;
  uint32_t edge_points = 0;
  uint32_t clusters = 0;
  uint32_t candidate_quads = 0;
  uint32_t raw_detections = 0;
  uint32_t final_detections = 0;
  uint32_t overflow_flags = 0;
  StageTimings timings{};

  float tile_rejection_rate() const noexcept {
    if (total_tiles == 0) return 0.0f;
    return 1.0f - (static_cast<float>(active_tiles) / static_cast<float>(total_tiles));
  }
};

// Output of a single detection call.
struct DetectionResult {
  std::vector<TagDetection> detections;
  FrameStats stats{};
};

// Apple Silicon Metal device capability summary.
struct DeviceInfo {
  std::string name;
  bool has_unified_memory = false;
  uint64_t recommended_max_working_set_bytes = 0;
  uint64_t max_buffer_length_bytes = 0;
  uint64_t max_threadgroup_memory_bytes = 0;
  uint32_t simd_width = 32;
  bool supports_metal3 = false;
  bool supports_apple9 = false;
};

}  // namespace gpu_apriltags
