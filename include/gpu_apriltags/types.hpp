#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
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

// Synchronization mechanism for synchronous detect() / detect_batch() completion.
enum class SyncWaitMode : uint32_t {
  // Standard Metal waitUntilCompleted (0% CPU usage during GPU execution).
  Blocking = 0,
  // Bounded low-latency spin on per-slot MTLSharedEvent (Metal-spec-coherent
  // GPU->CPU completion; avoids Mach wake-up jitter and falls back to blocking
  // wait after 2 ms so GPU stalls never livelock).
  HybridSpin = 1,
};

// Detection pipeline execution mode.
enum class PipelineMode : uint32_t {
  // Full-frame AprilTag 3 pipeline (Stages 0-7). Default for 100% compatibility.
  DenseAprilTag3 = 0,
  // Sparse multi-scale pyramid proposal + 32 KB SRAM crop refinement/decode megakernel.
  SparseMegakernel = 1,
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
  // 1-kernel GPU Direct ESM homography video tracker with periodic keyframe refresh
  // and automatic full-detection fallback on track loss.
  DirectEsmTracking = 4,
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

  // DirectEsmTracking: maximum Gauss-Newton / ESM iterations per inter-frame.
  uint32_t esm_max_iters = 6;

  // DirectEsmTracking: minimum photometric correlation (NCC) to accept a tracked tag.
  float esm_min_ncc = 0.65f;

  // DirectEsmTracking: maximum per-corner shift (pixels) from predicted pose before track loss.
  float esm_max_corner_shift_px = 40.0f;
};

// Axis-aligned region of interest in full-resolution image coordinates (pixels).
struct RoiRect {
  uint32_t x = 0;
  uint32_t y = 0;
  uint32_t width = 0;
  uint32_t height = 0;
};

// Lens distortion model for optional calibrated edge refinement & decoding.
enum class DistortionModel : uint32_t {
  None = 0,
  BrownConrady = 1,
  KannalaBrandt = 2,
};

// Camera intrinsics & distortion parameters (default DistortionModel::None).
struct CameraIntrinsics {
  DistortionModel model = DistortionModel::None;
  float fx = 0.0f;
  float fy = 0.0f;
  float cx = 0.0f;
  float cy = 0.0f;
  // Brown-Conrady: k1, k2, p1, p2, k3, k4, k5, k6.
  // Kannala-Brandt fisheye: k1, k2, k3, k4 (p1, p2, k5, k6 ignored).
  float k1 = 0.0f;
  float k2 = 0.0f;
  float p1 = 0.0f;
  float p2 = 0.0f;
  float k3 = 0.0f;
  float k4 = 0.0f;
  float k5 = 0.0f;
  float k6 = 0.0f;
};

// Non-owning view of an 8-bit single-channel grayscale image.
struct ImageView {
  const uint8_t* data = nullptr;
  uint32_t width = 0;
  uint32_t height = 0;
  // Row stride in bytes. 0 means tightly packed (stride == width).
  uint32_t stride = 0;
  // Optional total allocation size in bytes backing `data`. When `data` is
  // page-aligned and backed by a page-rounded allocation with
  // `backing_bytes >= height * effective_stride()`, Metal wraps it zero-copy
  // via `newBufferWithBytesNoCopy`. 0 preserves legacy exact-size check.
  size_t backing_bytes = 0;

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

  // Stage 6.5: Single-CB direct interior-edge photometric refinement on surviving detections.
  // Jointly aligns the tag's known binary pattern (outer border + interior bit edges)
  // directly against full-res grayscale intensities through the exact forward lens
  // distortion model, outputting refined corners, homography, and Fisher corner_cov.
  bool refine_photometric_interior = false;

  // Maximum Levenberg-Marquardt / ESM iterations for Stage 6.5 photometric refinement.
  uint32_t photometric_max_iters = 5;

  // Unsharp-mask sharpening weight during bit decoding (AprilTag 3 default 0.25).
  float decode_sharpening = 0.25f;

  // Maximum bit errors corrected during Hamming decoding.
  uint32_t max_hamming = 2;

  // Accept a 3-bit error on families with min_hamming >= 11 (e.g. tag36h11)
  // when the 3 corrupted payload bits form a single 8-connected occlusion cluster.
  bool allow_contiguous_3bit = true;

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

  // Optional pre-allocation resolution hint (0 = lazy allocation on first frame;
  // buffers grow automatically if exceeded).
  uint32_t max_width = 0;
  uint32_t max_height = 0;

  // Ring-buffer depth for pipelined asynchronous execution (1..3).
  uint32_t inflight_frames = 2;

  // Synchronization wait mode for synchronous detect() / detect_batch() calls.
  // Default Blocking preserves 0% CPU usage; HybridSpin reduces sync wake-up jitter.
  SyncWaitMode sync_wait_mode = SyncWaitMode::Blocking;

  // Optional camera calibration for distortion-aware Stage 5/6 edge fitting & decoding.
  // Default model is DistortionModel::None (zero overhead, bit-compatible with uncalibrated path).
  CameraIntrinsics camera{};

  // Stage 0 feasible-region / ROI preprocessing settings.
  RoiConfig roi{};

  // Detection pipeline mode (default DenseAprilTag3 preserves existing behavior).
  PipelineMode pipeline_mode = PipelineMode::DenseAprilTag3;

  // Minimum expected tag side length in pixels for SparseMegakernel stride selection.
  uint32_t min_tag_px = 22;

  // Enable per-stage GPU timing telemetry (FrameStats::timings). Each stage is
  // submitted as its own command buffer and waited on, so per-frame latency is
  // higher than in normal single-command-buffer operation: use for analysis only.
  bool enable_profiling = false;

  // Copy intermediate GPU buffers (tile mask, threshold image, component labels,
  // edge points, candidate quads) back to the CPU into DetectionResult::debug.
  // Slow; intended for visualization and debugging only.
  bool capture_debug_buffers = false;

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

  // Per-corner 2x2 covariance [sxx, sxy, syy] in pixel^2 (CCW corner order).
  std::array<std::array<float, 3>, 4> corner_cov{};
  bool has_corner_cov = false;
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
  double photometric_refine_ms = 0.0;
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

// CPU copies of intermediate GPU buffers (DetectorConfig::capture_debug_buffers).
struct DebugCapture {
  // Working (decimated) image size and ROI tile grid.
  uint32_t work_width = 0;
  uint32_t work_height = 0;
  uint32_t tiles_x = 0;
  uint32_t tiles_y = 0;
  uint32_t tile_size = 0;

  // tiles_x * tiles_y; non-zero = tile kept by the Stage 0 ROI filter.
  std::vector<uint8_t> tile_mask;
  // work_width * work_height; 0 = black, 255 = white, 127 = skipped / low contrast.
  std::vector<uint8_t> threshold;
  // work_width * work_height; connected-component root pixel index, or
  // 0xFFFFFFFF where the pixel was not labelled.
  std::vector<uint32_t> labels;
  // Boundary edge points (x, y) in working-image pixels.
  std::vector<std::array<float, 2>> edge_points;
  // Candidate quads [x0, y0, ... x3, y3] in full-resolution pixels.
  std::vector<std::array<float, 8>> candidate_quads;
};

// Output of a single detection call.
struct DetectionResult {
  std::vector<TagDetection> detections;
  FrameStats stats{};
  // Set only when DetectorConfig::capture_debug_buffers is enabled.
  std::shared_ptr<const DebugCapture> debug;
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
