#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <future>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "gpu_apriltags/types.hpp"

namespace gpu_apriltags::detail {

struct TransparentStringHash {
  using is_transparent = void;
  size_t operator()(std::string_view sv) const noexcept {
    return std::hash<std::string_view>{}(sv);
  }
  size_t operator()(const std::string& s) const noexcept {
    return std::hash<std::string_view>{}(s);
  }
  size_t operator()(const char* s) const noexcept {
    return std::hash<std::string_view>{}(s);
  }
};

struct TransparentStringEq {
  using is_transparent = void;
  bool operator()(std::string_view a, std::string_view b) const noexcept { return a == b; }
};

// Exact kernel names defined in docs/kernel_abi.md.
struct KernelNames {
  static constexpr const char* kDecimateAndBlur = "decimate_and_blur";
  static constexpr const char* kRoiRasterMask = "roi_raster_mask";
  static constexpr const char* kRoiPyr2xDownsample = "roi_pyr2x_downsample";
  static constexpr const char* kRoiScoreTilesPyr2x = "roi_score_tiles_pyr2x";
  static constexpr const char* kRoiScoreTiles = "roi_score_tiles";
  static constexpr const char* kRoiTensorPoolH = "roi_tensor_pool_h";
  static constexpr const char* kRoiTensorPoolVGate = "roi_tensor_pool_v_gate";
  static constexpr const char* kRoiDilateAndCompact = "roi_dilate_and_compact";
  static constexpr const char* kRoiWriteIndirectArgs = "roi_write_indirect_args";

  static constexpr const char* kThresholdAndCclTileLocalUf = "threshold_and_ccl_tile_local_uf";
  static constexpr const char* kCclSeamStitch = "ccl_seam_stitch";
  static constexpr const char* kCclFlattenAndCount = "ccl_flatten_and_count";
  static constexpr const char* kCclCompactBlobs = "ccl_compact_blobs";

  static constexpr const char* kExtractBoundaryEdges = "extract_boundary_edges";
  static constexpr const char* kWriteEdgeSortIndirectArgs = "write_edge_sort_indirect_args";
  static constexpr const char* kRadixSortHistogram = "radix_sort_histogram";
  static constexpr const char* kRadixSortScanBuckets = "radix_sort_scan_buckets";
  static constexpr const char* kRadixSortScanTotals = "radix_sort_scan_totals";
  static constexpr const char* kRadixSortScatter = "radix_sort_scatter";
  static constexpr const char* kClusterCountBlockRuns = "cluster_count_block_runs";
  static constexpr const char* kClusterScanBlockRuns = "cluster_scan_block_runs";
  static constexpr const char* kClusterWriteRunBounds = "cluster_write_run_bounds";
  static constexpr const char* kClusterFilterAndCompact = "cluster_filter_and_compact";
  static constexpr const char* kWriteClustersIndirectArgs = "write_clusters_indirect_args";

  static constexpr const char* kFitQuadsPerCluster = "fit_quads_per_cluster";
  static constexpr const char* kWriteQuadsIndirectArgs = "write_quads_indirect_args";

  static constexpr const char* kRefineQuadEdges = "refine_quad_edges";

  static constexpr const char* kDecodeCandidateQuads = "decode_candidate_quads";
  static constexpr const char* kNmsDeduplicateDetections = "nms_deduplicate_detections";
  static constexpr const char* kPhotometricRefineDetections = "photometric_refine_detections";

  static constexpr const char* kEsmTrackTags = "esm_track_tags";
  static constexpr const char* kEsmTrackTagsPinhole = "esm_track_tags_pinhole";

  // Phase 3B: Sparse Multi-Scale Proposal + 32 KB SRAM Crop Megakernel
  static constexpr const char* kSparsePyramidAndTileGate = "sparse_pyramid_and_tile_gate";
  static constexpr const char* kSparseHa4BlockCcl = "sparse_ha4_block_ccl";
  static constexpr const char* kSparseStitchAndPropose = "sparse_stitch_and_propose";
  static constexpr const char* kSramCropRefineAndDecode = "sram_crop_refine_and_decode";
};

class MetalContext {
 public:
  struct CompiledLibraries {
    id<MTLDevice> device = nil;
    id<MTLLibrary> library_fast = nil;
    id<MTLLibrary> library_safe = nil;
    std::vector<id<MTLLibrary>> libraries;
    std::unordered_map<std::string, id<MTLComputePipelineState>, TransparentStringHash, TransparentStringEq> psos;
    std::vector<std::string> missing_kernels;
    mutable std::shared_future<void> archive_save_future;

    void wait_archive_save() const noexcept {
      if (archive_save_future.valid()) {
        try {
          archive_save_future.wait();
        } catch (...) {
        }
      }
    }
  };

  explicit MetalContext(const std::string& shader_dir = {});
  ~MetalContext();

  MetalContext(const MetalContext&) = delete;
  MetalContext& operator=(const MetalContext&) = delete;

  static bool is_metal_available();
  static DeviceInfo query_device_info();

  id<MTLDevice> device() const noexcept { return device_; }
  id<MTLCommandQueue> queue() const noexcept { return queue_; }

  id<MTLComputePipelineState> pso(std::string_view name) const noexcept;
  id<MTLComputePipelineState> pso(const char* name) const noexcept;
  id<MTLComputePipelineState> require_pso(const char* name) const;
  bool all_pipeline_kernels_ready() const noexcept { return compiled_ && compiled_->missing_kernels.empty(); }
  bool has_safe_math_library() const noexcept { return compiled_ && compiled_->library_safe != nil; }
  const std::vector<std::string>& missing_kernels() const noexcept {
    if (compiled_) return compiled_->missing_kernels;
    static const std::vector<std::string> kEmpty;
    return kEmpty;
  }

 private:
  static std::shared_ptr<const CompiledLibraries> compile_libraries(id<MTLDevice> device,
                                                                    const std::string& shader_dir);
  static std::shared_ptr<const CompiledLibraries> get_or_compile_embedded_libraries(id<MTLDevice> device);

  id<MTLDevice> device_ = nil;
  id<MTLCommandQueue> queue_ = nil;
  std::shared_ptr<const CompiledLibraries> compiled_;
};

}  // namespace gpu_apriltags::detail
