#include "gpu_workspace.hpp"

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>

namespace gpu_apriltags::detail {

namespace {

id<MTLBuffer> alloc_buffer(id<MTLDevice> device, size_t bytes, MTLResourceOptions opts, const char* label) {
  const size_t clamped = std::max<size_t>(bytes, 16u);
  id<MTLBuffer> buf = [device newBufferWithLength:clamped options:opts];
  if (!buf) {
    throw std::runtime_error(std::string("Failed to allocate Metal buffer '") + label + "' (" +
                             std::to_string(clamped) + " bytes)");
  }
  buf.label = [NSString stringWithUTF8String:label];
  return buf;
}

}  // namespace

void GpuFrameSlot::ensure_work_gray(id<MTLDevice> device, uint32_t work_w, uint32_t work_h) {
  const size_t req_bytes = std::max<size_t>(16u, static_cast<size_t>(work_w) * static_cast<size_t>(work_h));
  if (!work_gray || req_bytes > cap_work_gray_bytes) {
    cap_work_gray_bytes = std::max(cap_work_gray_bytes, req_bytes);
    work_gray = alloc_buffer(device, cap_work_gray_bytes, MTLResourceStorageModePrivate, "work_gray");
  }
}

void GpuFrameSlot::ensure_roi_half_gray(id<MTLDevice> device, uint32_t work_w, uint32_t work_h) {
  const size_t req_bytes = std::max<size_t>(
      16u, static_cast<size_t>((work_w + 1u) / 2u) * static_cast<size_t>((work_h + 1u) / 2u));
  if (!roi_half_gray || req_bytes > cap_roi_half_bytes) {
    cap_roi_half_bytes = std::max(cap_roi_half_bytes, req_bytes);
    roi_half_gray = alloc_buffer(device, cap_roi_half_bytes, MTLResourceStorageModePrivate, "roi_half_gray");
  }
}

void GpuFrameSlot::ensure_esm_capacity(id<MTLDevice> device) {
  constexpr MTLResourceOptions kShared = MTLResourceStorageModeShared;
  if (!frame_params) {
    frame_params = alloc_buffer(device, kFrameParamsBytes, kShared, "frame_params");
  }
  if (!esm_inputs) {
    esm_inputs = alloc_buffer(device, max_esm_tracks * sizeof(GpuEsmTrackInput), kShared, "esm_inputs");
  }
  if (!detections) {
    detections = alloc_buffer(device, max_detections * sizeof(GpuTagDetection), kShared, "detections");
  }
  if (!counters) {
    counters = alloc_buffer(device, sizeof(GpuPipelineCounters), kShared, "counters");
  }
}

void GpuFrameSlot::ensure_sync_event(id<MTLDevice> device) {
  if (!sync_event) {
    sync_event = [device newSharedEvent];
    sync_event_value = 0u;
  }
}

void GpuFrameSlot::ensure_capacity(id<MTLDevice> device,
                                   uint32_t full_w,
                                   uint32_t full_h,
                                   uint32_t work_w,
                                   uint32_t work_h,
                                   uint32_t tile_size,
                                   bool need_work_gray,
                                   bool need_roi_half_gray) {
  const uint32_t ts = (tile_size == 0) ? GPU_APRILTAG_ROI_TILE_SIZE : tile_size;
  const uint32_t tiles_x = (work_w + ts - 1u) / ts;
  const uint32_t tiles_y = (work_h + ts - 1u) / ts;
  const uint32_t total_tiles = std::max(1u, tiles_x * tiles_y);

  const size_t req_work_px = static_cast<size_t>(work_w) * static_cast<size_t>(work_h);
  const size_t cap_work_px = static_cast<size_t>(cap_work_w) * static_cast<size_t>(cap_work_h);

  const bool need_work = (req_work_px > cap_work_px) || !thresh_img;
  const bool need_tiles = (total_tiles > cap_tiles) || !tile_mask;
  const bool need_fixed = !frame_params || !counters || !detections || !indirect_args ||
                          !cluster_spans || !esm_inputs || !roi_hints;

  constexpr MTLResourceOptions kPriv = MTLResourceStorageModePrivate;
  constexpr MTLResourceOptions kShared = MTLResourceStorageModeShared;

  if (need_tiles) {
    cap_tiles = std::max(cap_tiles, total_tiles);
    tile_mask_raw = alloc_buffer(device, cap_tiles * sizeof(uint8_t), kPriv, "tile_mask_raw");
    tile_mask = alloc_buffer(device, cap_tiles * sizeof(uint8_t), kPriv, "tile_mask");
    active_tile_list = alloc_buffer(device, cap_tiles * sizeof(GpuRoiTile), kPriv, "active_tile_list");
    roi_tensor_a = alloc_buffer(device, cap_tiles * 8u, kPriv, "roi_tensor_a");  // half4 = 8 bytes
    roi_tensor_b = alloc_buffer(device, cap_tiles * 8u, kPriv, "roi_tensor_b");  // half4 = 8 bytes
  }

  if (need_work) {
    cap_work_w = std::max(cap_work_w, work_w);
    cap_work_h = std::max(cap_work_h, work_h);
    const size_t work_px = static_cast<size_t>(cap_work_w) * static_cast<size_t>(cap_work_h);

    thresh_img = alloc_buffer(device, work_px * sizeof(uint8_t), kPriv, "thresh_img");
    uf_parent = alloc_buffer(device, work_px * sizeof(uint32_t), kPriv, "uf_parent");

    // Up to ~0.85 boundary edges/pixel can occur on dense high-frequency clutter
    // with ROI disabled; sizing at 90% of work_px prevents edge overflow while
    // keeping lazy-allocated workspaces compact at 640p/720p/1080p.
    const uint32_t desired_edges =
        static_cast<uint32_t>(std::clamp<size_t>((work_px * 9u) / 10u, 65536u, 7602176u));
    max_edge_points = std::max(max_edge_points, desired_edges);
    max_sort_blocks = (max_edge_points + 1023u) / 1024u;

    // Disjoint-lifetime buffer aliasing (same MTLBuffer -> 100% automatic Metal hazard tracking,
    // zero conflict with capture_debug_buffers which only reads tile_mask/thresh_img/uf_parent/edges/quads):
    //   1) uf_size (dead after Stage 2d) <-> sort_keys_b / run_starts (written starting Stage 3b)
    //   2) root_to_blob (dead after Stage 3a) <-> radix_hist / block_run_counts (written starting Stage 3b)
    const size_t uf_size_alias_bytes =
        std::max<size_t>(work_px, static_cast<size_t>(max_edge_points) + 1u) * sizeof(uint32_t);
    uf_size = alloc_buffer(device, uf_size_alias_bytes, kPriv, "uf_size_sort_keys_b");
    sort_keys_b = uf_size;

    const size_t root_hist_alias_bytes = std::max<size_t>(
        work_px * sizeof(uint16_t),
        (256u * static_cast<size_t>(max_sort_blocks) + 1u) * sizeof(uint32_t));
    root_to_blob = alloc_buffer(device, root_hist_alias_bytes, kPriv, "root_to_blob_radix_hist");
    radix_hist = root_to_blob;

    edge_points = alloc_buffer(device, max_edge_points * sizeof(GpuEdgePoint), kPriv, "edge_points");
    sort_keys_a = alloc_buffer(device, max_edge_points * sizeof(uint32_t), kPriv, "sort_keys_a");
    sort_vals_a = alloc_buffer(device, max_edge_points * sizeof(uint32_t), kPriv, "sort_vals_a");
    sort_vals_b = alloc_buffer(device, max_edge_points * sizeof(uint32_t), kPriv, "sort_vals_b");
    radix_bucket_totals = alloc_buffer(device, 256u * sizeof(uint32_t), kPriv, "radix_bucket_totals");
  }

  if (need_work_gray) {
    ensure_work_gray(device, std::max(cap_work_w, work_w), std::max(cap_work_h, work_h));
  }
  if (need_roi_half_gray) {
    ensure_roi_half_gray(device, std::max(cap_work_w, work_w), std::max(cap_work_h, work_h));
  }

  if (need_fixed) {
    ensure_esm_capacity(device);
    if (!roi_hints) {
      roi_hints = alloc_buffer(device, max_roi_hints * sizeof(GpuRoiHintRect), kShared, "roi_hints");
    }
    if (!cluster_spans) {
      cluster_spans = alloc_buffer(device, max_clusters * sizeof(GpuClusterSpan), kPriv, "cluster_spans");
    }
    if (!candidate_quads) {
      candidate_quads = alloc_buffer(device, max_quads * sizeof(GpuCandidateQuad), kPriv, "candidate_quads");
    }
    if (!indirect_args) {
      indirect_args = alloc_buffer(device, sizeof(GpuIndirectArgTable), kPriv, "indirect_args");
    }
  }
  (void)full_w;
  (void)full_h;
}

void GpuFrameSlot::ensure_sparse_capacity(id<MTLDevice> device,
                                          const GpuSparseParams& sp,
                                          uint32_t num_pols,
                                          size_t pyr_bytes,
                                          uint32_t total_tmm) {
  constexpr MTLResourceOptions kPriv = MTLResourceStorageModePrivate;

  ensure_esm_capacity(device);
  if (!indirect_args) {
    indirect_args = alloc_buffer(device, sizeof(GpuIndirectArgTable), kPriv, "indirect_args");
  }

  const size_t req_pyr = std::max<size_t>(16u, pyr_bytes);
  if (!sparse_pyr || req_pyr > cap_sparse_pyr_bytes) {
    cap_sparse_pyr_bytes = std::max(cap_sparse_pyr_bytes, req_pyr);
    sparse_pyr = alloc_buffer(device, cap_sparse_pyr_bytes, kPriv, "sparse_pyr");
  }

  const uint32_t req_tmm = std::max(1u, total_tmm);
  if (!sparse_tile_mm || req_tmm > cap_sparse_tmm) {
    cap_sparse_tmm = std::max(cap_sparse_tmm, req_tmm);
    sparse_tile_mm = alloc_buffer(device, static_cast<size_t>(cap_sparse_tmm) * 4u, kPriv, "sparse_tile_mm");
  }

  const uint32_t req_regions = std::max(1u, sp.region_w * sp.region_h);
  if (!sparse_region_noise || req_regions > cap_sparse_regions) {
    cap_sparse_regions = std::max(cap_sparse_regions, req_regions);
    sparse_region_noise = alloc_buffer(device, cap_sparse_regions, kPriv, "sparse_region_noise");
  }

  const uint32_t req_blocks = std::max(1u, sp.total_blocks_per_pol * std::max(1u, num_pols));
  if (!sparse_block_active || req_blocks > cap_sparse_blocks) {
    cap_sparse_blocks = std::max(cap_sparse_blocks, req_blocks);
    sparse_block_active = alloc_buffer(device, cap_sparse_blocks, kPriv, "sparse_block_active");
    sparse_border_blocks =
        alloc_buffer(device, static_cast<size_t>(cap_sparse_blocks) * sizeof(uint32_t), kPriv, "sparse_border_blocks");
    sparse_border_ids = alloc_buffer(device, static_cast<size_t>(cap_sparse_blocks) * 128u * sizeof(uint32_t), kPriv,
                                     "sparse_border_ids");
  }

  if (!sparse_blobs) {
    sparse_blobs =
        alloc_buffer(device, static_cast<size_t>(max_sparse_blobs) * sizeof(GpuSparseBlob), kPriv, "sparse_blobs");
    sparse_raw_crops = alloc_buffer(device, static_cast<size_t>(max_sparse_raw_crops) * sizeof(GpuSparseCrop), kPriv,
                                    "sparse_raw_crops");
    sparse_crops =
        alloc_buffer(device, static_cast<size_t>(max_sparse_crops) * sizeof(GpuSparseCrop), kPriv, "sparse_crops");
  }
}

id<MTLBuffer> GpuFrameSlot::prepare_input_buffer(id<MTLDevice> device,
                                                 const ImageView& view,
                                                 uint32_t& out_stride,
                                                 double& out_upload_ms) {
  const auto t0 = std::chrono::steady_clock::now();
  const uint32_t src_stride = view.effective_stride();
  if (src_stride < view.width) {
    throw std::invalid_argument("ImageView stride (" + std::to_string(src_stride) +
                                ") must be >= width (" + std::to_string(view.width) + ")");
  }
  const size_t total_bytes = static_cast<size_t>(src_stride) * static_cast<size_t>(view.height);

  // Zero-copy fast path when caller passes page-aligned memory on Apple Silicon Unified Memory.
  // Callers with non-page-multiple frame sizes (e.g. 1280x720 = 921,600 B on 16 KiB pages)
  // can pass the page-rounded allocation capacity in view.backing_bytes (>= total_bytes).
  static const size_t kPageSize = static_cast<size_t>(getpagesize());
  const uintptr_t addr = reinterpret_cast<uintptr_t>(view.data);
  const bool backing_ok = (view.backing_bytes == 0u) || (view.backing_bytes >= total_bytes);
  const size_t wrap_bytes =
      (view.backing_bytes >= total_bytes) ? view.backing_bytes : total_bytes;
  if (backing_ok && (total_bytes > 0u) && (addr % kPageSize == 0u) &&
      (wrap_bytes >= total_bytes) && (wrap_bytes % kPageSize == 0u)) {
    id<MTLBuffer> nocopy = [device newBufferWithBytesNoCopy:const_cast<uint8_t*>(view.data)
                                                     length:wrap_bytes
                                                    options:MTLResourceStorageModeShared
                                                deallocator:nil];
    if (nocopy) {
      out_stride = src_stride;
      const auto t1 = std::chrono::steady_clock::now();
      out_upload_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
      return nocopy;
    }
  }

  // Lazily allocate or grow staging buffer only when host memcpy is actually required.
  const size_t req_packed_bytes = static_cast<size_t>(view.width) * static_cast<size_t>(view.height);
  const size_t cap_full_bytes = static_cast<size_t>(cap_full_w) * static_cast<size_t>(cap_full_h);
  if (!input_staging || req_packed_bytes > cap_full_bytes) {
    cap_full_w = std::max(cap_full_w, view.width);
    cap_full_h = std::max(cap_full_h, view.height);
    const size_t alloc_bytes = static_cast<size_t>(cap_full_w) * static_cast<size_t>(cap_full_h);
    input_staging = alloc_buffer(device, alloc_bytes, MTLResourceStorageModeShared, "input_staging");
  }

  // Stage into tightly-packed shared memory buffer (zero PCIe copy — unified RAM memcpy).
  uint8_t* dst = static_cast<uint8_t*>(input_staging.contents);
  if (src_stride == view.width) {
    std::memcpy(dst, view.data, static_cast<size_t>(view.width) * static_cast<size_t>(view.height));
  } else {
    for (uint32_t y = 0; y < view.height; ++y) {
      std::memcpy(dst + static_cast<size_t>(y) * view.width,
                  view.data + static_cast<size_t>(y) * src_stride,
                  view.width);
    }
  }
  out_stride = view.width;
  const auto t1 = std::chrono::steady_clock::now();
  out_upload_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  return input_staging;
}

void GpuFamilyBuffers::upload(id<MTLDevice> device,
                              const std::vector<GpuTagFamilyDesc>& descs,
                              const std::vector<uint64_t>& codes) {
  if (descs.empty() || codes.empty()) {
    throw std::invalid_argument("At least one AprilTag family with non-empty codes must be enabled");
  }
  num_families = static_cast<uint32_t>(descs.size());
  family_descs =
      alloc_buffer(device, descs.size() * sizeof(GpuTagFamilyDesc), MTLResourceStorageModeShared, "family_descs");
  std::memcpy(family_descs.contents, descs.data(), descs.size() * sizeof(GpuTagFamilyDesc));

  family_codes =
      alloc_buffer(device, codes.size() * sizeof(uint64_t), MTLResourceStorageModeShared, "family_codes");
  std::memcpy(family_codes.contents, codes.data(), codes.size() * sizeof(uint64_t));
}

}  // namespace gpu_apriltags::detail
