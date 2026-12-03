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

void GpuFrameSlot::ensure_capacity(id<MTLDevice> device,
                                   uint32_t full_w,
                                   uint32_t full_h,
                                   uint32_t work_w,
                                   uint32_t work_h,
                                   uint32_t tile_size) {
  const uint32_t ts = (tile_size == 0) ? GPU_APRILTAG_ROI_TILE_SIZE : tile_size;
  const uint32_t tiles_x = (work_w + ts - 1u) / ts;
  const uint32_t tiles_y = (work_h + ts - 1u) / ts;
  const uint32_t total_tiles = std::max(1u, tiles_x * tiles_y);

  const size_t req_work_px = static_cast<size_t>(work_w) * static_cast<size_t>(work_h);
  const size_t cap_work_px = static_cast<size_t>(cap_work_w) * static_cast<size_t>(cap_work_h);

  const bool need_work = (req_work_px > cap_work_px) || !thresh_img;
  const bool need_tiles = (total_tiles > cap_tiles) || !tile_mask;
  const bool need_fixed = !counters || !detections || !indirect_args || !cluster_spans;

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
    const size_t half_px = std::max<size_t>(
        16u, static_cast<size_t>((cap_work_w + 1u) / 2u) * static_cast<size_t>((cap_work_h + 1u) / 2u));

    work_gray = alloc_buffer(device, work_px * sizeof(uint8_t), kPriv, "work_gray");
    roi_half_gray = alloc_buffer(device, half_px * sizeof(uint8_t), kPriv, "roi_half_gray");
    thresh_img = alloc_buffer(device, work_px * sizeof(uint8_t), kPriv, "thresh_img");
    uf_parent = alloc_buffer(device, work_px * sizeof(uint32_t), kPriv, "uf_parent");
    uf_size = alloc_buffer(device, work_px * sizeof(uint32_t), kPriv, "uf_size");
    root_to_blob = alloc_buffer(device, work_px * sizeof(uint16_t), kPriv, "root_to_blob");

    // Up to ~0.85 boundary edges/pixel can occur on dense high-frequency clutter
    // with ROI disabled; sizing at 90% of work_px prevents edge overflow while
    // keeping lazy-allocated workspaces compact at 640p/720p/1080p.
    const uint32_t desired_edges =
        static_cast<uint32_t>(std::clamp<size_t>((work_px * 9u) / 10u, 65536u, 7602176u));
    max_edge_points = std::max(max_edge_points, desired_edges);
    max_sort_blocks = (max_edge_points + 1023u) / 1024u;

    edge_points = alloc_buffer(device, max_edge_points * sizeof(GpuEdgePoint), kPriv, "edge_points");
    sort_keys_a = alloc_buffer(device, max_edge_points * sizeof(uint32_t), kPriv, "sort_keys_a");
    sort_keys_b = alloc_buffer(device, (max_edge_points + 1u) * sizeof(uint32_t), kPriv, "sort_keys_b");
    sort_vals_a = alloc_buffer(device, max_edge_points * sizeof(uint32_t), kPriv, "sort_vals_a");
    sort_vals_b = alloc_buffer(device, max_edge_points * sizeof(uint32_t), kPriv, "sort_vals_b");
    radix_hist =
        alloc_buffer(device, (256u * max_sort_blocks + 1u) * sizeof(uint32_t), kPriv, "radix_hist");
    radix_bucket_totals = alloc_buffer(device, 256u * sizeof(uint32_t), kPriv, "radix_bucket_totals");
  }

  if (need_fixed) {
    roi_hints = alloc_buffer(device, max_roi_hints * sizeof(GpuRoiHintRect), kShared, "roi_hints");
    detections = alloc_buffer(device, max_detections * sizeof(GpuTagDetection), kShared, "detections");
    counters = alloc_buffer(device, sizeof(GpuPipelineCounters), kShared, "counters");

    cluster_spans = alloc_buffer(device, max_clusters * sizeof(GpuClusterSpan), kPriv, "cluster_spans");
    candidate_quads = alloc_buffer(device, max_quads * sizeof(GpuCandidateQuad), kPriv, "candidate_quads");
    indirect_args = alloc_buffer(device, sizeof(GpuIndirectArgTable), kPriv, "indirect_args");
  }
  (void)full_w;
  (void)full_h;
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
  static const size_t kPageSize = static_cast<size_t>(getpagesize());
  const uintptr_t addr = reinterpret_cast<uintptr_t>(view.data);
  if ((addr % kPageSize == 0) && (total_bytes % kPageSize == 0)) {
    id<MTLBuffer> nocopy = [device newBufferWithBytesNoCopy:const_cast<uint8_t*>(view.data)
                                                     length:total_bytes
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
