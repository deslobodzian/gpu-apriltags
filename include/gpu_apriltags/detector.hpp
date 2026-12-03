#pragma once

#include <cstdint>
#include <memory>
#include <span>

#include "gpu_apriltags/tag_families.hpp"
#include "gpu_apriltags/types.hpp"

namespace gpu_apriltags {

class GpuAprilTagDetector;

// Unified-memory grayscale image buffer backed by MTLResourceStorageModeShared.
// Writing image bytes into `data()` avoids any CPU->GPU copy before detection.
class SharedImageBuffer {
 public:
  SharedImageBuffer() noexcept;
  ~SharedImageBuffer();

  SharedImageBuffer(SharedImageBuffer&& other) noexcept;
  SharedImageBuffer& operator=(SharedImageBuffer&& other) noexcept;
  SharedImageBuffer(const SharedImageBuffer&) = delete;
  SharedImageBuffer& operator=(const SharedImageBuffer&) = delete;

  uint8_t* data() noexcept;
  const uint8_t* data() const noexcept;
  uint32_t width() const noexcept;
  uint32_t height() const noexcept;
  uint32_t stride() const noexcept;
  size_t size_bytes() const noexcept;
  bool valid() const noexcept;

  ImageView view() const noexcept {
    return ImageView{data(), width(), height(), stride()};
  }

 private:
  friend class GpuAprilTagDetector;
  struct Impl;
  std::unique_ptr<Impl> impl_;
  explicit SharedImageBuffer(std::unique_ptr<Impl> impl) noexcept;
};

// Handle for a pipelined asynchronous GPU detection submission.
class AsyncTicket {
 public:
  AsyncTicket() noexcept;
  ~AsyncTicket();

  AsyncTicket(AsyncTicket&& other) noexcept;
  AsyncTicket& operator=(AsyncTicket&& other) noexcept;
  AsyncTicket(const AsyncTicket&) = delete;
  AsyncTicket& operator=(const AsyncTicket&) = delete;

  uint64_t frame_id() const noexcept;
  bool is_ready() const;

  // Waits for the GPU command buffer to complete and returns decoded tags
  // read directly from shared memory (zero extra copies).
  DetectionResult wait();

 private:
  friend class GpuAprilTagDetector;
  struct Impl;
  std::unique_ptr<Impl> impl_;
  explicit AsyncTicket(std::unique_ptr<Impl> impl) noexcept;
};

// 100% GPU-resident Apple Metal AprilTag detector.
// Public API is pure C++20; Objective-C++ Metal bindings live behind PIMPL.
class GpuAprilTagDetector {
 public:
  explicit GpuAprilTagDetector(const DetectorConfig& config = {});
  ~GpuAprilTagDetector();

  GpuAprilTagDetector(GpuAprilTagDetector&& other) noexcept;
  GpuAprilTagDetector& operator=(GpuAprilTagDetector&& other) noexcept;
  GpuAprilTagDetector(const GpuAprilTagDetector&) = delete;
  GpuAprilTagDetector& operator=(const GpuAprilTagDetector&) = delete;

  // Query Metal device availability and Apple Silicon GPU properties.
  static bool is_metal_available();
  static DeviceInfo query_device_info();

  // Allocate a zero-copy unified-memory image buffer owned by the caller.
  // `row_alignment` defaults to 64 bytes for optimal GPU coalescing.
  SharedImageBuffer allocate_shared_image(uint32_t width,
                                          uint32_t height,
                                          uint32_t row_alignment = 64);

  // Pre-allocate internal GPU buffers for (width, height) and warm up PSO caches.
  void warmup(uint32_t width, uint32_t height);

  // Synchronous detection from raw host memory (copies into shared staging slot
  // if not page-aligned, then executes the entire pipeline on GPU with zero
  // intermediate CPU roundtrips).
  DetectionResult detect(const ImageView& image);
  DetectionResult detect(const ImageView& image,
                         std::span<const RoiRect> external_rois);

  // Zero-copy synchronous detection from a unified-memory SharedImageBuffer.
  DetectionResult detect(const SharedImageBuffer& image);
  DetectionResult detect(const SharedImageBuffer& image,
                         std::span<const RoiRect> external_rois);

  // Pipelined asynchronous submission (up to `config.inflight_frames` in flight).
  // Caller must not overwrite `image` until `ticket.wait()` returns.
  AsyncTicket detect_async(const SharedImageBuffer& image);
  AsyncTicket detect_async(const SharedImageBuffer& image,
                           std::span<const RoiRect> external_rois);

  // Single-command-buffer multi-camera batch detection.
  // Encodes all K camera views (potentially heterogeneous resolutions/intrinsics)
  // into ONE MTLCommandBuffer and waits once, amortizing Metal sync overhead and
  // overlapping independent camera dispatches across GPU cores.
  std::vector<DetectionResult> detect_batch(const std::vector<ImageView>& views);
  std::vector<DetectionResult> detect_batch(const std::vector<ImageView>& views,
                                            std::span<const CameraIntrinsics> per_cam_intrinsics);
  std::vector<DetectionResult> detect_batch(const std::vector<const SharedImageBuffer*>& views);
  std::vector<DetectionResult> detect_batch(const std::vector<const SharedImageBuffer*>& views,
                                            std::span<const CameraIntrinsics> per_cam_intrinsics);

  // Runtime configuration & ROI controls.
  const DetectorConfig& config() const noexcept;
  void set_roi_config(const RoiConfig& roi_config);
  void reset_temporal_roi();

  // Register a custom AprilTag family and upload its code table to GPU memory.
  void add_custom_family(const TagFamilySpec& spec);

 private:
  friend class AsyncTicket;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gpu_apriltags
