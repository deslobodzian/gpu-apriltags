// Minimal pure-C++20 example for gpu-apriltags (zero Objective-C required).
// Renders a synthetic tag36h11 marker into a zero-copy unified-memory
// SharedImageBuffer and runs the 100% GPU-resident Apple Metal pipeline.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "gpu_apriltags/detector.hpp"
#include "gpu_apriltags/tag_families.hpp"

namespace {

// Render an official AprilTag into a grayscale buffer using TagFamilySpec.
void render_tag(uint8_t* img,
                uint32_t stride,
                uint32_t img_w,
                uint32_t img_h,
                const gpu_apriltags::TagFamilySpec& family,
                uint32_t tag_id,
                uint32_t origin_x,
                uint32_t origin_y,
                uint32_t cell_px) {
  const int tw = static_cast<int>(family.total_width);
  const int wab = static_cast<int>(family.width_at_border);
  const int min_c = (wab - tw) / 2;
  const uint64_t code = family.codes[tag_id];

  auto fill_cell = [&](int cx, int cy, uint8_t val) {
    const uint32_t x0 = origin_x + static_cast<uint32_t>(cx - min_c) * cell_px;
    const uint32_t y0 = origin_y + static_cast<uint32_t>(cy - min_c) * cell_px;
    for (uint32_t dy = 0; dy < cell_px; ++dy) {
      if (y0 + dy >= img_h) continue;
      for (uint32_t dx = 0; dx < cell_px; ++dx) {
        if (x0 + dx >= img_w) continue;
        img[(y0 + dy) * stride + (x0 + dx)] = val;
      }
    }
  };

  // Fill outer white quiet zone, then black border, then payload bits.
  for (int y = min_c; y < min_c + tw; ++y) {
    for (int x = min_c; x < min_c + tw; ++x) {
      const bool in_border = (x >= 0 && x < wab && y >= 0 && y < wab);
      fill_cell(x, y, in_border ? 20u : 235u);
    }
  }
  for (uint32_t b = 0; b < family.nbits; ++b) {
    const uint64_t bit = (code >> (family.nbits - 1u - b)) & 1ULL;
    fill_cell(family.bit_x[b], family.bit_y[b], bit ? 235u : 20u);
  }
}

void print_result(const char* label, const gpu_apriltags::DetectionResult& res) {
  const auto& s = res.stats;
  std::printf("[%s] detected=%zu | gpu=%.3f ms | wall=%.3f ms | active_tiles=%u/%u (%.1f%% rejected) | quads=%u\n",
              label,
              res.detections.size(),
              s.timings.total_gpu_ms,
              s.timings.total_wall_ms,
              s.active_tiles,
              s.total_tiles,
              s.tile_rejection_rate() * 100.0f,
              s.candidate_quads);
  for (const auto& d : res.detections) {
    std::printf("  tag id=%d hamming=%d rot=%d margin=%.1f center=(%.2f, %.2f)\n"
                "    corners=[(%.2f,%.2f), (%.2f,%.2f), (%.2f,%.2f), (%.2f,%.2f)]\n",
                d.id,
                d.hamming,
                d.rotation,
                d.decision_margin,
                d.center[0],
                d.center[1],
                d.corners[0][0], d.corners[0][1],
                d.corners[1][0], d.corners[1][1],
                d.corners[2][0], d.corners[2][1],
                d.corners[3][0], d.corners[3][1]);
  }
}

}  // namespace

int main() {
  using namespace gpu_apriltags;

  if (!GpuAprilTagDetector::is_metal_available()) {
    std::fprintf(stderr, "Metal GPU not available.\n");
    return 1;
  }

  const DeviceInfo dev = GpuAprilTagDetector::query_device_info();
  std::printf("GPU: %s (unified=%s, metal3=%s, simd=%u)\n",
              dev.name.c_str(),
              dev.has_unified_memory ? "yes" : "no",
              dev.supports_metal3 ? "yes" : "no",
              dev.simd_width);

  DetectorConfig cfg;
  cfg.families = {TagFamilyId::Tag36h11};
  cfg.quad_decimate = 1.0f;
  cfg.refine_edges = true;
  cfg.roi.mode = RoiMode::AutoTileFilter;

  GpuAprilTagDetector detector(cfg);

  constexpr uint32_t kWidth = 1280;
  constexpr uint32_t kHeight = 720;
  SharedImageBuffer image = detector.allocate_shared_image(kWidth, kHeight);

  // Fill background with a smooth illumination gradient.
  uint8_t* ptr = image.data();
  for (uint32_t y = 0; y < kHeight; ++y) {
    for (uint32_t x = 0; x < kWidth; ++x) {
      ptr[y * image.stride() + x] = static_cast<uint8_t>(110u + (x * 40u) / kWidth + (y * 25u) / kHeight);
    }
  }

  // Render two tag36h11 markers (ID 42 and ID 7).
  const TagFamilySpec& fam = get_builtin_family(TagFamilyId::Tag36h11);
  render_tag(ptr, image.stride(), kWidth, kHeight, fam, 42, 220, 180, 14);
  render_tag(ptr, image.stride(), kWidth, kHeight, fam, 7, 860, 400, 10);

  // Warm up Metal pipeline caches.
  detector.warmup(kWidth, kHeight);

  // Run with Stage 0 Feasible-Region ROI filter enabled (default).
  const DetectionResult res_roi = detector.detect(image);
  print_result("AutoTileFilter", res_roi);

  // Compare against full-frame GPU detection (ROI disabled).
  RoiConfig roi_off = cfg.roi;
  roi_off.mode = RoiMode::Disabled;
  detector.set_roi_config(roi_off);
  const DetectionResult res_full = detector.detect(image);
  print_result("RoiDisabled   ", res_full);

  return (res_roi.detections.size() == 2 && res_full.detections.size() == 2) ? 0 : 2;
}
