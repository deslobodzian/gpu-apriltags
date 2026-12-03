# gpu-apriltags

A **100% GPU-resident C++20 AprilTags detection library for Apple Silicon (Apple Metal)** with **GPU feasible-region / ROI preprocessing** and **Metal Indirect Compute Dispatch**.

Inspired by **FRC Team 971's CUDA AprilTag architecture** and the **AprilTag 2 / 3** papers, `gpu-apriltags` executes every stage—from ROI tile pruning and adaptive thresholding through connected components, GPU radix sort, quad fitting, subpixel edge refinement, homography, linear illumination gray-model bit sampling, parallel Hamming decoding, and NMS—inside a **single Metal command buffer with zero intermediate CPU roundtrips**.

- **Pure C++20 public API** (zero Objective-C headers exposed; zero external dependencies beyond macOS `Metal.framework` & `Foundation.framework`; works with Command Line Tools alone—no full Xcode required).
- **Multi-family native GPU decoding:** `tag36h11`, `tag25h9`, `tag16h5`, `tagStandard41h12` (including reversed borders and exterior bits), plus custom family registration.
- **Exact AprilTag 3 accuracy:** **100.0% recall, 0 false positives, `0.014–0.096 px` RMS subpixel corner error**, and **`0.00000 px`** deterministic repeatability verified against official AprilRobotics `apriltag` v3.4.5.

---

## 1. Benchmark Highlights (Apple M4 Pro — 8 P-Cores vs 16-Core Metal GPU)

Measured on **Apple M4 Pro** (macOS 26.3, 12-core CPU with 8 Performance cores, 16-core GPU, 24 GB Unified Memory), `tag36h11`, `refine_edges=true`, **100% recall / 0 FP** across all scenes. Full methodology, per-scene breakdown, and raw CSV live in [`benchmarks/gpu_vs_cpu_results.md`](benchmarks/gpu_vs_cpu_results.md).

| Resolution | Scene | CPU 1T (`dec=1.0`) | CPU 8T (`dec=1.0`) | GPU `roi_off` (`dec=1.0`) | GPU `roi_auto` (`dec=1.0`) | Speedup vs CPU 8T / 1T | ROI Gain (`auto` vs `off`) | GPU `roi_auto` (`dec=2.0`) | vs CPU 8T (`dec=2.0`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **640×480** | sparse | 11.53 ms | 3.53 ms | 0.77 ms | **0.52 ms** | **6.8×** / 22.2× | 1.5× | **0.38 ms** | **3.4×** |
| **1280×720** | sparse | 42.79 ms | 10.31 ms | 1.89 ms | **0.70 ms** | **14.7×** / 61.1× | 2.7× | **0.50 ms** | **5.5×** |
| **1920×1080** | sparse | 103.96 ms | 22.65 ms | 3.82 ms | **1.22 ms (817 FPS)** | **18.5×** / **84.9×** | **3.1×** | **0.69 ms** | **8.6×** |
| **3840×2160** | sparse | 476.61 ms | 89.80 ms | 15.90 ms | **2.87 ms (349 FPS)** | **31.3×** / **166.3×** | **5.5×** | **1.39 ms** | **17.2×** |

**Video Stream & Pipelined Modes (`dec=1.0`, sparse):**
- **`RoiMode::TemporalTracking`** (moving tag stream + periodic refresh, 100% recall / 0 FP): **1080p = `0.81 ms` (1,235 FPS, 28.0× vs CPU 8T)** | **4K = `1.82 ms` (551 FPS, 49.5× vs CPU 8T)**.
- **Pipelined `detect_async()`** (depth 3 with zero-copy `SharedImageBuffer`): **1080p = `1.00 ms/frame` (1,001 FPS, 22.7× vs CPU 8T)** | **4K = `2.54 ms/frame` (394 FPS, 35.4× vs CPU 8T)**.

**Stage by stage, GPU vs CPU** (real intermediate buffers and timings from one 1080p frame; [MP4](docs/media/pipeline_stages.mp4), regenerate with `scripts/render_pipeline_video.py`):

![Each pipeline stage with its GPU and CPU time](docs/media/pipeline_stages.gif)

**Compared with NAPA:** [NAPA](https://github.com/zwatx/NAPA), a sparse-sampling CPU detector, is faster than this library: on the same M4 Pro and the same scenes, one NAPA thread takes `0.19 ms` on the 1080p sparse scene against `1.35 ms` here (`0.83 ms` at `dec=2.0`), with equal accuracy. Full tables and caveats: [`benchmarks/napa_comparison_results.md`](benchmarks/napa_comparison_results.md).

---

## 2. 100% GPU-Resident 8-Stage Metal Pipeline

All stages run inside **one `MTLCommandBuffer`** and **one `MTLComputeCommandEncoder`** (`MTLBarrierScopeBuffers` between stages), with zero-copy unified-memory input (`SharedImageBuffer` / `newBufferWithBytesNoCopy:`) and shared-memory readback of only the final decoded tags. See [`docs/architecture.md`](docs/architecture.md) and [`docs/kernel_abi.md`](docs/kernel_abi.md) for the complete specification.

| Stage | Shader File | Dispatch | Key GPU Technique |
| :--- | :--- | :--- | :--- |
| **Stage 0** | `shaders/stage0_roi.metal` | Direct | Optional decimate/blur + **Normalized Multi-Scale Macro Structure Tensor** (`Pyr2x-Macro` / `FastFull-Macro`) + 3×3 halo + 2-level `simd_prefix_exclusive_sum` compaction → `active_tile_list[]` & `MTLDispatchThreadgroupsIndirectArguments` |
| **Stage 1** | `shaders/stage1_threshold.metal` | Indirect (`active_tiles`) | Fused single-pass `16×16` adaptive threshold using a `24×24` (576 B) threadgroup SRAM halo (replaces 3 full-frame passes) |
| **Stage 2** | `shaders/stage2_ccl.metal` | Indirect (`active_tiles`) | Two-level Union-Find (lock-free tile SRAM UF + seam-only `atomic_min` stitch, ~16× fewer global atomics) + SIMD-coalesced root counting + `>=25 px` blob filtering into dense 16-bit IDs |
| **Stage 3** | `shaders/stage3_edges_sort.metal` | Indirect (`active_tiles` → `edge_sort`) | SIMD-compacted boundary edge extraction (`18×18` SRAM halo) + 4-pass 8-bit zero-atomic SIMD-ballot GPU Radix Sort + cluster span compaction |
| **Stage 4** | `shaders/stage4_quad_fit.metal` | Indirect (`clusters`) | 1 TG (256 threads, ≤14 KB SRAM) per cluster: deterministic angular bucketing & bitonic sort, centroid-centered FP32 prefix moments, parallel $\binom{K}{4}$ corner selection & 4-line intersection |
| **Stage 5** | `shaders/stage5_refine_edges.metal` | Indirect (`quads`) | Full-resolution subpixel normal-gradient sampling (1 SIMD group per edge), `simd_sum` centered line refit & divergence guard |
| **Stage 6–7** | `shaders/stage6_decode_nms.metal` | Indirect (`quads` → `nms`) | Closed-form homography `H`, parallel linear `white`/`black` `graymodel`, border-relative payload sampling + Laplacian sharpening, 64-thread `popcount(uint64_t)` Hamming search (4 rotations), exact SAT GPU NMS |

---

## 3. Feasible-Region / ROI Preprocessing

Standard AprilTag runs adaptive thresholding, Union-Find CCL, and boundary clustering over the entire frame—even on smooth walls, 1D stripes, or empty backgrounds. Stage 0 prunes infeasible `16×16` tiles **before** Stage 1 and drives Stages 1–3a via **Metal Indirect Dispatch** so rejected tiles launch **literally zero GPU threadgroups**. Full study and benchmarks are in [`docs/roi_preprocessing.md`](docs/roi_preprocessing.md).

- **`RoiMode::AutoTileFilter` (default):** Uses a rotationally-invariant **Normalized Multi-Scale Macro Structure Tensor** (`0.036 ms` @ 720p, `0.054 ms` @ 1080p, `0.155 ms` @ 4K). Rejects smooth noisy backgrounds (`100%`), 0°/90°/45° 1D stripes (`70–90%`), and cluttered backgrounds (`81–88%`), while preserving **100% recall** on tiny `20–24 px` low-contrast tags, `60°` tilted tags, and giant `640 px` tags (delivering **3.1×–5.5×** extra end-to-end GPU speedup on sparse scenes).
- **`RoiMode::TemporalTracking`:** Rasterizes predicted tag bounding boxes (`GpuRoiHintRect[]`) in `~0.006–0.012 ms` with periodic full-frame `AutoTileFilter` refresh and automatic fallback on lost tags.
- **`RoiMode::ExternalMask`:** Restricts GPU detection strictly to caller-provided `RoiRect` regions.
- **`RoiMode::Disabled`:** Full-frame GPU baseline for A/B comparison.

---

## 4. Build, Test & Benchmark Commands

Requires macOS on Apple Silicon with Command Line Tools (`clang++`, `make`, `python3`; optional `CMakeLists.txt` is also included).

```bash
# Build static library (build/libgpu_apriltags.a) — embeds all Metal shaders
make -j8

# Build and run the minimal pure-C++20 example (examples/basic_detect.cpp)
make example && ./build/basic_detect

# Run official CPU AprilTag reference tests (31/31)
make -C benchmarks -j8 test

# Run full GPU accuracy, determinism, multi-family & ROI parity suite (30/30)
make -C benchmarks -j8 test-gpu

# Run full CPU vs GPU benchmark suite
make -C benchmarks -j8 bench-gpu

# Compare against NAPA (downloads its GPL-3.0 source into benchmarks/build/napa)
make -C benchmarks -j8 bench-napa
```

---

## 5. Pure-C++20 API Quick Start

```cpp
#include "gpu_apriltags/detector.hpp"

using namespace gpu_apriltags;

DetectorConfig cfg;
cfg.families = {TagFamilyId::Tag36h11};   // or Tag25h9, Tag16h5, TagStandard41h12
cfg.quad_decimate = 1.0f;                // 1.0 (full-res) or 2.0 (2x decimated)
cfg.refine_edges = true;
cfg.roi.mode = RoiMode::AutoTileFilter;  // or TemporalTracking / ExternalMask / Disabled

GpuAprilTagDetector detector(cfg);

// Zero-copy unified-memory frame buffer (no CPU->GPU memcpy)
SharedImageBuffer frame = detector.allocate_shared_image(1920, 1080);
// ... write 8-bit grayscale pixels into frame.data() (row stride = frame.stride()) ...

DetectionResult result = detector.detect(frame);
// Or pipelined async execution:
//   AsyncTicket ticket = detector.detect_async(frame);
//   DetectionResult result = ticket.wait();

for (const TagDetection& tag : result.detections) {
  // tag.id, tag.family, tag.hamming, tag.decision_margin,
  // tag.center[2], tag.corners[4][2] (CCW), tag.homography[9]
}
```
