# gpu-apriltags

A **100% GPU-resident C++20 AprilTags detection, tracking, and 6-DoF pose estimation library for Apple Silicon (Apple Metal)** with **zero intermediate CPU roundtrips**, **zero external dependencies**, and **0% CPU usage during GPU detection**.

<p align="center">
  <img src="docs/media/gpu_vs_napa_showcase.gif" alt="gpu-apriltags Phase 0-3 vs NAPA Showcase" width="880" />
  <br />
  <em>Real Apple M4 Pro frames &amp; live timings: <code>DirectEsmTracking</code> vs NAPA, 5-dispatch <code>SparseMegakernel</code> at 4K, 150° fisheye Stage 6.5 photometric refinement (44.2× tighter), and FP64 IMU/4-cam pose (<a href="docs/media/gpu_vs_napa_showcase.mp4">full-res MP4</a>).</em>
</p>

`gpu-apriltags` combines three composable GPU detection architectures with a backend-agnostic pure-C++20 FP64 6-DoF Pose & Ambiguity Engine:

- **Pure C++20 public API** (zero Objective-C headers exposed; zero external dependencies beyond macOS `Metal.framework` & `Foundation.framework`; works with Command Line Tools alone—no full Xcode required).
- **Multi-family native GPU decoding:** `tag36h11`, `tag25h9`, `tag16h5`, `tagStandard41h12` (including reversed borders and exterior bits), plus custom family registration.
- **Three composable GPU detection modes:**
  1. **`PipelineMode::SparseMegakernel` (5-dispatch GPU-NAPA SRAM megakernel):** zero blit clear, zero global threshold/CCL/radix sort; beats NAPA head-to-head on 4K still frames, dense/cluttered scenes, and small-tag (`min_tag_px=16`) regimes at 0% CPU.
  2. **`RoiMode::DirectEsmTracking` (1-kernel GPU Direct ESM homography tracker):** tracks moving/distorted tags in **`0.074 ms` GPU** (`0.099–0.203 ms` async = **10,100 FPS @ 720p, 8,616 FPS @ 1080p, 4,930 FPS @ 4K**), beating NAPA **1.5×–4.1×** on video streams with automatic full-detection fallback on track loss.
  3. **`PipelineMode::DenseAprilTag3` (8-stage ROI-accelerated Metal pipeline):** full AprilTag 3 semantics with Stage 0 Macro Structure Tensor tile pruning and optional Stage 6.5 **Direct Interior-Edge Photometric Refinement** (`refine_photometric_interior = true`, pushing 150° Kannala-Brandt fisheye RMS from `1.427 px` down to **`0.032 px`** — **44.6×** tighter!).
- **Single-CB multi-camera `detect_batch()`:** encodes $K$ heterogeneous calibrated cameras into **one `MTLCommandBuffer`** (1 commit, 1 wait), achieving **`1,182 cam-FPS`** on a 4-camera 1280×800 Brown-Conrady rig.
- **Backend-agnostic pure-C++20 FP64 Pose & Ambiguity Engine (`camera_model.hpp`, `pose.hpp`):** IPPE-Square dual hypotheses + anisotropic Fisher Information covariance (`5.6 µs`), SQPnP + Huber/Cauchy IRLS + coplanar mirror-path search (`12.9 µs`), 3-axis IMU & flat-floor heading MAP (`0/200` planar flips vs `59/200` raw), dual-mode rolling-shutter compensation (`450–600°/s`), and generalized $N$-camera rig localization (`39.7 µs`).

---

## 1. Benchmark Highlights (Apple M4 Pro — 8 P-Cores vs 16-Core Metal GPU)

Measured on **Apple M4 Pro** (macOS 26.3, 12-core CPU with 8 Performance cores, 16-core GPU, 24 GB Unified Memory), `tag36h11`, `refine_edges=true`, **100% recall / 0 FP** across all scenes.

### A. Moving-Tag Video Streams vs NAPA (30 distinct frames, 3 tags over clutter, 90/90 TP, 0 FP)

| Resolution | NAPA 1T (`min22`) | NAPA 8T (`min22`) | `SparseMegakernel` (`min22`) | `DirectEsmTracking` Sync (`GPU`) | `DirectEsmTracking` Async | Async FPS | Speedup vs NAPA 1T / 8T | RMS Corner |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1280×720** | 0.151 ms | 0.256 ms | 0.367 ms | 0.210 ms (`0.074 ms`) | **0.099 ms** | **10,100 FPS** | **1.53×** / **2.59×** | `0.020–0.023 px` |
| **1920×1080** | 0.286 ms | 0.417 ms | 0.417 ms | **0.210 ms** (`0.074 ms`) | **0.116 ms** | **8,616 FPS** | **2.47×** / **3.59×** | `0.020 px` |
| **3840×2160** | 0.840 ms | 0.792 ms | **0.568 ms** | **0.222 ms** (`0.093 ms`) | **0.203 ms** | **4,930 FPS** | **4.14×** / **3.90×** | `0.021–0.022 px` |

*(Includes automatic periodic keyframe refresh + zero-drop fallback on track loss.)*

### B. Cold Still Frames: `SparseMegakernel` vs NAPA vs Dense Metal vs AprilTag 3 (median ms, 100% TP / 0 FP)

| Resolution | Scene | NAPA 1T (`min22`) | NAPA 8T (`min22`) | NAPA 1T (`min16`) | `Sparse` Sync (`min22`) | `Sparse` Async (`min22`) | `Sparse` Sync / Async (`min16`) | Dense Metal (`dec=1.0` / `2.0`) | CPU AprilTag 3 8T (`dec=2.0`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1280×720** | sparse | 0.107 | 0.208 | 0.324 | 0.363 | 0.171 | 0.424 / **0.197** | 0.855 / 0.488 | 2.741 |
| **1280×720** | challenging | 0.373 | 0.515 | 0.792 | **0.356** | **0.152** | **0.412** / **0.198** | 1.403 / 0.582 | 3.680 |
| **1920×1080** | sparse | 0.200 | 0.351 | 0.549 | 0.420 | **0.188** | 0.554 / **0.277** | 1.360 / 0.856 | 5.943 |
| **1920×1080** | dense (16 tags) | 0.448 | 0.608 | 0.888 | 0.456 | **0.225** | **0.743** / **0.368** | 1.595 / 0.924 | 5.509 |
| **1920×1080** | challenging | 0.466 | 0.651 | 1.467 | **0.417** | **0.197** | **0.516** / **0.271** | 2.300 / 0.824 | 7.377 |
| **1920×1080** | empty clutter | 1.151 | 1.045 | 3.321 | **0.779** | **0.454** | **1.034** / **0.704** | 4.285 / 1.469 | 7.440 |
| **3840×2160** | sparse | 0.551 | 0.659 | 1.485 | 0.681 | **0.293** | **1.062** / **0.808** | 2.901 / 1.503 | 23.787 |
| **3840×2160** | dense (16 tags) | 0.900 | 0.953 | 2.075 | **0.758** | **0.401** | **1.319** / **0.889** | 3.882 / 1.674 | 21.966 |
| **3840×2160** | challenging | 0.998 | 1.090 | 3.972 | **0.526** | **0.270** | **0.882** / **0.547** | 5.594 / 1.284 | 26.832 |
| **3840×2160** | empty clutter | 5.014 | 3.447 | 12.684 | **1.107** | **0.748** | **1.860** / **1.320** | 16.579 / 4.617 | 25.761 |

Full 16-scene tables, methodology, and raw CSV live in [`benchmarks/napa_comparison_results.md`](benchmarks/napa_comparison_results.md) and [`benchmarks/gpu_vs_cpu_results.md`](benchmarks/gpu_vs_cpu_results.md). Head-to-head results on the external 4,500-image public [`zwatx/napa-apriltag-benchmark`](https://huggingface.co/datasets/zwatx/napa-apriltag-benchmark) corpus (`v1.1.0`: `main`, `stress`, `range`) live in [`benchmarks/napa_corpus_results.md`](benchmarks/napa_corpus_results.md).

### C. Real-World Stress Accuracy & End-to-End Pose (`bench_realworld --ab-photometric`, Apple M4 Pro)

| Real-World Stress Category | Uncalibrated / Baseline | Calibrated Stage 5/6 (`MTLMathModeSafe`) | + Stage 6.5 Interior Photometric | Key Result |
| :--- | ---: | ---: | ---: | :--- |
| **150° Kannala-Brandt Fisheye (1080p edges, 7.7 px bow)** | `5.052 px` | `1.427 px` | **`0.032 px`** (`0.00 cm / 0.02°`) | **44.6×** tighter than Stage 5/6 (**158×** vs uncal), 100% recall |
| **120° Brown-Conrady Corners (4.4 px bow)** | `2.606 px` | `0.080 px` | **`0.029 px`** (`0.00 cm / 0.03°`) | **90×** tighter vs uncal, 100% recall, 0 FP |
| **10% Edge + 2-bit / 20% Corner + 3-bit Contiguous Occlusion** | — | `4/4` (100% recall, 0 FP) | **`0.032 px`** on 10%+2-bit (**23.7×**) | 8-connected 3-bit gate accepts contiguous occlusion, rejects scattered errors |
| **Motion Blur (4–14 px) & Defocus ($\sigma$=1–3 px) & Noise** | — | `26/27` (`96.3%`, 0 FP) | `0.240 → 0.164 px` (`14px` blur `0.635 → 0.239 px`) | Blur-adaptive gradient-centroid / midpoint-crossing locator |
| **Rolling Shutter (300–600°/s, 8–15 ms, 49 px shear)** | `14.95°` pose err | `9/9` (`0.018–0.025 px`) | **`0.01 cm / 0.05°`** compensated pose | Dual-mode gyro (`1.4e-13°`) & gyro-free (`0.13°`) RS compensation |
| **Small / Distant / Tilted (1–8 m, 13.7–23 px, 0–65° tilt)** | — | `23/23` (`100%`, 0 FP) | `12–24px`: `0.140 → 0.097 px`, **`1 → 0` flips** | `0.06–2.47 cm` pose accuracy from 1.0 m to 8.0 m |
| **4-Camera 1280×800 BC 120° Rig (`detect_batch` 1 CB)** | `4.37 ms` seq (`915 cam-FPS`) | **`3.39 ms`** (`1,182 cam-FPS`) | **`3.55 ms`** (`1,126 cam-FPS`, Max `0.176 px`) | **`0.006 cm / 0.001°`** 6-DoF robot pose, 0 flips |
| **Empty Cluttered 1080p Distractors** | — | **0 FP** | **0 FP** (`+0.00 ms` overhead) | Zero false positives across all stress & distractor scenes |

**FP64 Pose Engine CPU Latency (Apple M4 Pro, `-O3`, zero external deps):**
- Single-Tag IPPE-Square + Anisotropic LM + FIM (Pinhole / Brown-Conrady): **`5.6 µs` / `6.1 µs`**
- Single-Tag IMU MAP (Gravity+Yaw or Flat-Floor+GyroHistory): **`12.2 µs`** (`0/200` flips @ 5–7 m vs `59/200` raw)
- Multi-Tag 4-Tag SQPnP + Huber/Cauchy IRLS LM + FIM: **`12.9 µs`** (anisotropic NEES = **`5.810`** vs ideal `6.000`, `94.2%` 95%-CI coverage)
- Multi-Camera 4-Cam Rig Joint LM + FIM: **`39.7 µs`** (`0/100` flips @ 5.2 m vs `24/100` single-cam, `1,107×` pos improvement)

**Stage by stage, GPU vs CPU** (real intermediate buffers and timings from one 1080p Dense frame; [MP4](docs/media/pipeline_stages.mp4), regenerate with `scripts/render_pipeline_video.py`):

![Each pipeline stage with its GPU and CPU time](docs/media/pipeline_stages.gif)

---

## 2. GPU Pipeline Architectures (Zero Intermediate CPU Roundtrips)

All detection pipelines execute inside **one `MTLCommandBuffer`** with zero-copy unified-memory input (`SharedImageBuffer` / `newBufferWithBytesNoCopy:`), lazy workspace allocation (`max_width = max_height = 0` by default), and a dual MSL library split: **`MTLMathModeFast`** for coarse proposal/threshold/CCL/quad-fit stages and **`MTLMathModeSafe`** for IEEE-strict subpixel refinement, lens undistortion, decoding, photometric alignment, and ESM tracking.

### A. `PipelineMode::SparseMegakernel` (5 Dispatches, Zero Blit Clear)
Implemented in `shaders/stage_sparse_megakernel.metal`:
1. **`sparse_pyramid_and_tile_gate` (`Fast`):** Single-pass `full_gray` read building `L0..L3` (`L0` skipped when `s0 == 1`), 35th-percentile regional noise floor, and `4×4` tile `(min, max, mean)`.
2. **`sparse_ha4_block_ccl` (`Fast`):** `10×10` block early exit, noise-adapted contrast gating, and **HA4 warp-run-length CCL** (`simd_ballot`/`clz`) in 12.7 KB SRAM.
3. **`sparse_stitch_and_propose` (`Fast`, 1 TG):** 28 KB SRAM Union-Find seam stitching, size/aspect/fill filtering, cross-scale AABB IoU dedup, and `crops_tg` indirect args.
4. **`sram_crop_refine_and_decode` (`Safe`, indirect `crops_tg`, ≤16 KB SRAM):** Adaptive-stride crop load, collision-free angular bucketing + quad fit, full-res Stage 5 Huber IRLS + lens undistortion + SPD `corner_cov[4][3]`, and Stage 6 bilinear `graymodel` + Soft-Decision LLR + 8-connected 3-bit occlusion decoding.
5. **`nms_deduplicate_detections` (`Safe`, 1 TG):** Exact SAT GPU NMS (+ optional Stage 6.5 photometric refinement in the same CB).

### B. `RoiMode::DirectEsmTracking` (1-Kernel Video Tracker)
Implemented in `shaders/stage_esm_track.metal` (`MTLMathModeSafe`, specialized pinhole/distorted PSOs via `[[function_constant(0)]]`):
- **1 single dispatch, 1 TG (128 threads) per tracked tag, zero blit encoder, zero Stage 0–6 dispatches.**
- Tracks 64 outer-border + up to 64 interior bit-cell transitions directly in `full_gray` through exact forward `CameraIntrinsics` distortion (`None`, `BrownConrady`, `KannalaBrandt`), using constant-velocity corner prediction, 7×7 coarse shift lock, in-register 8×8 Cholesky Direct ESM, bit/NCC/geometry validation, and 4-corner photometric Fisher Information `corner_cov[4][3]`.
- Composes with **both** `DenseAprilTag3` and `SparseMegakernel` keyframes and automatically falls back to full detection on the same frame if any tracked tag loses lock.

### C. `PipelineMode::DenseAprilTag3` (8-Stage ROI-Accelerated Pipeline)
| Stage | Shader File | Library / Dispatch | Key GPU Technique |
| :--- | :--- | :--- | :--- |
| **Stage 0** | `shaders/stage0_roi.metal` | `Fast` / Direct | Direct `work_stride` support + **Normalized Multi-Scale Macro Structure Tensor** (`Pyr2x-Macro`) + 3×3 halo + `simd_prefix_exclusive_sum` compaction → `active_tile_list[]` |
| **Stage 1+2** | `shaders/stage1_threshold.metal`, `shaders/stage2_ccl.metal` | `Fast` / Indirect (`active_tiles`) | Fused `threshold_and_ccl_tile_local_uf` (1.9 KB SRAM, zero full-frame blit clear) + `tile_mask`-gated seam stitch + dense 16-bit blob IDs |
| **Stage 3** | `shaders/stage3_edges_sort.metal` | `Fast` / Indirect (`active_tiles` → `edge_sort`) | `tile_mask` halo-gated boundary edge extraction + adaptive indirect 8-bit zero-atomic SIMD-ballot Radix Sort (skips upper passes when `valid_blob_count <= 255`) |
| **Stage 4** | `shaders/stage4_quad_fit.metal` | `Fast` / Indirect (`clusters`) | 1 TG (256 threads, ≤13.3 KB SRAM) per cluster: unbiased per-bin centroid downsampling (`>1024` edges), deterministic angular sort, parallel $\binom{K}{4}$ selection & 4-lane SIMD corner intersection |
| **Stage 5** | `shaders/stage5_refine_edges.metal` | `Safe` / Indirect (`quads`) | Edge-local `(s, n)` orthonormal frame (zero cancellation), gradient-weighted 3-iter Huber IRLS, blur-adaptive centroid/midpoint locator, per-sample Brown-Conrady / Kannala-Brandt inverse undistortion + forward Jacobian, Gauss-Markov per-corner `corner_cov[4][3]` |
| **Stage 6–7** | `shaders/stage6_decode_nms.metal` | `Safe` / Indirect (`quads` → `nms`) | Bilinear `graymodel`, distortion-aware homography, 2-stage `uint64_t` Hamming shortlist + FP32 Soft-Decision LLR, 8-connected 3-bit occlusion gate (`allow_contiguous_3bit`), exact SAT GPU NMS |
| **Stage 6.5** *(opt-in)* | `shaders/stage6b_photometric_refine.metal` | `Safe` / Indirect (`photometric_tg`) | Single-CB direct interior+outer edge Huber/Cauchy LM-ESM (up to 256 samples/tag) through exact forward distortion + analytic Jacobian + photometric Fisher `corner_cov[4][3]` |

---

## 3. Pure C++20 FP64 Pose & Ambiguity Engine (`camera_model.hpp`, `pose.hpp`)

Compiled cleanly into `libgpu_apriltags.a` with **zero Metal or external dependencies** (pure standard C++20 FP64):

- **`CameraModel` (`include/gpu_apriltags/camera_model.hpp`):** `None`, 8-parameter `BrownConrady`, 4-parameter `KannalaBrandt` equidistant fisheye, exact analytic `project_with_jacobian`, damped-Newton `unproject` (`<= 1.5e-11 px` round-trip), and rolling-shutter `pixel_time_offset_s`. Constructs directly from detector `CameraIntrinsics` via `CameraModel::from_intrinsics`.
- **Single-Tag IPPE-Square + Anisotropic LM (`solve_single_tag`):** Computes both planar PnP hypotheses, refines each directly against raw distorted pixels weighted by per-corner $\Sigma_{u,i}^{-1}$ (`TagObservation::from_detection` consumes `TagDetection::corner_cov` automatically), and emits bimodal `PoseWithCovariance` with tempered Fréchet SE(3) moment-matching, log-likelihood gap, and nonlinear `transform_by`/`compose`/`inverse`.
- **Multi-Tag Global SQPnP + Robust IRLS (`solve_multi_tag`):** Global SQPnP initialization + 3D SVD coplanar mirror-path search + Huber/Cauchy IRLS LM + per-tag $\chi^2$ outlier rejection.
- **First-Class IMU / Gravity / Heading MAP (`solve_with_imu_prior`):**
  - **Mode A (`OrientationPrior`):** 3-axis roll/pitch/yaw orientation prior with full $3\times 3$ covariance.
  - **Mode B (`PlanarFloorHeadingPrior`):** Flat-floor + gyro heading prior with `GyroHistory` timestamped SLERP/yaw interpolation (mathematically eliminates distant single-tag planar flips).
- **Dual-Mode Rolling-Shutter Compensation (`RollingShutterCorrector`):** Mode 1 (gyro/twist-compensated rays & time-varying LM) and Mode 2 (gyro-free corner velocity tracker).
- **Generalized $N$-Camera Rig Solver (`solve_multi_camera`):** Jointly solves a single $T_{\text{field\_robot}}$ across detections from any number of calibrated cameras (`CameraRig`) with multi-seed initialization, cross-camera outlier gating, and optional IMU fusion.

---

## 4. Build, Test & Benchmark Commands

Uses **Bazel (Bzlmod)** (`.bazelversion` = `8.6.0`). Cross-platform pose & CPU reference targets build and test on both Linux and macOS; Apple Metal GPU targets require macOS on Apple Silicon with Command Line Tools (`clang++`, `python3`, `bazel`).

```bash
# Build all compatible libraries, examples, tests, and benchmarks
bazel build //...

# Build and run the minimal pure-C++20 example (macOS Apple Silicon)
bazel run //examples:basic_detect

# Build & run ALL test suites end-to-end:
#   - //tests:test_pose_estimator (pure C++20 FP64 pose suites; Linux + macOS)
#   - //tests:test_cpu_reference  (official AprilTag 3 reference tests; Linux + macOS)
#   - //tests:test_realworld      (E2E GPU detector + pose stress suite; macOS Metal)
#   - //tests:test_gpu_apriltag   (GPU Dense, Sparse, ESM, Photometric, Batch tests; macOS Metal)
bazel test //...

# Run CPU baseline and Metal GPU benchmarks
bazel run //benchmarks:bench_cpu_apriltag
bazel run //benchmarks:bench_gpu_apriltag
bazel run //benchmarks:bench_realworld -- --ab-distortion
bazel run //benchmarks:bench_realworld -- --ab-photometric

# Run head-to-head benchmark vs NAPA & AprilTag 3 (fetches GPL-3.0 NAPA into git-ignored benchmarks/build/napa)
./scripts/fetch_napa.sh
bazel run //benchmarks:bench_vs_napa -- --no-cpu

# Run on the public 4,500-image zwatx/napa-apriltag-benchmark corpus (v1.1.0, GPL-3.0-only;
# fetched into git-ignored benchmarks/build/napa_benchmark; set HF_TOKEN to avoid HF rate limits)
./scripts/fetch_napa_benchmark.sh                        # or --splits range for quick 900-frame subset
bazel run //benchmarks:bench_napa_corpus -- --reps 3     # head-to-head with NAPA (use --reps 10 for NAPA protocol)
bazel run //benchmarks:bench_napa_corpus_gpu -- --reps 3 # GPL-free GPU-only (+ optional --with-cpu)
```

---

## 5. Pure-C++20 API Quick Start

### GPU Detection, Sparse Megakernel, Direct ESM Tracking & Multi-Camera Batching

```cpp
#include "gpu_apriltags/detector.hpp"
#include "gpu_apriltags/pose.hpp"

using namespace gpu_apriltags;

DetectorConfig cfg;
cfg.families = {TagFamilyId::Tag36h11};        // or Tag25h9, Tag16h5, TagStandard41h12
cfg.pipeline_mode = PipelineMode::SparseMegakernel; // or PipelineMode::DenseAprilTag3
cfg.min_tag_px = 22;                           // lower to 16 for tiny distant tags
cfg.roi.mode = RoiMode::DirectEsmTracking;     // 1-kernel video tracker (or AutoTileFilter)
cfg.refine_edges = true;
cfg.refine_photometric_interior = true;        // optional Stage 6.5 interior-edge LM-ESM
cfg.camera = {DistortionModel::BrownConrady, 600.f, 600.f, 640.f, 360.f, -0.28f, 0.08f};

GpuAprilTagDetector detector(cfg);

// Zero-copy unified-memory frame buffer (no CPU->GPU memcpy)
SharedImageBuffer frame = detector.allocate_shared_image(1280, 720);
// ... write 8-bit grayscale pixels into frame.data() (row stride = frame.stride()) ...

DetectionResult result = detector.detect(frame);
// Or pipelined async execution:
//   AsyncTicket ticket = detector.detect_async(frame);
//   DetectionResult result = ticket.wait();
// Or single-command-buffer multi-camera rig detection:
//   auto rig_results = detector.detect_batch({&cam0, &cam1, &cam2, &cam3}, per_cam_intrinsics);
```

### End-to-End 6-DoF Pose Estimation (with Anisotropic Corner Covariance & IMU Prior)

```cpp
CameraModel cam = CameraModel::from_intrinsics(cfg.camera, 1280, 720);

std::vector<TagObservation> obs;
for (const TagDetection& det : result.detections) {
  // Automatically imports det.corners and anisotropic det.corner_cov[4][3]
  obs.push_back(TagObservation::from_detection(det, /*tag_size_m=*/0.1651));
}

// Single-tag bimodal IPPE-Square + anisotropic LM (returns T_cam_tag + 6x6 FIM cov)
PoseWithCovariance single = solve_single_tag(obs[0], cam);

// Or multi-tag + IMU flat-floor heading MAP (eliminates distant planar flips)
ImuPrior imu = ImuPrior::make_planar_floor_heading(/*yaw_rad=*/robot_yaw);
PoseWithCovariance robot_pose = solve_with_imu_prior(obs, field_layout, cam, T_robot_cam, imu);
// Or generalized N-camera rig localization:
//   PoseWithCovariance rig_pose = solve_multi_camera(all_cam_obs, field_layout, camera_rig);
```
