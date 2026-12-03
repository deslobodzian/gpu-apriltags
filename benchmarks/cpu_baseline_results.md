# Official CPU AprilTag (`tag36h11`) Baseline Results

This document records the exact latency, throughput (FPS), accuracy, and per-stage profiling baseline of the official [AprilRobotics/apriltag](https://github.com/AprilRobotics/apriltag) C reference library on the target Apple Silicon workstation. All future Metal GPU implementations plug into the same [`bench_common.hpp`](bench_common.hpp) harness and 16-scene test suite for strict apples-to-apples comparison.

---

## 1. Environment & Build Configuration

| Property | Value |
|---|---|
| **Machine / SoC** | Apple M4 Pro (Mac mini, `arm64`) |
| **CPU Cores** | 12 logical cores: **8 Performance (P) cores** + **4 Efficiency (E) cores** |
| **Unified Memory** | 24 GB |
| **OS** | macOS Darwin 25.3.0 (`RELEASE_ARM64_T6041`) |
| **Reference Library** | `AprilRobotics/apriltag` v3.4.5 (commit `b7c0ebe`) in `third_party/apriltag` |
| **Tag Family** | `tag36h11` (`bits_corrected = 2`, `refine_edges = true`, `decode_sharpening = 0.25`, `quad_sigma = 0.0`) |
| **Compiler Flags** | Apple Clang (`clang` C99 / `clang++` C++17), `-O3 -DNDEBUG` |
| **Timing Methodology** | 5 warmup iterations + 15–80 timed iterations per case (adaptive 600 ms budget), reporting median, P95, mean latency (ms) and median FPS |
| **Raw CSV** | [`benchmarks/cpu_baseline_results.csv`](cpu_baseline_results.csv) |

---

## 2. Benchmark Suite Specification (16 Scenes)

Generated deterministically by [`tests/scene_generator.cpp`](../tests/scene_generator.cpp) using official `apriltag_to_image` bit patterns, exact 3D pinhole projective homographies, and 4×4 stratified supersampling (`tag36h11`, 8-bit grayscale):

| Scene Type | Tags (GT) | Tag Area (% of Frame) | Characteristics |
|---|---:|---:|---|
| **`sparse`** | 3 | 4.01% – 4.11% | Realistic indoor wall/floor gradient + multi-octave procedural texture + geometric clutter + sensor noise (`σ=2.5`); >95% non-tag pixels (key ROI-acceleration test). |
| **`dense`** | 16 | 8.35% – 11.35% | 4×4 jittered grid across frame, varied scales, full 0–360° roll rotations, ±26° pitch/yaw perspective warps over textured background + noise (`σ=2.5`). |
| **`challenging`** | 8 | 1.87% – 4.52% | 4 small tags (**26–40 px** absolute black-border width at every resolution) + 4 steeply tilted tags (35–48° out-of-plane), low contrast (`black≈75, white≈178`), directional illumination gradient + radial vignetting, optical Gaussian blur (`σ=0.75 px`), and sensor noise (`σ=7.5`). |
| **`empty`** | 0 | 0.00% | High-frequency noise (`σ=18`), checkerboard distractors, high-contrast bars/lines, and dense geometric clutter (false-positive & ROI rejection test). |

Resolutions tested for every scene type: **`640×480`**, **`1280×720`**, **`1920×1080`**, and **`3840×2160`**.

---

## 3. Summary Latency Comparison (Median ms / Median FPS)

### Full Resolution (`quad_decimate = 1.0`)

| Resolution | Scene | 1 Thread (ms / FPS) | 4 Threads (ms / FPS) | 8 P-Cores (ms / FPS) | 8T Speedup vs 1T |
|---|---|---:|---:|---:|---:|
| **640×480** | `sparse` | 11.53 ms / 86.7 | 4.53 ms / 220.5 | **3.53 ms / 283.4** | 3.27× |
| **640×480** | `dense` | 8.84 ms / 113.2 | 3.52 ms / 283.8 | **2.96 ms / 337.5** | 2.98× |
| **640×480** | `challenging` | 15.32 ms / 65.3 | 5.40 ms / 185.1 | **4.22 ms / 236.7** | 3.63× |
| **640×480** | `empty` | 13.04 ms / 76.7 | 4.72 ms / 211.8 | **3.71 ms / 269.3** | 3.51× |
| **1280×720** | `sparse` | 42.79 ms / 23.4 | 14.56 ms / 68.7 | **10.31 ms / 97.0** | 4.15× |
| **1280×720** | `dense` | 35.87 ms / 27.9 | 12.20 ms / 82.0 | **8.96 ms / 111.5** | 4.00× |
| **1280×720** | `challenging` | 49.67 ms / 20.1 | 16.66 ms / 60.0 | **11.46 ms / 87.3** | 4.33× |
| **1280×720** | `empty` | 43.25 ms / 23.1 | 14.52 ms / 68.9 | **10.05 ms / 99.5** | 4.30× |
| **1920×1080** | `sparse` | 103.96 ms / 9.6 | 34.04 ms / 29.4 | **22.65 ms / 44.2** | 4.59× |
| **1920×1080** | `dense` | 91.34 ms / 10.9 | 30.13 ms / 33.2 | **20.32 ms / 49.2** | 4.49× |
| **1920×1080** | `challenging` | 115.26 ms / 8.7 | 36.98 ms / 27.0 | **24.47 ms / 40.9** | 4.71× |
| **1920×1080** | `empty` | 108.37 ms / 9.2 | 34.76 ms / 28.8 | **22.95 ms / 43.6** | 4.72× |
| **3840×2160** | `sparse` | 476.61 ms / 2.1 | 147.66 ms / 6.8 | **89.80 ms / 11.1** | 5.31× |
| **3840×2160** | `dense` | 443.04 ms / 2.3 | 138.93 ms / 7.2 | **84.81 ms / 11.8** | 5.22× |
| **3840×2160** | `challenging` | 499.53 ms / 2.0 | 153.97 ms / 6.5 | **93.00 ms / 10.8** | 5.37× |
| **3840×2160** | `empty` | 454.90 ms / 2.2 | 139.49 ms / 7.2 | **85.56 ms / 11.7** | 5.32× |

### 2× Decimated Quad Detection (`quad_decimate = 2.0`)

| Resolution | Scene | 1 Thread (ms / FPS) | 4 Threads (ms / FPS) | 8 P-Cores (ms / FPS) | 8T Speedup vs 1T |
|---|---|---:|---:|---:|---:|
| **640×480** | `sparse` | 2.74 ms / 364.6 | **1.23 ms / 815.4** | 1.29 ms / 772.8 | 2.12× |
| **640×480** | `dense` | 2.13 ms / 470.3 | **1.01 ms / 987.2** | 1.13 ms / 887.9 | 1.89× |
| **640×480** | `challenging` | 3.63 ms / 275.2 | 1.48 ms / 676.8 | **1.46 ms / 683.9** | 2.49× |
| **640×480** | `empty` | 3.84 ms / 260.4 | 1.60 ms / 623.1 | **1.49 ms / 673.3** | 2.59× |
| **1280×720** | `sparse` | 8.48 ms / 117.9 | 3.08 ms / 324.6 | **2.74 ms / 365.0** | 3.10× |
| **1280×720** | `dense` | 7.51 ms / 133.1 | 2.78 ms / 359.9 | **2.57 ms / 389.5** | 2.93× |
| **1280×720** | `challenging` | 13.74 ms / 72.8 | 4.58 ms / 218.6 | **3.66 ms / 273.0** | 3.75× |
| **1280×720** | `empty` | 11.86 ms / 84.3 | 4.10 ms / 244.1 | **3.38 ms / 296.1** | 3.51× |
| **1920×1080** | `sparse` | 23.39 ms / 42.8 | 7.74 ms / 129.2 | **5.93 ms / 168.6** | 3.94× |
| **1920×1080** | `dense` | 20.72 ms / 48.3 | 7.05 ms / 141.9 | **5.49 ms / 182.3** | 3.78× |
| **1920×1080** | `challenging` | 30.92 ms / 32.3 | 10.11 ms / 98.9 | **7.38 ms / 135.6** | 4.19× |
| **1920×1080** | `empty` | 31.63 ms / 31.6 | 10.19 ms / 98.1 | **7.50 ms / 133.4** | 4.22× |
| **3840×2160** | `sparse` | 118.52 ms / 8.4 | 36.77 ms / 27.2 | **23.92 ms / 41.8** | 4.95× |
| **3840×2160** | `dense` | 105.36 ms / 9.5 | 33.00 ms / 30.3 | **22.15 ms / 45.1** | 4.76× |
| **3840×2160** | `challenging` | 135.76 ms / 7.4 | 41.33 ms / 24.2 | **28.16 ms / 35.5** | 4.82× |
| **3840×2160** | `empty` | 128.63 ms / 7.8 | 39.50 ms / 25.3 | **27.18 ms / 36.8** | 4.73× |

---

## 4. Detailed Full-Matrix Latency & Accuracy Tables (Median / P95 / Mean)

### `quad_decimate = 1.0`, `nthreads = 8` (Max Performance Cores)

| Scene | Res | Median (ms) | P95 (ms) | Mean (ms) | FPS (med) | TP/GT | FP | Recall | Prec | RMS Corner (px) | Max Corner (px) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sparse` | 640×480 | 3.53 | 3.62 | 3.53 | 283.4 | 3/3 | 0 | 100.0% | 100.0% | 0.047 | 0.073 |
| `dense` | 640×480 | 2.96 | 3.03 | 2.97 | 337.5 | 16/16 | 0 | 100.0% | 100.0% | 0.037 | 0.134 |
| `challenging` | 640×480 | 4.22 | 4.28 | 4.23 | 236.7 | 8/8 | 0 | 100.0% | 100.0% | 0.113 | 0.285 |
| `empty` | 640×480 | 3.71 | 3.78 | 3.71 | 269.3 | 0/0 | 0 | 100.0% | 100.0% | — | — |
| `sparse` | 1280×720 | 10.31 | 10.38 | 10.30 | 97.0 | 3/3 | 0 | 100.0% | 100.0% | 0.036 | 0.071 |
| `dense` | 1280×720 | 8.96 | 9.04 | 8.97 | 111.5 | 16/16 | 0 | 100.0% | 100.0% | 0.043 | 0.169 |
| `challenging` | 1280×720 | 11.46 | 11.57 | 11.48 | 87.3 | 8/8 | 0 | 100.0% | 100.0% | 0.114 | 0.236 |
| `empty` | 1280×720 | 10.05 | 10.14 | 10.05 | 99.5 | 0/0 | 0 | 100.0% | 100.0% | — | — |
| `sparse` | 1920×1080 | 22.65 | 22.85 | 22.67 | 44.2 | 3/3 | 0 | 100.0% | 100.0% | 0.017 | 0.031 |
| `dense` | 1920×1080 | 20.32 | 21.36 | 20.50 | 49.2 | 16/16 | 0 | 100.0% | 100.0% | 0.036 | 0.096 |
| `challenging` | 1920×1080 | 24.47 | 24.58 | 24.47 | 40.9 | 8/8 | 0 | 100.0% | 100.0% | 0.117 | 0.212 |
| `empty` | 1920×1080 | 22.95 | 23.05 | 22.96 | 43.6 | 0/0 | 0 | 100.0% | 100.0% | — | — |
| `sparse` | 3840×2160 | 89.80 | 90.63 | 89.84 | 11.1 | 3/3 | 0 | 100.0% | 100.0% | 0.020 | 0.042 |
| `dense` | 3840×2160 | 84.81 | 85.12 | 84.85 | 11.8 | 16/16 | 0 | 100.0% | 100.0% | 0.032 | 0.091 |
| `challenging` | 3840×2160 | 93.00 | 93.44 | 93.08 | 10.8 | 8/8 | 0 | 100.0% | 100.0% | 0.098 | 0.178 |
| `empty` | 3840×2160 | 85.56 | 85.71 | 85.55 | 11.7 | 0/0 | 0 | 100.0% | 100.0% | — | — |

### `quad_decimate = 2.0`, `nthreads = 8` (Max Performance Cores)

| Scene | Res | Median (ms) | P95 (ms) | Mean (ms) | FPS (med) | TP/GT | FP | Recall | Prec | RMS Corner (px) | Max Corner (px) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sparse` | 640×480 | 1.29 | 1.36 | 1.30 | 772.8 | 3/3 | 0 | 100.0% | 100.0% | 0.048 | 0.078 |
| `dense` | 640×480 | 1.13 | 1.18 | 1.13 | 887.9 | 16/16 | 0 | 100.0% | 100.0% | 0.040 | 0.132 |
| `challenging` | 640×480 | 1.46 | 1.52 | 1.46 | 683.9 | 8/8 | 0 | 100.0% | 100.0% | 0.108 | 0.240 |
| `empty` | 640×480 | 1.49 | 1.54 | 1.49 | 673.3 | 0/0 | 0 | 100.0% | 100.0% | — | — |
| `sparse` | 1280×720 | 2.74 | 2.80 | 2.74 | 365.0 | 3/3 | 0 | 100.0% | 100.0% | 0.040 | 0.077 |
| `dense` | 1280×720 | 2.57 | 2.64 | 2.59 | 389.5 | 16/16 | 0 | 100.0% | 100.0% | 0.046 | 0.160 |
| `challenging` | 1280×720 | 3.66 | 3.74 | 3.70 | 273.0 | 8/8 | 0 | 100.0% | 100.0% | 0.108 | 0.210 |
| `empty` | 1280×720 | 3.38 | 3.44 | 3.38 | 296.1 | 0/0 | 0 | 100.0% | 100.0% | — | — |
| `sparse` | 1920×1080 | 5.93 | 6.00 | 5.93 | 168.6 | 3/3 | 0 | 100.0% | 100.0% | 0.024 | 0.047 |
| `dense` | 1920×1080 | 5.49 | 5.58 | 5.49 | 182.3 | 16/16 | 0 | 100.0% | 100.0% | 0.039 | 0.078 |
| `challenging` | 1920×1080 | 7.38 | 7.46 | 7.38 | 135.6 | 8/8 | 0 | 100.0% | 100.0% | 0.122 | 0.270 |
| `empty` | 1920×1080 | 7.50 | 7.58 | 7.49 | 133.4 | 0/0 | 0 | 100.0% | 100.0% | — | — |
| `sparse` | 3840×2160 | 23.92 | 24.08 | 23.95 | 41.8 | 3/3 | 0 | 100.0% | 100.0% | 0.011 | 0.018 |
| `dense` | 3840×2160 | 22.15 | 22.59 | 22.22 | 45.1 | 16/16 | 0 | 100.0% | 100.0% | 0.034 | 0.126 |
| `challenging` | 3840×2160 | 28.16 | 28.69 | 28.21 | 35.5 | 8/8 | 0 | 100.0% | 100.0% | 0.100 | 0.220 |
| `empty` | 3840×2160 | 27.18 | 27.46 | 27.17 | 36.8 | 0/0 | 0 | 100.0% | 100.0% | — | — |

*(Complete 96-row table including `nthreads=1` and `nthreads=4` for both `quad_decimate=1.0` and `2.0` is stored in [`benchmarks/cpu_baseline_results.csv`](cpu_baseline_results.csv).)*

---

## 5. CPU Pipeline Stage Breakdown (1920×1080, `quad_decimate = 1.0`)

Measured via official AprilTag's built-in `timeprofile_t`:

| Pipeline Stage | `sparse` 1T (ms) | `sparse` 8T (ms / %) | `dense` 8T (ms / %) | `empty` 8T (ms / %) |
|---|---:|---:|---:|---:|
| `threshold` | 1.64 | 0.61 (2.6%) | 0.60 (2.8%) | 0.57 (2.4%) |
| `unionfind` (CCL) | 15.58 | 3.75 (15.8%) | 3.78 (17.5%) | 3.65 (15.1%) |
| `make clusters` (edge clustering) | 31.37 | 8.71 (36.7%) | 8.23 (38.2%) | 8.36 (34.5%) |
| `fit quads to clusters` | 71.50 | 10.00 (42.1%) | 8.30 (38.5%) | 10.41 (43.0%) |
| `decode + refinement` | 2.17 | 0.33 (1.4%) | 0.29 (1.4%) | 0.83 (3.4%) |
| Overhead (`quads`/reconcile/cleanup) | 0.26 | 0.35 (1.5%) | 0.33 (1.5%) | 0.41 (1.7%) |
| **Total (profiled run)** | **122.51** | **23.75 (100%)** | **21.54 (100%)** | **24.23 (100%)** |

### Key Bottleneck Insights for the Metal GPU Pipeline
1. **>94% of CPU time is spent in CCL + clustering + quad fitting** (`unionfind` + `make clusters` + `fit quads` = 22.46 ms of 23.75 ms on 8 P-cores at 1080p).
2. **Zero spatial pruning on CPU**: `empty` (0 tags) and `sparse` (4% tag area) take **more** time than `dense` (16 tags) because noisy/textured background creates thousands of useless connected components and edge clusters! A GPU active-tile feasible-region prefilter + indirect dispatch that skips 80–95% of empty/smooth/1D-edge tiles will directly eliminate the majority of downstream GPU work.
3. **Sublinear CPU thread scaling**: Going from 1 → 8 P-cores achieves 4.5–5.3× speedup at 1080p/4K (and only 2.1–2.6× at 640×480 `dec=2.0`, where 8T is slightly slower than 4T due to workerpool synchronization overhead).
4. **Target Bar for Metal GPU**:
   - **Must beat 8-core M4 Pro CPU `dec=1.0`** decisively across 720p (`< 10 ms`), 1080p (`< 20–24 ms`), and 4K (`< 85–93 ms`) — ideally reaching **< 2–4 ms at 1080p** and **< 8–12 ms at 4K** while also beating **8-core CPU `dec=2.0`** (`5.5–7.5 ms` at 1080p, `22–28 ms` at 4K) with full-resolution accuracy!
   - **Accuracy bar**: 100% recall & 0 FP on `sparse`, `dense`, and `empty`, high recall on `challenging`, and subpixel RMS corner error well below `0.5 px` (CPU achieves `0.02–0.12 px`).

---

## 6. Reproducing Tests & Benchmarks

```bash
# Build reference library, unit verification suite, and CPU baseline benchmark
make -C benchmarks -j8 all

# Run accuracy & corner-convention verification tests (must pass all 27 checks)
./benchmarks/build/test_cpu_reference

# Run full CPU baseline benchmark and export CSV
./benchmarks/build/bench_cpu_apriltag --csv benchmarks/cpu_baseline_results.csv

# Optional: dump all 16 generated scenes as PGM + JSON ground truth for inspection/GPU tests
./benchmarks/build/bench_cpu_apriltag --quick --dump-scenes /tmp/apriltag_scenes
```
