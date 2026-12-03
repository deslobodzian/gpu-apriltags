# Apple Metal GPU vs Official CPU AprilTag (`tag36h11`) Benchmark Results

This report compares the 100% GPU-resident Apple Metal `gpu_apriltags` C++20 library against the official [AprilRobotics/apriltag](https://github.com/AprilRobotics/apriltag) v3.4.5 C reference library (`third_party/apriltag`, commit `b7c0ebe`) on identical hardware, identical 16-scene ground-truth inputs, and identical `bench_common.hpp` timing and subpixel accuracy harnesses.

---

## 1. Hardware, Software & Methodology

| Property | Value |
|---|---|
| **Machine / SoC** | Apple M4 Pro (Mac mini, `arm64`, 24 GB Unified Memory) |
| **CPU** | 12 logical cores: **8 Performance (P) cores** + **4 Efficiency (E) cores** |
| **GPU** | Apple M4 Pro **16-core GPU** (`MTLGPUFamilyApple9` / Metal 3, SIMD width 32, 32 KB threadgroup SRAM, zero-copy unified memory) |
| **OS / Compiler** | macOS Darwin 25.3.0, Apple Clang (`-O3 -DNDEBUG`, C99 for CPU `apriltag`, C++20 + MSL 3.2 for `gpu_apriltags`) |
| **Tag Family & Settings** | `tag36h11`, `max_hamming = 2`, `refine_edges = true`, `decode_sharpening = 0.25`, `quad_sigma = 0.0` |
| **GPU Execution** | Single `MTLCommandBuffer` + single `MTLComputeCommandEncoder` (Stages 0–7, zero intermediate CPU roundtrips), zero-copy `SharedImageBuffer` (`MTLResourceStorageModeShared`) |
| **Timing Protocol** | 5 warmup runs + 20–100 timed runs per configuration (600 ms adaptive budget), reporting wall-clock median / P95 / mean ms, GPU execution ms, and median FPS |
| **Raw CSV Data** | [`benchmarks/cpu_baseline_results.csv`](cpu_baseline_results.csv) & [`benchmarks/gpu_benchmark_results.csv`](gpu_benchmark_results.csv) |

---

## 2. Executive Summary — Accuracy & Headline Speedups

### Verification Suite Verdict (`test_gpu_apriltag`: **30 / 30 PASS**, Bit-Exact Deterministic)
- **16 Synthetic Benchmark Scenes** (`640×480` to `3840×2160` × `sparse`, `dense`, `challenging`, `empty`): **100.0% recall**, **100.0% precision (0 FP)**, **`overflow_flags = 0x0`** on every scene for both `RoiMode::Disabled` and `RoiMode::AutoTileFilter`.
- **Subpixel Corner Accuracy**: **`0.014 – 0.033 px` RMS** on `sparse`/`dense` and **`0.082 – 0.100 px` RMS** on `challenging` (matching or improving upon official CPU AprilTag's `0.011 – 0.123 px` RMS).
- **Multi-Family GPU Decoding**: **100% PASS** (`0.008 – 0.012 px` RMS, 0 corner-order mismatches) on `tag36h11`, `tag25h9`, `tag16h5`, and reversed-border exterior-bit `tagStandard41h12` both individually and simultaneously.
- **Edge Cases & Bit-Exact Parity**: **100% PASS** on blank frames (0/3600 active tiles), 100% uniform noise (0 FP), odd non-multiple-of-16 dimensions (`643×481`, `1277×719`), `SharedImageBuffer` vs `ImageView` vs `detect_async()` (`0.00000 px` bit-exact deterministic parity), and 20-frame `TemporalTracking` stream (`60/60` TP, 0 FP).

### Headline Latency & Speedup Table (Median Wall-Clock ms, `100%` Recall, `0 FP`)

#### Full Resolution (`quad_decimate = 1.0`)

| Res | Scene | CPU 1T (ms) | CPU 4T (ms) | CPU 8T (ms) | GPU `roi_off` (ms) | GPU `roi_auto` (ms / FPS) | GPU `roi_auto` vs CPU 8T | GPU `roi_auto` vs CPU 1T | ROI Speedup (`auto` vs `off`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **640×480** | `sparse` | 11.53 | 4.53 | 3.53 | 0.76 | **0.52 ms / 1933 FPS** | **6.82×** | 22.28× | 1.48× |
| **640×480** | `dense` | 8.84 | 3.52 | 2.96 | 0.73 | **0.67 ms / 1497 FPS** | **4.43×** | 13.23× | 1.09× |
| **640×480** | `challenging` | 15.32 | 5.40 | 4.22 | 0.87 | **0.90 ms / 1109 FPS** | **4.68×** | 16.98× | 0.96× |
| **640×480** | `empty` | 13.04 | 4.72 | 3.71 | 0.79 | **0.81 ms / 1239 FPS** | **4.60×** | 16.15× | 0.98× |
| **1280×720** | `sparse` | 42.79 | 14.56 | 10.31 | 1.81 | **0.69 ms / 1448 FPS** | **14.92×** | 61.95× | **2.62×** |
| **1280×720** | `dense` | 35.87 | 12.20 | 8.96 | 1.68 | **0.97 ms / 1030 FPS** | **9.23×** | 36.95× | 1.73× |
| **1280×720** | `challenging` | 49.67 | 16.66 | 11.46 | 2.08 | **1.25 ms / 801 FPS** | **9.18×** | 39.77× | 1.66× |
| **1280×720** | `empty` | 43.25 | 14.52 | 10.05 | 1.82 | **1.85 ms / 540 FPS** | **5.43×** | 23.36× | 0.98× |
| **1920×1080** | `sparse` | 103.96 | 34.04 | 22.65 | 3.83 | **1.24 ms / 804 FPS** | **18.21×** | 83.60× | **3.09×** |
| **1920×1080** | `dense` | 91.34 | 30.13 | 20.32 | 3.63 | **1.45 ms / 692 FPS** | **14.06×** | 63.21× | **2.50×** |
| **1920×1080** | `challenging` | 115.26 | 36.98 | 24.47 | 4.41 | **2.11 ms / 474 FPS** | **11.59×** | 54.60× | **2.09×** |
| **1920×1080** | `empty` | 108.37 | 34.76 | 22.95 | 3.98 | **4.05 ms / 247 FPS** | **5.67×** | 26.79× | 0.98× |
| **3840×2160** | `sparse` | 476.61 | 147.66 | 89.80 | 15.90 | **2.86 ms / 350 FPS** | **31.41×** | **166.68×** | **5.56×** |
| **3840×2160** | `dense` | 443.04 | 138.93 | 84.81 | 15.20 | **3.81 ms / 262 FPS** | **22.24×** | **116.18×** | **3.99×** |
| **3840×2160** | `challenging` | 499.53 | 153.97 | 93.00 | 18.09 | **5.44 ms / 184 FPS** | **17.08×** | 91.76× | **3.32×** |
| **3840×2160** | `empty` | 454.90 | 139.49 | 85.56 | 15.91 | **16.08 ms / 62 FPS** | **5.32×** | 28.29× | 0.99× |

> **Cross-decimation highlight:** At **full resolution (`dec=1.0`)**, GPU `roi_auto` (`1.24 ms` at 1080p, `2.86 ms` at 4K) is **4.8× faster at 1080p** and **8.4× faster at 4K** than 8-core M4 Pro CPU even when CPU runs with `quad_decimate = 2.0` (`5.93 ms` at 1080p, `23.92 ms` at 4K)!

#### 2× Decimated Quad Detection (`quad_decimate = 2.0`)

| Res | Scene | CPU 1T (ms) | CPU 4T (ms) | CPU 8T (ms) | GPU `roi_off` (ms) | GPU `roi_auto` (ms / FPS) | GPU `roi_auto` vs CPU 8T | GPU `roi_auto` vs CPU 1T | ROI Speedup (`auto` vs `off`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **640×480** | `sparse` | 2.74 | 1.23 | 1.29 | 0.43 | **0.36 ms / 2785 FPS** | **3.60×** | 7.64× | 1.19× |
| **640×480** | `dense` | 2.13 | 1.01 | 1.13 | 0.44 | **0.41 ms / 2426 FPS** | **2.73×** | 5.16× | 1.07× |
| **640×480** | `challenging` | 3.63 | 1.48 | 1.46 | 0.39 | **0.39 ms / 2581 FPS** | **3.77×** | 9.38× | 1.00× |
| **640×480** | `empty` | 3.84 | 1.60 | 1.49 | 0.38 | **0.39 ms / 2545 FPS** | **3.78×** | 9.77× | 0.97× |
| **1280×720** | `sparse` | 8.48 | 3.08 | 2.74 | 0.62 | **0.46 ms / 2175 FPS** | **5.96×** | 18.44× | 1.35× |
| **1280×720** | `dense` | 7.51 | 2.78 | 2.57 | 0.63 | **0.57 ms / 1752 FPS** | **4.50×** | 13.17× | 1.11× |
| **1280×720** | `challenging` | 13.74 | 4.58 | 3.66 | 0.72 | **0.49 ms / 2029 FPS** | **7.43×** | 27.88× | 1.47× |
| **1280×720** | `empty` | 11.86 | 4.10 | 3.38 | 0.70 | **0.70 ms / 1434 FPS** | **4.84×** | 17.02× | 1.00× |
| **1920×1080** | `sparse` | 23.39 | 7.74 | 5.93 | 1.01 | **0.68 ms / 1477 FPS** | **8.76×** | 34.54× | 1.49× |
| **1920×1080** | `dense` | 20.72 | 7.05 | 5.49 | 0.97 | **0.76 ms / 1315 FPS** | **7.21×** | 27.24× | 1.28× |
| **1920×1080** | `challenging` | 30.92 | 10.11 | 7.38 | 1.27 | **0.63 ms / 1581 FPS** | **11.66×** | 48.87× | **2.02×** |
| **1920×1080** | `empty` | 31.63 | 10.19 | 7.50 | 1.28 | **1.28 ms / 782 FPS** | **5.86×** | 24.72× | 1.00× |
| **3840×2160** | `sparse` | 118.52 | 36.77 | 23.92 | 3.23 | **1.37 ms / 728 FPS** | **17.42×** | 86.31× | **2.36×** |
| **3840×2160** | `dense` | 105.36 | 33.00 | 22.15 | 3.16 | **1.56 ms / 641 FPS** | **14.19×** | 67.51× | **2.03×** |
| **3840×2160** | `challenging` | 135.76 | 41.33 | 28.16 | 4.29 | **1.14 ms / 879 FPS** | **24.75×** | **119.29×** | **3.76×** |
| **3840×2160** | `empty` | 128.63 | 39.50 | 27.18 | 4.24 | **4.34 ms / 230 FPS** | **6.26×** | 29.61× | 0.98× |

---

## 3. TemporalTracking ROI & Pipelined Async Throughput

### `RoiMode::TemporalTracking` (30-Frame Moving Sparse Robotics Stream, Refresh Every 15 Frames)

| Config | Res | Median (ms) | P95 (ms) | Mean (ms) | FPS (med) | Avg Active Tiles | Recall | FP | RMS Corner (px) | Speedup vs CPU 8T |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `metal_temporal_dec1.0` | 1280×720 | **0.70** | 0.94 | 0.75 | **1425.1** | 22.3% | 100.0% | 0 | 0.027 | **14.69×** |
| `metal_temporal_dec1.0` | 1920×1080 | **0.80** | 1.02 | 0.83 | **1245.6** | 16.2% | 100.0% | 0 | 0.022 | **28.21×** |
| `metal_temporal_dec1.0` | 3840×2160 | **1.83** | 2.22 | 1.86 | **547.2** | 11.2% | 100.0% | 0 | 0.017 | **49.14×** |
| `metal_temporal_dec2.0` | 1280×720 | **0.44** | 0.47 | 0.44 | **2262.1** | 41.3% | 100.0% | 0 | 0.027 | **6.20×** |
| `metal_temporal_dec2.0` | 1920×1080 | **0.50** | 0.57 | 0.52 | **1981.3** | 28.3% | 100.0% | 0 | 0.022 | **11.75×** |
| `metal_temporal_dec2.0` | 3840×2160 | **1.01** | 1.31 | 1.04 | **990.2** | 16.1% | 100.0% | 0 | 0.018 | **23.69×** |

### Pipelined Async Throughput (`detect_async()` + `SharedImageBuffer`, Ring Depth = 3, `AutoTileFilter`)

| Config | Scene | Res | Effective (ms/frame) | Sustained FPS | Speedup vs CPU 8T |
|---|---|---|---:|---:|---:|
| `metal_async_auto_dec1.0` | `sparse` | 1280×720 | **0.60** | **1664.4** | **17.15×** |
| `metal_async_auto_dec1.0` | `dense` | 1280×720 | **0.74** | **1357.8** | **12.17×** |
| `metal_async_auto_dec1.0` | `sparse` | 1920×1080 | **0.98** | **1017.2** | **23.04×** |
| `metal_async_auto_dec1.0` | `dense` | 1920×1080 | **1.20** | **833.9** | **16.95×** |
| `metal_async_auto_dec1.0` | `sparse` | 3840×2160 | **2.54** | **393.0** | **35.29×** |
| `metal_async_auto_dec1.0` | `dense` | 3840×2160 | **3.46** | **288.7** | **24.49×** |
| `metal_async_auto_dec2.0` | `sparse` | 1280×720 | **0.28** | **3602.7** | **9.87×** |
| `metal_async_auto_dec2.0` | `dense` | 1280×720 | **0.34** | **2937.5** | **7.54×** |
| `metal_async_auto_dec2.0` | `sparse` | 1920×1080 | **0.44** | **2285.6** | **13.55×** |
| `metal_async_auto_dec2.0` | `dense` | 1920×1080 | **0.53** | **1875.4** | **10.29×** |
| `metal_async_auto_dec2.0` | `sparse` | 3840×2160 | **1.10** | **907.4** | **21.71×** |
| `metal_async_auto_dec2.0` | `dense` | 3840×2160 | **1.28** | **779.0** | **17.26×** |

---

## 4. GPU Pipeline Telemetry & Accuracy Detail (`AutoTileFilter`, `dec=1.0`)

| Scene | Res | Wall (ms) | GPU (ms) | Active Tiles | Rejected % | Blobs | Edges | Clusters | Quads | TP/GT | FP | RMS (px) | Ovfl |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sparse` | 640×480 | 0.52 | 0.38 | 535/1200 | 55.4% | 271 | 79,355 | 263 | 73 | 3/3 | 0 | 0.032 | `0x0` |
| `dense` | 640×480 | 0.67 | 0.52 | 939/1200 | 21.8% | 437 | 139,442 | 431 | 137 | 16/16 | 0 | 0.029 | `0x0` |
| `challenging` | 640×480 | 0.90 | 0.75 | 1200/1200 | 0.0% | 756 | 233,995 | 745 | 125 | 8/8 | 0 | 0.085 | `0x0` |
| `empty` | 640×480 | 0.81 | 0.66 | 1200/1200 | 0.0% | 636 | 207,423 | 626 | 148 | 0/0 | 0 | — | `0x0` |
| `sparse` | 1280×720 | 0.69 | 0.56 | 995/3600 | 72.4% | 536 | 142,549 | 529 | 128 | 3/3 | 0 | 0.027 | `0x0` |
| `dense` | 1280×720 | 0.97 | 0.82 | 1781/3600 | 50.5% | 836 | 247,646 | 829 | 227 | 16/16 | 0 | 0.033 | `0x0` |
| `challenging` | 1280×720 | 1.25 | 1.11 | 1974/3600 | 45.2% | 1,453 | 361,937 | 1,431 | 248 | 8/8 | 0 | 0.096 | `0x0` |
| `empty` | 1280×720 | 1.85 | 1.71 | 3600/3600 | 0.0% | 1,855 | 667,245 | 1,842 | 423 | 0/0 | 0 | — | `0x0` |
| `sparse` | 1920×1080 | 1.24 | 1.09 | 2191/8160 | 73.1% | 1,282 | 335,047 | 1,267 | 283 | 3/3 | 0 | 0.014 | `0x0` |
| `dense` | 1920×1080 | 1.45 | 1.32 | 3107/8160 | 61.9% | 1,501 | 419,147 | 1,486 | 357 | 16/16 | 0 | 0.032 | `0x0` |
| `challenging` | 1920×1080 | 2.11 | 1.99 | 3860/8160 | 52.7% | 2,889 | 687,665 | 2,827 | 509 | 8/8 | 0 | 0.095 | `0x0` |
| `empty` | 1920×1080 | 4.05 | 3.89 | 8160/8160 | 0.0% | 4,409 | 1,544,432 | 4,398 | 1,001 | 0/0 | 0 | — | `0x0` |
| `sparse` | 3840×2160 | 2.86 | 2.71 | 5568/32400 | 82.8% | 3,102 | 940,389 | 3,084 | 603 | 3/3 | 0 | 0.021 | `0x0` |
| `dense` | 3840×2160 | 3.81 | 3.66 | 8641/32400 | 73.3% | 4,292 | 1,326,828 | 4,269 | 829 | 16/16 | 0 | 0.017 | `0x0` |
| `challenging` | 3840×2160 | 5.44 | 5.29 | 10037/32400 | 69.0% | 8,320 | 1,791,688 | 7,975 | 1,270 | 8/8 | 0 | 0.088 | `0x0` |
| `empty` | 3840×2160 | 16.08 | 15.86 | 32400/32400 | 0.0% | 17,772 | 6,196,039 | 17,758 | 4,014 | 0/0 | 0 | — | `0x0` |

### Key Takeaways
1. **Always-on GPU ROI (`AutoTileFilter`) delivers huge real-world speedups at near-zero worst-case cost:**
   - Rejects **72.4%–82.8%** of tiles on `sparse` (720p–4K) and **45.2%–69.0%** on `challenging`, speeding up the GPU pipeline itself by **2.6× (720p)**, **3.1× (1080p)**, and **5.6× (4K)** with **zero recall loss (100% parity)**.
   - Even on the adversarial `empty` stress scene (global σ=18 noise + checkerboards everywhere, 0% tiles rejected), Stage 0 adds `< 0.17 ms` at 4K (`~1.0%` overhead vs `roi_off`).
2. **TemporalTracking pushes robotics video streams past 1,245 FPS at 1080p and ~547 FPS at 4K (`dec=1.0`)**:
   - Reduces active tiles to **11.2%–16.2%** while maintaining **100.0% recall** and **0.017–0.022 px** subpixel accuracy across 30 moving frames (**28.2×–49.1×** faster than 8-core M4 Pro CPU).
3. **Zero-copy unified memory + single command buffer + bit-exact determinism**:
   - Wall-clock minus GPU execution overhead is only **~0.13–0.15 ms** per synchronous frame and drops further under `detect_async()` pipelining (**0.98 ms/frame = 1,017 FPS at 1080p**, **2.54 ms/frame = 393 FPS at 4K**).

---

## 5. Reproducing Everything

```bash
# 1. Build Metal GPU library (embeds all 7 Metal shaders)
make clean && make -j8

# 2. Build & run CPU reference tests + Metal GPU verification tests (31 + 30 checks)
make -C benchmarks -j8 all gpu
./benchmarks/build/test_cpu_reference
./benchmarks/build/test_gpu_apriltag

# 3. Run full CPU & GPU benchmark suites
./benchmarks/build/bench_cpu_apriltag --csv benchmarks/cpu_baseline_results.csv
./benchmarks/build/bench_gpu_apriltag --csv benchmarks/gpu_benchmark_results.csv
```
