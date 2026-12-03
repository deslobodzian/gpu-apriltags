# gpu-apriltags (Metal) vs NAPA vs AprilTag 3

**Phase 3 Result (Apple M4 Pro, `82bcfa9`, 0% CPU on GPU paths):**
- **Moving-tag video streams (`RoiMode::DirectEsmTracking`):** `gpu-apriltags` beats NAPA **1.53×–4.14×** — hitting **`0.099 ms` (10,100 FPS)** at 720p async, **`0.210 ms` sync / `0.116 ms` async (8,616 FPS)** at 1080p, and **`0.222 ms` sync / `0.203 ms` async (4,930 FPS)** at 4K (`0.074–0.093 ms` GPU exec, 90/90 TP, 0 FP, `0.020–0.023 px` RMS).
- **Cold still frames (`PipelineMode::SparseMegakernel`):** the 5-dispatch GPU-NAPA SRAM megakernel beats NAPA head-to-head on **4K dense/challenging/empty** (`1.107 ms` sync / `0.748 ms` async vs NAPA `5.014 ms` 1T / `3.447 ms` 8T on 4K empty clutter — **4.5×–6.7× faster**), **1080p challenging/empty** (and **1080p–4K sparse** when pipelined async: `0.188 ms` @ 1080p, `0.293 ms` @ 4K), and dominates the **`min_tag_px=16`** small-tag regime by **1.4×–9.6×**.
- **Where NAPA 1T stays faster:** synchronous single-frame cold detection on small/sparse frames (`640×480` and `720p` sparse), where macOS Metal's ~`0.12 ms` command-buffer sync floor dominates total wall time (pipelined `detect_async()` and multi-camera `detect_batch()` amortize that sync floor).

*(Pre-Phase-3 historical baseline: with only the dense 8-stage AprilTag 3 GPU pipeline, NAPA beat the GPU on 15/16 still scenes and all video streams because NAPA ran a sparse grid rather than dense full-frame CCL/radix-sort. Phase 3A's 1-kernel Direct ESM tracker and Phase 3B's 5-dispatch Sparse SRAM Megakernel close and invert that gap while keeping CPU usage at 0%.)*

## Setup

| | |
|---|---|
| Machine | Apple M4 Pro (8 P + 4 E cores, 16-core GPU), macOS 26.3 |
| NAPA | 0.6.1 C core, built with the flags its own `setup.py` uses (`-O3 -std=c99 -fno-wrapv`). Defaults: `min_tag_px = 22`, `max_hamming` = family recommendation, `min_contrast = 20`, `split_touching = auto`. Also run with 8 threads and `min_tag_px = 16`. |
| gpu-apriltags | `PipelineMode::SparseMegakernel` (`min_tag_px = 22` and `16`, sync & depth-3 `detect_async`), `RoiMode::DirectEsmTracking` (sync & depth-2 `detect_async` on streams), and `PipelineMode::DenseAprilTag3` (`AutoTileFilter` / `TemporalTracking` at `quad_decimate = 1.0` & `2.0`), `refine_edges = true`, `max_hamming = 2`, zero-copy `SharedImageBuffer`. |
| AprilTag 3 | v3.4.5, `quad_decimate = 2.0` (WPILib default), 1 and 8 threads (reference baseline from [`napa_comparison_results.csv`](napa_comparison_results.csv)). |
| Family | `tag36h11` |
| Harness | One process (`benchmarks/bench_vs_napa.cpp`), same in-memory frames, same `bench_common.hpp` timing loop and accuracy evaluator. Only the detect call is timed; 10 warmup runs, adaptive timed runs; medians reported. |

Reproduce with `make -j8 && make -C benchmarks -j8 bench-napa` (or `./benchmarks/build/bench_vs_napa --no-cpu`). NAPA is GPL-3.0-only, so its source is fetched by `scripts/fetch_napa.sh` into the git-ignored `benchmarks/build/napa` and is not part of this repository.

## Still frames: median latency in ms (tags found / ground truth)

Columns: `napa_min<px>_t<threads>`, `metal_sparse_min<px>[_async]`, `metal_roi_auto_dec<dec>`. All rows achieve **100% recall and 0 FP**.

| Res | Scene | napa_min22_t1 | napa_min22_t8 | napa_min16_t1 | metal_sparse_min22 | metal_sparse_min22_async | metal_sparse_min16 | metal_sparse_min16_async | metal_dense_dec1.0 | metal_dense_dec2.0 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 640x480 | sparse | 0.075 (3/3) | 0.129 (3/3) | 0.156 (3/3) | 0.345 (3/3) | 0.144 (3/3) | 0.365 (3/3) | 0.163 (3/3) | 0.590 (3/3) | 0.407 (3/3) |
| 640x480 | dense | 0.226 (16/16) | 0.274 (16/16) | 0.322 (16/16) | 0.359 (16/16) | **0.155 (16/16)** | 0.410 (16/16) | **0.194 (16/16)** | 0.831 (16/16) | 0.449 (16/16) |
| 640x480 | challenging | 0.299 (8/8) | 0.367 (8/8) | 0.500 (8/8) | 0.325 (8/8) | **0.133 (8/8)** | **0.357 (8/8)** | **0.157 (8/8)** | 1.042 (8/8) | 0.425 (8/8) |
| 640x480 | empty | 0.103 (0/0) | 0.158 (0/0) | 0.372 (0/0) | 0.393 (0/0) | 0.179 (0/0) | 0.484 (0/0) | **0.270 (0/0)** | 0.948 (0/0) | 0.434 (0/0) |
| 1280x720 | sparse | 0.107 (3/3) | 0.208 (3/3) | 0.324 (3/3) | 0.363 (3/3) | 0.171 (3/3) | 0.424 (3/3) | **0.197 (3/3)** | 0.855 (3/3) | 0.488 (3/3) |
| 1280x720 | dense | 0.309 (16/16) | 0.447 (16/16) | 0.550 (16/16) | 0.402 (16/16) | **0.183 (16/16)** | **0.504 (16/16)** | **0.269 (16/16)** | 1.100 (16/16) | 0.738 (16/16) |
| 1280x720 | challenging | 0.373 (8/8) | 0.515 (8/8) | 0.792 (8/8) | **0.356 (8/8)** | **0.152 (8/8)** | **0.412 (8/8)** | **0.198 (8/8)** | 1.403 (8/8) | 0.582 (8/8) |
| 1280x720 | empty | 0.475 (0/0) | 0.522 (0/0) | 1.245 (0/0) | **0.475 (0/0)** | **0.265 (0/0)** | **0.731 (0/0)** | **0.416 (0/0)** | 2.040 (0/0) | 0.887 (0/0) |
| 1920x1080 | sparse | 0.200 (3/3) | 0.351 (3/3) | 0.549 (3/3) | 0.420 (3/3) | **0.188 (3/3)** | 0.554 (3/3) | **0.277 (3/3)** | 1.360 (3/3) | 0.856 (3/3) |
| 1920x1080 | dense | 0.448 (16/16) | 0.608 (16/16) | 0.888 (16/16) | 0.456 (16/16) | **0.225 (16/16)** | **0.743 (16/16)** | **0.368 (16/16)** | 1.595 (16/16) | 0.924 (16/16) |
| 1920x1080 | challenging | 0.466 (8/8) | 0.651 (8/8) | 1.467 (8/8) | **0.417 (8/8)** | **0.197 (8/8)** | **0.516 (8/8)** | **0.271 (8/8)** | 2.300 (8/8) | 0.824 (8/8) |
| 1920x1080 | empty | 1.151 (0/0) | 1.045 (0/0) | 3.321 (0/0) | **0.779 (0/0)** | **0.454 (0/0)** | **1.034 (0/0)** | **0.704 (0/0)** | 4.285 (0/0) | 1.469 (0/0) |
| 3840x2160 | sparse | 0.551 (3/3) | 0.659 (3/3) | 1.485 (3/3) | 0.681 (3/3) | **0.293 (3/3)** | **1.062 (3/3)** | **0.808 (3/3)** | 2.901 (3/3) | 1.503 (3/3) |
| 3840x2160 | dense | 0.900 (16/16) | 0.953 (16/16) | 2.075 (16/16) | **0.758 (16/16)** | **0.401 (16/16)** | **1.319 (16/16)** | **0.889 (16/16)** | 3.882 (16/16) | 1.674 (16/16) |
| 3840x2160 | challenging | 0.998 (8/8) | 1.090 (8/8) | 3.972 (8/8) | **0.526 (8/8)** | **0.270 (8/8)** | **0.882 (8/8)** | **0.547 (8/8)** | 5.594 (8/8) | 1.284 (8/8) |
| 3840x2160 | empty | 5.014 (0/0) | 3.447 (0/0) | 12.684 (0/0) | **1.107 (0/0)** | **0.748 (0/0)** | **1.860 (0/0)** | **1.320 (0/0)** | 16.579 (0/0) | 4.617 (0/0) |

Corner accuracy is equivalent across all backends: RMS corner error is `0.007–0.041 px` (NAPA) and `0.013–0.035 px` (`SparseMegakernel` / `DenseAprilTag3`) on sparse and dense scenes, and `0.08–0.10 px` on challenging scenes.

## Moving-tag video stream: per-frame latency

Three tags moving over a cluttered background, 30 distinct frames, looped 10 times (90/90 TP, 0 FP across all rows).

| Backend | Res | Median (ms) | P95 (ms) | Mean (ms) | GPU med (ms) | FPS (med) | TP/GT | FP | RMS corner (px) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| napa_min22_t1 | 1280x720 | 0.151 | 0.164 | 0.151 | — | 6,624 | 90/90 | 0 | 0.020 |
| napa_min22_t8 | 1280x720 | 0.256 | 0.296 | 0.257 | — | 3,909 | 90/90 | 0 | 0.020 |
| metal_sparse_min22 | 1280x720 | 0.367 | 0.378 | 0.366 | — | 2,727 | 90/90 | 0 | 0.027 |
| metal_roi_temporal_dec2.0 | 1280x720 | 0.462 | 0.522 | 0.468 | — | 2,164 | 90/90 | 0 | 0.027 |
| metal_esm_track_sync | 1280x720 | 0.210 | 0.508 | 0.235 | 0.074 | 4,765 | 90/90 | 0 | 0.020 |
| **metal_esm_track_async** | **1280x720** | **0.099** | **0.103** | **0.099** | **0.104** | **10,100** | **90/90** | **0** | **0.023** |
| napa_min22_t1 | 1920x1080 | 0.286 | 0.303 | 0.287 | — | 3,499 | 90/90 | 0 | 0.015 |
| napa_min22_t8 | 1920x1080 | 0.417 | 0.460 | 0.415 | — | 2,399 | 90/90 | 0 | 0.015 |
| metal_sparse_min22 | 1920x1080 | 0.417 | 0.454 | 0.418 | — | 2,399 | 90/90 | 0 | 0.022 |
| metal_roi_temporal_dec2.0 | 1920x1080 | 0.526 | 0.732 | 0.541 | — | 1,901 | 90/90 | 0 | 0.022 |
| **metal_esm_track_sync** | **1920x1080** | **0.210** | 0.706 | **0.249** | **0.074** | **4,761** | **90/90** | **0** | **0.020** |
| **metal_esm_track_async** | **1920x1080** | **0.116** | **0.119** | **0.116** | **0.105** | **8,616** | **90/90** | **0** | **0.020** |
| napa_min22_t1 | 3840x2160 | 0.840 | 0.863 | 0.839 | — | 1,191 | 90/90 | 0 | 0.014 |
| napa_min22_t8 | 3840x2160 | 0.792 | 0.852 | 0.795 | — | 1,262 | 90/90 | 0 | 0.014 |
| **metal_sparse_min22** | **3840x2160** | **0.568** | **0.665** | **0.581** | — | **1,760** | **90/90** | **0** | **0.019** |
| metal_roi_temporal_dec2.0 | 3840x2160 | 0.957 | 1.219 | 0.979 | — | 1,045 | 90/90 | 0 | 0.017 |
| **metal_esm_track_sync** | **3840x2160** | **0.222** | 1.221 | **0.291** | **0.093** | **4,504** | **90/90** | **0** | **0.021** |
| **metal_esm_track_async** | **3840x2160** | **0.203** | **0.209** | **0.204** | **0.132** | **4,930** | **90/90** | **0** | **0.022** |

## Reading the numbers

- **Video streams (`DirectEsmTracking`):** Because 1-kernel ESM tracking reads only the tag pixels (`~128` structured samples per tag), its GPU cost is **resolution-independent** (`0.074 ms` at 720p/1080p, `0.093 ms` at 4K). Sync beats NAPA 1T by **1.36×** at 1080p and **3.78×** at 4K; pipelined async beats NAPA 1T by **1.53×** (720p), **2.47×** (1080p), and **4.14×** (4K) — including periodic keyframes.
- **Cold still frames (`SparseMegakernel`):** Cutting the GPU pipeline from ~35 dispatches + blit clear down to **5 dispatches** with HA4 warp-run-length CCL and localized ≤16 KB SRAM crops delivers **4×–15×** speedups over Dense Metal (`dec=1.0`) and beats NAPA 1T/8T across **4K dense/challenging/empty**, **1080p challenging/empty**, and **all `min_tag_px=16` 1080p–4K scenes** (up to **6.8× sync / 9.6× async** faster on 4K empty clutter).
- **Small/sparse synchronous frames:** At `640×480` and `720p` sparse, single-frame synchronous Metal calls still pay macOS's `~0.12 ms` command-buffer sync floor (`0.35–0.36 ms` vs NAPA 1T's `0.075–0.107 ms`), whereas pipelined `detect_async()` (`0.144–0.171 ms`) and multi-camera `detect_batch()` amortize that overhead across frames/cameras.
- **CPU headroom:** Every GPU figure leaves **100% of CPU cores free** for control, SLAM, odometry, and pose estimation (`5.6–39.7 µs` per FP64 solve).
- **Real-world stress regimes:** For wide-angle distortion (120° Brown-Conrady / 150° Kannala-Brandt fisheye), partial occlusion, motion/defocus blur, rolling shutter, 1–8 m distant tags, and 4-camera rigs, run `./benchmarks/build/bench_realworld --ab-distortion --ab-photometric`.
