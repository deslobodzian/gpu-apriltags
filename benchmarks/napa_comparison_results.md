# gpu-apriltags (Metal) vs NAPA vs AprilTag 3

**Result: NAPA is faster.** On an Apple M4 Pro, NAPA 0.6.1 on a single CPU thread beats the Metal
pipeline on 15 of the 16 benchmark scenes and on every video stream, by 3–8× against the GPU at full
resolution and 1.2–6× against the GPU with `quad_decimate = 2`. The one scene the GPU wins is the 4K
frame with no tags, by about 10%, and only against single-threaded NAPA. Accuracy is equal: every
detector finds every tag with no false positives.

[NAPA](https://github.com/zwatx/NAPA) is a CPU detector that samples a sparse grid, skips flat
regions, and does full-resolution work only on tag candidates. `gpu-apriltags` runs the complete
AprilTag 3 algorithm (threshold, connected components, clustering, quad fitting on every kept tile)
on the GPU. Both are far faster than the official CPU library; NAPA wins because it does much less
work per frame, not because it does the same work faster.

## Setup

| | |
|---|---|
| Machine | Apple M4 Pro (8 P + 4 E cores, 16-core GPU), macOS 26.3 |
| NAPA | 0.6.1 C core, built with the flags its own `setup.py` uses (`-O3 -std=c99 -fno-wrapv`). Python defaults: `min_tag_px = 22`, `max_hamming` = family recommendation, `min_contrast = 20`, `split_touching = auto`. Also run with 8 threads and with `min_tag_px = 16`. |
| gpu-apriltags | `RoiMode::AutoTileFilter` (and `TemporalTracking` on streams), `refine_edges`, `max_hamming = 2`, zero-copy `SharedImageBuffer` input, at `quad_decimate` 1.0 and 2.0 |
| AprilTag 3 | v3.4.5, `quad_decimate = 2.0` (the WPILib default), 1 and 8 threads |
| Family | `tag36h11` |
| Harness | One process, same in-memory frames, same `bench_common.hpp` timing loop and accuracy evaluator. Only the detect call is timed; 10 warmup runs, then 30–400 timed runs; medians reported. |

Reproduce with `make -j8 && make -C benchmarks -j8 bench-napa`. NAPA is GPL-3.0-only, so its source is
downloaded by `scripts/fetch_napa.sh` into the git-ignored `benchmarks/build/napa` and is not part of
this repository. Raw data: [`napa_comparison_results.csv`](napa_comparison_results.csv).

## Still frames: median latency in ms (tags found / ground truth)

Columns: `napa_min<min_tag_px>_t<threads>`, `metal_roi_auto_dec<quad_decimate>`,
`apriltag3_dec<quad_decimate>_t<threads>`.

| Res | Scene | napa_min22_t1 | napa_min22_t8 | napa_min16_t1 | metal_roi_auto_dec1.0 | metal_roi_auto_dec2.0 | apriltag3_dec2.0_t1 | apriltag3_dec2.0_t8 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 640x480 | sparse | 0.073 (3/3) | 0.129 (3/3) | 0.156 (3/3) | 0.574 (3/3) | 0.415 (3/3) | 2.535 (3/3) | 1.278 (3/3) |
| 640x480 | dense | 0.225 (16/16) | 0.273 (16/16) | 0.322 (16/16) | 0.807 (16/16) | 0.456 (16/16) | 2.018 (16/16) | 1.119 (16/16) |
| 640x480 | challenging | 0.300 (8/8) | 0.366 (8/8) | 0.502 (8/8) | 1.011 (8/8) | 0.441 (8/8) | 3.432 (8/8) | 1.448 (8/8) |
| 640x480 | empty | 0.107 (0/0) | 0.150 (0/0) | 0.368 (0/0) | 0.932 (0/0) | 0.455 (0/0) | 3.631 (0/0) | 1.474 (0/0) |
| 1280x720 | sparse | 0.103 (3/3) | 0.211 (3/3) | 0.324 (3/3) | 0.836 (3/3) | 0.522 (3/3) | 8.022 (3/3) | 2.741 (3/3) |
| 1280x720 | dense | 0.300 (16/16) | 0.446 (16/16) | 0.549 (16/16) | 1.081 (16/16) | 0.730 (16/16) | 7.181 (16/16) | 2.593 (16/16) |
| 1280x720 | challenging | 0.375 (8/8) | 0.507 (8/8) | 0.791 (8/8) | 1.368 (8/8) | 0.553 (8/8) | 13.067 (8/8) | 3.680 (8/8) |
| 1280x720 | empty | 0.515 (0/0) | 0.524 (0/0) | 1.239 (0/0) | 1.972 (0/0) | 0.855 (0/0) | 11.350 (0/0) | 3.399 (0/0) |
| 1920x1080 | sparse | 0.190 (3/3) | 0.339 (3/3) | 0.546 (3/3) | 1.350 (3/3) | 0.831 (3/3) | 22.255 (3/3) | 5.943 (3/3) |
| 1920x1080 | dense | 0.441 (16/16) | 0.605 (16/16) | 0.879 (16/16) | 1.574 (16/16) | 0.911 (16/16) | 19.717 (16/16) | 5.509 (16/16) |
| 1920x1080 | challenging | 0.459 (8/8) | 0.649 (8/8) | 1.450 (8/8) | 2.242 (8/8) | 0.797 (8/8) | 29.396 (8/8) | 7.377 (8/8) |
| 1920x1080 | empty | 1.208 (0/0) | 1.048 (0/0) | 3.288 (0/0) | 4.165 (0/0) | 1.418 (0/0) | 30.051 (0/0) | 7.440 (0/0) |
| 3840x2160 | sparse | 0.550 (3/3) | 0.657 (3/3) | 1.470 (3/3) | 2.987 (3/3) | 1.507 (3/3) | 113.126 (3/3) | 23.787 (3/3) |
| 3840x2160 | dense | 0.912 (16/16) | 0.953 (16/16) | 2.059 (16/16) | 3.943 (16/16) | 1.687 (16/16) | 101.183 (16/16) | 21.966 (16/16) |
| 3840x2160 | challenging | 0.973 (8/8) | 1.092 (8/8) | 3.947 (8/8) | 5.559 (8/8) | 1.256 (8/8) | 130.255 (8/8) | 26.832 (8/8) |
| 3840x2160 | empty | 4.982 (0/0) | 3.445 (0/0) | 12.654 (0/0) | 16.098 (0/0) | 4.461 (0/0) | 123.380 (0/0) | 25.761 (0/0) |

Corner accuracy is equivalent: RMS corner error is 0.007–0.041 px (NAPA) and 0.014–0.033 px (GPU) on
the sparse and dense scenes, and 0.09–0.10 px for both on the challenging scenes.

## Moving-tag video stream: per-frame latency

Three tags moving over a cluttered background, 30 distinct frames, looped 10 times.

| Backend | Res | Median (ms) | P95 (ms) | Mean (ms) | FPS (med) | TP/GT | FP | RMS corner (px) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| napa_min22_t1 | 1280x720 | 0.155 | 0.165 | 0.155 | 6448 | 90/90 | 0 | 0.020 |
| napa_min22_t8 | 1280x720 | 0.257 | 0.299 | 0.258 | 3890 | 90/90 | 0 | 0.020 |
| metal_roi_auto_dec1.0 | 1280x720 | 0.882 | 0.953 | 0.889 | 1134 | 90/90 | 0 | 0.027 |
| metal_roi_temporal_dec1.0 | 1280x720 | 0.708 | 0.844 | 0.701 | 1413 | 90/90 | 0 | 0.027 |
| metal_roi_auto_dec2.0 | 1280x720 | 0.536 | 0.571 | 0.538 | 1866 | 90/90 | 0 | 0.027 |
| metal_roi_temporal_dec2.0 | 1280x720 | 0.487 | 0.551 | 0.491 | 2053 | 90/90 | 0 | 0.027 |
| napa_min22_t1 | 1920x1080 | 0.286 | 0.302 | 0.286 | 3498 | 90/90 | 0 | 0.015 |
| napa_min22_t8 | 1920x1080 | 0.409 | 0.450 | 0.409 | 2443 | 90/90 | 0 | 0.015 |
| metal_roi_auto_dec1.0 | 1920x1080 | 1.211 | 1.293 | 1.224 | 826 | 90/90 | 0 | 0.022 |
| metal_roi_temporal_dec1.0 | 1920x1080 | 0.895 | 1.184 | 0.914 | 1118 | 90/90 | 0 | 0.022 |
| metal_roi_auto_dec2.0 | 1920x1080 | 0.717 | 0.779 | 0.716 | 1394 | 90/90 | 0 | 0.022 |
| metal_roi_temporal_dec2.0 | 1920x1080 | 0.550 | 0.695 | 0.563 | 1817 | 90/90 | 0 | 0.022 |
| napa_min22_t1 | 3840x2160 | 0.851 | 0.868 | 0.849 | 1175 | 90/90 | 0 | 0.014 |
| napa_min22_t8 | 3840x2160 | 0.789 | 0.849 | 0.792 | 1267 | 90/90 | 0 | 0.014 |
| metal_roi_auto_dec1.0 | 3840x2160 | 2.574 | 2.637 | 2.577 | 389 | 90/90 | 0 | 0.017 |
| metal_roi_temporal_dec1.0 | 3840x2160 | 1.898 | 2.563 | 1.937 | 527 | 90/90 | 0 | 0.017 |
| metal_roi_auto_dec2.0 | 3840x2160 | 1.261 | 1.345 | 1.273 | 793 | 90/90 | 0 | 0.018 |
| metal_roi_temporal_dec2.0 | 3840x2160 | 0.963 | 1.235 | 0.977 | 1039 | 90/90 | 0 | 0.018 |

## Reading the numbers

- **Tags present (the normal case):** NAPA on one thread takes 0.07–0.97 ms; the GPU takes 0.57–5.6 ms
  at full resolution and 0.42–1.7 ms at `quad_decimate = 2`.
- **Extra NAPA threads rarely help:** 8 threads are slower than 1 everywhere except the empty 1080p and
  4K frames and the 4K stream, where there is enough work to split.
- **Cluttered frames with no tags** are NAPA's worst case and the GPU's best relative showing: at 4K the
  GPU at `quad_decimate = 2` takes 4.46 ms against 4.98 ms for NAPA on one thread (3.45 ms on eight).
- **Small tags:** lowering NAPA to `min_tag_px = 16` costs it 1.4–4×, which puts it behind the GPU at
  `quad_decimate = 2` on most challenging and empty scenes, but it stays ahead of the GPU at full
  resolution on every scene.
- **Against AprilTag 3** at the WPILib default, NAPA is 9–200× faster on one thread and the GPU
  (`quad_decimate = 2`) is 4–100× faster.

## Limits of this comparison

- All scenes are synthetic and come from this repository's generator. Tags are at least about 20 px
  across, which suits NAPA's default `min_tag_px = 22`. Real camera frames (noise, blur, lens
  distortion) were not tested.
- NAPA uses one CPU core; the GPU numbers use the whole 16-core GPU. The GPU frees the CPU for other
  work, which this latency comparison does not credit.
- GPU timings assume the frame is already in a `SharedImageBuffer`. Copying a frame in from elsewhere
  adds to the GPU figure and not to NAPA's.
- One machine. A GPU with a different balance of CPU and GPU speed would shift the ratios.
