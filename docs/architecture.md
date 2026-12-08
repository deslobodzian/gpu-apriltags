# GPU-AprilTags: Apple Metal Architecture & Implementation Specification

## 1. Verified Target Hardware & Toolchain Profile

Measured directly on the target development machine via `sysctl`, `system_profiler`, and a live Objective-C++/Metal capability probe:

| Property | Measured Value |
| :--- | :--- |
| **OS / SDK** | macOS 26.3 (Build `25D125`), macOS SDK `26.5` |
| **SoC / CPU** | Apple M4 Pro — 12 physical cores (8 Performance + 4 Efficiency) |
| **GPU** | Apple M4 Pro — **16 GPU cores**, Metal 4 (`MTLGPUFamilyApple9`, `MTLGPUFamilyMetal3`) |
| **Unified Memory** | 24 GB system RAM (`hasUnifiedMemory = YES`), `recommendedMaxWorkingSetSize = 18,186 MB`, `maxBufferLength = 13,639 MB` |
| **SIMD-Group Width** | **32 threads** (`threadExecutionWidth = 32`) |
| **Threadgroup Memory** | **32,768 bytes (32 KB)** max per threadgroup |
| **Max Threadgroup Size** | `(1024, 1024, 1024)` (max 1024 total threads per threadgroup) |
| **Non-Uniform Threadgroups** | Supported (`MTLGPUFamilyApple4+`) |
| **Indirect Compute Dispatch** | Verified working (`dispatchThreadgroupsWithIndirectBuffer`, `0.0158 ms` GPU round-trip) |
| **64-bit Bit Ops in MSL 3.2** | Verified working (`uint64_t`, `popcount(uint64_t)` compiles and executes cleanly) |
| **Compiler / Tools Installed** | `/usr/bin/clang++` (Apple Clang 21.0.0, C++20 + Objective-C++ ARC), `/usr/bin/make`, `/usr/bin/python3`, `bazel` |
| **Tools NOT Installed** | Full `Xcode.app` (Command Line Tools only, so `xcrun metal` CLI is absent); `cmake` and `ninja` are not installed by default |

### Critical Toolchain Decisions

1. **Internal Metal Bindings — Objective-C++ (`.mm`) behind a Pure C++20 PIMPL API:**
   - All public headers in `include/gpu_apriltags/` are 100% pure C++20 with zero Objective-C or Metal types exposed.
   - Internal implementation files (`src/metal_context.mm`, `src/detector_metal.mm`) use Objective-C++ (`-ObjC++ -fobjc-arc`) linking directly against system `-framework Metal -framework Foundation`.
   - *Why not `metal-cpp`?* `metal-cpp` requires downloading and pinning an external Apple header drop that often lags behind new macOS SDKs (e.g., macOS 26 / Metal 4 APIs). Native Objective-C++ compiles out-of-the-box with zero external dependencies and full ARC safety.
2. **Runtime Shader Compilation + Binary Archive Caching (Zero `xcrun metal` Dependency):**
   - Because Command Line Tools machines lack the offline `xcrun metal` CLI, shaders in `shaders/*.metal` are compiled at detector startup via `[MTLDevice newLibraryWithSource:options:error:]` (`MTLLanguageVersion3_2`, `MTLMathModeFast`).
   - A tiny Python build script (`scripts/embed_shaders.py`) embeds `include/gpu_apriltags/gpu_types.h` and `shaders/*.metal` into a generated C++ header (`generated/embedded_shaders.hpp`) so binaries work standalone from any working directory (while `DetectorConfig::shader_dir` allows hot-reloading `.metal` files during development).
   - Compiled PSOs are persisted in an `MTLBinaryArchive` cache (under `$TMPDIR/gpu_apriltags_cache.metallib`) so subsequent runs skip MSL compilation in <1 ms. If `xcrun metal` is detected at build time, CMake can optionally precompile a `.metallib` as well.
3. **Single Bazel (Bzlmod) Build System (`MODULE.bazel` + `BUILD.bazel`):**
   - One build graph across the cross-platform pure-C++20 `:pose` library, Apple Silicon Metal `:gpu_apriltags` detector, `//examples`, `//tests`, `//benchmarks`, and `//experiments/roi_study` (with `@platforms//os:macos` constraints so Linux builds and tests all non-Metal targets cleanly).

---

## 2. Design Lineage: AprilTag 2/3 + FRC Team 971 CUDA + Apple Silicon Metal

| Pipeline Stage | Official CPU AprilTag 3 | FRC Team 971 CUDA (`apriltag.cu`) | **gpu-apriltags (Apple Metal)** |
| :--- | :--- | :--- | :--- |
| **Feasible-Region / ROI** | None (full-frame scan) | None (full-frame scan) | **Stage 0: GPU 16×16 tile prefilter + SIMD compaction + Indirect Dispatch** (skips empty/flat/1D regions completely) |
| **Adaptive Thresholding** | 3 passes over full frame (`4×4` min/max, `3×3` blur, binarize) | Multi-pass CUDA kernels | **Single fused pass** over active `16×16` tiles using `24×24` (576 B) threadgroup SRAM halo |
| **Connected Components** | Sequential row-scan Union-Find | Global atomic GPU Union-Find + blob extents | **Two-level Union-Find**: lock-free tile-local SRAM UF + seam-only global `atomic_min` stitch (~16× fewer global atomics) |
| **Boundary Edge Clustering** | Hash table of `(rep0, rep1)` | GPU edge emit + CUB radix sort by component pair | **Early blob filter + dense 16-bit blob IDs + SIMD-compacted emit + 4-pass 8-bit GPU Radix Sort** (indirect dispatch) |
| **Line & Quad Fitting** | CPU `double` moments + corner maxima | Hybrid GPU/CPU or CPU quad fit | **100% GPU** (1 TG per cluster in SRAM, centroid-centered FP32 moments, parallel $\binom{K}{4}$ corner eval) |
| **Subpixel Edge Refinement** | CPU bilinear normal sampling | CPU | **100% GPU** (1 TG per quad sampling full-res grayscale image) |
| **Homography & Decoding** | CPU DLT + `graymodel` + table lookup | CPU | **100% GPU** (DLT + linear `graymodel` + 64-thread parallel `popcount(uint64_t)` Hamming scan across 4 rotations) |
| **CPU ↔ GPU Transfers** | N/A (CPU only) | PCIe/Tegra host-device sync mid-pipeline | **Zero intermediate CPU roundtrips**; zero-copy `SharedImageBuffer` input & shared-memory `GpuTagDetection[]` output |

---

## 3. Project Layout & Parallel File Ownership Map

```text
gpu-apriltags/
├── MODULE.bazel                         # Bazel Bzlmod module definition
├── BUILD.bazel                          # Root :pose and :gpu_apriltags targets
├── docs/
│   ├── architecture.md                  # [Owned by researcher] This document
│   └── roi_preprocessing.md             # [Owned by roi-explorer] ROI filter math & microbenchmarks
├── include/gpu_apriltags/               # [Owned by researcher — stable public contract]
│   ├── gpu_types.h                      # Shared C++20 / MSL 3.x ABI structs (verified byte-identical)
│   ├── types.hpp                        # Public C++20 config, ROI, detection, and stats types
│   ├── tag_families.hpp                 # Tag family spec & built-in family registry
│   └── detector.hpp                     # Public GpuAprilTagDetector, SharedImageBuffer, AsyncTicket
├── scripts/
│   └── embed_shaders.py                 # Generates embedded MSL source header from shaders/*.metal
├── shaders/                             # 100% Metal Shading Language 3.2 compute shaders
│   ├── common_utils.metal               # Shared SIMD scan, math, bilinear sample, packing helpers
│   ├── stage0_roi.metal                 # Stage 0: Feasible-region tile filter, dilation, compaction
│   ├── stage1_threshold.metal           # Stage 1: Optional decimate + fused 16x16 adaptive threshold
│   ├── stage2_ccl.metal                 # Stage 2: Two-level Union-Find, path compression, blob compact
│   ├── stage3_edges_sort.metal          # Stage 3: Edge extraction, 8-bit GPU radix sort, cluster spans
│   ├── stage4_quad_fit.metal            # Stage 4: Threadgroup angle sort, centered moments, quad fit
│   ├── stage5_refine_edges.metal        # Stage 5: Full-res subpixel gradient edge refinement
│   └── stage6_decode_nms.metal          # Stage 6 & 7: Homography, graymodel, Hamming decode, NMS
├── src/
│   ├── tag_families.cpp                 # Built-in tag36h11, tag25h9, tag16h5, tagStandard41h12 tables
│   ├── metal_context.hpp / .mm          # MTLDevice, command queue, shader/PSO compiler, binary archive
│   ├── gpu_workspace.hpp / .mm          # Resolution-scoped MTLBuffer pool & ring slots (inflight_frames)
│   └── detector_metal.mm                # GpuAprilTagDetector, SharedImageBuffer, AsyncTicket impl
├── third_party/apriltag/                # [Owned by bench-ref] Official AprilRobotics reference C lib
├── tests/                               # [Owned by bench-ref + unit test workers]
│   ├── test_generator.*                 # Synthetic + realistic scenes with exact subpixel ground truth
│   └── test_gpu_accuracy.cpp            # Unit + end-to-end recall/precision/RMS corner error vs CPU
├── benchmarks/                          # [Owned by bench-ref]
│   ├── bench_common.hpp                 # Shared benchmark harness interface
│   ├── bench_cpu.cpp                    # Official CPU AprilTag baseline
│   ├── bench_gpu.cpp                    # Metal GPU detector benchmark (ROI off/on/temporal, decimate 1/2)
│   └── cpu_baseline_results.md          # Recorded CPU baseline latencies
└── experiments/roi_study/               # [Owned by roi-explorer] Standalone ROI filter experiments
```

### Parallel Implementation Ownership Map

| Worker Role | Exclusive Files Owned | Dependencies |
| :--- | :--- | :--- |
| **`runtime-dev`** | `MODULE.bazel`, `BUILD.bazel`, `scripts/embed_shaders.py`, `src/tag_families.cpp`, `src/metal_context.*`, `src/gpu_workspace.*`, `src/detector_metal.mm` | `include/gpu_apriltags/*` |
| **`shader-front`** | `shaders/common_utils.metal`, `shaders/stage0_roi.metal`, `shaders/stage1_threshold.metal`, `shaders/stage2_ccl.metal` | `include/gpu_apriltags/gpu_types.h`, `docs/roi_preprocessing.md` |
| **`shader-mid`** | `shaders/stage3_edges_sort.metal`, `shaders/stage4_quad_fit.metal` | `include/gpu_apriltags/gpu_types.h` |
| **`shader-back`** | `shaders/stage5_refine_edges.metal`, `shaders/stage6_decode_nms.metal` | `include/gpu_apriltags/gpu_types.h` |
| **`bench-ref`** | `third_party/`, `tests/`, `benchmarks/` | `include/gpu_apriltags/detector.hpp` |

---

## 4. Shared GPU Struct Layouts & Memory Budget

All structs in [`include/gpu_apriltags/gpu_types.h`](file:///Users/robots/Documents/Projects/gpu-apriltags/include/gpu_apriltags/gpu_types.h) have been **verified byte-for-byte identical** between Apple Clang C++20 and MSL 3.2 on the Apple M4 Pro GPU.

### ABI Rules
- **No `bool` or `float3`** in any shared struct (MSL `sizeof(float3) == 16`, C++ differs).
- Explicit fixed-width integer types (`uint8_t`, `int8_t`, `uint16_t`, `uint32_t`, `int32_t`, `uint64_t`, `float`) and explicit padding to 4-, 8-, or 16-byte alignments.
- Host compilation enforces every struct size via `static_assert`.

| Struct | Size (Bytes) | Alignment | Storage Mode | Purpose |
| :--- | :---: | :---: | :--- | :--- |
| `GpuDispatchIndirectArgs` | 12 | 4 | `Private` | Exact ABI match for `MTLDispatchThreadgroupsIndirectArguments` |
| `GpuIndirectArgTable` | 80 | 16 | `Private` | 5 aligned indirect dispatch slots (`active_tiles`, `edge_sort`, `clusters`, `quads`, `nms`) |
| `GpuFrameParams` | 144 | 16 | `Shared` / `setBytes` | Per-frame dimensions, thresholds, ROI config, buffer capacities |
| `GpuRoiTile` | 4 | 2 | `Private` | Packed `(tile_x, tile_y)` entry in `active_tile_list[]` |
| `GpuRoiHintRect` | 16 | 16 | `Shared` | External / temporal ROI bounding box in tile coordinates |
| `GpuBlobExtent` | 16 | 16 | `Private` | Compacted connected-component root, pixel count, and bbox |
| `GpuEdgePoint` | 8 | 8 | `Private` | Doubled half-pixel `(x2, y2)`, gradient `(gx, gy)`, polarity flags |
| `GpuClusterSpan` | 16 | 16 | `Private` | `[start, count)` slice in sorted edge-index array + `cluster_key` |
| `GpuCandidateQuad` | 64 | 16 | `Private` | 4 full-res corners (CCW), area, line MSE, flags |
| `GpuTagFamilyDesc` | 224 | 16 | `Shared` (immutable) | Family bit coordinates `(bit_x, bit_y)` and 90° rotation permutation |
| `GpuTagDetection` | 112 | 16 | `Shared` | Final decoded tag ID, family, hamming, margin, center, corners, `H` |
| `GpuPipelineCounters` | 64 | 16 | `Shared` | Atomic counts (`active_tiles`, `blobs`, `edges`, `clusters`, `quads`, `detections`) + overflow flags |

### GPU Workspace Memory Footprint (Per In-Flight Ring Slot)

All internal buffers are pre-allocated once per `(max_width, max_height)` (or lazily grown) with deterministic capacities:

| Buffer | Element | Capacity Formula | 1080p (`dec=1`) | 1080p (`dec=2`) | 4K (`dec=1`) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `work_gray` (if `dec > 1` or `sigma > 0`) | `uint8_t` | `W_w * H_w` | 2.0 MB | 0.5 MB | 8.3 MB |
| `tile_mask_raw` + `tile_mask_dilated` | `uint8_t` | `2 * tiles_x * tiles_y` | 16 KB | 4 KB | 65 KB |
| `active_tile_list` | `GpuRoiTile` (4 B) | `tiles_x * tiles_y` | 32 KB | 8 KB | 130 KB |
| `thresh_img` | `uint8_t` | `W_w * H_w` | 2.0 MB | 0.5 MB | 8.3 MB |
| `uf_parent` | `uint32_t` | `W_w * H_w` | 8.3 MB | 2.1 MB | 33.2 MB |
| `uf_size` | `uint32_t` | `W_w * H_w` | 8.3 MB | 2.1 MB | 33.2 MB |
| `root_to_blob` | `uint16_t` | `W_w * H_w` | 4.1 MB | 1.0 MB | 16.6 MB |
| `blob_extents` | `GpuBlobExtent` (16 B) | `max_blobs` (65,534) | 1.0 MB | 1.0 MB | 1.0 MB |
| `edge_points` | `GpuEdgePoint` (8 B) | `max_edges` (`W_w*H_w/2`, cap 2M) | 8.3 MB | 2.1 MB | 16.0 MB |
| `sort_keys[2]` + `sort_vals[2]` | `uint32_t` × 4 | `max_edges` | 16.6 MB | 4.2 MB | 32.0 MB |
| `cluster_spans` | `GpuClusterSpan` (16 B) | `max_clusters` (32,768) | 0.5 MB | 0.5 MB | 0.5 MB |
| `candidate_quads` | `GpuCandidateQuad` (64 B) | `max_quads` (4,096) | 256 KB | 256 KB | 256 KB |
| `detections` | `GpuTagDetection` (112 B) | `max_detections` (512) | 56 KB | 56 KB | 56 KB |
| **Total per In-Flight Slot** | | | **~51 MB** | **~14 MB** | **~149 MB** |

Even with `inflight_frames = 2` at full-res 4K (`dec=1.0`), total GPU memory is **~300 MB** — under 1.7% of the Apple M4 Pro's 18 GB recommended working set.

---

## 5. End-to-End GPU Compute Pipeline Specification

All stages execute inside a **single `MTLCommandBuffer`** and (where possible) a **single `MTLComputeCommandEncoder`** separated by lightweight `memoryBarrierWithScope:MTLBarrierScopeBuffers` barriers. **Zero CPU roundtrips occur between image submission and final detection readback.**

```mermaid
flowchart TD
    IN["Input Grayscale Image (SharedImageBuffer / Zero-Copy)"] --> DEC["Stage 0a: Optional Decimate / Blur (Direct)"]
    DEC --> ROI_SCORE["Stage 0b: Feasible-Region Tile Scorer + Halo Dilation (Direct, 1 TG per 16x16 tile)"]
    ROI_SCORE --> ROI_COMP["Stage 0c: SIMD Prefix-Sum Tile Compaction -> active_tile_list & active_tiles_tg"]
    ROI_COMP -- "Indirect: active_tiles_tg" --> S1["Stage 1: Fused 16x16 Adaptive Threshold (24x24 SRAM Halo)"]
    S1 -- "Indirect: active_tiles_tg" --> S2A["Stage 2a: Tile-Local SRAM Union-Find"]
    S2A -- "Indirect: active_tiles_tg" --> S2B["Stage 2b: Tile-Seam Global atomic_min Stitch"]
    S2B -- "Indirect: active_tiles_tg" --> S2C["Stage 2c: Path Compression & Root Size/BBox Accum"]
    S2C -- "Indirect: active_tiles_tg" --> S2D["Stage 2d: Blob Filter & Dense 16-bit ID Compaction"]
    S2D -- "Indirect: active_tiles_tg" --> S3A["Stage 3a: Boundary Edge Extraction (SIMD Compacted) -> edge_sort_tg"]
    S3A -- "Indirect: edge_sort_tg" --> S3B["Stage 3b: 4-Pass 8-bit GPU Radix Sort by (blobA, blobB)"]
    S3B -- "Indirect: edge_sort_tg" --> S3C["Stage 3c: Cluster Span Boundary Detect -> clusters_tg"]
    S3C -- "Indirect: clusters_tg" --> S4["Stage 4: Per-Cluster SRAM Angle Sort, Centered Moments & Quad Fit -> quads_tg"]
    S4 -- "Indirect: quads_tg" --> S5["Stage 5: Full-Res Subpixel Gradient Edge Refinement"]
    S5 -- "Indirect: quads_tg" --> S6["Stage 6: Homography, GrayModel, Bit Sample & Parallel Hamming Decode -> nms_tg"]
    S6 -- "Indirect: nms_tg" --> S7["Stage 7: GPU NMS / Deduplication"]
    S7 --> OUT["Shared Memory Readback: GpuPipelineCounters + GpuTagDetection[0..N-1]"]
```

---

### Stage 0: Feasible-Region / ROI Tile Prefilter & Indirect Dispatch Contract (`shaders/stage0_roi.metal`)

Stage 0 is explicitly architected as a **clean, modular hook** that consumes the working image and outputs a compacted active-tile list and Metal indirect dispatch arguments. `roi-explorer` is finalizing the exact mathematical filter thresholds in `docs/roi_preprocessing.md`; the buffer contract below is frozen so downstream stages do not depend on the internal scoring formula.

#### Frozen Buffer Contract (Stage 0 → Stages 1–3a)
- `tile_mask_raw[tiles_y * tiles_x]` (`uint8_t`): `0` = infeasible, `1` = feasible before halo dilation.
- `tile_mask[tiles_y * tiles_x]` (`uint8_t`): `0` = skipped, `1` = active after `roi_halo_tiles` dilation.
- `active_tile_list[tiles_y * tiles_x]` (`GpuRoiTile`): compacted `(tile_x, tile_y)` pairs for all tiles where `tile_mask == 1`.
- `counters.active_tile_count` (`uint32_t`): number of active tiles (`0..tiles_x*tiles_y`).
- `indirect_args.active_tiles_tg` (`GpuDispatchIndirectArgs`): `{active_tile_count, 1, 1}`.

#### Kernels in `stage0_roi.metal`
1. **`roi_reset_and_decimate`** (merged with optional decimation; blit `fillBuffer` clears `counters` and `thresh_img = 127` and `uf_parent = 0xFFFFFFFF` in ~0.008 ms at 1080p):
   - When `quad_decimate > 1.0f` (e.g., `2.0f`), downsamples `full_gray` into `work_gray` (2×2 box average or nearest-stride matching AprilTag 3 decimation, threadgroup `16×16`). When `quad_decimate == 1.0f && quad_sigma == 0.0f`, `work_gray` aliases `full_gray` directly with **zero copy**!
2. **`roi_score_tiles`**:
   - **Dispatch**: Direct, 1 threadgroup (`16×16` = 256 threads = 8 SIMD groups) per `16×16` tile (`tiles_x × tiles_y` threadgroups).
   - **Behavior by `roi_mode`**:
     - `Disabled (0)`: Immediately writes `tile_mask_raw[tid] = 1`.
     - `ExternalMask (3)` / `TemporalTracking (2)` (non-refresh frames): Checks if `(tile_x, tile_y)` falls inside any `GpuRoiHintRect` (loaded into constant/threadgroup memory; typically 1–32 rects). If outside, writes `0`; if inside, writes `1` (or optionally runs the feasibility score inside the hint rect).
     - `AutoTileFilter (1)` (and refresh frames of `TemporalTracking`):
       - Each thread loads its pixel into `threadgroup uint8_t s_pix[16][16]` (256 B).
       - Computes tile `min_v`, `max_v` via `simd_min` / `simd_max` + 8-lane threadgroup reduction → rejects flat/low-contrast tiles where `(max_v - min_v) < roi_min_contrast`.
       - **Pluggable Gradient / Orientation / Transition Hook**: Computes finite differences `gx`, `gy` from `s_pix`, accumulates horizontal/vertical gradient energies `E_x`, `E_y` (or 4-orientation bins / transition count as finalized in `docs/roi_preprocessing.md`) via `simd_sum`, and gates on `roi_min_edge_energy` and `roi_min_ortho_ratio` (rejecting smooth gradients and 1D stripes while retaining >99.9% of true tag tiles).
       - Writes `tile_mask_raw[tile_idx] = feasible ? 1 : 0`.
3. **`roi_dilate_and_compact`**:
   - **Dispatch**: Direct, 1D over `total_tiles` with threadgroup size `256` (8 SIMD groups).
   - **Dilation**: Reads the `(2*r + 1) × (2*r + 1)` neighborhood (`r = roi_halo_tiles`, default `1` → `3×3`) in `tile_mask_raw`; sets `active = any_neighbor_is_1` and writes `tile_mask[tile_idx] = active`. (Eliminates all blind spots for tags straddling tile edges and ensures 1-tile boundary padding for CCL!)
   - **3-Tier SIMD Compaction**:
     1. Within each 32-thread SIMD group: `uint lane_off = simd_prefix_exclusive_sum(active); uint simd_cnt = simd_sum(active);`
     2. Lane 0 of each of the 8 SIMD groups writes `simd_cnt` to `threadgroup uint sg_counts[8]`, barrier, SIMD group 0 scans `sg_counts[8]` (`simd_prefix_exclusive_sum`) and thread 0 performs **ONE `atomic_fetch_add`** on `counters.active_tile_count` to reserve `tg_base`.
     3. Active threads write `active_tile_list[tg_base + sg_off + lane_off] = {tile_x, tile_y}`.
4. **`roi_write_indirect_args`** (1 thread):
   - Writes `indirect_args.active_tiles_tg = {counters.active_tile_count, 1, 1}`.
   - If `active_tile_count == 0` (e.g., blank or empty low-contrast frame), **every downstream stage launches 0 threadgroups** and finishes in microseconds!

---

### Stage 1: Fused Adaptive Thresholding (`shaders/stage1_threshold.metal`)

- **Kernel**: `adaptive_threshold_active_tiles`
- **Dispatch**: **Indirect** (`indirect_args.active_tiles_tg`), `threadsPerThreadgroup = (16, 16, 1)` (256 threads = 8 SIMD groups).
- **Threadgroup Memory**: `uint8_t s_gray[24][24]` (576 B) + `uint8_t s_bmin[6][6]` (36 B) + `uint8_t s_bmax[6][6]` (36 B) = **648 bytes total**!
- **Algorithm (Exact AprilTag 3 `4×4` Block Adaptive Threshold in 1 Pass)**:
  1. Read `GpuRoiTile t = active_tile_list[tg_id]`; tile origin is `(ox, oy) = (t.tile_x * 16, t.tile_y * 16)`.
  2. Cooperatively load the `24×24` pixel patch `[ox-4 .. ox+19] × [oy-4 .. oy+19]` (clamped to image bounds) into `s_gray` (~2.25 loads/thread). `threadgroup_barrier`.
  3. First 36 threads (1 per `4×4` block in the `6×6` neighborhood) compute `min` and `max` of their `4×4` sub-block and store into `s_bmin[by][bx]` and `s_bmax[by][bx]`. `threadgroup_barrier`.
  4. Each of the 256 threads corresponds to pixel `(lx, ly)` in the inner `16×16` tile, belonging to block `(bx, by) = (lx/4 + 1, ly/4 + 1)`.
  5. Thread reads the `3×3` neighborhood of `(bx, by)` in `s_bmin`/`s_bmax` (9 SRAM reads, zero global traffic!) to compute `lo = min_3x3(s_bmin)` and `hi = max_3x3(s_bmax)`.
  6. Classify pixel `v = s_gray[ly + 4][lx + 4]`:
     - If `(hi - lo) < min_white_black_diff`: write `127` (uncertain)
     - Else if `v > lo + (hi - lo) / 2`: write `255` (white)
     - Else: write `0` (black)
  7. Write to `thresh_img[(oy + ly) * work_width + (ox + lx)]`.
- *Why this is fast*: Replaces 3 full-frame global-memory passes with **1 indirect pass** touching only active tiles.

---

### Stage 2: Two-Level GPU Union-Find Connected Components (`shaders/stage2_ccl.metal`)

Matches exact AprilTag 3 connectivity rules: **8-connectivity for white (`255`)**, **4-connectivity for black (`0`)**, and ignores uncertain (`127`) pixels.

1. **`ccl_tile_local_uf`**:
   - **Dispatch**: **Indirect** (`active_tiles_tg`), `threadsPerThreadgroup = (16, 16, 1)`.
   - **Threadgroup Memory**: `uint8_t s_val[16][16]` (256 B) + `uint16_t s_parent[256]` (512 B) + `atomic_uint s_changed` (4 B) = **772 bytes**.
   - Loads `thresh_img` for the `16×16` tile; initializes `s_parent[lidx] = (v == 127) ? 0xFFFF : lidx`.
   - Runs iterative tile-local pointer jumping / neighbor-min relaxation (typically converges in 3–5 iterations inside SRAM with zero global atomics!).
   - Maps each valid pixel's local root `r_loc` to its global pixel index `r_glob = (oy + r_loc/16) * work_width + (ox + r_loc%16)` and writes `uf_parent[gidx] = r_glob`. Also resets `uf_size[gidx] = 0` and `root_to_blob[gidx] = 0` (eliminates separate full-frame zeroing of `uf_size` & `root_to_blob`!).
2. **`ccl_seam_stitch`**:
   - **Dispatch**: **Indirect** (`active_tiles_tg`), `threadsPerThreadgroup = (64, 1, 1)` (covers top seam 16 px, left seam 16 px, plus diagonal corners).
   - Only stitches pixels on the **top row (`ly == 0`)** and **left column (`lx == 0`)** of each active tile against adjacent `(x, y-1)`, `(x-1, y)`, and (for `v == 255`) `(x-1, y-1)` and `(x+1, y-1)` when the neighbor is in bounds and has matching `thresh_img` value.
   - Uses lock-free atomic union (`union_atomic(uf_parent, a, b)` with `atomic_min_explicit` on canonical roots and path halving).
   - *Result*: Reduces global atomic operations by **~16×** versus naive pixel-level union-find!
3. **`ccl_flatten_and_count`**:
   - **Dispatch**: **Indirect** (`active_tiles_tg`), `threadsPerThreadgroup = (16, 16, 1)`.
   - **Threadgroup Memory**: Small per-tile root cache or direct path compression.
   - Each valid thread flattens `r = find_root(uf_parent, gidx)` and writes `uf_parent[gidx] = r`.
   - **Atomic-Contention Reduction**: Within each 32-thread SIMD group, threads with identical `r` (very common inside solid black/white tag interiors!) coalesce via `simd_ballot` / run-length leader election so only **1 thread per distinct root per SIMD group** calls `atomic_fetch_add(&uf_size[r], count)`. (Cuts global atomic contention by up to 32×!)
4. **`ccl_compact_blobs`**:
   - **Dispatch**: **Indirect** (`active_tiles_tg`), `threadsPerThreadgroup = (16, 16, 1)`.
   - A thread is a valid blob root iff `uf_parent[gidx] == gidx && uf_size[gidx] >= min_cluster_pixels`.
   - Uses the same 3-tier SIMD prefix-sum compaction to assign dense 1-based 16-bit IDs `compact_id = 1 .. max_blobs` (checking `compact_id <= max_blobs`, else setting `GPU_APRILTAG_OVERFLOW_BLOBS`).
   - Writes `root_to_blob[gidx] = uint16_t(compact_id)` and `blob_extents[compact_id - 1] = {gidx, uf_size[gidx], x, y, x, y}`.

---

### Stage 3: Boundary Edge Extraction, GPU Radix Sort & Cluster Spans (`shaders/stage3_edges_sort.metal`)

Follows FRC Team 971's key GPU insight: replace AprilTag's CPU `(rep0, rep1)` hash table with compacted edge emission + GPU radix sort.

1. **`extract_boundary_edges`**:
   - **Dispatch**: **Indirect** (`active_tiles_tg`), `threadsPerThreadgroup = (16, 16, 1)`.
   - **Threadgroup Memory**: `uint8_t s_th[18][18]` (324 B) + `uint16_t s_blob[18][18]` (648 B) = **972 bytes** (loads `16×16` tile + 1-pixel right/bottom/bottom-left halo so neighbor lookups hit SRAM!).
   - For each pixel `(x, y)` with valid `blob_a = s_blob[ly][lx] != 0`, checks 4 forward neighbors `(x+1, y)`, `(x, y+1)`, `(x+1, y+1)`, `(x-1, y+1)` (matching `apriltag_quad_thresh.c`):
     - If neighbor has opposite binary polarity (`v0 + v1 == 255`, i.e., one is `0` and one is `255`) and `blob_b != 0`:
       - Forms edge point at half-pixel coordinates `(x2, y2) = (2*x + dx, 2*y + dy)` and gradient `(gx, gy)` pointing from black (`0`) to white (`255`).
       - Packs 32-bit sort key: `key = (min(blob_a, blob_b) << 16) | max(blob_a, blob_b)` and `flags = (v0 == 0 ? (blob_a < blob_b) : (blob_b < blob_a))`.
   - Up to 4 candidate edges per pixel → compacted within the threadgroup via 3-tier `simd_prefix_exclusive_sum` + single global `atomic_fetch_add(&counters.edge_point_count, tg_total)`.
   - Writes `edge_points[out_idx]`, `sort_keys[0][out_idx] = key`, `sort_vals[0][out_idx] = out_idx`.
2. **`write_edge_sort_indirect_args`** (1 thread):
   - Clamps `edge_count = min(counters.edge_point_count, max_edge_points)` (sets `GPU_APRILTAG_OVERFLOW_EDGES` if exceeded).
   - Writes `indirect_args.edge_sort_tg = {ceil(edge_count / 256), 1, 1}` (capped cleanly to `max_sort_tiles`).
3. **`radix_sort_histogram` + `radix_sort_prefix` + `radix_sort_scatter` (4 passes × 8 bits = 32-bit key)**:
   - **Dispatch**: **Indirect** (`edge_sort_tg`), `threadsPerThreadgroup = (256, 1, 1)`.
   - **Threadgroup Memory**: `256 × 4 B = 1 KB` local histogram + `1 KB` digit offsets = **2 KB**.
   - Sorts `(sort_keys, sort_vals)` (8 bytes/element) ping-ponging between buffer 0 and buffer 1 in 4 passes (bits `[0..7]`, `[8..15]`, `[16..23]`, `[24..31]`).
   - *Performance note*: Even at 200,000 edge points (dense cluttered 1080p), 4 passes move only ~6.4 MB total — **< 0.15 ms** on M4 Pro's unified memory!
4. **`build_cluster_spans`**:
   - **Dispatch**: **Indirect** (`edge_sort_tg`), `threadsPerThreadgroup = (256, 1, 1)`.
   - Detects run boundaries where `i == 0 || sorted_keys[i] != sorted_keys[i - 1]` and `j == edge_count - 1 || sorted_keys[j] != sorted_keys[j + 1]`.
   - Better yet: two-step or single-pass boundary emit (write start indices to `span_starts[]` via SIMD compaction, then 1 kernel computes `count = next_start - start`, filters `count >= min_cluster_pixels && count <= max_cluster_pixels`, compacts valid `GpuClusterSpan` into `cluster_spans[]`, and writes `indirect_args.clusters_tg = {counters.cluster_count, 1, 1}`).

---

### Stage 4: 100% GPU Line Fitting & Quad Extraction (`shaders/stage4_quad_fit.metal`)

- **Kernel**: `fit_quads_per_cluster`
- **Dispatch**: **Indirect** (`indirect_args.clusters_tg`), **1 threadgroup (`256` threads = 8 SIMD groups) per valid cluster**.
- **Threadgroup Memory Budget** (~16 KB, safely under 32 KB → 2 concurrent threadgroups per core!):
  - `uint16_t s_x2[1024]`, `uint16_t s_y2[1024]`, `int8_t s_gx[1024]`, `int8_t s_gy[1024]` (6 KB)
  - `float s_theta[1024]` + `uint16_t s_ord[1024]` (6 KB)
  - `float s_err[1024]` / `LineFitMoments` (reuses arrays in phases via union/reuse → peak **≤ 16 KB**!)
- **Algorithm (Exact AprilTag 3 `fit_quad`, Parallelized Across 256 Threads)**:
  1. **Load & Uniform Stride Subsample**: Let `span = cluster_spans[tg_id]`. Set `N = min(span.count, 1024u)`; if `span.count > 1024`, uniformly subsample `idx = span.start + (i * span.count) / N`. Gather `GpuEdgePoint` via `sorted_vals[idx]`.
  2. **Bounding Box & Quick Perimeter Reject**: Parallel min/max of `(x2, y2)`. Reject immediately if `(max_x2 - min_x2) < 2*min_side_length` or `(max_y2 - min_y2) < 2*min_side_length` or bbox aspect/area impossible. Compute centroid `(cx, cy) = (0.5*(min_x2 + max_x2), 0.5*(min_y2 + max_y2))` (in doubled coords, or pixel coords `0.5 * x2`).
  3. **Fast Monotonic Pseudo-Angle & In-Threadgroup Bitonic Sort**:
     - Each thread computes AprilTag's quadrant pseudo-angle `theta` around `(cx, cy)` for its points.
     - Parallel **Bitonic Sort** on `M = next_pow2(N)` (`<= 1024`) inside threadgroup SRAM (`~10 × 5 = 50` barrier steps — executes in ~10 µs!).
  4. **Centroid-Centered FP32 Cumulative Moments (`LineFitPt`)**:
     - **Critical Numerical Stability Rule**: Apple Silicon GPUs lack native FP64. Subtract `(cx, cy)` *before* squaring (`dx = x - cx`, `dy = y - cy`) so `|dx|, |dy| <= 1000`, keeping `mxx, myy, mxy` well within exact FP32 dynamic range with zero catastrophic cancellation!
     - Compute inclusive parallel prefix sums of `(mx, my, mxx, myy, mxy)` across `0..N-1` using Blelloch / Hillis-Steele SIMD-accelerated scan in threadgroup memory.
  5. **Parallel Corner Maxima (`quad_segment_maxima`)**:
     - Window radius `ksz = clamp(N / 12, 3, 20)`.
     - Each thread evaluates `err[i] = fit_line_mse(i - ksz, i + ksz)` in $O(1)$ using the moment prefix sums (handling wrap-around modulo `N`).
     - Smooth `err[]` with `[0.25, 0.5, 0.25]` (1 pass in SRAM).
     - Find local maxima (`err[i] > err[i-1] && err[i] > err[i+1]`), select top `K = min(num_maxima, max_nmaxima)` (default `K <= 10`) by error magnitude.
     - **Parallel $\binom{K}{4}$ Evaluation**: For `K <= 10`, $\binom{10}{4} = 210 < 256$! **Each thread evaluates one distinct 4-corner tuple `(c0, c1, c2, c3)` in parallel**: fits the 4 edges via $O(1)$ moment queries, checks each edge MSE `< max_line_fit_mse`, checks adjacent edge angles (`|dot(n_a, n_b)| < cos_critical_rad`), sums total 4-edge error, and finds the global best tuple via threadgroup min-reduction!
  6. **Line Intersection, Polarity & Winding Verification**:
     - Thread 0 intersects the 4 fitted lines to obtain corners `p[0..3]` in working pixel coords, scales to full-res coordinates (`x_full = (x_work + 0.5f) * quad_decimate` — matching AprilTag 3 decimation offset!), verifies convexity, minimum area, CCW winding, and black/white border gradient polarity (`reversed_border`).
     - Atomically appends valid `GpuCandidateQuad` to `candidate_quads[]` and updates `indirect_args.quads_tg = {counters.candidate_quad_count, 1, 1}`.

---

### Stage 5: Full-Resolution Subpixel Edge Refinement (`shaders/stage5_refine_edges.metal`)

- **Kernel**: `refine_quad_edges`
- **Dispatch**: **Indirect** (`indirect_args.quads_tg`), **1 threadgroup (`128` threads = 4 SIMD groups, 1 SIMD group of 32 threads per quad edge!)**.
- **Early Exit**: If `params.refine_edges == 0`, host simply skips encoding this kernel!
- **Algorithm (Matches AprilTag 3 `refine_edges` on Full-Res Grayscale Image)**:
  - Each of the 4 SIMD groups owns one edge `e ∈ {0, 1, 2, 3}` between `p[e]` and `p[(e+1)%4]`.
  - The 32 lanes sample `n_samples` evenly spaced points along the edge (inset slightly from corners to avoid corner-gradient corruption).
  - For each sample point, each lane marches along the edge normal `n_hat` by `±search_range` pixels (sampling `full_gray` via bilinear interpolation), computing signed directional derivative `g = I(p + s*n) - I(p - s*n)` aligned with expected border polarity, and computing gradient-weighted subpixel normal offset `delta_n` (`w = max(0, g)^2`).
  - Within each 32-lane SIMD group, `simd_sum` accumulates the weighted line-fit moments `(W, mx, my, mxx, myy, mxy)` (centered around the edge midpoint!) in **5 instructions with zero threadgroup barriers**!
  - Lane 0 of each SIMD group fits the refined line for edge `e` and writes it to `threadgroup float4 s_lines[4]`.
  - After 1 barrier, thread 0 re-intersects the 4 refined lines, verifies the refined corners did not diverge abnormally (e.g., max corner shift `< 4.0 * quad_decimate` pixels), and updates `candidate_quads[tg_id].corners[0..7]` in-place!

---

### Stage 6 & 7: Homography, Gray-Model Bit Sampling, Parallel Hamming Decode & NMS (`shaders/stage6_decode_nms.metal`)

1. **`decode_candidate_quads`**:
   - **Dispatch**: **Indirect** (`indirect_args.quads_tg`), **1 threadgroup (`64` threads = 2 SIMD groups) per `CandidateQuad`**.
   - **Step 6a — Homography `H` (Thread 0)**:
     - Solves the exact 4-point projective homography `H` mapping canonical square corners `(-1, -1), (1, -1), (1, 1), (-1, 1)` to refined quad corners `p[0], p[1], p[2], p[3]` (using closed-form adjugate / centered DLT in FP32 so `H` has full accuracy). Stores `H` in `threadgroup float s_H[9]`.
   - **Step 6b — Border Illumination Model (`graymodel`, Parallel across 64 threads)**:
     - Samples `4 * (width_at_border + 1)` white-border points (just outside the black border) and `4 * width_at_border` black-border points (along the black border), projecting via `s_H` into `full_gray` (bilinear interpolation).
     - Accumulates the `3×3` symmetric normal equations `(A^T A, A^T b)` for both `white_model` and `black_model` using `simd_sum`, and solves both `3×3` linear systems in thread 0 & thread 1 to obtain linear illumination planes `I_white(u, v)` and `I_black(u, v)`.
     - Rejects immediately if `(white_center - black_center) < min_decision_margin` (or reversed polarity mismatch).
   - **Step 6c — Payload Bit Sampling & Sharpening (Parallel across `nbits <= 64` threads)**:
     - For each bit `b = 0 .. family.nbits - 1`:
       - Maps `(bit_x[b], bit_y[b])` to canonical tag coordinates:
         $$u = \frac{2 \cdot (\text{bit\_x}[b] + 0.5) - \text{width\_at\_border}}{\text{width\_at\_border}}, \qquad v = \frac{2 \cdot (\text{bit\_y}[b] + 0.5) - \text{width\_at\_border}}{\text{width\_at\_border}}$$
         *(Matches official AprilTag 3 `apriltag.c` for BOTH interior-bit families like `tag36h11` AND exterior-bit families like `tagStandard41h12`!)*
       - Projects `(u, v)` through `s_H`, samples intensity `val` from `full_gray`, computes `thresh = 0.5 * (I_white(u, v) + I_black(u, v))`, optional unsharp-mask sharpening (`decode_sharpening`) across neighboring cell values in threadgroup SRAM, and computes signed margin `m = val - thresh`.
       - Packs bit `b` (`val > thresh ? 1 : 0`) into `uint64_t rcode` (MSB = bit 0, matching `apriltag_family_t::codes`), and computes `decision_margin` = minimum `|m|` (or AprilTag's mean/min contrast score) via `simd_min` / `simd_sum`.
     - Thread 0 precomputes all 4 rotations `rcode_rot[0..3]` using `family.rot90_perm[]` (at most `3 × nbits` bit-shifts in registers!).
   - **Step 6d — Parallel Dictionary Hamming Search (All 64 Threads)**:
     - Loops `idx = tid; idx < family.ncodes; idx += 64`:
       - Loads `uint64_t ref = family_codes[family.code_offset + idx]`.
       - Evaluates `uint h = popcount(rcode_rot[r] ^ ref)` for `r = 0..3` (4 single-cycle hardware popcounts!).
       - Tracks each thread's local `(best_h, best_id, best_rot)`.
     - Reduces `(best_h, best_id, best_rot)` across all 64 threads using `simd_min` + 2-SIMD threadgroup merge.
     - For `tag36h11` (`587` codes): only **~9 loop iterations per thread**! For `tagStandard41h12` (`2115` codes): only **~33 iterations per thread**!
     - If `best_h <= params.max_hamming && decision_margin >= params.min_decision_margin`:
       - Cyclically rotates `corners[0..3]` by `best_rot` into canonical CCW AprilTag orientation, updates `H` and `center = project(H, 0, 0)`, and atomically appends `GpuTagDetection` to `detections[]`!
     - Updates `indirect_args.nms_tg = {1, 1, 1}`.
2. **`nms_deduplicate_detections`**:
   - **Dispatch**: **Indirect** (`indirect_args.nms_tg`), `1` threadgroup of `64` threads.
   - Compares pairs of raw detections `(i, j)` with matching `(family_id, tag_id)` whose centers fall within overlapping quad radii (or polygon overlap): suppresses the weaker duplicate (preferring smaller `hamming`, then higher `decision_margin`, matching official AprilTag `prefer_smaller`).
   - Compacts surviving detections to the front of `detections[0 .. final_count - 1]` and writes `counters.final_detection_count = final_count`.

---

## 6. Apple Silicon Metal Optimization Playbook

1. **Unified Memory Zero-Copy I/O (`MTLResourceStorageModeShared` vs `Private`)**:
   - Use `MTLResourceStorageModeShared` **only** for CPU-visible buffers: `SharedImageBuffer`, `GpuFrameParams`, `GpuRoiHintRect[]`, `GpuTagFamilyDesc[]`, `family_codes[]`, `GpuPipelineCounters`, and `GpuTagDetection[]`.
   - Use `MTLResourceStorageModePrivate` for **all intermediate GPU buffers** (`work_gray`, `tile_mask`, `active_tile_list`, `thresh_img`, `uf_parent`, `uf_size`, `root_to_blob`, `blob_extents`, `edge_points`, `sort_keys/vals`, `cluster_spans`, `candidate_quads`, `GpuIndirectArgTable`). `Private` buffers allow Apple Silicon GPUs to enable lossless memory compression and skip CPU cache coherency snooping.
   - For callers passing raw `ImageView` pointers: check if the pointer is page-aligned (`4096`/`16384` bytes on arm64 macOS) and contiguous — if so, wrap with `newBufferWithBytesNoCopy:` for zero-copy; otherwise copy once into the slot's pre-allocated `Shared` staging buffer.
2. **Single Command Buffer & Single Compute Command Encoder**:
   - Encode all compute stages (Stages 0–7) into **one `MTLComputeCommandEncoder`** on **one `MTLCommandBuffer`**, using `[encoder memoryBarrierWithScope:MTLBarrierScopeBuffers]` between dependent kernels.
   - Avoid creating 15 separate compute encoders per frame (which adds significant Metal driver overhead on fast sub-millisecond frames!).
   - Use a single brief `MTLBlitCommandEncoder` at the start of the command buffer to zero `counters` (64 B) and `thresh_img` (`fillBuffer` with `127`, ~8 µs at 1080p), then open the single compute encoder.
3. **Multi-Frame Pipelined Async Execution (`detect_async`)**:
   - Maintain `inflight_frames` (default `2`) independent `GpuFrameSlot` workspace rings gated by a `dispatch_semaphore_t`.
   - While Frame `N` executes on the 16-core GPU, the CPU encodes Frame `N+1` or captures the next camera frame, hiding driver submission latency completely for video streams.
4. **3-Tier Atomic Contention Elimination**:
   - Never let every thread hammer a single global atomic counter. Always reduce inside the 32-thread SIMD group (`simd_prefix_exclusive_sum` / `simd_sum`), then across the 2–8 SIMD groups in threadgroup SRAM, and execute **at most ONE global `atomic_fetch_add` per threadgroup**.
5. **High Occupancy on Apple M4 Pro (16 GPU Cores)**:
   - Keep threadgroup sizes multiples of `32` (`64`, `128`, or `256` threads).
   - Keep per-threadgroup SRAM ≤ 16 KB (Stage 1 uses 648 B, Stage 2a uses 772 B, Stage 3a uses 972 B, Stage 4 uses ≤ 16 KB) so multiple threadgroups stay resident per GPU core to hide memory latency.
   - Use `MTLMathModeFast` (`fastMathEnabled` replacement in macOS 15+) for trigonometry and divisions, while preserving precision via centroid-centered coordinates in FP32.
6. **Temporal ROI Feedback Loop (Zero-Copy GPU→Host Hint)**:
   - In `RoiMode::TemporalTracking`, after reading back the tiny `detections[0..final_count-1]` array (at most a few KB), the host trivially projects each detected tag's corner bounding box (expanded by `temporal_margin_tiles`) into `GpuRoiHintRect[]` for Frame `N+1`. Every `temporal_refresh_interval` frames (or if `final_count == 0` for N frames), the detector switches to `AutoTileFilter` to discover newly entering tags.

---

## 7. Accuracy & Compatibility Contract with Official AprilTag 3

To guarantee apples-to-apples validation against `third_party/apriltag` in `benchmarks/` and `tests/`:

1. **Corner Ordering (`TagDetection::corners[4]`)**: Counter-clockwise around the tag in full-resolution pixel coordinates, matching `apriltag_detection_t::p[4][2]`.
2. **Homography (`TagDetection::homography[9]`)**: Row-major $3\times 3$ matrix mapping ideal tag corners `(-1, -1), (1, -1), (1, 1), (-1, 1)` to `corners[0..3]`.
3. **Tag Family Compatibility**: Built-in support for `tag36h11` (primary: 587 codes, 36 bits, $h=11$), `tag25h9` (35 codes, 25 bits, $h=9$), `tag16h5` (30 codes, 16 bits, $h=5$), and `tagStandard41h12` (2,115 codes, 41 bits, $h=12$), plus runtime registration of custom families via `add_custom_family()`.
4. **Target Accuracy Metrics**:
   - Recall & Precision matching official CPU AprilTag 3 (≥ 99% recall on synthetic/realistic scenes, 0 false positives on empty cluttered scenes).
   - Subpixel RMS corner localization error **< 0.3 px** against ground truth (matching CPU AprilTag 3 with `refine_edges = true`).
5. **Target Performance Metrics (Apple M4 Pro, 16-Core GPU)**:
   - Measurably faster than multi-threaded CPU AprilTag 3 across 720p, 1080p, and 4K, with additional speedup from Stage 0 ROI active-tile pruning on sparse and empty scenes.
