# GPU-AprilTags: Metal Kernel ABI & Buffer Binding Contract

This document is the **single source of truth** for all Metal compute kernel function names, threadgroup dimensions, indirect dispatch byte offsets, and `[[buffer(N)]]` binding indices across Stages 0–7.

All `.metal` files in `shaders/` are concatenated after `include/gpu_apriltags/gpu_types.h` (and `shaders/common_utils.metal`) into a single MSL 3.2 library compiled at runtime via `MTLDevice newLibraryWithSource:options:error:`.

### General MSL Rules (All Shader Files)
1. **Do NOT `#include "gpu_types.h"`** inside `shaders/*.metal` — the embedder/runtime prepends `include/gpu_apriltags/gpu_types.h` once at the top of the compilation unit (for standalone `/tmp` unit tests, prepend `gpu_types.h` identically).
2. Prefix all file-local helper functions with `static inline` and a stage prefix (`s0_`, `s1_`, `s2_`, `s3_`, `s4_`, `s5_`, `s6_`) to guarantee zero symbol collisions across concatenated files.
3. All kernels bind `constant GpuFrameParams& params [[buffer(0)]]` at **index 0** (bound via `setBytes`).
4. Every kernel that may be dispatched with `0` elements or padded grids **must guard out-of-bounds thread indices cleanly**.
5. Every atomic append into a bounded buffer **must check capacity** before writing and set the corresponding `GPU_APRILTAG_OVERFLOW_*` bit in `counters->overflow_flags` if exceeded.

---

## 1. `GpuIndirectArgTable` Byte Offsets

Defined in `include/gpu_apriltags/gpu_types.h` (80 bytes, 16-byte aligned slots):

| Slot Name | Field in `GpuIndirectArgTable` | Byte Offset | Meaning |
| :--- | :--- | :---: | :--- |
| `active_tiles_tg` | `indirect_args->active_tiles_tg` | **`0`** | `{active_tile_count, 1, 1}` — 1 TG per active 16×16 ROI tile |
| `edge_sort_tg` | `indirect_args->edge_sort_tg` | **`16`** | `{ceil(edge_count / 1024), 1, 1}` — 1 TG per 1024 edges (`256` threads × 4 items) |
| `clusters_tg` | `indirect_args->clusters_tg` | **`32`** | `{cluster_count, 1, 1}` — 1 TG per valid boundary cluster |
| `quads_tg` | `indirect_args->quads_tg` | **`48`** | `{candidate_quad_count, 1, 1}` — 1 TG per candidate quad |
| `nms_tg` | `indirect_args->nms_tg` | **`64`** | `{raw_detection_count > 0 ? 1 : 0, 1, 1}` — 1 TG for final NMS |

---

## 2. Pre-Stage Blit Initialization (Host Encoded in `MTLBlitCommandEncoder`)

Before opening the single `MTLComputeCommandEncoder`, the runtime executes:
1. `fillBuffer: counters` (64 B) → `0`
2. `fillBuffer: indirect_args` (80 B) → `0`
3. `fillBuffer: thresh_img` (`work_width * work_height` B) → `127` (uncertain/inactive sentinel)
4. `fillBuffer: uf_parent` (`work_width * work_height * 4` B) → `0xFF` (`GPU_APRILTAG_INVALID_PIXEL = 0xFFFFFFFFu`)

*(Note: `uf_size` and `root_to_blob` are zeroed per active pixel inside `ccl_tile_local_uf`, and Stage 3a gates neighbor reads on `thresh_img != 127`.)*

---

## 3. Stage-by-Stage Kernel Signatures & Buffer Tables

### Stage 0: Decimation & Feasible-Region / ROI Tile Prefilter (`shaders/stage0_roi.metal`)

Implements the Normalized Multi-Scale Macro Structure Tensor (`Pyr2x-Macro` / `FastFull-Macro`) from `docs/roi_preprocessing.md`, plus `TemporalTracking`, `ExternalMask`, and `Disabled` modes.

**Stage 0 Private Scratch Buffers (allocated in `GpuFrameSlot`):**
- `roi_half_gray`: `uint8_t[((work_width + 1) / 2) * ((work_height + 1) / 2)]` (2× box-downsampled grayscale for `Pyr2x-Macro` when `quad_decimate == 1.0f && work_width >= 1280 && (work_width % 4 == 0) && (work_height % 4 == 0)`)
- `roi_tensor_a`, `roi_tensor_b`: `half4[tiles_x * tiles_y]` (ping-pong unit-normalized structure tensor buffers, 8 B/tile)

**Default Fallback Rule for `GpuFrameParams` ROI Tunables:**
- If `params.roi_min_edge_energy <= 0.0f`: use `180.0f` (`Pyr2x-Macro`) / `600.0f` (`FastFull-Macro`).
- If `params.roi_min_ortho_ratio <= 0.0f`: use `0.06f`.
- Auto macro box radius: `R = clamp(work_width / 320u, 6u, 10u)` (`6` @ 720p/1080p, `10` @ 4K).

#### 0a. `decimate_and_blur` *(encoded only when `quad_decimate > 1.0f || quad_sigma > 0.0f || full_stride != full_width`)*
- **Dispatch**: Direct, `threads = (work_width, work_height, 1)`, `threadsPerThreadgroup = (16, 16, 1)`
- **Bindings**:
  - `buffer(0)`: `constant GpuFrameParams& params`
  - `buffer(1)`: `device const uint8_t* full_gray` (stride `params.full_stride`)
  - `buffer(2)`: `device uint8_t* work_gray` (tightly packed, stride `params.work_width`)

#### 0b-0. `roi_raster_mask` *(encoded for `Disabled`, `TemporalTracking`, and `ExternalMask` — zero image reads)*
- **Dispatch**: Direct, `threads = (tiles_x, tiles_y, 1)`, `threadsPerThreadgroup = (16, 16, 1)`
- **Bindings**:
  - `buffer(0)`: `constant GpuFrameParams& params`
  - `buffer(1)`: `device const GpuRoiHintRect* roi_hints`
  - `buffer(2)`: `device uint8_t* tile_mask_raw`
- **Contract**: `DISABLED (0)` writes `1`; `TEMPORAL (2)` / `EXTERNAL (3)` rasterizes `roi_hints[0..num_roi_hints-1]` into `tile_mask_raw[tid] = 1/0`.

#### 0b-1. `roi_pyr2x_downsample` *(encoded when `roi_mode == AUTO_TILE && quad_decimate == 1.0f && work_width >= 1280 && (work_width % 4 == 0) && (work_height % 4 == 0)`)*
- **Dispatch**: Direct, `threads = (work_width / 4, work_height / 4, 1)`, `threadsPerThreadgroup = (16, 16, 1)`
- **Bindings**:
  - `buffer(0)`: `constant GpuFrameParams& params`
  - `buffer(1)`: `device const uint8_t* work_gray`
  - `buffer(2)`: `device uint8_t* roi_half_gray` (`(work_width / 2) × (work_height / 2)`, tightly packed)

#### 0b-2. `roi_score_tiles_pyr2x` *(encoded in `Pyr2x-Macro` fast-path)*
- **Dispatch**: Direct, `threadgroups = (tiles_x, tiles_y, 1)`, `threadsPerThreadgroup = (8, 8, 1)` (64 threads = 2 SIMD groups)
- **Bindings**:
  - `buffer(0)`: `constant GpuFrameParams& params`
  - `buffer(1)`: `device const uint8_t* roi_half_gray`
  - `buffer(2)`: `device uint8_t* tile_mask_raw` (bit 0 = `weak`, bit 1 = `local_strong`)
  - `buffer(3)`: `device half4* roi_tensor_a`

#### 0b-3. `roi_score_tiles` *(encoded in `FastFull-Macro` AutoTile path)*
- **Dispatch**: Direct, `threadgroups = (tiles_x, tiles_y, 1)`, `threadsPerThreadgroup = (8, 8, 1)` (64 threads = 2 SIMD groups)
- **Bindings**:
  - `buffer(0)`: `constant GpuFrameParams& params`
  - `buffer(1)`: `device const uint8_t* work_gray`
  - `buffer(2)`: `device uint8_t* tile_mask_raw` (bit 0 = `weak`, bit 1 = `local_strong`)
  - `buffer(3)`: `device half4* roi_tensor_a`

#### 0b-4. `roi_tensor_pool_h` *(encoded only when `roi_mode == AUTO_TILE`)*
- **Dispatch**: Direct, `threads = (tiles_x, tiles_y, 1)`, `threadsPerThreadgroup = (16, 16, 1)`
- **Bindings**:
  - `buffer(0)`: `constant GpuFrameParams& params`
  - `buffer(1)`: `device const half4* roi_tensor_a`
  - `buffer(2)`: `device half4* roi_tensor_b`

#### 0b-5. `roi_tensor_pool_v_gate` *(encoded only when `roi_mode == AUTO_TILE`)*
- **Dispatch**: Direct, `threads = (tiles_x, tiles_y, 1)`, `threadsPerThreadgroup = (16, 16, 1)`
- **Bindings**:
  - `buffer(0)`: `constant GpuFrameParams& params`
  - `buffer(1)`: `device const half4* roi_tensor_b`
  - `buffer(2)`: `device uint8_t* tile_mask_raw` *(reads `weak`/`local_strong` bits, writes final binary `0` or `1`)*

#### 0c. `roi_dilate_and_compact`
- **Dispatch**: Direct, `threadgroups = (ceil(total_tiles / 256), 1, 1)`, `threadsPerThreadgroup = (256, 1, 1)`
- **Bindings**:
  - `buffer(0)`: `constant GpuFrameParams& params`
  - `buffer(1)`: `device const uint8_t* tile_mask_raw`
  - `buffer(2)`: `device uint8_t* tile_mask`
  - `buffer(3)`: `device GpuRoiTile* active_tile_list`
  - `buffer(4)`: `device GpuPipelineCounters* counters`
- **Contract**: Dilates `tile_mask_raw` by `params.roi_halo_tiles` (skipped when `roi_mode == DISABLED`), writes `tile_mask`, SIMD-compacts active `(tile_x, tile_y)` into `active_tile_list[]`, increments `counters->active_tile_count`, and stores `counters->total_tiles = tiles_x * tiles_y`.

#### 0d. `roi_write_indirect_args`
- **Dispatch**: Direct, `threadgroups = (1, 1, 1)`, `threadsPerThreadgroup = (1, 1, 1)`
- **Bindings**:
  - `buffer(0)`: `constant GpuFrameParams& params`
  - `buffer(1)`: `device GpuPipelineCounters* counters`
  - `buffer(2)`: `device GpuIndirectArgTable* indirect_args`
- **Contract**: Writes `indirect_args->active_tiles_tg = {counters->active_tile_count, 1, 1}`.

---

### Stage 1: Fused Adaptive Thresholding (`shaders/stage1_threshold.metal`)

#### 1. `adaptive_threshold_active_tiles`
- **Dispatch**: **Indirect** (`indirect_args`, offset **`0`** = `active_tiles_tg`), `threadsPerThreadgroup = (16, 16, 1)`
- **Bindings**:
  - `buffer(0)`: `constant GpuFrameParams& params`
  - `buffer(1)`: `device const uint8_t* work_gray`
  - `buffer(2)`: `device const GpuRoiTile* active_tile_list`
  - `buffer(3)`: `device uint8_t* thresh_img`
- **Contract**: Loads `24×24` halo into SRAM, computes `6×6` 4×4-block min/max + `3×3` neighborhood min/max, emits `0` (black), `255` (white), or `127` (uncertain) into `thresh_img`.

---

### Stage 2: Two-Level GPU Union-Find CCL & Blob Compaction (`shaders/stage2_ccl.metal`)

#### 2a. `ccl_tile_local_uf`
- **Dispatch**: **Indirect** (`indirect_args`, offset **`0`** = `active_tiles_tg`), `threadsPerThreadgroup = (16, 16, 1)`
- **Bindings**:
  - `buffer(0)`: `constant GpuFrameParams& params`
  - `buffer(1)`: `device const uint8_t* thresh_img`
  - `buffer(2)`: `device const GpuRoiTile* active_tile_list`
  - `buffer(3)`: `device uint32_t* uf_parent`
  - `buffer(4)`: `device uint32_t* uf_size`
  - `buffer(5)`: `device uint16_t* root_to_blob`
- **Contract**: Runs lock-free tile-local UF in SRAM (8-conn for `255`, 4-conn for `0`), writes global root index to `uf_parent[gidx]` (or `0xFFFFFFFFu` for `127`), and zeros `uf_size[gidx] = 0` and `root_to_blob[gidx] = 0`.

#### 2b. `ccl_seam_stitch`
- **Dispatch**: **Indirect** (`indirect_args`, offset **`0`** = `active_tiles_tg`), `threadsPerThreadgroup = (64, 1, 1)`
- **Bindings**:
  - `buffer(0)`: `constant GpuFrameParams& params`
  - `buffer(1)`: `device const uint8_t* thresh_img`
  - `buffer(2)`: `device const GpuRoiTile* active_tile_list`
  - `buffer(3)`: `device atomic_uint* uf_parent`
- **Contract**: Stitches top row (`ly == 0`) and left column (`lx == 0`) of each active tile across tile seams via lock-free atomic union (`atomic_min_explicit`), honoring 8-conn for white (`255`) and 4-conn for black (`0`).

#### 2c. `ccl_flatten_and_count`
- **Dispatch**: **Indirect** (`indirect_args`, offset **`0`** = `active_tiles_tg`), `threadsPerThreadgroup = (16, 16, 1)`
- **Bindings**:
  - `buffer(0)`: `constant GpuFrameParams& params`
  - `buffer(1)`: `device const GpuRoiTile* active_tile_list`
  - `buffer(2)`: `device uint32_t* uf_parent`
  - `buffer(3)`: `device atomic_uint* uf_size`
- **Contract**: Flattens each valid pixel `uf_parent[gidx]` to its canonical root `r` and increments `uf_size[r]` (using SIMD coalescing to avoid global atomic contention).

#### 2d. `ccl_compact_blobs`
- **Dispatch**: **Indirect** (`indirect_args`, offset **`0`** = `active_tiles_tg`), `threadsPerThreadgroup = (16, 16, 1)`
- **Bindings**:
  - `buffer(0)`: `constant GpuFrameParams& params`
  - `buffer(1)`: `device const GpuRoiTile* active_tile_list`
  - `buffer(2)`: `device const uint32_t* uf_parent`
  - `buffer(3)`: `device const uint32_t* uf_size`
  - `buffer(4)`: `device uint16_t* root_to_blob`
  - `buffer(5)`: `device GpuBlobExtent* blob_extents`
  - `buffer(6)`: `device GpuPipelineCounters* counters`
- **Contract**: For every root (`uf_parent[gidx] == gidx && uf_size[gidx] >= params.min_cluster_pixels`), SIMD-compacts dense 1-based 16-bit ID `1 .. max_blobs` into `root_to_blob[gidx]` and writes `blob_extents[id - 1]`.

---

### Stage 3: Boundary Edge Extraction, 4-Pass GPU Radix Sort & Cluster Spans (`shaders/stage3_edges_sort.metal`)

**Constants for Stage 3**:
- `S3_ITEMS_PER_THREAD = 4`
- `S3_TG_SIZE = 256`
- `S3_BLOCK_ITEMS = 1024` (`256 × 4`)
- `max_sort_blocks = ceil(max_edge_points / 1024)` (max `2048` for `max_edge_points = 2,097,152`)
- `radix_hist` buffer capacity: `256 * max_sort_blocks` `uint32_t`s (column-major: `radix_hist[digit * num_blocks + block_id]`).
- `radix_bucket_totals` buffer capacity: `256` `uint32_t`s.

#### 3a. `extract_boundary_edges`
- **Dispatch**: **Indirect** (`indirect_args`, offset **`0`** = `active_tiles_tg`), `threadsPerThreadgroup = (16, 16, 1)`
- **Bindings**:
  - `buffer(0)`: `constant GpuFrameParams& params`
  - `buffer(1)`: `device const uint8_t* thresh_img`
  - `buffer(2)`: `device const GpuRoiTile* active_tile_list`
  - `buffer(3)`: `device const uint32_t* uf_parent`
  - `buffer(4)`: `device const uint16_t* root_to_blob`
  - `buffer(5)`: `device GpuEdgePoint* edge_points`
  - `buffer(6)`: `device uint32_t* sort_keys_a`
  - `buffer(7)`: `device uint32_t* sort_vals_a`
  - `buffer(8)`: `device GpuPipelineCounters* counters`
- **Contract**: Loads `16×16` tile + 1-px halo (`18×18` SRAM); checks 4 forward neighbors `(x+1,y)`, `(x,y+1)`, `(x+1,y+1)`, `(x-1,y+1)` where `v0 + v1 == 255` and both blobs are non-zero; emits `GpuEdgePoint`, `sort_keys_a[idx] = (min(b0,b1) << 16) | max(b0,b1)`, `sort_vals_a[idx] = idx`.

#### 3b-0. `write_edge_sort_indirect_args`
- **Dispatch**: Direct, `threadgroups = (1, 1, 1)`, `threadsPerThreadgroup = (1, 1, 1)`
- **Bindings**:
  - `buffer(0)`: `constant GpuFrameParams& params`
  - `buffer(1)`: `device GpuPipelineCounters* counters`
  - `buffer(2)`: `device GpuIndirectArgTable* indirect_args`
- **Contract**: Clamps `counters->edge_point_count` to `params.max_edge_points` (setting `GPU_APRILTAG_OVERFLOW_EDGES` if clamped) and sets `indirect_args->edge_sort_tg = {(edge_count + 1023u) / 1024u, 1, 1}`.

#### 3b-1. `radix_sort_histogram` *(invoked 4 times: `pass_shift = 0, 8, 16, 24`)*
- **Dispatch**: **Indirect** (`indirect_args`, offset **`16`** = `edge_sort_tg`), `threadsPerThreadgroup = (256, 1, 1)`
- **Bindings**:
  - `buffer(0)`: `constant GpuFrameParams& params`
  - `buffer(1)`: `constant uint32_t& pass_shift` *(bound via `setBytes`)*
  - `buffer(2)`: `device const GpuPipelineCounters* counters`
  - `buffer(3)`: `device const uint32_t* keys_in` *(even passes: `sort_keys_a`, odd passes: `sort_keys_b`)*
  - `buffer(4)`: `device uint32_t* radix_hist` *(`256 * num_blocks` uint32s)*

#### 3b-2. `radix_sort_scan_buckets` *(invoked 4 times)*
- **Dispatch**: Direct, `threadgroups = (256, 1, 1)` (1 TG per 8-bit digit `d ∈ [0..255]`), `threadsPerThreadgroup = (256, 1, 1)`
- **Bindings**:
  - `buffer(0)`: `constant GpuFrameParams& params`
  - `buffer(1)`: `device const GpuPipelineCounters* counters`
  - `buffer(2)`: `device uint32_t* radix_hist` *(in-place exclusive prefix sum per digit `d` over `0..num_blocks-1`)*
  - `buffer(3)`: `device uint32_t* radix_bucket_totals` *(writes total count for digit `d`)*
- **Contract**: Immediately returns if `counters->edge_point_count == 0`.

#### 3b-3. `radix_sort_scan_totals` *(invoked 4 times)*
- **Dispatch**: Direct, `threadgroups = (1, 1, 1)`, `threadsPerThreadgroup = (256, 1, 1)`
- **Bindings**:
  - `buffer(0)`: `constant GpuFrameParams& params`
  - `buffer(1)`: `device const GpuPipelineCounters* counters`
  - `buffer(2)`: `device uint32_t* radix_bucket_totals` *(in-place exclusive prefix sum of 256 buckets)*

#### 3b-4. `radix_sort_scatter` *(invoked 4 times: `pass_shift = 0, 8, 16, 24`)*
- **Dispatch**: **Indirect** (`indirect_args`, offset **`16`** = `edge_sort_tg`), `threadsPerThreadgroup = (256, 1, 1)`
- **Bindings**:
  - `buffer(0)`: `constant GpuFrameParams& params`
  - `buffer(1)`: `constant uint32_t& pass_shift` *(bound via `setBytes`)*
  - `buffer(2)`: `device const GpuPipelineCounters* counters`
  - `buffer(3)`: `device const uint32_t* keys_in`
  - `buffer(4)`: `device const uint32_t* vals_in`
  - `buffer(5)`: `device const uint32_t* radix_hist`
  - `buffer(6)`: `device const uint32_t* radix_bucket_totals`
  - `buffer(7)`: `device uint32_t* keys_out` *(even passes: `sort_keys_b`, odd passes: `sort_keys_a`)*
  - `buffer(8)`: `device uint32_t* vals_out` *(even passes: `sort_vals_b`, odd passes: `sort_vals_a`)*
- **Contract**: After pass 3 (`pass_shift = 24`), sorted keys and values reside in `sort_keys_a` and `sort_vals_a`. `radix_hist` and `sort_keys_b` are free for Stage 3c.

#### 3c-1. `cluster_count_block_runs`
- **Dispatch**: **Indirect** (`indirect_args`, offset **`16`** = `edge_sort_tg`), `threadsPerThreadgroup = (256, 1, 1)`
- **Bindings**:
  - `buffer(0)`: `constant GpuFrameParams& params`
  - `buffer(1)`: `device const GpuPipelineCounters* counters`
  - `buffer(2)`: `device const uint32_t* sort_keys_a`
  - `buffer(3)`: `device uint32_t* block_run_counts` *(aliases `radix_hist`)*
- **Contract**: Counts run starts (`i == 0 || key[i] != key[i-1]`) in block `b`, writes `block_run_counts[b]`.

#### 3c-2. `cluster_scan_block_runs`
- **Dispatch**: Direct, `threadgroups = (1, 1, 1)`, `threadsPerThreadgroup = (256, 1, 1)`
- **Bindings**:
  - `buffer(0)`: `constant GpuFrameParams& params`
  - `buffer(1)`: `device const GpuPipelineCounters* counters`
  - `buffer(2)`: `device uint32_t* block_run_counts` *(aliases `radix_hist`; in-place exclusive prefix sum over `0..num_blocks-1`, writes `total_runs` to `block_run_counts[num_blocks]`)*

#### 3c-3. `cluster_write_run_bounds`
- **Dispatch**: **Indirect** (`indirect_args`, offset **`16`** = `edge_sort_tg`), `threadsPerThreadgroup = (256, 1, 1)`
- **Bindings**:
  - `buffer(0)`: `constant GpuFrameParams& params`
  - `buffer(1)`: `device const GpuPipelineCounters* counters`
  - `buffer(2)`: `device const uint32_t* sort_keys_a`
  - `buffer(3)`: `device const uint32_t* block_run_counts` *(aliases `radix_hist`)*
  - `buffer(4)`: `device uint32_t* run_starts` *(aliases `sort_keys_b`, capacity `max_edge_points + 1`)*
- **Contract**: Writes ordered `run_starts[run_id] = i` for every run start and `run_starts[total_runs] = edge_count`.

#### 3c-4. `cluster_filter_and_compact`
- **Dispatch**: **Indirect** (`indirect_args`, offset **`16`** = `edge_sort_tg`), `threadsPerThreadgroup = (256, 1, 1)`
- **Bindings**:
  - `buffer(0)`: `constant GpuFrameParams& params`
  - `buffer(1)`: `device const uint32_t* sort_keys_a`
  - `buffer(2)`: `device const uint32_t* block_run_counts` *(aliases `radix_hist`; `total_runs = block_run_counts[num_blocks]`)*
  - `buffer(3)`: `device const uint32_t* run_starts` *(aliases `sort_keys_b`)*
  - `buffer(4)`: `device GpuClusterSpan* cluster_spans`
  - `buffer(5)`: `device GpuPipelineCounters* counters`
- **Contract**: For each `rid < total_runs` (4 items/thread matching `edge_sort_tg`), computes `count = run_starts[rid + 1] - run_starts[rid]`; filters `params.min_cluster_pixels <= count <= params.max_cluster_pixels`; SIMD-compacts passing `GpuClusterSpan` into `cluster_spans[]` and increments `counters->cluster_count`.

#### 3c-5. `write_clusters_indirect_args`
- **Dispatch**: Direct, `threadgroups = (1, 1, 1)`, `threadsPerThreadgroup = (1, 1, 1)`
- **Bindings**:
  - `buffer(0)`: `constant GpuFrameParams& params`
  - `buffer(1)`: `device GpuPipelineCounters* counters`
  - `buffer(2)`: `device GpuIndirectArgTable* indirect_args`
- **Contract**: Clamps `counters->cluster_count` to `params.max_clusters` (setting `GPU_APRILTAG_OVERFLOW_CLUSTERS` if clamped) and sets `indirect_args->clusters_tg = {cluster_count, 1, 1}`.

---

### Stage 4: GPU Line Fitting & Quad Extraction (`shaders/stage4_quad_fit.metal`)

#### 4a. `fit_quads_per_cluster`
- **Dispatch**: **Indirect** (`indirect_args`, offset **`32`** = `clusters_tg`), `threadsPerThreadgroup = (256, 1, 1)` (1 TG per valid cluster)
- **Bindings**:
  - `buffer(0)`: `constant GpuFrameParams& params`
  - `buffer(1)`: `device const GpuClusterSpan* cluster_spans`
  - `buffer(2)`: `device const uint32_t* sort_vals_a`
  - `buffer(3)`: `device const GpuEdgePoint* edge_points`
  - `buffer(4)`: `device GpuCandidateQuad* candidate_quads`
  - `buffer(5)`: `device GpuPipelineCounters* counters`
- **Contract**: Fits 4 lines via SRAM angle sort + centroid-centered FP32 prefix moments + parallel $\binom{K}{4}$ corner selection; validates convexity, area, min side length, CCW winding, and border polarity; scales corners to full-res image coordinates (`x_full = (x_work + 0.5f) * params.quad_decimate` when `quad_decimate > 1.0f`, else `x_work`); atomically appends valid `GpuCandidateQuad` to `candidate_quads[]` and increments `counters->candidate_quad_count`.

#### 4b. `write_quads_indirect_args`
- **Dispatch**: Direct, `threadgroups = (1, 1, 1)`, `threadsPerThreadgroup = (1, 1, 1)`
- **Bindings**:
  - `buffer(0)`: `constant GpuFrameParams& params`
  - `buffer(1)`: `device GpuPipelineCounters* counters`
  - `buffer(2)`: `device GpuIndirectArgTable* indirect_args`
- **Contract**: Clamps `counters->candidate_quad_count` to `params.max_quads` (setting `GPU_APRILTAG_OVERFLOW_QUADS` if clamped) and sets `indirect_args->quads_tg = {quad_count, 1, 1}`.

---

### Stage 5: Full-Resolution Subpixel Edge Refinement (`shaders/stage5_refine_edges.metal`)

#### 5. `refine_quad_edges` *(encoded only when `params.refine_edges != 0`)*
- **Dispatch**: **Indirect** (`indirect_args`, offset **`48`** = `quads_tg`), `threadsPerThreadgroup = (128, 1, 1)` (4 SIMD groups, 1 per quad edge)
- **Bindings**:
  - `buffer(0)`: `constant GpuFrameParams& params`
  - `buffer(1)`: `device const uint8_t* full_gray` (stride `params.full_stride`)
  - `buffer(2)`: `device GpuCandidateQuad* candidate_quads` (updated in-place)
  - `buffer(3)`: `device const GpuPipelineCounters* counters` (bounds check: `if (tg_id >= counters->candidate_quad_count) return;`)
- **Contract**: Refines each edge via bilinear normal gradient sampling on `full_gray` (`nx = p[b].y - p[a].y`, `ny = -(p[b].x - p[a].x)`, negated if `reversed_border`), refits 4 lines via centered weighted least squares, re-intersects corners, guards against divergence, updates `candidate_quads[tg_id].corners` and sets `GPU_APRILTAG_FLAG_REFINED`.

---

### Stage 6 & 7: Homography, Gray-Model Bit Decoding, Hamming Search & NMS (`shaders/stage6_decode_nms.metal`)

#### 6a. `decode_candidate_quads`
- **Dispatch**: **Indirect** (`indirect_args`, offset **`48`** = `quads_tg`), `threadsPerThreadgroup = (64, 1, 1)` (2 SIMD groups per candidate quad)
- **Bindings**:
  - `buffer(0)`: `constant GpuFrameParams& params`
  - `buffer(1)`: `device const uint8_t* full_gray` (stride `params.full_stride`)
  - `buffer(2)`: `device const GpuCandidateQuad* candidate_quads`
  - `buffer(3)`: `device const GpuTagFamilyDesc* family_descs`
  - `buffer(4)`: `device const uint64_t* family_codes`
  - `buffer(5)`: `device GpuTagDetection* detections`
  - `buffer(6)`: `device GpuPipelineCounters* counters`
- **Contract**: Computes `quad->H` mapping `(-1,-1),(1,-1),(1,1),(-1,1)` → `candidate_quads[tg_id].corners[0..3]`, fits linear `white_model`/`black_model` illumination planes, samples all `family.nbits` payload bits using exact border-relative official coordinates (`u = (2*(bit_x + 0.5) - width_at_border) / width_at_border`, `v = (2*(bit_y + 0.5) - width_at_border) / width_at_border`), runs 64-thread parallel `popcount(uint64_t)` Hamming search across all 4 rotations via `rot90_perm[]` (matching `apriltag.c::rotate90`), computes `det.H = quad.H * R(rot * pi/2)`, `det.center = project(det.H, 0, 0)`, and canonical CCW `det.corners = {H(-1,+1), H(+1,+1), H(+1,-1), H(-1,-1)}`, then atomically appends to `detections[]` and increments `counters->raw_detection_count`.

#### 6b. `write_nms_indirect_args`
- **Dispatch**: Direct, `threadgroups = (1, 1, 1)`, `threadsPerThreadgroup = (1, 1, 1)`
- **Bindings**:
  - `buffer(0)`: `constant GpuFrameParams& params`
  - `buffer(1)`: `device GpuPipelineCounters* counters`
  - `buffer(2)`: `device GpuIndirectArgTable* indirect_args`
- **Contract**: Clamps `counters->raw_detection_count` to `params.max_detections` (setting `GPU_APRILTAG_OVERFLOW_DETECTIONS` if clamped) and sets `indirect_args->nms_tg = {counters->raw_detection_count > 0 ? 1u : 0u, 1, 1}`.

#### 7. `nms_deduplicate_detections`
- **Dispatch**: **Indirect** (`indirect_args`, offset **`64`** = `nms_tg`), `threadsPerThreadgroup = (64, 1, 1)` (1 TG)
- **Bindings**:
  - `buffer(0)`: `constant GpuFrameParams& params`
  - `buffer(1)`: `device GpuTagDetection* detections`
  - `buffer(2)`: `device GpuPipelineCounters* counters`
- **Contract**: Suppresses duplicate overlapping detections (preferring smaller `hamming`, then higher `decision_margin`), compacts survivors to `detections[0 .. final_count - 1]` with `valid = 1`, and writes `counters->final_detection_count = final_count`.

---

## 4. Coordinate & Polarity Conventions (Cross-Stage Alignment)

1. **Working vs. Full-Res Coordinates** *(aligned with `apriltag_quad_thresh.c` L630, `apriltag.c` L1143, `tests/scene_generator.cpp` L395)*:
   - Pixel `(x, y)` occupies `[x, x+1] × [y, y+1]` (center at `(x + 0.5, y + 0.5)`).
   - Stage 3a emits doubled working coordinates `(x2, y2) = (2*x + dx, 2*y + dy)`.
   - Stage 4 converts `(x2, y2)` to working coordinates `x_work = x2 * 0.5f + 0.5f`, `y_work = y2 * 0.5f + 0.5f`, and scales to full-res image coordinates via:
     - `x_full = x_work * params.quad_decimate`
     - `y_full = y_work * params.quad_decimate`
     *(Applies uniformly for both `quad_decimate == 1.0f` and `quad_decimate > 1.0f`, matching `refine_edges` pixel-center sampling.)*
2. **Corner Winding (`GpuCandidateQuad::corners` vs `GpuTagDetection::corners`)** *(verified against `third_party/apriltag/apriltag.c`)*:
   - **Stage 4 → Stage 5 → Stage 6 (`GpuCandidateQuad::corners[0..3]`)**: Matches official `fit_quad` — **positive signed cross product in y-down image coords** (`(p1.x - p0.x)*(p2.y - p0.y) - (p1.y - p0.y)*(p2.x - p0.x) > 0`, i.e. `TL -> TR -> BR -> BL`).
     - Stage 5 outward normal per edge `(a -> b)`: `nx = p[b].y - p[a].y`, `ny = -(p[b].x - p[a].x)` (negated when `reversed_border != 0`).
     - Stage 6 `quad->H` maps ideal corners `(-1, -1) -> p[0]`, `(1, -1) -> p[1]`, `(1, 1) -> p[2]`, `(-1, 1) -> p[3]`.
   - **Stage 6 → Stage 7 → Output (`GpuTagDetection::corners[0..3]`)**: Matches official `apriltag_detection_t::p[4][2]`:
     - `R(theta)` with `theta = rotation * pi / 2`: `[[c, -s, 0], [s, c, 0], [0, 0, 1]]`, `det.H = quad.H * R`.
     - `det.center = project(det.H, 0, 0)`.
     - `det.corners[0] = project(det.H, -1, +1)` (bottom-left), `det.corners[1] = project(det.H, +1, +1)` (bottom-right), `det.corners[2] = project(det.H, +1, -1)` (top-right), `det.corners[3] = project(det.H, -1, -1)` (top-left) — visually counter-clockwise.
3. **Bit Coordinates & `rot90_perm` (`GpuTagFamilyDesc`)** *(verified against `third_party/apriltag/apriltag.c`)*:
   - `bit_x[i]` and `bit_y[i]` hold the **exact official border-relative coordinates** from `apriltag_family_t` (e.g., `1..6` for `tag36h11`, `-2..6` for `tagStandard41h12`).
   - Canonical projection coordinate for bit `i`:
     - `tagx = (2.0f * (float(bit_x[i]) + 0.5f) - float(width_at_border)) / float(width_at_border)`
     - `tagy = (2.0f * (float(bit_y[i]) + 0.5f) - float(width_at_border)) / float(width_at_border)`
   - Sharpening grid index: `min_coord = (int(width_at_border) - int(total_width)) / 2`; cell `(bit_x[i] - min_coord, bit_y[i] - min_coord)` in `[0, total_width - 1]^2`.
   - Codeword bit packing: `i = 0` is **MSB** (`bit_pos = nbits - 1`), `i = nbits - 1` is **LSB** (`bit_pos = 0`).
   - `rot90_perm[i]` definition (exact match to `apriltag.c::rotate90(w, nbits)`): **`new_bit[i] = old_bit[rot90_perm[i]]`**, i.e., if `p = (nbits % 4 == 1) ? nbits - 1 : nbits`, then `rot90_perm[i] = (i < p) ? (i + p / 4) % p : i`.
4. **Buffer Sizing Guarantee**:
   - `sort_keys_b` is allocated with `max_edge_points + 1` elements so `run_starts[total_runs] = edge_count` is always strictly in bounds even when `total_runs == max_edge_points`.
   - `radix_hist` is allocated with `256 * max_sort_blocks + 1` elements so `block_run_counts[num_blocks]` is always strictly in bounds even when `num_blocks == max_sort_blocks`.
