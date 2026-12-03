#!/usr/bin/env python3
"""Render the stage-by-stage pipeline video (GIF + MP4) from a stage dump.

    make -C benchmarks build/stage_dump
    mkdir -p benchmarks/build/stage_dump_out
    benchmarks/build/stage_dump benchmarks/build/stage_dump_out
    python3 scripts/render_pipeline_video.py benchmarks/build/stage_dump_out docs/media [--stills]

Needs Pillow and NumPy; the MP4 additionally needs imageio-ffmpeg (or ffmpeg on
PATH) and is skipped without it. Every image shown is a real intermediate buffer
of the Metal pipeline and every number comes from stages.json.
"""

import json
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 720
SURFACE = (25, 25, 25)
PANEL = (16, 16, 16)
TEXT = (239, 239, 239)
TEXT_2 = (156, 156, 156)
GRID = (56, 56, 56)
CPU = (231, 102, 36)   # orange: official AprilTag 3 on the CPU
GPU = (51, 140, 237)   # blue: gpu-apriltags on Metal
NAPA = (0, 168, 136)   # aqua: NAPA (CPU), summary only

IMG_X, IMG_Y, IMG_W, IMG_H = 40, 104, 768, 432
COL_X, COL_W = 848, 392
TOTAL_Y = 572

FONT = "/System/Library/Fonts/HelveticaNeue.ttc"


def font(size, bold=False):
    try:
        return ImageFont.truetype(FONT, size, index=1 if bold else 0)
    except OSError:
        return ImageFont.load_default()


def fmt_ms(v):
    return f"{v:.2f} ms" if v < 10 else f"{v:.1f} ms"


def load(dump):
    meta = json.loads((dump / "stages.json").read_text())
    w, h = meta["width"], meta["height"]
    ww, wh = meta["work_width"], meta["work_height"]
    if (ww, wh) != (w, h):
        sys.exit("render_pipeline_video.py expects a full-resolution (quad_decimate = 1) dump")
    raw = (dump / "frame.pgm").read_bytes()
    gray = np.frombuffer(raw[-w * h:], dtype=np.uint8).reshape(h, w)
    tiles = np.fromfile(dump / "tile_mask.bin", dtype=np.uint8).reshape(meta["tiles_y"], meta["tiles_x"])
    thresh = np.fromfile(dump / "threshold.bin", dtype=np.uint8).reshape(wh, ww)
    labels = np.fromfile(dump / "labels.bin", dtype=np.uint32).reshape(wh, ww)
    edges = np.fromfile(dump / "edges.bin", dtype=np.float32).reshape(-1, 2)
    quads = np.fromfile(dump / "quads.bin", dtype=np.float32).reshape(-1, 4, 2)
    return meta, gray, tiles, thresh, labels, edges, quads


def to_panel(rgb):
    return Image.fromarray(rgb).resize((IMG_W, IMG_H), Image.LANCZOS)


def stage_images(meta, gray, tiles, thresh, labels, edges, quads):
    """One panel-sized RGB image per stage, built from the dumped GPU buffers."""
    h, w = gray.shape
    ts = meta["tile_size"]
    active = np.kron(tiles > 0, np.ones((ts, ts), dtype=bool))[:h, :w]
    g3 = np.repeat(gray[:, :, None], 3, axis=2)
    dim = (g3 * 0.22).astype(np.uint8)
    sx, sy = IMG_W / w, IMG_H / h

    out = {}
    out["input"] = to_panel(g3)

    # Stage 0: tiles the ROI filter kept stay lit, rejected tiles go dark.
    out["roi"] = to_panel(np.where(active[:, :, None], g3, dim))

    # Stage 1: binarised image; skipped pixels (127) stay at the panel colour.
    t3 = np.empty((h, w, 3), dtype=np.uint8)
    t3[:] = PANEL
    t3[thresh == 255] = (235, 235, 235)
    t3[thresh == 0] = (70, 70, 70)
    out["threshold"] = to_panel(t3)

    # Stage 2: one colour per connected component (hash of its root index).
    valid = labels != 0xFFFFFFFF
    hashed = (labels.astype(np.uint64) * np.uint64(2654435761)) & np.uint64(0xFFFFFFFF)
    lab = np.empty((h, w, 3), dtype=np.uint8)
    lab[..., 0] = 70 + ((hashed >> np.uint64(8)) & np.uint64(0xFF)).astype(np.uint8) % 170
    lab[..., 1] = 70 + ((hashed >> np.uint64(16)) & np.uint64(0xFF)).astype(np.uint8) % 170
    lab[..., 2] = 70 + ((hashed >> np.uint64(24)) & np.uint64(0xFF)).astype(np.uint8) % 170
    lab[~valid] = PANEL
    out["ccl"] = to_panel(lab)

    # Stage 3: boundary edge points over the dimmed frame.
    e3 = dim.copy()
    ex = np.clip(edges[:, 0].astype(np.int32), 0, w - 1)
    ey = np.clip(edges[:, 1].astype(np.int32), 0, h - 1)
    for dy in (0, 1):
        for dx in (0, 1):
            e3[np.clip(ey + dy, 0, h - 1), np.clip(ex + dx, 0, w - 1)] = (255, 214, 102)
    out["edges"] = to_panel(e3)

    # Stage 4: every candidate quad.
    q_img = to_panel(dim)
    d = ImageDraw.Draw(q_img)
    for q in quads:
        pts = [(float(x) * sx, float(y) * sy) for x, y in q]
        d.line(pts + [pts[0]], fill=(255, 214, 102), width=1)
    out["quads"] = q_img

    # Stages 5-7: decoded tags on the original frame.
    f_img = to_panel(g3)
    d = ImageDraw.Draw(f_img)
    for det in meta["detections"]:
        pts = [(x * sx, y * sy) for x, y in det["corners"]]
        d.line(pts + [pts[0]], fill=(80, 220, 120), width=3)
        top = min(pts, key=lambda p: p[1])
        label = f"id {det['id']}"
        f = font(18, bold=True)
        tw = d.textlength(label, font=f)
        bx, by = top[0] - tw / 2 - 6, top[1] - 34
        d.rounded_rectangle([bx, by, bx + tw + 12, by + 26], radius=4, fill=(16, 16, 16))
        d.text((bx + 6, by + 3), label, font=f, fill=TEXT)
    out["final"] = f_img
    return out


def build_stages(meta):
    c8 = meta["cpu_8t"]["stages"]
    g = meta["gpu"]["profiled_stages"]
    n = meta["counters"]
    skipped = 100.0 * (1.0 - n["active_tiles"] / n["total_tiles"])
    return [
        dict(key="input", title="Input frame", cpu=None, gpu=None,
             text=f"A {meta['width']}×{meta['height']} grayscale frame with "
                  f"{meta['ground_truth_tags']} tags over a cluttered background. "
                  "The frame already sits in unified memory, so the GPU reads it "
                  "with no upload copy."),
        dict(key="roi", title="Stage 0 · Skip tiles that cannot hold a tag", cpu=0.0, gpu=g["roi_prefilter"],
             text=f"A gradient-structure score per 16×16 tile rejects {skipped:.0f}% of the "
                  f"frame ({n['total_tiles'] - n['active_tiles']:,} of {n['total_tiles']:,} tiles). "
                  "Every later stage is dispatched only over the lit tiles. "
                  "The CPU library has no such step and processes every pixel."),
        dict(key="threshold", title="Stage 1 · Adaptive threshold", cpu=c8["threshold"], gpu=g["threshold"],
             text="Each kept tile is binarised by one GPU thread group against its local "
                  "min/max. Dark areas here are the tiles and low-contrast pixels that "
                  "were never touched."),
        dict(key="ccl", title="Stage 2 · Connected components", cpu=c8["unionfind"], gpu=g["ccl"],
             text=f"Union-find runs inside each tile in parallel, then tile seams are "
                  f"stitched with atomic operations: {n['blobs']:,} blobs, one colour each."),
        dict(key="edges", title="Stage 3 · Boundary points and clustering", cpu=c8["make clusters"],
             gpu=g["edges_sort"],
             text=f"{n['edge_points']:,} black/white boundary points are extracted and grouped "
                  f"into {n['clusters']:,} clusters by a GPU radix sort, replacing the CPU's "
                  "hash table."),
        dict(key="quads", title="Stage 4 · Fit quads", cpu=c8["fit quads to clusters"] + c8.get("quads", 0.0),
             gpu=g["quad_fit"],
             text=f"All clusters are line-fitted at once, one thread group per cluster, "
                  f"leaving {n['candidate_quads']} candidate quads."),
        dict(key="final", title="Stages 5–7 · Refine edges, decode, deduplicate",
             cpu=c8["decode+refinement"] + c8.get("reconcile", 0.0),
             gpu=g["refine_edges"] + g["decode_nms"],
             text=f"Every candidate is refined to sub-pixel edges and decoded in parallel; "
                  f"{n['detections']} tags survive. Only these few results are read back "
                  "by the CPU."),
    ]


def draw_bar(d, x, y, length, height, color):
    if length <= 0:
        return
    length = max(length, 3)
    d.rounded_rectangle([x, y, x + length, y + height], radius=min(4, length / 2), fill=color)


def draw_frame(meta, stages, images, idx, t, summary=False):
    """Frame for stage idx; t in [0, 1] animates the transition into it."""
    img = Image.new("RGB", (W, H), SURFACE)
    d = ImageDraw.Draw(img)
    st = stages[idx]

    d.text((40, 24), f"gpu-apriltags vs CPU AprilTag 3  ·  {meta['width']}×{meta['height']}, "
                     f"{meta['ground_truth_tags']} tags  ·  Apple M4 Pro", font=font(15), fill=TEXT_2)
    title = "End to end, same frame" if summary else st["title"]
    d.text((40, 50), title, font=font(30, bold=True), fill=TEXT)

    # Stage image, cross-faded from the previous stage.
    cur = images[st["key"]]
    if idx > 0 and t < 1.0 and not summary:
        cur = Image.blend(images[stages[idx - 1]["key"]], cur, t)
    img.paste(cur, (IMG_X, IMG_Y))
    d.rectangle([IMG_X - 1, IMG_Y - 1, IMG_X + IMG_W, IMG_Y + IMG_H], outline=GRID)

    if summary:
        draw_summary(d, meta, t)
        return img

    # Right column: what this stage does, and its CPU vs GPU time.
    y = IMG_Y
    for line in textwrap.wrap(st["text"], width=44):
        d.text((COL_X, y), line, font=font(17), fill=TEXT)
        y += 25
    y = max(y + 22, IMG_Y + 232)
    if st["gpu"] is not None:
        d.text((COL_X, y), "This stage", font=font(15, bold=True), fill=TEXT_2)
        y += 30
        scale = (COL_W - 150) / max(st["cpu"], st["gpu"])
        for name, value, color in (("CPU", st["cpu"], CPU), ("GPU", st["gpu"], GPU)):
            d.text((COL_X, y + 3), name, font=font(16, bold=True), fill=TEXT)
            length = value * scale * t
            draw_bar(d, COL_X + 48, y, length, 24, color)
            label = fmt_ms(value) if value > 0 else "no equivalent step"
            d.text((COL_X + 48 + max(length, 0) + 8, y + 3), label, font=font(16), fill=TEXT)
            y += 38
        if st["cpu"] > 0:
            d.text((COL_X, y + 8), f"{st['cpu'] / st['gpu']:.0f}× faster", font=font(34, bold=True), fill=TEXT)
            d.text((COL_X, y + 52), "on the GPU than 8 CPU threads", font=font(15), fill=TEXT_2)

    # Running total across the stages shown so far.
    d.line([40, TOTAL_Y - 16, W - 40, TOTAL_Y - 16], fill=GRID)
    d.text((40, TOTAL_Y), "Running total", font=font(15, bold=True), fill=TEXT_2)
    cpu_total = sum(s["cpu"] for s in stages if s["cpu"] is not None)
    x0, track = 200, W - 40 - 200 - 110
    scale = track / cpu_total
    for row, (name, sub, key, color) in enumerate((
            ("CPU", "AprilTag 3, 8 threads", "cpu", CPU),
            ("GPU", "gpu-apriltags, Metal", "gpu", GPU))):
        ry = TOTAL_Y + 30 + row * 46
        d.text((40, ry - 2), name, font=font(16, bold=True), fill=TEXT)
        d.text((40, ry + 18), sub, font=font(12), fill=TEXT_2)
        x, total = float(x0), 0.0
        for j, s in enumerate(stages[: idx + 1]):
            if s[key] is None or s[key] <= 0:
                continue
            frac = t if j == idx else 1.0
            seg = s[key] * scale * frac
            total += s[key] * frac
            if seg >= 3:  # 2 px surface gap between stage segments
                draw_bar(d, x, ry + 2, seg - 2, 24, color)
            else:
                d.rectangle([x, ry + 2, x + max(seg, 1), ry + 26], fill=color)
            x += seg
        d.text((x + 10, ry + 5), fmt_ms(total), font=font(16), fill=TEXT)
    d.text((40, H - 26), "Medians on one frame. GPU per-stage times use one command buffer per stage "
                         "(profiling mode); CPU stages are the library's own time profile.",
           font=font(12), fill=TEXT_2)
    return img


def draw_summary(d, meta, t):
    g = meta["gpu"]
    rows = [
        ("AprilTag 3 on CPU, 8 threads", meta["cpu_8t"]["total_ms"], CPU),
        ("gpu-apriltags, ROI filter off", g["wall_roi_off_ms"], GPU),
        ("gpu-apriltags, ROI filter on", g["wall_ms"], GPU),
    ]
    if meta.get("napa_1t_ms", 0) > 0:
        rows.append(("NAPA on CPU, 1 thread", meta["napa_1t_ms"], NAPA))
    y = IMG_Y
    d.text((COL_X, y), "Wall-clock time per frame", font=font(15, bold=True), fill=TEXT_2)
    y += 34
    scale = (COL_W - 90) / max(v for _, v, _ in rows)
    for name, value, color in rows:
        d.text((COL_X, y), name, font=font(16), fill=TEXT)
        length = value * scale * t
        draw_bar(d, COL_X, y + 24, length, 20, color)
        d.text((COL_X + max(length, 3) + 8, y + 25), fmt_ms(value), font=font(16, bold=True), fill=TEXT)
        y += 62
    cpu8, cpu1 = meta["cpu_8t"]["total_ms"], meta["cpu_1t"]["total_ms"]
    lines = [
        f"gpu-apriltags is {cpu8 / g['wall_ms']:.0f}× faster than AprilTag 3 on 8 CPU threads "
        f"({cpu1 / g['wall_ms']:.0f}× faster than on 1 thread, {fmt_ms(cpu1)}).",
        f"Skipping empty tiles alone is worth {g['wall_roi_off_ms'] / g['wall_ms']:.1f}×.",
    ]
    if meta.get("napa_1t_ms", 0) > 0:
        lines.append(
            f"NAPA, a sparse-sampling CPU detector, is still {g['wall_ms'] / meta['napa_1t_ms']:.1f}× "
            "faster than this GPU pipeline on this frame.")
    ty = TOTAL_Y - 4
    d.line([40, TOTAL_Y - 16, W - 40, TOTAL_Y - 16], fill=GRID)
    for line in lines:
        d.text((40, ty), line, font=font(19), fill=TEXT)
        ty += 32
    d.text((40, H - 26), "Medians over repeated runs of one synthetic 1080p frame; every detector finds all "
                         "the tags. Full tables: benchmarks/napa_comparison_results.md",
           font=font(12), fill=TEXT_2)


def ease(x):
    return 1.0 - (1.0 - x) ** 3


def sequence(meta, stages, images, fade_frames):
    """Yields (image, is_hold) for every animation step."""
    for idx in range(len(stages)):
        for k in range(1, fade_frames + 1):
            yield draw_frame(meta, stages, images, idx, ease(k / fade_frames)), k == fade_frames
    last = len(stages) - 1
    for k in range(1, fade_frames + 1):
        yield draw_frame(meta, stages, images, last, ease(k / fade_frames), summary=True), k == fade_frames


def find_ffmpeg():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return shutil.which("ffmpeg")


def main():
    stills = "--stills" in sys.argv
    if stills:
        sys.argv.remove("--stills")
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    dump, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    data = load(dump)
    meta = data[0]
    images = stage_images(*data)
    stages = build_stages(meta)

    # GIF: few transition frames, long hold on each finished stage.
    hold_ms, final_hold_ms, step_ms = 3200, 7000, 70
    frames, durations = [], []
    seq = list(sequence(meta, stages, images, fade_frames=6))
    for i, (im, hold) in enumerate(seq):
        frames.append(im.resize((960, 540), Image.LANCZOS).quantize(colors=128, dither=Image.Dither.NONE))
        durations.append((final_hold_ms if i == len(seq) - 1 else hold_ms) if hold else step_ms)
    gif = out_dir / "pipeline_stages.gif"
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    print(f"wrote {gif} ({gif.stat().st_size / 1e6:.1f} MB, {len(frames)} frames)")

    # Stills of each finished stage, for checking the layout.
    if stills:
        for i, (im, hold) in enumerate(s for s in seq if s[1]):
            im.save(out_dir / f"pipeline_stage_{i}.png")

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        print("ffmpeg not found: skipping the MP4")
        return
    fps = 30
    mp4 = out_dir / "pipeline_stages.mp4"
    proc = subprocess.Popen(
        [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
         "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
         "-movflags", "+faststart", str(mp4)],
        stdin=subprocess.PIPE)
    seq30 = list(sequence(meta, stages, images, fade_frames=18))
    for i, (im, hold) in enumerate(seq30):
        raw = im.tobytes()
        repeat = 1
        if hold:
            repeat = int(fps * (final_hold_ms if i == len(seq30) - 1 else hold_ms) / 1000)
        for _ in range(repeat):
            proc.stdin.write(raw)
    proc.stdin.close()
    if proc.wait() != 0:
        sys.exit("ffmpeg failed")
    print(f"wrote {mp4} ({mp4.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
