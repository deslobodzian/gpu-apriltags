#!/usr/bin/env python3
"""Download zwatx/napa-apriltag-benchmark from Hugging Face into a git-ignored directory.

Dataset: https://huggingface.co/datasets/zwatx/napa-apriltag-benchmark (GPL-3.0-only)
Copyright (c) 2026 Zachary Wilson. Fetched on demand into benchmarks/build/napa_benchmark
and never committed to or distributed with this repository.

Supports HF_TOKEN / HUGGING_FACE_HUB_TOKEN for higher Hugging Face Hub rate limits, and
automatically handles unauthenticated resolver rate limits (3,000 req / 300 s) via
coordinated Retry-After / RateLimit backoff.

Usage:
  ./scripts/fetch_napa_benchmark.sh [--dest DIR] [--revision REV] [--splits main,stress,range]
                                    [--jobs 16] [--max-frames N] [--skip-hash-check]
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
import urllib.error
import urllib.request

REPO_ID = "zwatx/napa-apriltag-benchmark"
DEFAULT_REVISION = os.environ.get("NAPA_BENCHMARK_REV", "v1.1.0")
DEFAULT_DEST = "benchmarks/build/napa_benchmark"
VALID_SPLITS = ("main", "stress", "range")
TOP_LEVEL_FILES = (
    "LICENSE",
    "NOTICE",
    "THIRD_PARTY_NOTICES",
    "README.md",
    "manifest.json",
    "results/2026-10-30_cpu_full_corpus/analysis.json",
)


class RateLimiter:
    """Coordinates HTTP 429 cooldown across download worker threads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._resume_at = 0.0
        self._last_logged_until = 0.0

    def wait_if_paused(self, stop_event: threading.Event) -> None:
        while not stop_event.is_set():
            with self._lock:
                remaining = self._resume_at - time.monotonic()
            if remaining <= 0.0:
                return
            stop_event.wait(min(remaining, 1.0))

    def backoff(self, wait_seconds: float, reason: str) -> None:
        wait_seconds = max(1.0, min(wait_seconds, 320.0))
        target = time.monotonic() + wait_seconds
        should_log = False
        with self._lock:
            if target > self._resume_at + 0.5:
                self._resume_at = target
            if self._resume_at > self._last_logged_until + 1.0:
                self._last_logged_until = self._resume_at
                should_log = True
        if should_log:
            print(
                f"  [rate-limit] {reason}; pausing workers for {wait_seconds:.0f}s "
                "(set HF_TOKEN to avoid unauthenticated HF rate limits)...",
                flush=True,
            )


def parse_retry_after(headers: object) -> float:
    """Extract wait duration from HTTP 429 Retry-After or RateLimit headers."""
    if headers is None:
        return 30.0
    ra = headers.get("Retry-After") if hasattr(headers, "get") else None
    if ra:
        try:
            return float(ra) + 1.0
        except ValueError:
            pass
    rl = headers.get("RateLimit") if hasattr(headers, "get") else None
    if rl:
        m = re.search(r"t=(\d+)", str(rl))
        if m:
            return float(int(m.group(1))) + 2.0
    return 60.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def hf_resolve_url(revision: str, rel_path: str) -> str:
    return f"https://huggingface.co/datasets/{REPO_ID}/resolve/{revision}/{rel_path}"


def download_file(
    revision: str,
    rel_path: str,
    dest_path: Path,
    limiter: RateLimiter,
    stop_event: threading.Event,
    hf_token: str | None = None,
    expected_sha256: str | None = None,
    skip_hash_check: bool = False,
    retries: int = 5,
    max_rate_limit_waits: int = 8,
) -> tuple[str, str]:
    """Download one file atomically with SHA-256 verification.

    Returns (rel_path, status) where status is 'cached' or 'downloaded'.
    """
    if stop_event.is_set():
        raise RuntimeError("cancelled")

    if dest_path.exists() and dest_path.stat().st_size > 0:
        if skip_hash_check or not expected_sha256:
            return rel_path, "cached"
        if sha256_file(dest_path) == expected_sha256:
            return rel_path, "cached"

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    url = hf_resolve_url(revision, rel_path)
    tmp_path = dest_path.with_name(f".{dest_path.name}.tmp.{os.getpid()}.{threading.get_ident()}")

    headers = {"User-Agent": "gpu-apriltags-napa-benchmark-fetcher/1.0"}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"

    last_err: Exception | None = None
    attempt = 0
    rl_waits = 0
    while attempt < retries and not stop_event.is_set():
        limiter.wait_if_paused(stop_event)
        if stop_event.is_set():
            break
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                h = hashlib.sha256()
                with tmp_path.open("wb") as out:
                    while True:
                        chunk = resp.read(1 << 18)
                        if not chunk:
                            break
                        out.write(chunk)
                        h.update(chunk)
            got_sha = h.hexdigest()
            if expected_sha256 and got_sha != expected_sha256:
                raise ValueError(
                    f"SHA-256 mismatch for {rel_path}: expected {expected_sha256}, got {got_sha}"
                )
            os.replace(tmp_path, dest_path)
            return rel_path, "downloaded"
        except urllib.error.HTTPError as exc:
            last_err = exc
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            if exc.code == 429 and rl_waits < max_rate_limit_waits:
                rl_waits += 1
                wait_s = parse_retry_after(exc.headers)
                limiter.backoff(wait_s, "HTTP 429 from Hugging Face Hub")
                continue
            attempt += 1
            if attempt < retries:
                stop_event.wait(min(15.0, 0.5 * (2**attempt)))
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            last_err = exc
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            attempt += 1
            if attempt < retries:
                stop_event.wait(min(15.0, 0.5 * (2**attempt)))

    raise RuntimeError(f"Failed to download {rel_path}: {last_err}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch zwatx/napa-apriltag-benchmark into a git-ignored directory."
    )
    parser.add_argument(
        "--dest",
        default=DEFAULT_DEST,
        help=f"Destination directory (default: {DEFAULT_DEST})",
    )
    parser.add_argument(
        "--revision",
        default=DEFAULT_REVISION,
        help=f"Hugging Face dataset revision/tag (default: {DEFAULT_REVISION})",
    )
    parser.add_argument(
        "--splits",
        default="main,stress,range",
        help="Comma-separated evaluation groups to fetch: main,stress,range (default: all)",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=16,
        help="Number of parallel download workers (default: 16)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Optional cap on PNG frames downloaded per split (0 = all frames; for smoke tests)",
    )
    parser.add_argument(
        "--skip-hash-check",
        action="store_true",
        help="Skip SHA-256 verification on already-existing local files for faster resume",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    for s in splits:
        if s not in VALID_SPLITS:
            print(
                f"Error: invalid split '{s}'. Valid splits: {', '.join(VALID_SPLITS)}",
                file=sys.stderr,
            )
            return 2

    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    jobs = max(1, args.jobs)
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    limiter = RateLimiter()
    stop_event = threading.Event()

    print(
        f"Fetching {REPO_ID} @ {args.revision} (splits: {', '.join(splits)}) into {dest} ...",
        flush=True,
    )

    # 1. Fetch license/notice/manifest metadata first.
    manifest_hashes: dict[str, str] = {}
    for rel in TOP_LEVEL_FILES:
        _, status = download_file(
            args.revision,
            rel,
            dest / rel,
            limiter=limiter,
            stop_event=stop_event,
            hf_token=hf_token,
            expected_sha256=manifest_hashes.get(rel),
            skip_hash_check=args.skip_hash_check,
        )
        if rel == "manifest.json":
            try:
                manifest = json.loads((dest / rel).read_text(encoding="utf-8"))
                manifest_hashes = manifest.get("files_sha256", {})
            except Exception as exc:
                print(f"Warning: could not parse manifest.json: {exc}", file=sys.stderr)
        print(f"  [{status}] {rel}", flush=True)

    # 2. For each split, fetch metadata.jsonl and then fetch all referenced PNGs in parallel.
    total_downloaded = 0
    total_cached = 0
    t_start = time.monotonic()

    for split in splits:
        meta_rel = f"data/{split}/metadata.jsonl"
        meta_path = dest / meta_rel
        _, status = download_file(
            args.revision,
            meta_rel,
            meta_path,
            limiter=limiter,
            stop_event=stop_event,
            hf_token=hf_token,
            expected_sha256=manifest_hashes.get(meta_rel),
            skip_hash_check=args.skip_hash_check,
        )
        print(f"  [{status}] {meta_rel}", flush=True)

        tasks: list[tuple[str, Path, str | None]] = []
        with meta_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                file_name = rec["file_name"]
                png_rel = f"data/{split}/{file_name}"
                png_sha = rec.get("png_sha256") or manifest_hashes.get(png_rel)
                tasks.append((png_rel, dest / png_rel, png_sha))
                if args.max_frames > 0 and len(tasks) >= args.max_frames:
                    break

        split_downloaded = 0
        split_cached = 0
        done = 0
        n_tasks = len(tasks)
        t_split = time.monotonic()

        pool = ThreadPoolExecutor(max_workers=jobs)
        try:
            futs = [
                pool.submit(
                    download_file,
                    args.revision,
                    rel,
                    path,
                    limiter,
                    stop_event,
                    hf_token,
                    sha,
                    args.skip_hash_check,
                )
                for rel, path, sha in tasks
            ]
            for fut in as_completed(futs):
                _, st = fut.result()
                done += 1
                if st == "downloaded":
                    split_downloaded += 1
                else:
                    split_cached += 1
                if done == n_tasks or done % 200 == 0:
                    elapsed = time.monotonic() - t_split
                    print(
                        f"  [{split}] {done}/{n_tasks} "
                        f"({split_downloaded} downloaded, {split_cached} cached, {elapsed:.1f}s)",
                        flush=True,
                    )
        except BaseException:
            stop_event.set()
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        else:
            pool.shutdown(wait=True)

        total_downloaded += split_downloaded
        total_cached += split_cached

    total_elapsed = time.monotonic() - t_start
    print(
        f"Done in {total_elapsed:.1f}s: {total_downloaded} downloaded, "
        f"{total_cached} cached in {dest}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
