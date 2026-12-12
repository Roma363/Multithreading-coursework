#!/usr/bin/env python3
"""Benchmark parallel indexing scalability (threads=1..N) via POST /api/index."""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import requests


def compute_dataset_stats(dataset_dir: Path) -> tuple[int, int]:
    total_files = 0
    total_bytes = 0
    for root, _, files in os.walk(dataset_dir):
        for name in files:
            if name.endswith(".txt"):
                total_files += 1
                total_bytes += (Path(root) / name).stat().st_size
    return total_files, total_bytes


def run_index(url: str, threads: int, timeout: float = 300.0) -> tuple[int, float]:
    resp = requests.post(
        f"{url.rstrip('/')}/api/index",
        json={"threads": threads},
        timeout=timeout,
    )
    resp.raise_for_status()
    data = resp.json()
    return int(data["documents_indexed"]), float(data["time_ms"])


def plot_results(rows: list[dict[str, float | int]], out_png: Path, dataset_gb: float, docs: int) -> None:
    threads = [int(r["threads"]) for r in rows]
    times_s = [float(r["time_ms"]) / 1000.0 for r in rows]
    speedups = [float(r["speedup"]) for r in rows]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)

    # Subplot 1: Build Time vs Threads
    bars = ax1.bar([str(t) for t in threads], times_s, color="#2563eb", alpha=0.85, width=0.58)
    ax1.set_title(f"Index Build Time vs Threads ({docs:,} docs, {dataset_gb:.2f} GB)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Indexing Threads", fontsize=10)
    ax1.set_ylabel("Build Time (seconds)", fontsize=10)
    for bar, val in zip(bars, times_s):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(times_s) * 0.015,
            f"{val:.2f}s",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    # Subplot 2: Speedup vs Ideal Linear
    ax2.plot(threads, speedups, marker="o", linewidth=2.2, color="#059669", label="Measured Speedup")
    ax2.plot(threads, threads, linestyle="--", linewidth=1.5, color="#6b7280", label="Ideal Linear (y = x)")
    ax2.set_title("Parallel Speedup vs Thread Count", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Indexing Threads", fontsize=10)
    ax2.set_ylabel("Speedup (T₁ / Tₙ)", fontsize=10)
    ax2.set_xticks(threads)
    ax2.legend(loc="upper left", frameon=True)
    for x, y in zip(threads, speedups):
        ax2.annotate(f"{y:.2f}x", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark indexing scaling across thread counts.")
    parser.add_argument("--url", default="http://localhost:8080", help="Search server base URL")
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/large"), help="Dataset directory path")
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8, 12, 16], help="Thread counts to test")
    parser.add_argument("--csv", type=Path, default=Path("benchmarks/indexing_scaling.csv"), help="Output CSV path")
    parser.add_argument("--png", type=Path, default=Path("benchmarks/indexing_scaling.png"), help="Output PNG path")
    parser.add_argument("--no-warmup", action="store_true", help="Skip initial page-cache warmup pass")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    total_files, total_bytes = compute_dataset_stats(args.dataset_dir)
    if total_files == 0:
        print(f"Error: no .txt files found in {args.dataset_dir}", file=sys.stderr)
        return 1

    dataset_mb = total_bytes / (1024 * 1024)
    dataset_gb = total_bytes / 1_000_000_000
    print(f"Dataset: {total_files} files, {dataset_gb:.3f} GB ({dataset_mb:.1f} MiB)")

    if not args.no_warmup:
        warmup_threads = max(args.threads)
        print(f"Running warmup index build with threads={warmup_threads} (warming OS page cache)...")
        docs, w_ms = run_index(args.url, warmup_threads)
        print(f"Warmup complete: {docs} docs in {w_ms:.1f} ms")

    rows: list[dict[str, float | int]] = []
    base_time_ms: float | None = None

    for t in args.threads:
        docs, time_ms = run_index(args.url, t)
        if base_time_ms is None:
            base_time_ms = time_ms
        speedup = base_time_ms / time_ms if time_ms > 0 else 0.0
        efficiency = (speedup / t) * 100.0
        docs_per_sec = docs / (time_ms / 1000.0) if time_ms > 0 else 0.0
        mb_per_sec = dataset_mb / (time_ms / 1000.0) if time_ms > 0 else 0.0

        row = {
            "threads": t,
            "documents_indexed": docs,
            "time_ms": round(time_ms, 2),
            "speedup": round(speedup, 3),
            "efficiency_pct": round(efficiency, 2),
            "docs_per_sec": round(docs_per_sec, 1),
            "mb_per_sec": round(mb_per_sec, 2),
        }
        rows.append(row)
        print(
            f"  threads={t:2d} | time={time_ms:8.2f} ms | speedup={speedup:5.2f}x | "
            f"eff={efficiency:5.1f}% | {docs_per_sec:7.1f} docs/s | {mb_per_sec:6.1f} MiB/s"
        )
        time.sleep(0.3)

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with open(args.csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    plot_results(rows, args.png, dataset_gb, total_files)
    print(f"Saved {args.csv} and {args.png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
