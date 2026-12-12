#!/usr/bin/env python3
"""Benchmark REST (/api/search) and WebSocket (/ws/search) throughput vs concurrent clients."""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import csv
import json
import statistics
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import requests
import websockets

QUERIES = [
    "multithreading mutex lock",
    "distributed consensus raft",
    "inverted index bm25",
    "gpu inference quantization",
    "linux kernel pagecache",
    "websocket streaming pipeline",
    "sharded hash map",
    "database transaction wal",
]


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * (p / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def bench_rest_level(url: str, clients: int, requests_per_client: int) -> dict[str, float | int | str]:
    endpoint = f"{url.rstrip('/')}/api/search"

    def worker(worker_id: int) -> list[float]:
        latencies: list[float] = []
        with requests.Session() as sess:
            for i in range(requests_per_client):
                q = QUERIES[(worker_id + i) % len(QUERIES)]
                t0 = time.perf_counter()
                resp = sess.post(endpoint, json={"query": q, "mode": "keyword", "limit": 10}, timeout=30.0)
                resp.raise_for_status()
                latencies.append((time.perf_counter() - t0) * 1000.0)
        return latencies

    t_start = time.perf_counter()
    all_latencies: list[float] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=clients) as ex:
        futures = [ex.submit(worker, wid) for wid in range(clients)]
        for fut in concurrent.futures.as_completed(futures):
            all_latencies.extend(fut.result())
    total_time = time.perf_counter() - t_start

    all_latencies.sort()
    total_reqs = len(all_latencies)
    rps = total_reqs / total_time if total_time > 0 else 0.0

    return {
        "mode": "rest_keyword",
        "clients": clients,
        "total_requests": total_reqs,
        "total_time_s": round(total_time, 3),
        "throughput_rps": round(rps, 2),
        "mean_ms": round(statistics.mean(all_latencies), 2),
        "p50_ms": round(percentile(all_latencies, 50), 2),
        "p95_ms": round(percentile(all_latencies, 95), 2),
        "p99_ms": round(percentile(all_latencies, 99), 2),
    }


async def ws_worker(ws_url: str, worker_id: int, queries_count: int) -> list[float]:
    latencies: list[float] = []
    async with websockets.connect(ws_url, open_timeout=15, close_timeout=10) as ws:
        for i in range(queries_count):
            q = QUERIES[(worker_id + i) % len(QUERIES)]
            t0 = time.perf_counter()
            await ws.send(json.dumps({"query": q, "limit": 10}))
            while True:
                raw = await asyncio.wait_for(ws.recv(), timeout=60.0)
                msg = json.loads(raw)
                if msg.get("stage") == "done":
                    break
            latencies.append((time.perf_counter() - t0) * 1000.0)
    return latencies


async def bench_ws_level_async(ws_url: str, clients: int, queries_per_client: int) -> dict[str, float | int | str]:
    t_start = time.perf_counter()
    tasks = [ws_worker(ws_url, i, queries_per_client) for i in range(clients)]
    results = await asyncio.gather(*tasks)
    total_time = time.perf_counter() - t_start

    all_latencies = sorted(lat for sub in results for lat in sub)
    total_reqs = len(all_latencies)
    rps = total_reqs / total_time if total_time > 0 else 0.0

    return {
        "mode": "ws_ollama",
        "clients": clients,
        "total_requests": total_reqs,
        "total_time_s": round(total_time, 3),
        "throughput_rps": round(rps, 2),
        "mean_ms": round(statistics.mean(all_latencies), 2),
        "p50_ms": round(percentile(all_latencies, 50), 2),
        "p95_ms": round(percentile(all_latencies, 95), 2),
        "p99_ms": round(percentile(all_latencies, 99), 2),
    }


def plot_results(
    rest_rows: list[dict[str, float | int | str]],
    ws_rows: list[dict[str, float | int | str]],
    out_png: Path,
) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=150)

    # Subplot 1: REST Keyword Search Throughput & p95 Latency
    c_rest = [int(r["clients"]) for r in rest_rows]
    rps_rest = [float(r["throughput_rps"]) for r in rest_rows]
    p95_rest = [float(r["p95_ms"]) for r in rest_rows]

    bars = ax1.bar([str(c) for c in c_rest], rps_rest, color="#2563eb", alpha=0.85, width=0.55, label="Throughput (req/s)")
    ax1.set_title("REST /api/search Throughput vs Concurrent Clients", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Concurrent Clients", fontsize=10)
    ax1.set_ylabel("Throughput (req/s)", fontsize=10, color="#1d4ed8")
    for bar, val in zip(bars, rps_rest):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(rps_rest) * 0.015,
            f"{val:.0f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    ax1_r = ax1.twinx()
    ax1_r.plot([str(c) for c in c_rest], p95_rest, color="#dc2626", marker="o", linewidth=2.0, label="p95 Latency (ms)")
    ax1_r.set_ylabel("p95 Latency (ms)", fontsize=10, color="#dc2626")
    ax1_r.grid(False)

    # Subplot 2: WS /ws/search (OllamaQueue Serialization)
    if ws_rows:
        c_ws = [int(r["clients"]) for r in ws_rows]
        rps_ws = [float(r["throughput_rps"]) for r in ws_rows]
        mean_ws = [float(r["mean_ms"]) for r in ws_rows]

        ax2.bar([str(c) for c in c_ws], rps_ws, color="#059669", alpha=0.82, width=0.5, label="Throughput (req/s)")
        ax2.set_title("WS /ws/search (OllamaQueue Serialized Pipeline)", fontsize=11, fontweight="bold")
        ax2.set_xlabel("Concurrent WS Clients", fontsize=10)
        ax2.set_ylabel("Throughput (req/s)", fontsize=10, color="#047857")

        ax2_r = ax2.twinx()
        ax2_r.plot([str(c) for c in c_ws], mean_ws, color="#d97706", marker="s", linewidth=2.0, label="Mean Latency (ms)")
        ax2_r.set_ylabel("Mean End-to-End Latency (ms)", fontsize=10, color="#d97706")
        ax2_r.grid(False)
        for x_idx, val in enumerate(mean_ws):
            ax2_r.annotate(f"{val:.0f}ms", (x_idx, val), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5)
    else:
        ax2.text(0.5, 0.5, "WS /ws/search benchmark skipped", ha="center", va="center", transform=ax2.transAxes)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark search throughput under concurrent clients.")
    parser.add_argument("--url", default="http://localhost:8080", help="Search server base URL")
    parser.add_argument("--clients", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64], help="REST client counts")
    parser.add_argument("--reqs-per-client", type=int, default=20, help="Requests per REST client")
    parser.add_argument("--ws-clients", type=int, nargs="+", default=[1, 2, 4, 8], help="WS client counts")
    parser.add_argument("--ws-reqs-per-client", type=int, default=2, help="Queries per WS client")
    parser.add_argument("--skip-ws", action="store_true", help="Skip WebSocket + Ollama benchmark")
    parser.add_argument("--csv", type=Path, default=Path("benchmarks/query_throughput.csv"), help="Output CSV path")
    parser.add_argument("--png", type=Path, default=Path("benchmarks/query_throughput.png"), help="Output PNG path")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base = args.url.rstrip("/")
    ws_url = base.replace("http://", "ws://").replace("https://", "wss://") + "/ws/search"

    # Warmup REST search
    requests.post(f"{base}/api/search", json={"query": "multithreading", "mode": "keyword"}, timeout=15).raise_for_status()

    print("Benchmarking REST POST /api/search...")
    rest_rows: list[dict[str, float | int | str]] = []
    for c in args.clients:
        row = bench_rest_level(base, c, args.reqs_per_client)
        rest_rows.append(row)
        print(
            f"  clients={c:2d} | {row['throughput_rps']:7.1f} req/s | "
            f"p50={row['p50_ms']:6.2f} ms | p95={row['p95_ms']:6.2f} ms | p99={row['p99_ms']:6.2f} ms"
        )

    ws_rows: list[dict[str, float | int | str]] = []
    if not args.skip_ws:
        print("Benchmarking WebSocket /ws/search (serialized OllamaQueue)...")
        for c in args.ws_clients:
            row = asyncio.run(bench_ws_level_async(ws_url, c, args.ws_reqs_per_client))
            ws_rows.append(row)
            print(
                f"  ws_clients={c:2d} | {row['throughput_rps']:5.2f} req/s | "
                f"mean={row['mean_ms']:7.1f} ms | p95={row['p95_ms']:7.1f} ms"
            )

    all_rows = rest_rows + ws_rows
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with open(args.csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    plot_results(rest_rows, ws_rows, args.png)
    print(f"Saved {args.csv} and {args.png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
