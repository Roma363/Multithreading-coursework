#!/usr/bin/env python3
"""Multiprocessing English text dataset generator (>= 1 GB, >= 10,000 docs).

Generates realistic multi-topic English .txt documents with a Zipf-like term
distribution so BM25 ranking, snippets, and LLM query expansion behave naturally.
"""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
import random
import sys
import time
from pathlib import Path

TOPICS: list[dict[str, object]] = [
    {
        "name": "multithreading",
        "title": "Concurrency, Thread Pools, and Lock-Free Synchronization",
        "keywords": [
            "thread", "mutex", "lock", "deadlock", "concurrency", "parallelism",
            "atomic", "futex", "semaphore", "condition", "variable", "scheduler",
            "queue", "worker", "pool", "race", "synchronization", "cas", "memory",
            "barrier", "cache", "line", "false", "sharing", "spinlock", "rwlock",
        ],
        "sentences": [
            "Modern multicore processors rely on fine-grained synchronization to scale throughput across hardware threads.",
            "A thread pool avoids the overhead of repeated thread creation by reusing a fixed set of worker threads.",
            "False sharing occurs when independent threads modify adjacent variables residing on the same 64-byte cache line.",
            "Sharded hash tables partition keys across independent buckets protected by separate shared mutexes.",
            "Lock-free algorithms use atomic compare-and-swap instructions to guarantee system-wide progress without blocking.",
            "Condition variables allow consumer threads to sleep efficiently until a producer enqueues new work items.",
            "ThreadSanitizer instruments memory accesses at compile time to detect subtle data races under concurrent load.",
            "Read-write locks permit multiple concurrent readers while serializing exclusive writers on a shared resource.",
        ],
    },
    {
        "name": "distributed",
        "title": "Distributed Systems, Consensus, and Fault Tolerance",
        "keywords": [
            "distributed", "consensus", "raft", "paxos", "replication", "shard",
            "partition", "quorum", "leader", "election", "heartbeat", "timeout",
            "consistency", "availability", "latency", "throughput", "cluster",
            "node", "failover", "snapshot", "log", "append", "commit", "gossip",
        ],
        "sentences": [
            "Consensus protocols such as Raft ensure that replicated state machines agree on a deterministic log order.",
            "Network partitions force distributed databases to trade off between linearizable consistency and high availability.",
            "Consistent hashing minimizes key movement when storage nodes join or leave a partitioned cluster.",
            "Leader election relies on randomized heartbeat timeouts to prevent split-vote livelocks.",
            "Write-ahead logs and periodic snapshots allow crashed replicas to recover state rapidly after restart.",
            "Quorum reads and writes tolerate minority node failures without sacrificing durability guarantees.",
            "Backpressure mechanisms prevent fast producers from overwhelming slower downstream consumers in a pipeline.",
            "Vector clocks capture causal ordering of events across asynchronous distributed nodes.",
        ],
    },
    {
        "name": "databases",
        "title": "Databases, Storage Engines, and Query Optimization",
        "keywords": [
            "database", "index", "btree", "lsm", "compaction", "transaction",
            "acid", "isolation", "mvcc", "snapshot", "wal", "buffer", "page",
            "query", "planner", "join", "scan", "checkpoint", "recovery",
            "inverted", "posting", "bm25", "tfidf", "relevance", "snippet",
        ],
        "sentences": [
            "Inverted indexes map each normalized token to a compact posting list of document identifiers and term frequencies.",
            "Okapi BM25 scores documents by balancing term frequency saturation against inverse document frequency.",
            "Multi-version concurrency control lets analytical readers observe a consistent snapshot without blocking writers.",
            "Log-structured merge trees buffer writes in memory and flush sorted runs sequentially to disk.",
            "Write-ahead logging guarantees atomicity and durability even when the storage engine crashes mid-transaction.",
            "Byte-offset metadata enables O(1) seek operations when extracting contextual snippets for top-ranked results.",
            "Buffer pool managers evict cold pages using clock or LRU-K replacement policies.",
            "Cost-based query optimizers estimate selectivity using histograms and index cardinality statistics.",
        ],
    },
    {
        "name": "ai_llm",
        "title": "Machine Learning, LLM Inference, and Semantic Search",
        "keywords": [
            "model", "transformer", "attention", "token", "embedding", "inference",
            "quantization", "gpu", "vram", "cuda", "tensor", "batch", "latency",
            "prompt", "expansion", "synonym", "semantic", "retrieval", "rag",
            "ollama", "qwen", "context", "kv", "cache", "generation", "weight",
        ],
        "sentences": [
            "Large language models expand short user queries with domain-relevant synonyms to improve search recall.",
            "Quantized models reduce memory footprint so inference fits comfortably within 4 GiB of laptop GPU VRAM.",
            "Serializing inference requests through a dedicated FIFO queue prevents GPU memory thrashing under burst load.",
            "Key-value caching accelerates autoregressive token decoding by reusing previously computed attention states.",
            "Hybrid retrieval combines exact lexical BM25 matching with weighted query expansion terms.",
            "Hardware acceleration on CUDA cores dramatically lowers time-to-first-token compared to CPU execution.",
            "Prompt engineering constrains model output to concise keyword lists suitable for downstream tokenization.",
            "Fallback mechanisms ensure search remains responsive even when the external LLM service is temporarily unavailable.",
        ],
    },
    {
        "name": "os_kernel",
        "title": "Operating Systems, Memory Management, and Linux Kernel",
        "keywords": [
            "kernel", "syscall", "process", "virtual", "memory", "paging",
            "tlb", "allocator", "mmap", "epoll", "socket", "descriptor", "io",
            "filesystem", "inode", "pagecache", "context", "switch", "interrupt",
            "cfs", "cgroup", "namespace", "container", "docker", "wsl",
        ],
        "sentences": [
            "The Linux page cache transparently buffers recently read files in kernel memory to accelerate repeated I/O.",
            "Control groups and namespaces isolate CPU, memory, and network resources for containerized workloads.",
            "Virtual memory subsystems translate process addresses through multi-level page tables cached in the TLB.",
            "Context switches save and restore CPU registers when preempting threads across logical cores.",
            "Memory-mapped files allow applications to access large datasets without explicit user-space read buffers.",
            "Non-blocking I/O multiplexers like epoll scale to thousands of concurrent network connections.",
            "Direct seek operations avoid loading entire multi-megabyte documents into heap memory.",
            "NUMA-aware allocators place heap objects close to the CPU socket executing the requesting thread.",
        ],
    },
    {
        "name": "networking",
        "title": "Computer Networks, HTTP, and Real-Time WebSockets",
        "keywords": [
            "network", "tcp", "udp", "http", "websocket", "socket", "packet",
            "congestion", "bandwidth", "latency", "tls", "handshake", "keepalive",
            "proxy", "load", "balancer", "dns", "routing", "buffer", "stream",
            "frame", "json", "rest", "api", "endpoint", "client", "server",
        ],
        "sentences": [
            "WebSocket upgrades an HTTP/1.1 connection into a full-duplex framed channel for real-time stage streaming.",
            "TCP congestion control probes available link bandwidth while reacting to packet loss and ECN signals.",
            "Persistent keep-alive connections amortize the cost of three-way handshakes across sequential REST requests.",
            "Separating long-lived WebSocket sessions from short REST handlers prevents head-of-line thread starvation.",
            "Reverse proxies terminate TLS and distribute incoming traffic across healthy backend worker pools.",
            "Structured JSON payloads provide a language-agnostic contract between C++ servers and browser clients.",
            "Socket timeouts protect server worker threads from stalling indefinitely on unresponsive upstream peers.",
            "Zero-copy sendfile transfers static web assets directly from kernel buffers to the network interface.",
        ],
    },
    {
        "name": "algorithms",
        "title": "Algorithms, Compilers, and Systems Performance",
        "keywords": [
            "algorithm", "complexity", "hash", "tree", "graph", "sort", "merge",
            "binary", "search", "heap", "priority", "cache", "locality", "simd",
            "vectorization", "compiler", "optimization", "inline", "branch",
            "prediction", "profiler", "benchmark", "amdahl", "speedup", "scaling",
        ],
        "sentences": [
            "Amdahl's Law bounds maximum parallel speedup by the irreducible serial fraction of a workload.",
            "Cache-friendly data layouts store contiguous structs in vectors rather than pointer-chasing linked lists.",
            "Power-of-two bucket counts replace expensive integer modulo operations with a single bitwise mask.",
            "Per-document local aggregation reduces global lock acquisitions by an order of magnitude during indexing.",
            "Branch predictors achieve near-perfect accuracy on tight ASCII tokenization loops.",
            "Priority queues maintain the top-K highest scoring documents in O(N log K) time.",
            "Profile-guided optimization aligns hot code paths and improves instruction cache utilization.",
            "Deterministic seeded benchmarks enable reproducible comparison across hardware and thread configurations.",
        ],
    },
    {
        "name": "security",
        "title": "Systems Security, Sandboxing, and Cryptography",
        "keywords": [
            "security", "encryption", "aes", "sha256", "signature", "certificate",
            "authentication", "authorization", "token", "sandbox", "traversal",
            "validation", "input", "sanitization", "audit", "vulnerability",
            "isolation", "privilege", "least", "integrity", "confidentiality",
        ],
        "sentences": [
            "Static file handlers canonicalize paths to prevent directory traversal attacks outside the web root.",
            "Strict JSON schema validation rejects malformed payloads and out-of-range thread parameters early.",
            "Multi-stage Docker builds minimize the runtime attack surface by omitting compilers from the final image.",
            "Cryptographic hash functions verify artifact integrity without exposing sensitive plaintext.",
            "Principle of least privilege restricts containerized services to read-only mounts of dataset volumes.",
            "Memory-safe RAII wrappers eliminate use-after-free and resource leak vulnerabilities in C++20.",
            "Rate limiting and bounded queues protect backend services against resource exhaustion attacks.",
            "Automated sanitizers uncover undefined behavior and concurrency bugs before production deployment.",
        ],
    },
]

COMMON_FILLER = [
    "system", "data", "process", "design", "performance", "execution", "architecture",
    "workload", "resource", "state", "operation", "implementation", "analysis", "result",
    "service", "request", "response", "module", "component", "structure", "engine",
    "pipeline", "metric", "measurement", "configuration", "environment", "protocol",
    "interface", "storage", "computation", "efficiency", "scalability", "reliability",
    "throughput", "latency", "overhead", "capacity", "strategy", "pattern", "mechanism",
    "model", "vector", "index", "document", "search", "query", "token", "stream",
]


def build_zipf_weights(n: int, alpha: float = 1.05) -> list[float]:
    weights = [1.0 / math.pow(i + 1, alpha) for i in range(n)]
    total = sum(weights)
    return [w / total for w in weights]


# Precompute cumulative distributions once at module import (inherited via fork/spawn)
TOPIC_CUM_WEIGHTS: list[list[float]] = []
for _t in TOPICS:
    kws = _t["keywords"]  # type: ignore[index]
    w = build_zipf_weights(len(kws))
    cum = []
    acc = 0.0
    for x in w:
        acc += x
        cum.append(acc)
    TOPIC_CUM_WEIGHTS.append(cum)

FILLER_CUM_WEIGHTS: list[float] = []
_fw = build_zipf_weights(len(COMMON_FILLER), alpha=0.95)
_acc = 0.0
for _x in _fw:
    _acc += _x
    FILLER_CUM_WEIGHTS.append(_acc)


def weighted_choice(items: list[str], cum_weights: list[float], rng: random.Random) -> str:
    r = rng.random()
    lo, hi = 0, len(cum_weights) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if r <= cum_weights[mid]:
            hi = mid
        else:
            lo = mid + 1
    return items[lo]


def generate_document(args: tuple[int, int, int, str]) -> int:
    doc_idx, target_bytes, seed, output_dir = args
    rng = random.Random(seed + doc_idx * 1000003)

    primary_idx = doc_idx % len(TOPICS)
    secondary_idx = (doc_idx * 7 + 3) % len(TOPICS)
    primary = TOPICS[primary_idx]
    secondary = TOPICS[secondary_idx]

    primary_kws: list[str] = primary["keywords"]  # type: ignore[assignment]
    secondary_kws: list[str] = secondary["keywords"]  # type: ignore[assignment]
    primary_sents: list[str] = primary["sentences"]  # type: ignore[assignment]
    secondary_sents: list[str] = secondary["sentences"]  # type: ignore[assignment]
    p_cum = TOPIC_CUM_WEIGHTS[primary_idx]
    s_cum = TOPIC_CUM_WEIGHTS[secondary_idx]

    # Pre-build a pool of ~80 realistic paragraphs for this document and assemble to target_bytes
    chunks: list[str] = [
        f"Document ID: doc_{doc_idx:05d} | Topic: {primary['title']} | Secondary: {secondary['name']}\n\n"
    ]
    current_size = len(chunks[0])

    # Vary size slightly (+/- 10%) for realistic distribution
    doc_target = int(target_bytes * rng.uniform(0.90, 1.10))

    para_idx = 0
    while current_size < doc_target:
        parts: list[str] = []
        # 2 anchor sentences from primary/secondary topics
        parts.append(primary_sents[(doc_idx + para_idx) % len(primary_sents)])
        if para_idx % 3 == 0:
            parts.append(secondary_sents[(doc_idx + para_idx) % len(secondary_sents)])

        # Synthetic Zipfian technical clauses
        num_clauses = rng.randint(4, 7)
        for _ in range(num_clauses):
            k1 = weighted_choice(primary_kws, p_cum, rng)
            k2 = weighted_choice(primary_kws, p_cum, rng)
            k3 = weighted_choice(secondary_kws, s_cum, rng)
            f1 = weighted_choice(COMMON_FILLER, FILLER_CUM_WEIGHTS, rng)
            f2 = weighted_choice(COMMON_FILLER, FILLER_CUM_WEIGHTS, rng)
            clause = (
                f"In {primary['name']} {f1}, {k1} and {k2} interact with {k3} "
                f"to optimize {f2} under high {weighted_choice(primary_kws, p_cum, rng)} load."
            )
            parts.append(clause)

        paragraph = " ".join(parts) + "\n\n"
        chunks.append(paragraph)
        current_size += len(paragraph)
        para_idx += 1

    content = "".join(chunks)
    out_path = os.path.join(output_dir, f"doc_{doc_idx:05d}.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(content)
    return len(content.encode("utf-8"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a large English .txt dataset (>= 1 GB, >= 10,000 files) for benchmarking."
    )
    parser.add_argument("--docs", type=int, default=10000, help="Number of .txt documents (default: 10000)")
    parser.add_argument("--target-gb", type=float, default=1.2, help="Target total dataset size in GB (default: 1.2)")
    parser.add_argument("--output", type=Path, default=Path("data/large"), help="Output directory (default: data/large)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42)")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 4, help="Worker processes (default: CPU count)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.docs < 1:
        print("Error: --docs must be >= 1", file=sys.stderr)
        return 1
    if args.target_gb <= 0:
        print("Error: --target-gb must be > 0", file=sys.stderr)
        return 1

    args.output.mkdir(parents=True, exist_ok=True)
    target_total_bytes = int(args.target_gb * 1_000_000_000)
    bytes_per_doc = max(1024, target_total_bytes // args.docs)

    print(f"Generating {args.docs} documents (~{args.target_gb:.2f} GB) into {args.output} using {args.workers} workers...")
    t0 = time.perf_counter()

    tasks = [(i, bytes_per_doc, args.seed, str(args.output)) for i in range(args.docs)]
    total_bytes = 0
    with mp.Pool(processes=args.workers) as pool:
        for size in pool.imap_unordered(generate_document, tasks, chunksize=100):
            total_bytes += size

    elapsed = time.perf_counter() - t0
    gb = total_bytes / 1_000_000_000
    gib = total_bytes / (1024 ** 3)
    print(
        f"Done: {args.docs} files, {gb:.3f} GB ({gib:.3f} GiB) in {elapsed:.2f}s "
        f"({total_bytes / (1024 * 1024) / elapsed:.1f} MiB/s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
