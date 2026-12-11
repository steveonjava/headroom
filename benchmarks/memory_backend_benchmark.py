#!/usr/bin/env python3
"""Compare memory backends (LocalBackend vs RelateBackend) on latency, footprint and recall.

Every (backend, N) cell runs in a fresh subprocess so RSS and caches are not shared.
Embeddings come from a deterministic bag-of-words hashing embedder by default, which
isolates storage-engine cost from model cost and needs no download.
Pass ``--embedder onnx`` to time the real default embedder instead.

Scenarios:
  latency     Load N memories through save_memory, then time save, search (with and
              without graph expansion), update and cold reopen; record RSS, disk use
              and event-loop lag under concurrent searches. For LocalBackend, also
              count SQLite statements and connections per search.
  contention  Many other-user and superseded near-duplicates of the query, plus a small
              set of the target user's own memories. Reports recall@10 against exact
              ground truth over the target user's current memories.

Example:
  python benchmarks/memory_backend_benchmark.py --backends local,relate --n 1000,10000 \\
      --seed 0 --out benchmarks/results/memory_backend_latency.json
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import platform
import random
import resource
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
# Run as a script sys.path[0] is benchmarks/, so an editable install of another
# checkout would win and we would silently measure the wrong tree.
sys.path.insert(0, str(ROOT))

from tests.test_memory.backend_contract_support import (  # noqa: E402
    DIM,
    HashingEmbedder,
    open_backend,
)

VOCAB = [f"w{i}" for i in range(3000)]
USERS = ["u0", "u1", "u2"]


# ---------------------------------------------------------------------------
# Corpus
# ---------------------------------------------------------------------------


def entity_pool(n: int) -> list[str]:
    """One entity per five memories (at least 500), so each entity is mentioned by
    about 15 memories and the graph stays sparse as N grows."""
    return [f"Entity{i}" for i in range(max(500, n // 5))]


def make_corpus(n: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    pool = entity_pool(n)
    corpus = []
    for i in range(n):
        ents = rng.sample(pool, 3)
        corpus.append(
            {
                "content": " ".join(rng.sample(VOCAB, 10)) + " " + " ".join(ents),
                "user_id": USERS[i % len(USERS)],
                "entities": ents,
                "relationships": [
                    {"source": ents[0], "target": ents[1], "type": "relates_to"},
                    {"source": ents[1], "target": ents[2], "type": "depends_on"},
                ],
                "importance": 0.5,
            }
        )
    return corpus


def percentiles(samples: list[float]) -> dict[str, float]:
    s = sorted(samples)

    def pick(q: float) -> float:
        return s[min(len(s) - 1, int(q * len(s)))]

    return {
        "p50_ms": round(pick(0.50), 3),
        "p95_ms": round(pick(0.95), 3),
        "p99_ms": round(pick(0.99), 3),
        "mean_ms": round(statistics.fmean(s), 3),
        "n": len(s),
    }


def disk_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def rss_mb() -> float:
    # ru_maxrss is KiB on Linux, bytes on macOS.
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (1024 * 1024 if sys.platform == "darwin" else 1024), 1)


def current_rss_mb() -> float:
    """Resident set size now (Linux ``/proc``); ``-1.0`` where unavailable."""
    try:
        with open("/proc/self/status") as f:
            kib = next(int(line.split()[1]) for line in f if line.startswith("VmRSS:"))
    except (OSError, StopIteration):
        return -1.0
    return round(kib / 1024, 1)


@contextlib.contextmanager
def count_sqlite() -> Any:
    """Count sqlite3 connections and statements opened inside the block."""
    counts = {"connections": 0, "statements": 0}
    real_connect = sqlite3.connect

    def counting_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        conn = real_connect(*args, **kwargs)
        counts["connections"] += 1

        def trace(_stmt: str) -> None:
            counts["statements"] += 1

        conn.set_trace_callback(trace)
        return conn

    sqlite3.connect = counting_connect  # type: ignore[assignment]
    try:
        yield counts
    finally:
        sqlite3.connect = real_connect  # type: ignore[assignment]


def make_embedder(kind: str) -> Any:
    if kind == "hash":
        return HashingEmbedder(DIM)
    from headroom.memory.config import EmbedderBackend, MemoryConfig
    from headroom.memory.factory import _create_embedder

    return _create_embedder(MemoryConfig(embedder_backend=EmbedderBackend.ONNX))


# ---------------------------------------------------------------------------
# Scenarios (run inside a worker subprocess)
# ---------------------------------------------------------------------------


async def event_loop_lag(backend: Any, queries: list[tuple[str, str]], concurrency: int) -> float:
    """Max scheduling delay of a 1 ms ticker while ``concurrency`` searches run."""
    lags: list[float] = []
    stop = False

    async def ticker() -> None:
        while not stop:
            t = time.perf_counter()
            await asyncio.sleep(0.001)
            lags.append((time.perf_counter() - t - 0.001) * 1000)

    tick = asyncio.create_task(ticker())
    sem = asyncio.Semaphore(concurrency)

    async def one(q: str, u: str) -> None:
        async with sem:
            await backend.search_memories(q, u, top_k=10, include_related=True)

    await asyncio.gather(*(one(q, u) for q, u in queries))
    stop = True
    await tick
    return round(max(lags) if lags else 0.0, 3)


async def scenario_latency(kind: str, n: int, seed: int, embedder_kind: str) -> dict[str, Any]:
    rng = random.Random(seed + 1)
    corpus = make_corpus(n, seed)
    embedder = make_embedder(embedder_kind)
    out: dict[str, Any] = {"backend": kind, "n": n, "scenario": "latency"}

    with tempfile.TemporaryDirectory(prefix=f"hr-membench-{kind}-") as tmp:
        root = Path(tmp)
        async with open_backend(kind, root, embedder=embedder) as backend:
            t0 = time.perf_counter()
            saved = []
            for item in corpus:
                saved.append(await backend.save_memory(**item))
            load_s = time.perf_counter() - t0
            out["load_memories_per_s"] = round(n / load_s, 1)

            # Queries: 4 words of a known memory; that memory is the expected hit.
            probes = rng.sample(range(n), min(200, n))
            queries = []
            for idx in probes:
                words = corpus[idx]["content"].split()[:10]
                queries.append(
                    (" ".join(rng.sample(words, 4)), corpus[idx]["user_id"], saved[idx].id)
                )

            # The embedder alone on the same queries: with a real model it is
            # most of a search, and its run-to-run noise swamps the store's part.
            samples = []
            for q, _, _ in queries:
                t = time.perf_counter()
                await embedder.embed(q)
                samples.append((time.perf_counter() - t) * 1000)
            out["embed_query"] = percentiles(samples)

            for include_related in (False, True):
                samples, hits = [], 0
                for q, u, expected in queries:
                    t = time.perf_counter()
                    res = await backend.search_memories(
                        q, u, top_k=10, include_related=include_related
                    )
                    samples.append((time.perf_counter() - t) * 1000)
                    hits += expected in [r.memory.id for r in res]
                key = "search_graph" if include_related else "search_vector"
                out[key] = percentiles(samples)
                out[key]["recall_at_10"] = round(hits / len(queries), 4)

            if kind == "local":
                with count_sqlite() as counts:
                    for q, u, _ in queries[:50]:
                        await backend.search_memories(q, u, top_k=10, include_related=True)
                out["sqlite_per_search_graph"] = {
                    "connections": round(counts["connections"] / 50, 1),
                    "statements": round(counts["statements"] / 50, 1),
                }

            samples = []
            for i in range(100):
                item = corpus[rng.randrange(n)]
                t = time.perf_counter()
                await backend.save_memory(**{**item, "content": item["content"] + f" extra{i}"})
                samples.append((time.perf_counter() - t) * 1000)
            out["save"] = percentiles(samples)

            samples = []
            for idx in rng.sample(range(n), min(100, n)):
                t = time.perf_counter()
                await backend.update_memory(saved[idx].id, corpus[idx]["content"] + " revised")
                samples.append((time.perf_counter() - t) * 1000)
            out["update"] = percentiles(samples)

            out["event_loop_max_lag_ms_16_concurrent"] = await event_loop_lag(
                backend, [(q, u) for q, u, _ in queries[:100]], 16
            )
            out["rss_mb_peak"] = rss_mb()

        out["disk_mb"] = round(disk_bytes(root) / 1e6, 2)
        out["steady"] = steady_rss_in_fresh_process(kind, root, embedder_kind, queries)

        t = time.perf_counter()
        async with open_backend(kind, root, embedder=embedder) as backend:
            await backend.search_memories(queries[0][0], queries[0][1], top_k=10)
            out["cold_open_first_search_ms"] = round((time.perf_counter() - t) * 1000, 1)
    return out


async def scenario_contention(
    kind: str, n_other: int, seed: int, embedder_kind: str
) -> dict[str, Any]:
    """Target user's relevant memories compete with closer matches from other rows."""
    rng = random.Random(seed)
    embedder = make_embedder(embedder_kind)
    topics = [rng.sample(VOCAB, 6) for _ in range(20)]
    out: dict[str, Any] = {"backend": kind, "n_other": n_other, "scenario": "contention"}

    with tempfile.TemporaryDirectory(prefix=f"hr-memcont-{kind}-") as tmp:
        async with open_backend(kind, Path(tmp), embedder=embedder) as backend:
            target_ids: dict[int, list[str]] = {}
            for t_idx, topic in enumerate(topics):
                # Target user: 5 memories that share 3 of the 6 topic words.
                for _ in range(5):
                    m = await backend.save_memory(
                        " ".join(topic[:3] + rng.sample(VOCAB, 7)), "target", 0.5
                    )
                    target_ids.setdefault(t_idx, []).append(m.id)
                # Target user's superseded versions: contain all 6 words (closest).
                for _ in range(2):
                    old = await backend.save_memory(
                        " ".join(topic + rng.sample(VOCAB, 2)), "target", 0.5
                    )
                    await backend.update_memory(old.id, " ".join(rng.sample(VOCAB, 8)))
            # Other users: near-duplicates containing all 6 topic words.
            per_topic = n_other // len(topics)
            for topic in topics:
                for j in range(per_topic):
                    await backend.save_memory(
                        " ".join(topic + rng.sample(VOCAB, 3)), f"other{j % 50}", 0.5
                    )

            recalls = []
            for t_idx, topic in enumerate(topics):
                res = await backend.search_memories(
                    " ".join(topic), "target", top_k=10, include_related=False
                )
                got = {r.memory.id for r in res}
                expected = set(target_ids[t_idx])
                recalls.append(len(got & expected) / len(expected))
    out["recall_at_10"] = round(statistics.fmean(recalls), 4)
    out["queries_with_zero_hits"] = sum(1 for r in recalls if r == 0)
    out["queries"] = len(recalls)
    return out


def steady_rss_in_fresh_process(
    kind: str, root: Path, embedder_kind: str, queries: list[tuple[str, str, str]]
) -> dict[str, Any]:
    """RSS of a new process that opens the built store and serves graph searches.

    The latency worker's peak includes the bulk load; a long-running proxy holds
    this instead. ``baseline`` is the process before the store opens (Python,
    headroom and the embedder), so the deltas are the store's own cost.
    """
    cmd = [
        sys.executable,
        __file__,
        "--worker",
        kind,
        "--scenario",
        "steady",
        "--worker-root",
        str(root),
        "--embedder",
        embedder_kind,
    ]
    payload = json.dumps([[q, u] for q, u, _ in queries[:50]])
    proc = subprocess.run(cmd, input=payload, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return {"error": (proc.stderr.strip().splitlines() or ["unknown error"])[-1]}
    return dict(json.loads(proc.stdout.strip().splitlines()[-1]))


async def scenario_steady(
    kind: str, root: Path, embedder_kind: str, queries: list[list[str]]
) -> dict[str, Any]:
    embedder = make_embedder(embedder_kind)
    await embedder.embed("warm up")
    baseline = current_rss_mb()
    async with open_backend(kind, root, embedder=embedder) as backend:
        opened = current_rss_mb()
        for q, u in queries:
            await backend.search_memories(q, u, top_k=10, include_related=True)
        served = current_rss_mb()
    return {
        "baseline_rss_mb": baseline,
        "after_open_rss_mb": opened,
        "after_searches_rss_mb": served,
        "searches": len(queries),
        "store_delta_mb": round(served - baseline, 1),
    }


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def run_worker(args: argparse.Namespace) -> None:
    if args.scenario == "steady":
        queries = json.loads(sys.stdin.read())
        result = asyncio.run(
            scenario_steady(args.worker, Path(args.worker_root), args.embedder, queries)
        )
    elif args.scenario == "latency":
        result = asyncio.run(scenario_latency(args.worker, args.worker_n, args.seed, args.embedder))
    else:
        result = asyncio.run(
            scenario_contention(args.worker, args.worker_n, args.seed, args.embedder)
        )
    print(json.dumps(result))


def environment() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
    }
    try:
        import relate

        info["relate_db"] = relate.__version__
    except ImportError:
        info["relate_db"] = None
    # A locally built wheel reports the same version as the release it
    # branched from; name the build explicitly when it is not a PyPI wheel.
    info["relate_build"] = os.environ.get("RELATE_BUILD", "pypi")
    try:
        import sqlite_vec

        info["sqlite_vec"] = getattr(sqlite_vec, "__version__", "unknown")
    except ImportError:
        info["sqlite_vec"] = None
    info["sqlite"] = sqlite3.sqlite_version
    with contextlib.suppress(Exception):
        info["headroom_commit"] = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--backends", default="local,relate")
    parser.add_argument(
        "--n", default="1000,10000", help="corpus sizes (latency) or other-user rows (contention)"
    )
    parser.add_argument(
        "--scenario", choices=["latency", "contention", "steady"], default="latency"
    )
    parser.add_argument("--embedder", choices=["hash", "onnx"], default="hash")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--worker-n", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--worker-root", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        run_worker(args)
        return

    results = []
    for n in [int(x) for x in args.n.split(",")]:
        for kind in args.backends.split(","):
            for rep in range(args.repeats):
                cmd = [
                    sys.executable,
                    __file__,
                    "--worker",
                    kind,
                    "--worker-n",
                    str(n),
                    "--scenario",
                    args.scenario,
                    "--embedder",
                    args.embedder,
                    "--seed",
                    str(args.seed),
                ]
                print(
                    f"running {args.scenario} {kind} n={n} rep={rep}", file=sys.stderr, flush=True
                )
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                if proc.returncode != 0:
                    tail = proc.stderr.strip().splitlines()[-1:] or ["unknown error"]
                    print(proc.stderr[-3000:], file=sys.stderr)
                    row = {"backend": kind, "n": n, "error": tail[0]}
                else:
                    row = json.loads(proc.stdout.strip().splitlines()[-1])
                row["repeat"] = rep
                results.append(row)
                print(json.dumps(row), flush=True)
                write_report(args, results)

    write_report(args, results)
    if args.out:
        print(f"wrote {args.out}", file=sys.stderr)


def write_report(args: argparse.Namespace, results: list[dict[str, Any]]) -> None:
    """Write everything measured so far, so a failed or interrupted run keeps its cells."""
    if not args.out:
        return
    report = {
        "scenario": args.scenario,
        "embedder": args.embedder,
        "seed": args.seed,
        "environment": environment(),
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
