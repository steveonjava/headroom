#!/usr/bin/env python3
"""Crash consistency: SIGKILL a process mid-write, then count inconsistent memory state.

A worker process saves memories (with entities and relationships) and supersedes
every third one in a loop. The parent kills it with SIGKILL at a random moment,
then inspects the store on disk:

LocalBackend (memory.db, memory_vectors.db, memory_graph.db, FTS5 in memory.db):
  unsearchable_vector  current memories with no vector-index row
  unsearchable_text    current memories with no FTS5 row
  ghost_index_rows     vector-index rows for memories that do not exist
  stale_index_rows     vector-index rows still present for superseded memories
  broken_supersede     superseded_by points at a memory that does not exist
  missing_entities     entity_refs with no graph entity for that user

RelateBackend (one store):
  the same properties, checked with Cypher.

Example:
  python benchmarks/memory_backend_crash.py --backends local,relate --trials 50 --seed 0
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests.test_memory.backend_contract_support import open_backend  # noqa: E402


async def worker(kind: str, root: Path, seed: int) -> None:
    rng = random.Random(seed)
    async with open_backend(kind, root) as backend:
        saved = []
        i = 0
        while True:
            ents = [f"Ent{rng.randrange(200)}" for _ in range(3)]
            m = await backend.save_memory(
                content=f"memory {i} about " + " ".join(ents),
                user_id="u",
                importance=0.5,
                entities=ents,
                relationships=[{"source": ents[0], "target": ents[1], "type": "rel"}],
            )
            saved.append(m.id)
            if i % 3 == 2:
                victim = saved.pop(rng.randrange(len(saved)))
                new = await backend.update_memory(victim, f"revised {i}")
                saved.append(new.id)
            i += 1
            if i == 5:
                print("ready", flush=True)


def check_local(root: Path) -> dict[str, int]:
    mem = sqlite3.connect(root / "memory.db")
    mem.execute("ATTACH DATABASE ? AS v", (str(root / "memory_vectors.db"),))
    mem.execute("ATTACH DATABASE ? AS g", (str(root / "memory_graph.db"),))
    current = "m.valid_until IS NULL AND m.superseded_by IS NULL"

    def one(sql: str) -> int:
        return int(mem.execute(sql).fetchone()[0])

    missing_entities = 0
    for (refs,) in mem.execute("SELECT entity_refs FROM memories"):
        for name in json.loads(refs or "[]"):
            hit = mem.execute(
                "SELECT 1 FROM g.entities WHERE user_id='u' AND name_lower=?", (name.lower(),)
            ).fetchone()
            missing_entities += hit is None
    out = {
        "memories": one("SELECT count(*) FROM memories"),
        "unsearchable_vector": one(
            f"SELECT count(*) FROM memories m WHERE {current} "
            "AND m.id NOT IN (SELECT memory_id FROM v.vec_metadata)"
        ),
        "unsearchable_text": one(
            f"SELECT count(*) FROM memories m WHERE {current} "
            "AND m.id NOT IN (SELECT memory_id FROM memory_fts)"
        ),
        "ghost_index_rows": one(
            "SELECT count(*) FROM v.vec_metadata WHERE memory_id NOT IN (SELECT id FROM memories)"
        ),
        "stale_index_rows": one(
            "SELECT count(*) FROM v.vec_metadata x JOIN memories m ON m.id = x.memory_id "
            "WHERE m.superseded_by IS NOT NULL"
        ),
        "broken_supersede": one(
            "SELECT count(*) FROM memories m WHERE m.superseded_by IS NOT NULL "
            "AND m.superseded_by NOT IN (SELECT id FROM memories)"
        ),
        "missing_entities": missing_entities,
    }
    mem.close()
    return out


def check_relate(root: Path) -> dict[str, int]:
    import relate

    db = relate.connect(str(root / "relate"), read_only=True)

    def one(q: str) -> int:
        return int(db.execute(q).fetchall()[0]["n"])

    out = {
        "memories": one("MATCH (m:Memory) RETURN count(m) AS n"),
        "unsearchable_vector": one(
            "MATCH (m:Memory) WHERE m.current = true AND m.embedding IS NULL RETURN count(m) AS n"
        ),
        "unsearchable_text": one(
            "MATCH (m:Memory) WHERE m.current = true AND m.content IS NULL RETURN count(m) AS n"
        ),
        "ghost_index_rows": 0,  # indexes are part of the node; there is nothing to orphan
        "stale_index_rows": one(
            "MATCH (m:Memory) WHERE m.superseded_by IS NOT NULL AND m.current = true "
            "RETURN count(m) AS n"
        ),
        "broken_supersede": one(
            "MATCH (m:Memory) WHERE m.superseded_by IS NOT NULL "
            "AND NOT EXISTS { (:Memory {id: m.superseded_by})-[:SUPERSEDES]->(m) } "
            "RETURN count(m) AS n"
        ),
        "missing_entities": one(
            "MATCH (m:Memory) UNWIND m.entity_refs AS name "
            "WITH m, name WHERE NOT EXISTS { (m)-[:MENTIONS]->(:Entity {key: 'u|' + toLower(name)}) } "
            "RETURN count(*) AS n"
        ),
    }
    db.close()
    return out


def trial(kind: str, seed: int, rng: random.Random) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix=f"hr-crash-{kind}-") as tmp:
        root = Path(tmp)
        proc = subprocess.Popen(
            [sys.executable, __file__, "--worker", kind, "--root", tmp, "--seed", str(seed)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert proc.stdout is not None
        line = proc.stdout.readline()
        if "ready" not in line:
            proc.kill()
            raise SystemExit(f"worker did not start: {proc.stderr.read() if proc.stderr else ''}")
        time.sleep(rng.uniform(0.05, 1.5))
        proc.send_signal(signal.SIGKILL)
        proc.wait()
        result = check_local(root) if kind == "local" else check_relate(root)
    result["backend"] = kind
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--backends", default="local,relate")
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--root", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        asyncio.run(worker(args.worker, Path(args.root), args.seed))
        return

    rng = random.Random(args.seed)
    summary: dict[str, Any] = {}
    for kind in args.backends.split(","):
        rows = [trial(kind, args.seed + t, rng) for t in range(args.trials)]
        keys = [k for k in rows[0] if k not in ("backend", "memories")]
        summary[kind] = {
            "trials": len(rows),
            "mean_memories_at_kill": round(sum(r["memories"] for r in rows) / len(rows), 1),
            "trials_with_any_inconsistency": sum(1 for r in rows if any(r[k] for k in keys)),
            "totals": {k: sum(r[k] for r in rows) for k in keys},
        }
        print(json.dumps({kind: summary[kind]}), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps({"seed": args.seed, "summary": summary}, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )


if __name__ == "__main__":
    main()
