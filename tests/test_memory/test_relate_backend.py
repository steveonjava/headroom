"""Behaviour specific to the Relate memory backend."""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

import pytest

pytest.importorskip("relate")

from headroom.memory.backends.relate import (  # noqa: E402
    RelateBackend,
    RelateBackendConfig,
    RelateStoreLockedError,
)

from .backend_contract_support import DIM, HashingEmbedder, open_backend  # noqa: E402


@pytest.mark.asyncio
async def test_search_on_empty_store_returns_nothing(tmp_path: Path) -> None:
    async with open_backend("relate", tmp_path) as backend:
        assert await backend.search_memories("anything", "u", include_related=True) == []
        assert await backend.search_memories("anything", "u", include_related=False) == []


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
async def test_store_directory_is_owner_only(tmp_path: Path) -> None:
    async with open_backend("relate", tmp_path) as backend:
        await backend.save_memory("Private note", "u", 0.5)
        mode = stat.S_IMODE(os.stat(backend._config.db_path).st_mode)

    assert mode & 0o077 == 0, oct(mode)


@pytest.mark.asyncio
async def test_saved_memory_holds_a_float32_embedding(tmp_path: Path) -> None:
    # A list of Python floats costs ~32 bytes a coordinate in every Memory a caller
    # keeps (119 MB for 10k 384-d memories); the model's contract is an array.
    np = pytest.importorskip("numpy")
    async with open_backend("relate", tmp_path) as backend:
        memory = await backend.save_memory("Embeddings stay packed", "u", 0.5)

    assert isinstance(memory.embedding, np.ndarray)
    assert memory.embedding.dtype == np.float32
    assert memory.embedding.shape == (DIM,)


@pytest.mark.asyncio
async def test_default_fields_are_not_stored_and_read_back_as_defaults(tmp_path: Path) -> None:
    async with open_backend("relate", tmp_path) as backend:
        plain = await backend.save_memory("Nothing extra", "u", 0.5)
        tagged = await backend.save_memory("Has metadata", "u", 0.5, metadata={"k": "v"})
        await backend.record_access([tagged.id])
        stored = await backend._run(
            lambda: backend._db.execute(
                "MATCH (m:Memory {id: $id}) RETURN keys(m) AS keys", {"id": plain.id}
            ).fetchall()
        )
        plain_back = await backend.get_memory(plain.id)
        tagged_back = await backend.get_memory(tagged.id)

    assert not {"metadata_json", "promotion_chain", "access_count"} & set(stored[0]["keys"])
    assert plain_back is not None and tagged_back is not None
    assert (plain_back.metadata, plain_back.promotion_chain, plain_back.access_count) == ({}, [], 0)
    assert tagged_back.metadata == {"k": "v"}
    assert tagged_back.access_count == 1


@pytest.mark.asyncio
async def test_hybrid_search_finds_exact_term_and_keeps_cosine_scores(tmp_path: Path) -> None:
    async with open_backend("relate", tmp_path, hybrid_search=True) as backend:
        target = await backend.save_memory("Deploy key rotated on ticket OPS-4471", "u", 0.5)
        await backend.save_memory("Deploy keys are rotated quarterly", "u", 0.5)

        results = await backend.search_memories(
            "OPS-4471 (deploy)", "u", top_k=2, include_related=False
        )

    assert results[0].memory.id == target.id
    assert all(-1.0 <= r.score <= 1.0 for r in results)


@pytest.mark.asyncio
async def test_two_hop_expansion_and_hop_limit(tmp_path: Path) -> None:
    rels = [
        {"source": "Alpha", "target": "Beta", "type": "uses"},
        {"source": "Beta", "target": "Gamma", "type": "uses"},
    ]
    for hops, expect_far in ((2, True), (0, False)):
        root = tmp_path / f"hops{hops}"
        async with open_backend("relate", root, graph_hops=hops) as backend:
            seed = await backend.save_memory(
                "Alpha service overview",
                "u",
                0.5,
                entities=["Alpha", "Beta", "Gamma"],
                relationships=rels,
            )
            far = await backend.save_memory("Owner of the system", "u", 0.5, entities=["Gamma"])
            # Weak vector matches (cosine ~0.33) fill the direct-hit window, so `far`
            # (cosine 0) can only arrive through the graph, scored 0.8 x the seed.
            for i in range(30):
                await backend.save_memory(f"Alpha note {i}", "u", 0.5)
            # Rewrite the seed's mentions so only Alpha is linked; Gamma is two hops away.
            await backend._run(
                lambda seed_id=seed.id: backend._db.execute(
                    "MATCH (m:Memory {id: $id})-[r:MENTIONS]->(e:Entity) "
                    "WHERE e.name <> 'Alpha' DELETE r",
                    {"id": seed_id},
                )
            )
            results = await backend.search_memories(
                "Alpha service overview", "u", top_k=5, include_related=True
            )
        ids = [r.memory.id for r in results]
        assert seed.id in ids
        assert (far.id in ids) is expect_far


@pytest.mark.asyncio
async def test_history_follows_supersession_chain(tmp_path: Path) -> None:
    async with open_backend("relate", tmp_path) as backend:
        v1 = await backend.save_memory("Standup at 9", "u", 0.5)
        v2 = await backend.update_memory(v1.id, "Standup at 10")
        v3 = await backend.update_memory(v2.id, "Standup at 11")
        history = await backend.get_history(v3.id)
        with pytest.raises(ValueError):
            await backend.update_memory(v1.id, "Standup at 8")

    assert [m.content for m in history] == ["Standup at 11", "Standup at 10", "Standup at 9"]


@pytest.mark.asyncio
async def test_second_writer_gets_clear_error_and_reader_still_works(tmp_path: Path) -> None:
    async with open_backend("relate", tmp_path) as writer:
        m = await writer.save_memory("Shared fact", "u", 0.5)

        second = RelateBackend(
            RelateBackendConfig(
                db_path=str(tmp_path / "relate"), vector_dimension=DIM, embedder=HashingEmbedder()
            )
        )
        with pytest.raises(RelateStoreLockedError):
            await second._ensure_initialized()

        reader = RelateBackend(
            RelateBackendConfig(
                db_path=str(tmp_path / "relate"),
                vector_dimension=DIM,
                embedder=HashingEmbedder(),
                read_only=True,
            )
        )
        try:
            got = await reader.get_memory(m.id)
        finally:
            await reader.close()

    assert got is not None and got.content == "Shared fact"


@pytest.mark.asyncio
async def test_wrong_embedding_dimension_is_rejected(tmp_path: Path) -> None:
    backend = RelateBackend(
        RelateBackendConfig(
            db_path=str(tmp_path / "relate"), vector_dimension=DIM, embedder=HashingEmbedder(16)
        )
    )
    try:
        with pytest.raises(ValueError, match="dimension"):
            await backend.save_memory("x", "u", 0.5)
    finally:
        await backend.close()


@pytest.mark.asyncio
async def test_delete_removes_entities_no_longer_mentioned(tmp_path: Path) -> None:
    async with open_backend("relate", tmp_path) as backend:
        a = await backend.save_memory("A uses Kafka", "u", 0.5, entities=["Kafka", "Shared"])
        await backend.save_memory("B uses Shared", "u", 0.5, entities=["Shared"])
        await backend.delete_memory(a.id)
        names = await backend._run(
            lambda: backend._query("MATCH (e:Entity) RETURN e.name AS name ORDER BY name")
        )

    assert [r["name"] for r in names] == ["Shared"]
