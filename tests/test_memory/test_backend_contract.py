"""Behaviour every memory backend must share, run against each backend."""

from __future__ import annotations

from pathlib import Path

import pytest

from .backend_contract_support import BACKENDS, open_backend


def _require(kind: str) -> None:
    if kind == "relate":
        pytest.importorskip("relate")
    if kind == "local":
        pytest.importorskip("sqlite_vec")


@pytest.fixture(params=BACKENDS)
def kind(request: pytest.FixtureRequest) -> str:
    _require(request.param)
    return request.param


@pytest.mark.asyncio
async def test_save_then_get_round_trips_fields(kind: str, tmp_path: Path) -> None:
    async with open_backend(kind, tmp_path) as backend:
        saved = await backend.save_memory(
            content="Alice prefers dark roast coffee",
            user_id="alice",
            importance=0.8,
            entities=["Alice", "coffee"],
            metadata={"source": "chat"},
            session_id="s1",
        )
        got = await backend.get_memory(saved.id)

    assert got is not None
    assert got.content == "Alice prefers dark roast coffee"
    assert got.user_id == "alice"
    assert got.session_id == "s1"
    assert got.importance == pytest.approx(0.8)
    assert sorted(got.entity_refs) == ["Alice", "coffee"]
    assert got.metadata["source"] == "chat"
    assert got.valid_until is None


@pytest.mark.asyncio
async def test_search_finds_relevant_memory_first(kind: str, tmp_path: Path) -> None:
    async with open_backend(kind, tmp_path) as backend:
        await backend.save_memory("The deploy pipeline runs on GitHub Actions", "u", 0.5)
        target = await backend.save_memory("Alice prefers dark roast coffee", "u", 0.5)
        await backend.save_memory("The database is Postgres 16", "u", 0.5)

        results = await backend.search_memories(
            "what coffee does Alice prefer", "u", top_k=3, include_related=False
        )

    assert results
    assert results[0].memory.id == target.id


@pytest.mark.asyncio
async def test_search_is_scoped_to_user(kind: str, tmp_path: Path) -> None:
    async with open_backend(kind, tmp_path) as backend:
        await backend.save_memory("Bob's laptop is a ThinkPad", "bob", 0.5)
        mine = await backend.save_memory("My laptop is a MacBook", "alice", 0.5)

        results = await backend.search_memories("laptop", "alice", top_k=5, include_related=False)

    assert [r.memory.id for r in results] == [mine.id]


@pytest.mark.asyncio
async def test_search_is_scoped_to_session(kind: str, tmp_path: Path) -> None:
    async with open_backend(kind, tmp_path) as backend:
        await backend.save_memory("Build uses cargo", "u", 0.5, session_id="s1")
        s2 = await backend.save_memory("Build uses make", "u", 0.5, session_id="s2")

        results = await backend.search_memories(
            "build tool", "u", top_k=5, include_related=False, session_id="s2"
        )

    assert [r.memory.id for r in results] == [s2.id]


@pytest.mark.asyncio
async def test_update_supersedes_and_hides_old_version(kind: str, tmp_path: Path) -> None:
    async with open_backend(kind, tmp_path) as backend:
        old = await backend.save_memory("Team standup is at 9am", "u", 0.5, entities=["standup"])
        new = await backend.update_memory(old.id, "Team standup is at 10am", user_id="u")

        results = await backend.search_memories("standup time", "u", top_k=5)
        old_after = await backend.get_memory(old.id)

    ids = [r.memory.id for r in results]
    assert new.id in ids
    assert old.id not in ids
    assert new.supersedes == old.id
    assert old_after is not None
    assert old_after.superseded_by == new.id
    assert old_after.valid_until is not None


@pytest.mark.asyncio
async def test_update_overlays_metadata_on_inherited_metadata(kind: str, tmp_path: Path) -> None:
    async with open_backend(kind, tmp_path) as backend:
        old = await backend.save_memory(
            "Deploys go out on Tuesdays",
            "u",
            0.5,
            metadata={"source": "chat", "confidence": 0.4},
        )
        new = await backend.update_memory(
            old.id,
            "Deploys go out on Thursdays",
            user_id="u",
            metadata={"confidence": 0.9, "verification": ["release calendar"]},
        )
        got = await backend.get_memory(new.id)

    assert got is not None
    assert got.metadata["source"] == "chat"
    assert got.metadata["confidence"] == pytest.approx(0.9)
    assert got.metadata["verification"] == ["release calendar"]


@pytest.mark.asyncio
async def test_save_skips_malformed_extracted_entities_and_relationships(
    kind: str, tmp_path: Path
) -> None:
    async with open_backend(kind, tmp_path) as backend:
        saved = await backend.save_memory(
            content="Alice works at Acme",
            user_id="u",
            importance=0.5,
            relationships=["not a dict", {"source": 1, "target": "Acme"}],  # type: ignore[list-item]
            extracted_entities=[
                {"entity": "Alice", "entity_type": "person"},
                "junk",  # type: ignore[list-item]
                {"entity": 7},  # type: ignore[dict-item]
                {"entity": "Acme", "entity_type": ["not", "a", "str"]},  # type: ignore[dict-item]
            ],
            extracted_relationships=[
                None,  # type: ignore[list-item]
                {"source": "Alice", "relationship": "works_at", "destination": "Acme"},
            ],
        )
        memories = await backend.get_user_memories("u")

    assert [m.id for m in memories] == [saved.id]
    assert sorted(saved.entity_refs) == ["Acme", "Alice"]


@pytest.mark.asyncio
async def test_update_rejects_other_users_memory(kind: str, tmp_path: Path) -> None:
    async with open_backend(kind, tmp_path) as backend:
        theirs = await backend.save_memory("Secret plan", "bob", 0.5)
        with pytest.raises(ValueError):
            await backend.update_memory(theirs.id, "Hijacked", user_id="alice")


@pytest.mark.asyncio
async def test_delete_removes_from_get_and_search(kind: str, tmp_path: Path) -> None:
    async with open_backend(kind, tmp_path) as backend:
        m = await backend.save_memory("Temporary note about lunch", "u", 0.5)
        assert await backend.delete_memory(m.id, user_id="u") is True
        assert await backend.get_memory(m.id) is None
        results = await backend.search_memories("lunch", "u", include_related=False)
        assert m.id not in [r.memory.id for r in results]
        assert await backend.delete_memory(m.id) is False


@pytest.mark.asyncio
async def test_delete_respects_owner(kind: str, tmp_path: Path) -> None:
    async with open_backend(kind, tmp_path) as backend:
        m = await backend.save_memory("Bob's note", "bob", 0.5)
        assert await backend.delete_memory(m.id, user_id="alice") is False
        assert await backend.get_memory(m.id) is not None


@pytest.mark.asyncio
async def test_graph_expansion_reaches_memory_through_related_entity(
    kind: str, tmp_path: Path
) -> None:
    async with open_backend(kind, tmp_path) as backend:
        seed = await backend.save_memory(
            "Alice manages Project Falcon",
            "u",
            0.5,
            entities=["Alice", "Project Falcon"],
            relationships=[{"source": "Alice", "target": "Project Falcon", "type": "manages"}],
        )
        linked = await backend.save_memory(
            "Project Falcon ships in March",
            "u",
            0.5,
            entities=["Project Falcon"],
        )

        results = await backend.search_memories(
            "who does Alice manage", "u", top_k=5, include_related=True
        )

    ids = [r.memory.id for r in results]
    assert seed.id in ids
    assert linked.id in ids


@pytest.mark.asyncio
async def test_facts_are_stored_as_separate_memories(kind: str, tmp_path: Path) -> None:
    async with open_backend(kind, tmp_path) as backend:
        first = await backend.save_memory(
            content="",
            user_id="u",
            importance=0.5,
            facts=["Uses Python 3.12", "Deploys with Docker"],
        )
        memories = await backend.get_user_memories("u")

    assert first.content == "Uses Python 3.12"
    assert sorted(m.content for m in memories) == ["Deploys with Docker", "Uses Python 3.12"]


@pytest.mark.asyncio
async def test_record_access_increments_count(kind: str, tmp_path: Path) -> None:
    async with open_backend(kind, tmp_path) as backend:
        m = await backend.save_memory("Counted memory", "u", 0.5)
        await backend.record_access([m.id])
        await backend.record_access([m.id])
        got = await backend.get_memory(m.id)

    assert got is not None
    assert got.access_count == 2


@pytest.mark.asyncio
async def test_memories_persist_across_reopen(kind: str, tmp_path: Path) -> None:
    async with open_backend(kind, tmp_path) as backend:
        m = await backend.save_memory("Persistent fact about rust", "u", 0.5)

    async with open_backend(kind, tmp_path) as backend:
        got = await backend.get_memory(m.id)
        results = await backend.search_memories("rust", "u", include_related=False)

    assert got is not None
    assert m.id in [r.memory.id for r in results]
