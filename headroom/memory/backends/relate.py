"""Relate backend for Headroom's memory system.

Stores memories, their embeddings, a full-text index and the entity graph in a
single embedded Relate store (https://relatedb.ai, PyPI ``relate-db``).

Compared with :class:`~headroom.memory.backends.local.LocalBackend`, which
coordinates three SQLite files (memories, sqlite-vec vectors and the entity
graph) plus an FTS5 index:

- A save, batch save or supersede is one transaction in one store.
- Search filters by user, session and supersession *before* ranking, so other
  users' rows cannot crowd the target user's results out of the top-k window.
- Vector search, graph expansion and scoring run as a single Cypher statement.
- Every memory links to the entities it mentions (``MENTIONS``), so graph
  expansion keeps working after a memory is updated.

Relate connections are bound to the thread that opened them, so every database
call runs on one dedicated worker thread. That also keeps blocking database work
off the asyncio event loop.

Relate allows one writer process per store. A second process that opens the
same store for writing gets :class:`RelateStoreLockedError`; open it with
``read_only=True`` to read alongside a running writer.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from headroom.fileperms import private_dir
from headroom.memory.models import Memory, normalize_entity_refs

try:
    import numpy as np
except ImportError:  # pragma: no cover - numpy ships with the memory extras
    np = None  # type: ignore[assignment]
from headroom.memory.ports import MemorySearchResult
from headroom.models.config import ML_MODEL_DEFAULTS

if TYPE_CHECKING:
    from headroom.memory.ports import Embedder

logger = logging.getLogger(__name__)

T = TypeVar("T")

_VECTOR_INDEX = "headroom_memory_embedding"
_TEXT_INDEX = "headroom_memory_content"

# Properties returned for a Memory. The embedding is left out on purpose: no
# caller of search or get needs it, and it is the largest value on the node.
_MEMORY_PROJECTION = (
    "{.id, .content, .user_id, .session_id, .agent_id, .turn_id, .importance, "
    ".created_ms, .valid_from_ms, .valid_until_ms, .supersedes, .superseded_by, "
    ".promoted_from, .promotion_chain, .access_count, .last_accessed_ms, "
    ".entity_refs, .metadata_json}"
)

# Characters that Relate's full-text query parser treats as syntax.
_FULLTEXT_SYNTAX = re.compile(r"[^\w\s]", re.UNICODE)


class RelateStoreLockedError(RuntimeError):
    """Another process holds the writer lease on this Relate store."""


def relate_store_path(sqlite_db_path: str | Path) -> Path:
    """The Relate store directory that stands in for a SQLite memory file.

    ``.../memory.db`` maps to ``.../memory_relate/``. The two never overlap,
    so switching the ``relate_memory_backend`` feature off returns to the
    SQLite memories exactly as they were.
    """
    path = Path(sqlite_db_path)
    return path.with_name(f"{path.stem}_relate")


@dataclass
class RelateBackendConfig:
    """Configuration for :class:`RelateBackend`.

    Attributes:
        db_path: Directory holding the Relate store. A directory store (not a
            single ``.rl`` file) lets read-only processes open it while a writer
            is running.
        embedder_backend: "onnx", "local", "openai" or "ollama", as for
            LocalBackend.
        embedder_model: Embedding model name.
        vector_dimension: Embedding size; must match the embedder.
        hybrid_search: Fuse vector and full-text rankings with reciprocal rank
            fusion. Scores stay cosine similarities either way, so similarity
            floors keep their meaning.
        graph_hops: How many RELATED hops graph expansion follows between
            entities (0 means memories that share an entity).
        graph_decay: A memory found only through the graph scores
            ``graph_decay`` times the best direct hit that reaches it.
        read_only: Open without taking the writer lease.
        embedder: Use this embedder instead of building one from the settings
            above (tests and benchmarks).
    """

    db_path: str = "memory_relate"
    embedder_backend: str = "onnx"
    embedder_model: str = field(default_factory=lambda: ML_MODEL_DEFAULTS.sentence_transformer)
    vector_dimension: int = field(
        default_factory=lambda: ML_MODEL_DEFAULTS.sentence_transformer_dim
    )
    openai_api_key: str | None = None
    ollama_base_url: str = "http://localhost:11434"
    hybrid_search: bool = False
    graph_hops: int = 2
    graph_decay: float = 0.8
    read_only: bool = False
    embedder: Embedder | None = None


def _utcnow() -> datetime:
    """Naive UTC now, the convention Memory uses for its timestamps."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _to_ms(value: datetime | None) -> int | None:
    """Epoch milliseconds for a datetime. Naive values are taken as UTC.

    Times are stored as integers because Relate maps a naive Python datetime to
    LOCAL DATETIME, which never compares equal to a zoned DATETIME.
    """
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return int(value.timestamp() * 1000)


def _from_ms(value: int | None) -> datetime | None:
    """Naive UTC datetime, matching the naive-UTC convention of Memory."""
    if value is None:
        return None
    return datetime.fromtimestamp(value / 1000, tz=timezone.utc).replace(tzinfo=None)


def _entity_key(user_id: str, name: str) -> str:
    return f"{user_id}|{name.strip().lower()}"


def _sanitize_fulltext(query: str) -> str:
    """Strip characters Relate's full-text parser rejects; words are OR'd."""
    words = _FULLTEXT_SYNTAX.sub(" ", query).split()
    reserved = {"AND", "OR", "NOT"}
    return " ".join(w for w in words if w not in reserved)


def _memory_from_row(row: dict[str, Any]) -> Memory:
    metadata_json = row.get("metadata_json")
    return Memory(
        id=row["id"],
        content=row.get("content") or "",
        user_id=row.get("user_id") or "",
        session_id=row.get("session_id"),
        agent_id=row.get("agent_id"),
        turn_id=row.get("turn_id"),
        created_at=_from_ms(row.get("created_ms")) or _utcnow(),
        valid_from=_from_ms(row.get("valid_from_ms")) or _utcnow(),
        valid_until=_from_ms(row.get("valid_until_ms")),
        importance=float(row.get("importance") or 0.0),
        supersedes=row.get("supersedes"),
        superseded_by=row.get("superseded_by"),
        promoted_from=row.get("promoted_from"),
        promotion_chain=list(row.get("promotion_chain") or []),
        access_count=int(row.get("access_count") or 0),
        last_accessed=_from_ms(row.get("last_accessed_ms")),
        entity_refs=normalize_entity_refs(row.get("entity_refs") or []),
        metadata=json.loads(metadata_json) if metadata_json else {},
    )


def _memory_row(memory: Memory, embedding: list[float]) -> dict[str, Any]:
    # Defaults are left off the node (a null property is not stored) and
    # restored by ``_memory_from_row``: at 10k memories an empty list, an
    # empty JSON object and a zero counter cost ~4 MB of resident store.
    return {
        "id": memory.id,
        "content": memory.content,
        "user_id": memory.user_id,
        "session_id": memory.session_id,
        "agent_id": memory.agent_id,
        "turn_id": memory.turn_id,
        "importance": float(memory.importance),
        "created_ms": _to_ms(memory.created_at),
        "valid_from_ms": _to_ms(memory.valid_from),
        "valid_until_ms": _to_ms(memory.valid_until),
        "current": memory.valid_until is None and memory.superseded_by is None,
        "supersedes": memory.supersedes,
        "superseded_by": memory.superseded_by,
        "promoted_from": memory.promoted_from,
        "promotion_chain": list(memory.promotion_chain) or None,
        "access_count": int(memory.access_count) or None,
        "last_accessed_ms": _to_ms(memory.last_accessed),
        "entity_refs": list(memory.entity_refs),
        "metadata_json": (
            json.dumps(memory.metadata, sort_keys=True, default=str) if memory.metadata else None
        ),
        "embedding": embedding,
    }


class RelateBackend:
    """Memory backend on one embedded Relate graph store.

    Implements the same surface as LocalBackend: save, search (with graph
    expansion), update by supersession, delete, get, list and access tracking.

    Usage:
        backend = RelateBackend(RelateBackendConfig(db_path="./memory_relate"))
        await backend.save_memory(
            content="Alice works at Acme Corp",
            user_id="user123",
            importance=0.8,
            entities=["Alice", "Acme Corp"],
            relationships=[{"source": "Alice", "target": "Acme Corp", "type": "works_at"}],
        )
        results = await backend.search_memories("Where does Alice work?", "user123")
    """

    # The store holds a writer lease until closed, so a router that evicts
    # this backend must close it (see ``storage_router``).
    close_on_evict = True

    def __init__(self, config: RelateBackendConfig | None = None) -> None:
        self._config = config or RelateBackendConfig()
        self._executor: ThreadPoolExecutor | None = None
        self._db: Any = None
        self._embedder: Embedder | None = self._config.embedder
        self._initialized = False
        self._init_lock: asyncio.Lock | None = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def _run(self, fn: Callable[[], T]) -> T:
        """Run ``fn`` on the thread that owns the Relate connection."""
        assert self._executor is not None
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, fn)

    async def _ensure_initialized(self) -> None:
        if self._initialized:
            return
        if self._init_lock is None:
            self._init_lock = asyncio.Lock()
        async with self._init_lock:
            if self._initialized:
                return
            if self._embedder is None:
                # From the process-wide embedder cache, shared with every other
                # backend: never closed here, or closing one project's store
                # (router eviction) would drop the model under all the others.
                self._embedder = self._create_embedder()
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="headroom-relate")
            try:
                await self._run(self._open)
            except BaseException:
                self._executor.shutdown(wait=False)
                self._executor = None
                raise
            self._initialized = True

    def _create_embedder(self) -> Embedder:
        from headroom.memory.config import EmbedderBackend, MemoryConfig
        from headroom.memory.factory import _create_embedder

        backend_map = {
            "local": EmbedderBackend.LOCAL,
            "onnx": EmbedderBackend.ONNX,
            "openai": EmbedderBackend.OPENAI,
            "ollama": EmbedderBackend.OLLAMA,
        }
        mem_config = MemoryConfig(
            embedder_backend=backend_map.get(self._config.embedder_backend, EmbedderBackend.ONNX),
            embedder_model=self._config.embedder_model,
            vector_dimension=self._config.vector_dimension,
            openai_api_key=self._config.openai_api_key,
            ollama_base_url=self._config.ollama_base_url,
        )
        return _create_embedder(mem_config)

    def _open(self) -> None:
        """Open the store and create the schema. Runs on the worker thread."""
        try:
            import relate
        except ImportError as e:  # pragma: no cover - exercised without the extra
            raise ImportError(
                "The Relate memory backend needs the relate-db package: "
                "pip install 'headroom-ai[relate]'"
            ) from e

        path = Path(self._config.db_path)
        if not self._config.read_only:
            # Owner-only, like the SQLite memory files (``connect_private_sqlite``):
            # the store holds the user's memories, and a 0700 directory keeps
            # every file Relate writes inside it private.
            private_dir(path)
        try:
            self._db = relate.connect(str(path), read_only=self._config.read_only)
        except Exception as e:
            if "locked" in str(e).lower():
                raise RelateStoreLockedError(
                    f"Another process is writing to the Relate memory store at {path}. "
                    "Relate allows one writer per store; open it with read_only=True "
                    "to read alongside that process."
                ) from e
            raise
        if self._config.read_only:
            return

        dim = int(self._config.vector_dimension)
        for statement in (
            "CREATE CONSTRAINT headroom_memory_id IF NOT EXISTS "
            "FOR (m:Memory) REQUIRE m.id IS UNIQUE",
            "CREATE CONSTRAINT headroom_entity_key IF NOT EXISTS "
            "FOR (e:Entity) REQUIRE e.key IS UNIQUE",
            f"CREATE VECTOR INDEX {_VECTOR_INDEX} IF NOT EXISTS "
            "FOR (m:Memory) ON (m.embedding) "
            "WITH [m.user_id, m.session_id, m.current] "
            f"OPTIONS {{indexConfig: {{`vector.dimensions`: {dim}, "
            "`vector.similarity_function`: 'cosine'}}",
            f"CREATE FULLTEXT INDEX {_TEXT_INDEX} IF NOT EXISTS "
            "FOR (m:Memory) ON EACH [m.content] "
            "OPTIONS {indexConfig: {`fulltext.analyzer`: 'english'}}",
        ):
            self._db.execute(statement)

    @property
    def embedder(self) -> Embedder | None:
        """The embedder, once the backend is initialized (for warm-up)."""
        return self._embedder

    async def close(self) -> None:
        """Checkpoint and close the store, and release the worker thread."""
        if self._executor is not None:
            db = self._db

            def _close() -> None:
                if db is not None:
                    db.close()

            try:
                await self._run(_close)
            finally:
                self._executor.shutdown(wait=True)
        self._executor = None
        self._db = None
        self._initialized = False

    # ------------------------------------------------------------------
    # Worker-thread helpers
    # ------------------------------------------------------------------

    def _query(self, cypher: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        return [dict(r) for r in self._db.execute(cypher, params or {}).fetchall()]

    def _in_transaction(self, work: Callable[[], T]) -> T:
        """Run ``work`` in one explicit transaction; roll back on any error."""
        self._db.autocommit = False
        try:
            result = work()
            self._db.commit()
            return result
        except BaseException:
            self._db.rollback()
            raise
        finally:
            self._db.autocommit = True

    async def _embed_many(self, texts: list[str]) -> list[list[float]]:
        assert self._embedder is not None
        if len(texts) == 1:
            vectors = [await self._embedder.embed(texts[0])]
        else:
            vectors = await self._embedder.embed_batch(texts)
        dim = int(self._config.vector_dimension)
        out: list[list[float]] = []
        for v in vectors:
            as_list = [float(x) for x in (v.tolist() if hasattr(v, "tolist") else v)]
            if len(as_list) != dim:
                raise ValueError(
                    f"Embedding has dimension {len(as_list)}, but the Relate store "
                    f"was configured for {dim}"
                )
            out.append(as_list)
        return out

    # ------------------------------------------------------------------
    # Writes
    # ------------------------------------------------------------------

    def _write_memories(
        self,
        rows: list[dict[str, Any]],
        entities: list[dict[str, Any]],
        relationships: list[dict[str, Any]],
    ) -> None:
        """Create memories, their entities, MENTIONS and RELATED edges. Worker thread."""
        dim = int(self._config.vector_dimension)
        self._db.execute(
            f"""
            UNWIND $rows AS r
            CREATE (m:Memory {{
                id: r.id, content: r.content, user_id: r.user_id,
                session_id: r.session_id, agent_id: r.agent_id, turn_id: r.turn_id,
                importance: r.importance, created_ms: r.created_ms,
                valid_from_ms: r.valid_from_ms, valid_until_ms: r.valid_until_ms,
                current: r.current, supersedes: r.supersedes,
                superseded_by: r.superseded_by, promoted_from: r.promoted_from,
                promotion_chain: r.promotion_chain, access_count: r.access_count,
                last_accessed_ms: r.last_accessed_ms, entity_refs: r.entity_refs,
                metadata_json: r.metadata_json,
                embedding: vector(r.embedding, {dim}, FLOAT32)
            }})
            """,
            {"rows": rows},
        )
        if entities:
            self._db.execute(
                """
                UNWIND $entities AS ent
                MERGE (e:Entity {key: ent.key})
                  ON CREATE SET e.name = ent.name, e.entity_type = ent.entity_type,
                                e.user_id = ent.user_id
                WITH e, ent
                UNWIND ent.memory_ids AS mid
                MATCH (m:Memory {id: mid})
                MERGE (m)-[:MENTIONS]->(e)
                """,
                {"entities": entities},
            )
        if relationships:
            self._db.execute(
                """
                UNWIND $rels AS rel
                MATCH (a:Entity {key: rel.source}), (b:Entity {key: rel.target})
                MERGE (a)-[r:RELATED {relation_type: rel.relation_type}]->(b)
                  ON CREATE SET r.source_memory_id = rel.source_memory_id
                """,
                {"rels": relationships},
            )

    async def save_memory(
        self,
        content: str,
        user_id: str,
        importance: float = 0.5,
        entities: list[str] | None = None,
        relationships: list[dict[str, Any]] | None = None,
        metadata: dict[str, Any] | None = None,
        session_id: str | None = None,
        agent_id: str | None = None,
        turn_id: str | None = None,
        facts: list[str] | None = None,
        extracted_entities: list[dict[str, str]] | None = None,
        extracted_relationships: list[dict[str, str]] | None = None,
    ) -> Memory:
        """Save a memory (or one memory per pre-extracted fact) in one transaction.

        Accepts the same arguments as LocalBackend.save_memory. Every created
        memory links to every entity, so graph expansion still finds it after
        another memory that mentions the same entity is updated or deleted.

        Returns:
            The first memory created.
        """
        await self._ensure_initialized()

        entity_names: list[str] = normalize_entity_refs(entities)
        entity_types: dict[str, str] = {}
        for ent in extracted_entities or []:
            # LLM-supplied junk is skipped rather than failing the save
            # (LocalBackend does the same).
            name = ent.get("entity", "") if isinstance(ent, dict) else None
            if not isinstance(name, str):
                logger.debug("memory_save: skipping malformed extracted entity %r", ent)
                continue
            if name and name not in entity_names:
                entity_names.append(name)
            if name:
                entity_type = ent.get("entity_type", "unknown")
                entity_types[name.lower()] = (
                    entity_type if isinstance(entity_type, str) else "unknown"
                )

        all_relationships: list[dict[str, Any]] = list(relationships or [])
        for rel in extracted_relationships or []:
            if not isinstance(rel, dict):
                logger.debug("memory_save: skipping malformed relationship %r", rel)
                continue
            all_relationships.append(
                {
                    "source": rel.get("source", ""),
                    "target": rel.get("destination", ""),
                    "type": rel.get("relationship", "related_to"),
                }
            )

        base_metadata = dict(metadata or {})
        if facts or extracted_entities or extracted_relationships:
            base_metadata["_pre_extracted"] = True
            if facts:
                base_metadata["_fact_count"] = len(facts)

        if facts:
            memories = [
                Memory(
                    content=fact,
                    user_id=user_id,
                    session_id=session_id,
                    agent_id=agent_id,
                    turn_id=turn_id,
                    importance=importance,
                    entity_refs=list(entity_names),
                    metadata={**base_metadata, "_fact_index": i},
                )
                for i, fact in enumerate(facts)
            ]
        else:
            memories = [
                Memory(
                    content=content,
                    user_id=user_id,
                    session_id=session_id,
                    agent_id=agent_id,
                    turn_id=turn_id,
                    importance=importance,
                    entity_refs=list(entity_names),
                    metadata=base_metadata,
                )
            ]

        await self.save_memories_batch(
            memories,
            entity_types=entity_types,
            relationships=all_relationships,
        )
        return memories[0]

    async def save_memories_batch(
        self,
        memories: list[Memory],
        entity_types: dict[str, str] | None = None,
        relationships: list[dict[str, Any]] | None = None,
    ) -> list[Memory]:
        """Embed and store many memories in one transaction.

        Entities are taken from each memory's ``entity_refs``. ``relationships``
        use the ``source``/``target``/``type`` (or ``relation``) keys and are
        resolved against the entities of the same user.
        """
        await self._ensure_initialized()
        if not memories:
            return []
        missing = [m for m in memories if m.embedding is None]
        if missing:
            vectors = await self._embed_many([m.content for m in missing])
            for m, v in zip(missing, vectors):
                # The model's contract is a float32 array (``LocalBackend`` does
                # the same). A list of Python floats costs about 32 bytes per
                # coordinate for as long as the caller keeps the Memory.
                m.embedding = np.asarray(v, dtype=np.float32) if np is not None else v
        rows = [
            _memory_row(
                m,
                [
                    float(x)
                    for x in (
                        m.embedding.tolist() if hasattr(m.embedding, "tolist") else m.embedding
                    )
                ],
            )
            for m in memories
        ]

        types = entity_types or {}
        entity_rows: dict[str, dict[str, Any]] = {}
        for m in memories:
            for name in m.entity_refs:
                key = _entity_key(m.user_id, name)
                row = entity_rows.setdefault(
                    key,
                    {
                        "key": key,
                        "name": name,
                        "entity_type": types.get(name.lower(), "unknown"),
                        "user_id": m.user_id,
                        "memory_ids": [],
                    },
                )
                row["memory_ids"].append(m.id)

        rel_rows: list[dict[str, Any]] = []
        primary = memories[0]
        for rel in relationships or []:
            if not isinstance(rel, dict):
                logger.debug("memory_save: skipping malformed relationship %r", rel)
                continue
            source = rel.get("source", "")
            target = rel.get("target", "")
            if not (isinstance(source, str) and isinstance(target, str)):
                logger.debug("memory_save: skipping malformed relationship %r", rel)
                continue
            if not source or not target:
                continue
            source_key = _entity_key(primary.user_id, source)
            target_key = _entity_key(primary.user_id, target)
            if source_key not in entity_rows or target_key not in entity_rows:
                continue
            # The memory_save tool schema names the key `relation`; direct
            # callers and older docs use `type`.
            rel_type = rel.get("type") or rel.get("relation") or "related_to"
            rel_rows.append(
                {
                    "source": source_key,
                    "target": target_key,
                    "relation_type": rel_type if isinstance(rel_type, str) else "related_to",
                    "source_memory_id": primary.id,
                }
            )

        entities = list(entity_rows.values())
        await self._run(
            lambda: self._in_transaction(lambda: self._write_memories(rows, entities, rel_rows))
        )
        return memories

    async def update_memory(
        self,
        memory_id: str,
        new_content: str,
        reason: str | None = None,
        user_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Memory:
        """Replace a memory with a new version, keeping the old one as history.

        The old memory stops being current, the new one gets a SUPERSEDES edge
        to it and inherits its scope, metadata and entity links. ``metadata``
        is overlaid onto the inherited metadata (the old version's keys are
        kept). All of this is one transaction.

        Raises:
            ValueError: If the memory does not exist, belongs to another user,
                or has already been superseded.
        """
        _ = reason
        await self._ensure_initialized()
        old = await self.get_memory(memory_id)
        if old is None or (user_id is not None and old.user_id != user_id):
            raise ValueError(f"Memory {memory_id} not found")
        if old.superseded_by is not None:
            raise ValueError(f"Memory {memory_id} was already superseded by {old.superseded_by}")

        now = _utcnow()
        new = Memory(
            content=new_content,
            user_id=old.user_id,
            session_id=old.session_id,
            agent_id=old.agent_id,
            turn_id=old.turn_id,
            importance=old.importance,
            entity_refs=list(old.entity_refs),
            metadata={**old.metadata, **(metadata or {})},
            created_at=now,
            valid_from=now,
            supersedes=old.id,
        )
        (embedding,) = await self._embed_many([new_content])
        row = _memory_row(new, embedding)
        now_ms = _to_ms(now)

        def _supersede() -> None:
            self._write_memories([row], [], [])
            self._db.execute(
                """
                MATCH (old:Memory {id: $old_id}), (new:Memory {id: $new_id})
                SET old.current = false, old.valid_until_ms = $now_ms,
                    old.superseded_by = $new_id
                CREATE (new)-[:SUPERSEDES]->(old)
                WITH old, new
                MATCH (old)-[:MENTIONS]->(e:Entity)
                MERGE (new)-[:MENTIONS]->(e)
                """,
                {"old_id": old.id, "new_id": new.id, "now_ms": now_ms},
            )

        await self._run(lambda: self._in_transaction(_supersede))
        new.embedding = None
        return new

    async def delete_memory(
        self,
        memory_id: str,
        reason: str | None = None,
        user_id: str | None = None,
    ) -> bool:
        """Delete a memory and any entity no other memory mentions."""
        _ = reason
        await self._ensure_initialized()

        def _delete() -> None:
            self._db.execute(
                """
                MATCH (m:Memory {id: $id})
                WHERE $user_id IS NULL OR m.user_id = $user_id
                OPTIONAL MATCH (m)-[:MENTIONS]->(e:Entity)
                WITH m, collect(e) AS ents
                DETACH DELETE m
                WITH ents
                UNWIND ents AS e
                WITH e WHERE NOT EXISTS { (e)<-[:MENTIONS]-(:Memory) }
                DETACH DELETE e
                """,
                {"id": memory_id, "user_id": user_id},
            )

        exists = await self.get_memory(memory_id)
        if exists is None or (user_id is not None and exists.user_id != user_id):
            return False
        await self._run(lambda: self._in_transaction(_delete))
        return True

    async def clear_user(self, user_id: str) -> int:
        """Delete every memory and entity for a user. Returns memories deleted."""
        await self._ensure_initialized()

        def _clear() -> int:
            rows = self._query(
                "MATCH (m:Memory {user_id: $u}) DETACH DELETE m RETURN count(*) AS n",
                {"u": user_id},
            )
            self._db.execute("MATCH (e:Entity {user_id: $u}) DETACH DELETE e", {"u": user_id})
            return int(rows[0]["n"]) if rows else 0

        return await self._run(lambda: self._in_transaction(_clear))

    async def record_access(self, memory_ids: list[str]) -> int:
        """Bump access counts for memories returned to a caller."""
        if not memory_ids:
            return 0
        await self._ensure_initialized()
        now_ms = _to_ms(_utcnow())

        def _touch() -> int:
            rows = self._query(
                """
                UNWIND $ids AS id
                MATCH (m:Memory {id: id})
                SET m.access_count = coalesce(m.access_count, 0) + 1,
                    m.last_accessed_ms = $now
                RETURN count(m) AS n
                """,
                {"ids": list(memory_ids), "now": now_ms},
            )
            return int(rows[0]["n"]) if rows else 0

        return await self._run(_touch)

    async def refresh_memory_indexes(self, memory_id: str) -> Memory | None:
        """Indexes live in the same store as the memory, so there is nothing to sync."""
        return await self.get_memory(memory_id)

    # ------------------------------------------------------------------
    # Reads
    # ------------------------------------------------------------------

    async def get_memory(self, memory_id: str) -> Memory | None:
        await self._ensure_initialized()
        rows = await self._run(
            lambda: self._query(
                f"MATCH (m:Memory {{id: $id}}) RETURN m {_MEMORY_PROJECTION} AS m",
                {"id": memory_id},
            )
        )
        return _memory_from_row(rows[0]["m"]) if rows else None

    async def get_user_memories(self, user_id: str, limit: int | None = 100) -> list[Memory]:
        """Current and historical memories for a user, newest first."""
        await self._ensure_initialized()
        limit_clause = "LIMIT $limit" if limit is not None else ""
        rows = await self._run(
            lambda: self._query(
                f"""
                MATCH (m:Memory {{user_id: $u}})
                RETURN m {_MEMORY_PROJECTION} AS m
                ORDER BY m.created_ms DESC, m.id {limit_clause}
                """,
                {"u": user_id, "limit": limit},
            )
        )
        return [_memory_from_row(r["m"]) for r in rows]

    async def get_session_memories(
        self, user_id: str, session_id: str, limit: int = 100
    ) -> list[Memory]:
        await self._ensure_initialized()
        rows = await self._run(
            lambda: self._query(
                f"""
                MATCH (m:Memory {{user_id: $u, session_id: $s}})
                RETURN m {_MEMORY_PROJECTION} AS m
                ORDER BY m.created_ms DESC, m.id LIMIT $limit
                """,
                {"u": user_id, "s": session_id, "limit": limit},
            )
        )
        return [_memory_from_row(r["m"]) for r in rows]

    async def get_history(self, memory_id: str) -> list[Memory]:
        """The memory and every version it superseded, newest first."""
        await self._ensure_initialized()
        rows = await self._run(
            lambda: self._query(
                f"""
                MATCH (m:Memory {{id: $id}})
                OPTIONAL MATCH (m)-[:SUPERSEDES*1..100]->(old:Memory)
                WITH m, collect(old {_MEMORY_PROJECTION}) AS older
                RETURN m {_MEMORY_PROJECTION} AS m, older
                """,
                {"id": memory_id},
            )
        )
        if not rows:
            return []
        history = [_memory_from_row(rows[0]["m"])]
        history += sorted(
            (_memory_from_row(r) for r in rows[0]["older"]),
            key=lambda m: m.valid_from,
            reverse=True,
        )
        return history

    async def prepare_search_query(self, user_text: str, context: str) -> str:
        """Apply the local embedder's query window, as LocalBackend does."""
        await self._ensure_initialized()
        prepare: Callable[[str, str], Awaitable[str]] | None = getattr(
            self._embedder, "prepare_query", None
        )
        if prepare is not None:
            return await prepare(user_text, context)
        return "\n".join(part for part in (user_text, context) if part)

    def _search_statement(
        self,
        *,
        session_filter: bool,
        include_related: bool,
        hybrid: bool,
    ) -> str:
        session_clause = " AND m.session_id = $sid" if session_filter else ""
        vector_search = (
            f"MATCH (m:Memory) SEARCH m IN (VECTOR INDEX {_VECTOR_INDEX} FOR $v "
            f"WHERE m.user_id = $u AND m.current = true{session_clause} LIMIT $k) SCORE AS vs"
        )
        if hybrid:
            # A fulltext window filters only by entity set (`m IN <list>`), not
            # by property (Relate ADR-0714, from 1.5.0). Collect this user's
            # current memories first so the filter still applies before the
            # top-k, never after it.
            candidate_clause = session_clause.replace("m.", "c.")
            text_search = (
                f"MATCH (c:Memory) WHERE c.user_id = $u AND c.current = true{candidate_clause} "
                f"WITH collect(c) AS mine "
                f"MATCH (m:Memory) SEARCH m IN (FULLTEXT INDEX {_TEXT_INDEX} FOR $q "
                f"WHERE m IN mine LIMIT $k) SCORE AS fs"
            )
            seeds = f"""
            CALL () {{
              {vector_search}
              WITH m ORDER BY vs DESC, m.id
              WITH collect(m) AS ms
              UNWIND range(0, size(ms) - 1) AS i
              RETURN ms[i] AS m, i + 1 AS rank
              UNION ALL
              {text_search}
              WITH m ORDER BY fs DESC, m.id
              WITH collect(m) AS ms
              UNWIND range(0, size(ms) - 1) AS i
              RETURN ms[i] AS m, i + 1 AS rank
            }}
            WITH m, sum(1.0 / (60 + rank)) AS rrf
            WITH m, rrf, vector.similarity.cosine(m.embedding, $v) AS s
            WHERE s >= $min
            """
            order = "ORDER BY rrf DESC, m.id LIMIT $k"
        else:
            seeds = f"{vector_search} WITH m, vs AS s, vs AS rrf WHERE s >= $min"
            order = ""

        if not include_related:
            return f"""
            {seeds}
            WITH m, s, rrf {order}
            RETURN m {_MEMORY_PROJECTION} AS m, s, rrf, [] AS related
            """

        # Expand entities one hop at a time, keeping for each entity the best
        # score of any direct hit that reaches it. Merging per hop keeps the
        # work proportional to the entities reached rather than to the number
        # of paths, which explodes on dense graphs.
        #
        # The far end of every expansion is unlabelled and its predicates sit
        # after a WITH: with `(r:Memory)` and inline property predicates,
        # relate-db 1.3 plans a scan of every Memory node instead of expanding
        # from the bound entities (69 ms vs 7 ms at 10k memories). RELATED
        # only joins entities and MENTIONS only points from memories, so the
        # labels add nothing.
        hops = max(0, int(self._config.graph_hops))
        expand = "".join(
            """
              CALL (ents) {
                UNWIND ents AS x
                WITH x.e AS e0, x.s AS s0
                MATCH (e0)-[:RELATED]-(n)
                RETURN collect({e: n, s: s0}) AS step
              }
              CALL (ents, step) {
                UNWIND ents + step AS x
                WITH x.e AS e, max(x.s) AS s
                RETURN collect({e: e, s: s}) AS merged
              }
              WITH merged AS ents
            """
            for _ in range(hops)
        )
        related_session = " AND r.session_id = $sid" if session_filter else ""
        return f"""
        {seeds}
        WITH m, s, rrf {order}
        WITH collect(m) AS ms, collect(s) AS ss, collect(rrf) AS rrfs
        CALL (ms, ss) {{
          UNWIND range(0, size(ms) - 1) AS i
          WITH ms[i] AS m, ss[i] AS s
          MATCH (m)-[:MENTIONS]->(e)
          WITH e, max(s) AS s
          WITH collect({{e: e, s: s}}) AS ents
          {expand}
          UNWIND ents AS x
          WITH x.e AS e, x.s AS s
          MATCH (e)<-[:MENTIONS]-(r)
          WITH ms, r, s
          WHERE r.current = true AND r.user_id = $u{related_session} AND NOT r IN ms
          WITH r, max(s) AS seed
          WITH r, seed, vector.similarity.cosine(r.embedding, $v) AS rs
          ORDER BY seed DESC, rs DESC, r.id LIMIT $rk
          RETURN collect({{m: r {_MEMORY_PROJECTION}, seed: seed}}) AS related
        }}
        UNWIND range(0, size(ms) - 1) AS i
        WITH ms[i] AS m, ss[i] AS s, rrfs[i] AS rrf, related
        RETURN m {_MEMORY_PROJECTION} AS m, s, rrf, related
        """

    async def search_memories(
        self,
        query: str,
        user_id: str,
        top_k: int = 10,
        entities: list[str] | None = None,
        include_related: bool = True,
        min_similarity: float = 0.0,
        session_id: str | None = None,
    ) -> list[MemorySearchResult]:
        """Search current memories for a user, with optional graph expansion.

        One Cypher statement finds the nearest current memories for this user
        (and session, when given), optionally fused with full-text ranking, and
        collects current memories that share or neighbour their entities.
        Direct hits score by cosine similarity. A memory reached only through
        the graph scores ``graph_decay`` times the best direct hit that reaches
        it; expansion keeps the ``top_k`` best of those, breaking ties by the
        memory's own similarity to the query.
        """
        await self._ensure_initialized()
        (vector,) = await self._embed_many([query])
        hybrid = bool(self._config.hybrid_search and _sanitize_fulltext(query))
        statement = self._search_statement(
            session_filter=session_id is not None,
            include_related=include_related,
            hybrid=hybrid,
        )
        params = {
            "v": vector,
            "u": user_id,
            "k": top_k * 2 if include_related else top_k,
            "min": float(min_similarity),
            "sid": session_id,
            "q": _sanitize_fulltext(query),
            "rk": top_k,
        }
        rows = await self._run(lambda: self._query(statement, params))

        decay = float(self._config.graph_decay)
        best: dict[str, MemorySearchResult] = {}
        # Hybrid mode orders direct hits by fused rank and puts graph-only
        # memories after them; otherwise everything orders by score.
        order: dict[str, tuple[int, float]] = {}
        for row in rows:
            memory = _memory_from_row(row["m"])
            score = float(row["s"])
            best[memory.id] = MemorySearchResult(
                memory=memory,
                score=score,
                related_entities=list(memory.entity_refs),
                related_memories=[],
            )
            order[memory.id] = (1, float(row["rrf"])) if hybrid else (0, score)
        # The related set is the same on every row; read it once.
        for rel_row in (rows[0].get("related") or []) if rows else []:
            related = _memory_from_row(rel_row["m"])
            if related.id in best:
                continue
            related_score = float(rel_row["seed"]) * decay
            best[related.id] = MemorySearchResult(
                memory=related,
                score=related_score,
                related_entities=list(related.entity_refs),
                related_memories=[],
            )
            order[related.id] = (0, related_score)

        results = list(best.values())
        if entities:
            wanted = {e.lower() for e in normalize_entity_refs(entities)}
            results = [
                r for r in results if any(ref.lower() in wanted for ref in r.related_entities)
            ]
        results.sort(key=lambda r: (order[r.memory.id], r.score), reverse=True)
        return results[:top_k]

    # ------------------------------------------------------------------
    # Capabilities
    # ------------------------------------------------------------------

    @property
    def supports_graph(self) -> bool:
        return True

    @property
    def supports_vector_search(self) -> bool:
        return True

    @property
    def supports_text_search(self) -> bool:
        return True
