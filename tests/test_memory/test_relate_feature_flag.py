"""The ``relate_memory_backend`` rollout feature: off by default, and when on the
proxy's embedded memory is stored in Relate, per project, beside the SQLite files."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from headroom.memory import storage_router as sr_mod
from headroom.proxy.memory_handler import MemoryConfig, MemoryHandler, MemoryMode
from headroom.rollout import resolve_rollout

from .backend_contract_support import HashingEmbedder

FEATURE = "relate_memory_backend"


def test_feature_is_off_by_default_on_every_channel() -> None:
    for channel in ("stable", "beta", "canary", "dev"):
        assert not resolve_rollout({"HEADROOM_ROLLOUT_CHANNEL": channel}).is_enabled(FEATURE)


@pytest.mark.parametrize(
    "env",
    [{"HEADROOM_MEMORY_RELATE": "1"}, {"HEADROOM_FEATURES": FEATURE}],
)
def test_feature_turns_on_with_one_setting(env: dict[str, str]) -> None:
    assert resolve_rollout(env).is_enabled(FEATURE)


@pytest.mark.parametrize(
    "env",
    [
        {"HEADROOM_MEMORY_RELATE": "0"},
        {"HEADROOM_FEATURES": FEATURE, "HEADROOM_DISABLE_FEATURES": FEATURE},
    ],
)
def test_feature_turns_off(env: dict[str, str]) -> None:
    assert not resolve_rollout(env).is_enabled(FEATURE)


def _handler(tmp_path: Path, *, relate_store: bool) -> MemoryHandler:
    config = MemoryConfig(
        enabled=True,
        backend="local",
        db_path=str(tmp_path / "memory.db"),
        mode=MemoryMode.AUTO_TAIL,
        relate_store=relate_store,
    )
    return MemoryHandler(config, agent_type="test")


def _ctx(cwd: str) -> sr_mod.RequestContext:
    return sr_mod.RequestContext(
        headers={"x-headroom-cwd": cwd}, system_prompt="", base_user_id="alice"
    )


def test_feature_on_stores_each_project_in_relate(tmp_path: Path) -> None:
    pytest.importorskip("relate")
    from headroom.memory.backends.relate import RelateBackend

    async def run() -> None:
        with patch("headroom.memory.factory._create_embedder", return_value=HashingEmbedder()):
            handler = _handler(tmp_path, relate_store=True)
            await handler._ensure_initialized()
            assert isinstance(handler._backend, RelateBackend)
            assert handler.health_status()["store"] == "relate"
            assert (tmp_path / "memory_relate").is_dir()
            assert not (tmp_path / "memory.db").exists()

            ctx = _ctx(str(tmp_path / "project-a"))
            await handler._execute_save(
                {"content": "Project A deploys with blue-green"}, "alice", request_context=ctx
            )
            backend, _scope, user_id = handler._resolve_for_request("alice", ctx)
            assert isinstance(backend, RelateBackend)
            assert backend._config.db_path.endswith("_relate")
            hits = await backend.search_memories("blue-green deploys", user_id)
            assert [h.memory.content for h in hits] == ["Project A deploys with blue-green"]
            project_store = backend._config.db_path

            await handler.close()

        # Closing released every writer lease: the store opens again in-process.
        reopened = RelateBackend(
            type(backend._config)(db_path=project_store, embedder=HashingEmbedder())
        )
        await reopened._ensure_initialized()
        await reopened.close()

    asyncio.run(run())


def test_feature_off_keeps_sqlite(tmp_path: Path) -> None:
    from headroom.memory.backends.local import LocalBackend

    async def run() -> None:
        with patch("headroom.memory.factory._create_embedder", return_value=HashingEmbedder()):
            handler = _handler(tmp_path, relate_store=False)
            await handler._ensure_initialized()
            assert isinstance(handler._backend, LocalBackend)
            assert handler.health_status()["store"] == "sqlite"
            assert not (tmp_path / "memory_relate").exists()
            await handler.close()

    asyncio.run(run())


def test_feature_on_without_relate_db_names_the_fix(tmp_path: Path) -> None:
    pytest.importorskip("relate")
    from headroom.memory.backends.relate import RelateBackend

    def missing(self: Any) -> None:
        raise ImportError("No module named 'relate'")

    async def run() -> None:
        with (
            patch("headroom.memory.factory._create_embedder", return_value=HashingEmbedder()),
            patch.object(RelateBackend, "_open", missing),
        ):
            handler = _handler(tmp_path, relate_store=True)
            with pytest.raises(ImportError, match=r"headroom-ai\[relate\]"):
                await handler._init_backend_locked()

    asyncio.run(run())


@pytest.mark.parametrize(("flag", "store"), [("1", "relate"), ("0", "sqlite")])
def test_proxy_reports_the_store_the_feature_selects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag: str, store: str
) -> None:
    pytest.importorskip("fastapi")
    pytest.importorskip("relate")
    from fastapi.testclient import TestClient

    from headroom.proxy.server import ProxyConfig, create_app

    monkeypatch.setenv("HEADROOM_SKIP_UPSTREAM_CHECK", "1")
    monkeypatch.setenv("HEADROOM_MEMORY_RELATE", flag)
    config = ProxyConfig(
        optimize=False,
        cache_enabled=False,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        memory_enabled=True,
        memory_backend="local",
        memory_db_path=str(tmp_path / "memory.db"),
    )
    with (
        patch("headroom.memory.factory._create_embedder", return_value=HashingEmbedder(384)),
        TestClient(create_app(config)) as client,
    ):
        memory = client.get("/readyz").json()["checks"]["memory"]

    assert memory["status"] == "healthy"
    assert memory["store"] == store
    assert (tmp_path / "memory_relate").is_dir() is (store == "relate")
