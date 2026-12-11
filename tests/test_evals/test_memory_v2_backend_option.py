"""`headroom evals memory-v2 --backend/--embedder` builds the backend under test."""

from __future__ import annotations

import pytest
from click.testing import CliRunner

from headroom.cli.evals import _memory_backend_factory, evals


def test_help_lists_the_backend_options() -> None:
    result = CliRunner().invoke(evals, ["memory-v2", "--help"])

    assert result.exit_code == 0, result.output
    assert "--backend [local|relate]" in result.output
    assert "--embedder [onnx|local]" in result.output
    assert "--drop-unsupported-params" in result.output


def test_default_keeps_the_evaluators_own_backend() -> None:
    assert _memory_backend_factory("local", None) is None


def test_local_with_an_embedder_builds_a_local_backend() -> None:
    from headroom.memory.backends.local import LocalBackend

    factory = _memory_backend_factory("local", "onnx")
    assert factory is not None
    backend = factory("conversation-1")

    assert isinstance(backend, LocalBackend)


def test_relate_builds_a_fresh_relate_backend_per_conversation() -> None:
    pytest.importorskip("relate")
    from headroom.memory.backends.relate import RelateBackend

    factory = _memory_backend_factory("relate", None)
    assert factory is not None
    first = factory("conversation-1")
    second = factory("conversation-2")

    assert isinstance(first, RelateBackend)
    assert isinstance(second, RelateBackend)
    assert first._config.db_path != second._config.db_path
    assert first._config.embedder_backend == "onnx"
