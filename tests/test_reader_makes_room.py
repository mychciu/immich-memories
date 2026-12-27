"""On a small machine a local reader and Laya take turns in memory."""

import asyncio
from types import SimpleNamespace

import pytest

from immich_memories import local_inference
from immich_memories.analysis.audience import laya_reader
from immich_memories.analysis.llm import query
from immich_memories.config.models.llm import LLMConfig

GB = 1024**3


class Scorer:
    """Stands in for loaded weights."""

    def __init__(self):
        self.loaded = True

    def close(self):
        self.loaded = False


@pytest.fixture
def scorer(monkeypatch):
    held = Scorer()
    reader = laya_reader.LayaReader(held, threshold=0.5, checkpoint_id="test")
    monkeypatch.setattr(laya_reader, "_READERS", {("test",): reader})
    return held


def _ask(monkeypatch, scorer, *, base_url, memory):
    seen = []

    # WHY: the HTTP call to a model server
    async def answer(*args, **kwargs):
        seen.append(scorer.loaded)
        return "ok"

    budget = memory and SimpleNamespace(size=memory)
    monkeypatch.setattr(local_inference, "memory_budget", lambda: budget)
    monkeypatch.setattr(query, "_query_openai", answer)
    config = LLMConfig(
        enabled=True, provider="openai-compatible", base_url=base_url, model="reader"
    )
    asyncio.run(query._dispatch("?", config, 0, 10, 10, False, (), "low"))
    return seen


@pytest.mark.parametrize(
    ("base_url", "memory", "laya_loaded"),
    [
        ("http://reader:8092/v1", 5 * GB, False),
        ("http://reader:8092/v1", 32 * GB, True),
        ("http://reader:8092/v1", None, True),
        ("https://api.example.com/v1", 5 * GB, True),
    ],
)
def test_laya_leaves_memory_only_for_a_local_reader_on_a_small_machine(
    monkeypatch, scorer, base_url, memory, laya_loaded
):
    assert _ask(monkeypatch, scorer, base_url=base_url, memory=memory) == [laya_loaded]
