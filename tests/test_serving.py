from __future__ import annotations

from pathlib import Path

import pytest

from mlx_stt.errors import MlxSttError
from mlx_stt.serving import GIB, InsufficientMemoryError, ServingEngine, parse_memory_budget

ASR_17B = "qwen3-asr-1.7b-8bit"
ASR_06B = "qwen3-asr-0.6b-8bit"


class FakeAsrEngine:
    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.asr = None
        self.aligner = None
        self.loaded = False
        self.unload_count = 0
        FakeAsrEngine.instances.append(self)

    def load(self):
        self.loaded = True
        self.unload_count = 0

    def unload_asr(self):
        self.asr = None
        self.loaded = False
        self.unload_count += 1

    def transcribe(self, input_path, *, align=True, language=None):
        return {
            "text": "ok",
            "language": "zh",
            "duration_seconds": 1.0,
            "segments": [],
        }


@pytest.fixture(autouse=True)
def fake_serving_models(monkeypatch):
    import mlx_stt.serving as serving

    FakeAsrEngine.instances = []
    monkeypatch.setattr(serving, "TranscriptionEngine", FakeAsrEngine)
    monkeypatch.setattr(serving, "resolve_model", lambda *args, **kwargs: Path("/models/model"))
    monkeypatch.setattr(serving, "load_stt_model", lambda path: object())
    return FakeAsrEngine


def test_parse_memory_budget_defaults_and_units():
    assert parse_memory_budget(None, 16 * GIB) == int(16 * GIB * 0.75)
    assert parse_memory_budget(None, None) == 8 * GIB
    assert parse_memory_budget("75%", 16 * GIB) == 12 * GIB
    assert parse_memory_budget("8GiB", None) == 8 * GIB
    assert parse_memory_budget("8G", None) == 8 * GIB
    assert parse_memory_budget("8192M", None) == 8 * GIB
    assert parse_memory_budget("8", None) == 8 * GIB
    with pytest.raises(MlxSttError):
        parse_memory_budget("not-a-size", None)


def test_resolve_model_alias_accepts_allowed_names(fake_serving_models):
    engine = ServingEngine(allowed_aliases=[ASR_17B, ASR_06B], default_alias=ASR_17B, memory_budget_bytes=32 * GIB)

    assert engine.resolve_model_alias(None) == ASR_17B
    assert engine.resolve_model_alias("") == ASR_17B
    assert engine.resolve_model_alias("default") == ASR_17B
    assert engine.resolve_model_alias(ASR_06B) == ASR_06B
    assert engine.resolve_model_alias("qwen3-asr-0.6b") == ASR_06B
    assert engine.resolve_model_alias("mlx-community/Qwen3-ASR-0.6B-8bit") == ASR_06B


def test_resolve_model_alias_rejects_disallowed_and_unknown(fake_serving_models):
    engine = ServingEngine(allowed_aliases=[ASR_06B], default_alias=ASR_06B, memory_budget_bytes=32 * GIB)

    with pytest.raises(MlxSttError, match="not allowed"):
        engine.resolve_model_alias(ASR_17B)
    with pytest.raises(MlxSttError, match="Unsupported local model"):
        engine.resolve_model_alias("not-a-model")


def test_model_infos_and_health_report_loaded_state(fake_serving_models):
    engine = ServingEngine(allowed_aliases=[ASR_17B, ASR_06B], default_alias=ASR_17B, memory_budget_bytes=32 * GIB)
    engine.load()

    infos = {info["alias"]: info for info in engine.model_infos()}
    assert infos[ASR_17B]["loaded"] is True
    assert infos[ASR_17B]["default"] is True
    assert infos[ASR_06B]["loaded"] is False

    health = engine.health_info()
    assert health["default_model"] == ASR_17B
    assert health["allowed_models"] == [ASR_17B, ASR_06B]
    assert health["loaded_models"] == [ASR_17B]
    assert health["alignment"] is True


def test_lru_eviction_keeps_only_models_that_fit(fake_serving_models):
    engine = ServingEngine(allowed_aliases=[ASR_17B, ASR_06B], default_alias=ASR_17B, memory_budget_bytes=9 * GIB)
    engine.load()

    engine.transcribe(ASR_06B, Path("audio.wav"), align=False)

    assert engine._loaded[ASR_17B] is False
    assert engine._loaded[ASR_06B] is True
    by_alias = {instance.kwargs["model_alias"]: instance for instance in fake_serving_models.instances}
    assert by_alias[ASR_17B].unload_count == 1
    assert by_alias[ASR_06B].loaded is True

    engine.transcribe(ASR_17B, Path("audio.wav"), align=False)

    assert engine._loaded[ASR_17B] is True
    assert engine._loaded[ASR_06B] is False


def test_insufficient_memory_budget_raises(fake_serving_models):
    engine = ServingEngine(allowed_aliases=[ASR_17B], default_alias=ASR_17B, memory_budget_bytes=3 * GIB)

    with pytest.raises(InsufficientMemoryError):
        engine.load()
