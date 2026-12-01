from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from mlx_stt import __version__
from mlx_stt.cli import main, parse_model_paths, parse_serve_models


def newly_imported_mlx_modules(before):
    return sorted(
        name
        for name in set(sys.modules) - before
        if name == "mlx" or name.startswith("mlx.") or name == "mlx_audio" or name.startswith("mlx_audio.")
    )


def test_version_does_not_import_mlx(capsys):
    before = set(sys.modules)

    with pytest.raises(SystemExit) as exc_info:
        main(["--version"])

    assert exc_info.value.code == 0
    assert f"mlx-stt {__version__}" in capsys.readouterr().out
    assert newly_imported_mlx_modules(before) == []


def test_help_does_not_import_mlx(capsys):
    before = set(sys.modules)

    with pytest.raises(SystemExit) as exc_info:
        main(["--help"])

    assert exc_info.value.code == 0
    help_output = capsys.readouterr().out
    assert "transcribe" in help_output
    assert "serve" in help_output
    assert newly_imported_mlx_modules(before) == []


def test_serve_help_does_not_import_mlx(capsys):
    before = set(sys.modules)

    with pytest.raises(SystemExit) as exc_info:
        main(["serve", "--help"])

    assert exc_info.value.code == 0
    help_output = capsys.readouterr().out
    assert "--port" in help_output
    assert "--api-key" in help_output
    assert "--memory-budget" in help_output
    assert newly_imported_mlx_modules(before) == []


def test_package_version_matches_pyproject():
    import tomllib

    pyproject = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8"))

    assert __version__ == pyproject["project"]["version"]


def test_parse_serve_models_supports_repeated_and_comma_values():
    assert parse_serve_models(None) == ["qwen3-asr-1.7b-8bit"]
    assert parse_serve_models(["qwen3-asr-0.6b-8bit,qwen3-asr-1.7b-8bit", "qwen3-asr-0.6b-8bit"]) == [
        "qwen3-asr-0.6b-8bit",
        "qwen3-asr-1.7b-8bit",
    ]
    assert parse_serve_models(["qwen3-asr-0.6b", "mlx-community/Qwen3-ASR-1.7B-8bit"]) == [
        "qwen3-asr-0.6b-8bit",
        "qwen3-asr-1.7b-8bit",
    ]


def test_parse_model_paths_requires_alias_for_multiple_models(tmp_path):
    allowed = ["qwen3-asr-1.7b-8bit", "qwen3-asr-0.6b-8bit"]
    paths = parse_model_paths(["qwen3-asr-0.6b=/models/small"], allowed)
    assert paths == {"qwen3-asr-0.6b-8bit": Path("/models/small")}

    with pytest.raises(Exception, match="exactly one allowed"):
        parse_model_paths(["/models/one"], allowed)
    assert parse_model_paths(["/models/one"], ["qwen3-asr-0.6b-8bit"]) == {
        "qwen3-asr-0.6b-8bit": Path("/models/one")
    }


def test_serve_uses_environment_api_key(monkeypatch):
    import mlx_stt.server
    import mlx_stt.serving

    captured = {}

    class FakeEngine:
        def __init__(self, **kwargs):
            captured["engine"] = kwargs

        def load(self):
            captured["loaded"] = True

    def fake_serve(engine, **kwargs):
        captured["engine_instance"] = engine
        captured["serve"] = kwargs

    monkeypatch.setattr(mlx_stt.serving, "ServingEngine", FakeEngine)
    monkeypatch.setattr(mlx_stt.server, "serve", fake_serve)
    monkeypatch.setenv("MLX_STT_API_KEY", "secret")

    assert main(["serve", "--port", "8123", "--model", "qwen3-asr-0.6b-8bit"]) == 0
    assert captured["engine"]["allowed_aliases"] == ["qwen3-asr-0.6b-8bit"]
    assert captured["engine"]["default_alias"] == "qwen3-asr-0.6b-8bit"
    assert captured["engine"]["memory_budget_bytes"] > 0
    assert captured["loaded"] is True
    assert captured["serve"]["port"] == 8123
    assert captured["serve"]["api_key"] == "secret"


def test_serve_allows_multiple_models_and_memory_budget(monkeypatch):
    import mlx_stt.server
    import mlx_stt.serving

    captured = {}

    class FakeEngine:
        def __init__(self, **kwargs):
            captured["engine"] = kwargs

        def load(self):
            pass

    monkeypatch.setattr(mlx_stt.serving, "ServingEngine", FakeEngine)
    monkeypatch.setattr(mlx_stt.server, "serve", lambda *_args, **_kwargs: None)

    assert (
        main(
            [
                "serve",
                "--model",
                "qwen3-asr-1.7b-8bit,qwen3-asr-0.6b-8bit",
                "--memory-budget",
                "8GB",
            ]
        )
        == 0
    )
    assert captured["engine"]["allowed_aliases"] == ["qwen3-asr-1.7b-8bit", "qwen3-asr-0.6b-8bit"]
    assert captured["engine"]["default_alias"] == "qwen3-asr-1.7b-8bit"
    assert captured["engine"]["memory_budget_bytes"] == 8_000_000_000


def test_serve_warns_at_startup_when_ffmpeg_is_missing(monkeypatch, capsys):
    import mlx_stt.audio
    import mlx_stt.server
    import mlx_stt.serving

    class FakeEngine:
        def __init__(self, **_kwargs):
            pass

        def load(self):
            pass

    monkeypatch.setattr(mlx_stt.audio, "ffmpeg_executable", lambda: None)
    monkeypatch.setattr(mlx_stt.serving, "ServingEngine", FakeEngine)
    monkeypatch.setattr(mlx_stt.server, "serve", lambda *_args, **_kwargs: None)

    assert main(["serve"]) == 0
    assert "ffmpeg was not found" in capsys.readouterr().err


def test_transcribe_normalizes_language_and_passes_output_format(monkeypatch):
    import mlx_stt.transcribe

    calls = {}

    def fake_transcribe_audio(**kwargs):
        calls.update(kwargs)
        return {}

    monkeypatch.setattr(mlx_stt.transcribe, "transcribe_audio", fake_transcribe_audio)

    assert (
        main(
            [
                "transcribe",
                "input.wav",
                "-o",
                "result.srt",
                "--format",
                "srt",
                "--language",
                "english",
                "--no-align",
            ]
        )
        == 0
    )
    assert calls["language"] == "English"
    assert calls["output_format"] == "srt"
    assert calls["align"] is False


def test_transcribe_align_is_opt_in(monkeypatch):
    import mlx_stt.transcribe

    calls = {}

    def fake_transcribe_audio(**kwargs):
        calls.update(kwargs)
        return {}

    monkeypatch.setattr(mlx_stt.transcribe, "transcribe_audio", fake_transcribe_audio)

    assert main(["transcribe", "input.wav", "-o", "result.json"]) == 0
    assert calls["align"] is False
    assert main(["transcribe", "input.wav", "-o", "result.json", "--align"]) == 0
    assert calls["align"] is True
    assert main(["transcribe", "input.wav", "-o", "result.json", "--no-align"]) == 0
    assert calls["align"] is False


def test_transcribe_rejects_unknown_language(capsys):
    assert main(["transcribe", "input.wav", "-o", "result.json", "--language", "Klingon", "--no-align"]) == 2
    assert "Unsupported ASR language" in capsys.readouterr().err


def test_transcribe_rejects_aligner_unsupported_language_with_alignment(capsys):
    assert main(["transcribe", "input.wav", "-o", "result.json", "--language", "Arabic", "--align"]) == 2
    assert "not supported by the forced aligner" in capsys.readouterr().err


def test_external_pythonpath_is_appended(monkeypatch, tmp_path):
    import mlx_stt.cli as cli_module

    first = tmp_path / "one"
    second = tmp_path / "two"
    first.mkdir()
    second.mkdir()
    monkeypatch.setenv("MLX_STT_PYTHONPATH", os.pathsep.join([str(first), str(second)]))
    before = list(sys.path)
    try:
        cli_module._apply_external_pythonpath()
        cli_module._apply_external_pythonpath()
        assert str(first.resolve()) in sys.path
        assert str(second.resolve()) in sys.path
        assert sys.path.count(str(first.resolve())) == 1
    finally:
        sys.path[:] = before
