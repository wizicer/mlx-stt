from __future__ import annotations

import json
from types import SimpleNamespace

from mlx_stt.transcribe import transcribe_audio


class FakeAsr:
    def generate(self, _path, *, language, verbose=False):
        assert language == "Chinese"
        return SimpleNamespace(text="你好", total_time=0.1, total_tokens=2)


class FakeAligner:
    def generate(self, _path, *, text, language):
        assert text == "你好"
        assert language == "Chinese"
        return SimpleNamespace(
            items=[
                SimpleNamespace(text="你", start_time=0.1, end_time=0.2),
                SimpleNamespace(text="好", start_time=0.2, end_time=0.4),
            ]
        )


def make_model(path):
    path.mkdir(parents=True)
    (path / "config.json").write_text("{}", encoding="utf-8")
    return path


def test_transcribe_with_alignment_writes_json(tmp_path, write_pcm_wav, monkeypatch):
    source = write_pcm_wav(tmp_path / "input.wav", seconds=1.0)
    output = tmp_path / "result.json"
    asr_path = make_model(tmp_path / "asr-model")
    aligner_path = make_model(tmp_path / "aligner-model")
    loaded = []

    def fake_load(path):
        loaded.append(path)
        return FakeAsr() if path == asr_path else FakeAligner()

    monkeypatch.setattr("mlx_stt.transcribe.load_stt_model", fake_load)

    payload = transcribe_audio(
        input_path=source,
        output_path=output,
        model_path=asr_path,
        aligner_path=aligner_path,
        align=True,
    )

    assert loaded == [asr_path, aligner_path]
    written = json.loads(output.read_text(encoding="utf-8"))
    assert written == payload
    assert payload["text"] == "你好"
    assert payload["language"] == "zh"
    assert payload["metadata"]["alignment"] is True
    assert payload["metadata"]["chunk_count"] == 1
    assert payload["segments"][0]["tokens"] == [
        {"text": "你", "start": 0.1, "end": 0.2},
        {"text": "好", "start": 0.2, "end": 0.4},
    ]


def test_transcribe_no_align_does_not_load_aligner(tmp_path, write_pcm_wav, monkeypatch):
    source = write_pcm_wav(tmp_path / "input.wav", seconds=1.0)
    output = tmp_path / "result.json"
    asr_path = make_model(tmp_path / "asr-model")
    loaded = []

    def fake_load(path):
        loaded.append(path)
        return FakeAsr()

    monkeypatch.setattr("mlx_stt.transcribe.load_stt_model", fake_load)

    payload = transcribe_audio(
        input_path=source,
        output_path=output,
        model_path=asr_path,
        align=False,
    )

    assert loaded == [asr_path]
    assert payload["metadata"]["alignment"] is False
    assert payload["metadata"]["aligner"] is None
    assert "tokens" not in payload["segments"][0]
    assert payload["segments"][0]["start"] == 0


def test_transcribe_exports_srt_from_output_extension(tmp_path, write_pcm_wav, monkeypatch):
    source = write_pcm_wav(tmp_path / "input.wav", seconds=1.0)
    output = tmp_path / "result.srt"
    asr_path = make_model(tmp_path / "asr-model")
    aligner_path = make_model(tmp_path / "aligner-model")

    def fake_load(path):
        return FakeAsr() if path == asr_path else FakeAligner()

    monkeypatch.setattr("mlx_stt.transcribe.load_stt_model", fake_load)

    payload = transcribe_audio(
        input_path=source,
        output_path=output,
        model_path=asr_path,
        aligner_path=aligner_path,
        align=True,
    )

    assert payload["text"] == "你好"
    assert output.read_text(encoding="utf-8") == "1\n00:00:00,100 --> 00:00:00,400\n你好\n"


def test_transcribe_exports_vtt_with_explicit_format(tmp_path, write_pcm_wav, monkeypatch):
    source = write_pcm_wav(tmp_path / "input.wav", seconds=1.0)
    output = tmp_path / "result.txt"
    asr_path = make_model(tmp_path / "asr-model")
    aligner_path = make_model(tmp_path / "aligner-model")

    def fake_load(path):
        return FakeAsr() if path == asr_path else FakeAligner()

    monkeypatch.setattr("mlx_stt.transcribe.load_stt_model", fake_load)

    transcribe_audio(
        input_path=source,
        output_path=output,
        model_path=asr_path,
        aligner_path=aligner_path,
        align=True,
        output_format="vtt",
    )

    assert output.read_text(encoding="utf-8") == "WEBVTT\n\n00:00:00.100 --> 00:00:00.400\n你好\n"


def test_transcribe_exports_txt_from_output_extension(tmp_path, write_pcm_wav, monkeypatch):
    source = write_pcm_wav(tmp_path / "input.wav", seconds=1.0)
    output = tmp_path / "result.txt"
    asr_path = make_model(tmp_path / "asr-model")

    def fake_load(path):
        return FakeAsr()

    monkeypatch.setattr("mlx_stt.transcribe.load_stt_model", fake_load)

    transcribe_audio(
        input_path=source,
        output_path=output,
        model_path=asr_path,
        align=False,
    )

    assert output.read_text(encoding="utf-8") == "你好\n"


class FakeCohereAsr:
    def __init__(self):
        self.calls = []

    def generate(self, _path, *, language, transcript_mode, word_timestamps, verbose=False):
        self.calls.append(
            {
                "language": language,
                "transcript_mode": transcript_mode,
                "word_timestamps": word_timestamps,
            }
        )
        return SimpleNamespace(
            text="你好",
            total_time=0.1,
            total_tokens=2,
            segments=[
                {
                    "text": "你好",
                    "start": 0.1,
                    "end": 0.4,
                    "words": [
                        {"word": "你", "start": 0.1, "end": 0.2},
                        {"word": "好", "start": 0.2, "end": 0.4},
                    ],
                }
            ],
        )


def test_cohere_model_uses_builtin_word_timestamps(tmp_path, write_pcm_wav, monkeypatch):
    source = write_pcm_wav(tmp_path / "input.wav", seconds=1.0)
    output = tmp_path / "result.json"
    asr_path = make_model(tmp_path / "cohere-model")
    loaded = []
    fake = FakeCohereAsr()

    def fake_load(path):
        loaded.append(path)
        return fake

    monkeypatch.setattr("mlx_stt.transcribe.load_stt_model", fake_load)

    payload = transcribe_audio(
        input_path=source,
        output_path=output,
        model_alias="cohere-transcribe-2.0-nano-8bit",
        model_path=asr_path,
        align=True,
        language="chinese",
    )

    assert loaded == [asr_path]
    assert fake.calls == [
        {"language": "zh", "transcript_mode": "verbatim", "word_timestamps": True}
    ]
    assert payload["text"] == "你好"
    assert payload["language"] == "zh"
    segment = payload["segments"][0]
    assert segment["text"] == "你好"
    assert segment["start"] == 0.1
    assert segment["end"] == 0.4
    assert segment["tokens"] == [
        {"text": "你", "start": 0.1, "end": 0.2},
        {"text": "好", "start": 0.2, "end": 0.4},
    ]
    assert payload["metadata"]["aligner"] is None
    assert payload["metadata"]["alignment"] is True
    assert payload["metadata"]["transcript_mode"] == "verbatim"


def test_cohere_model_without_align_omits_tokens(tmp_path, write_pcm_wav, monkeypatch):
    source = write_pcm_wav(tmp_path / "input.wav", seconds=1.0)
    asr_path = make_model(tmp_path / "cohere-model")
    fake = FakeCohereAsr()

    monkeypatch.setattr("mlx_stt.transcribe.load_stt_model", lambda path: fake)

    payload = transcribe_audio(
        input_path=source,
        output_path=tmp_path / "result.json",
        model_alias="cohere-transcribe-2.0-8bit",
        model_path=asr_path,
        align=False,
        language="Auto",
        transcript_mode="clean",
    )

    assert fake.calls == [
        {"language": "auto", "transcript_mode": "clean", "word_timestamps": False}
    ]
    assert "tokens" not in payload["segments"][0]
