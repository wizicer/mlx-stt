from __future__ import annotations

import gc
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from .audio import duration_seconds, prepare_audio, split_wav
from .errors import MlxSttError
from .models import (
    ALIGNER_MODELS,
    ASR_MODELS,
    DEFAULT_ALIGNER_ALIAS,
    DEFAULT_ASR_ALIAS,
    canonical_language,
    resolve_model,
)
from .tokenizers import install_align_patches


def load_stt_model(path: Path) -> Any:
    from mlx_audio.stt.utils import load_model

    return load_model(str(path))


def output_language(language: str) -> str:
    normalized = language.strip().lower().replace("_", "-")
    if normalized in {"chinese", "zh", "zh-cn", "zh-hans", "zh-hant"}:
        return "zh"
    return language


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_name = handle.name
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temporary_name, path)
    finally:
        if temporary_name is not None and os.path.exists(temporary_name):
            os.unlink(temporary_name)


OUTPUT_FORMATS = {"json", "srt", "vtt", "txt"}


def infer_output_format(output_path: Path | str, explicit_format: str | None = None) -> str:
    if explicit_format is not None:
        output_format = explicit_format.strip().lower()
        if output_format not in OUTPUT_FORMATS:
            raise MlxSttError(f"Unsupported output format: {explicit_format}")
        return output_format
    suffix = Path(output_path).suffix.lower()
    if suffix in {".srt", ".vtt", ".txt"}:
        return suffix[1:]
    return "json"


def _subtitle_timestamp_parts(seconds: float) -> tuple[int, int, int, int]:
    total_ms = max(0, int(round(float(seconds) * 1000)))
    hours, remainder = divmod(total_ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return hours, minutes, secs, millis


def _srt_timestamp(seconds: float) -> str:
    hours, minutes, secs, millis = _subtitle_timestamp_parts(seconds)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _vtt_timestamp(seconds: float) -> str:
    hours, minutes, secs, millis = _subtitle_timestamp_parts(seconds)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def _subtitle_cues(payload: dict[str, Any]) -> list[tuple[float, float, str]]:
    cues = []
    for segment in payload.get("segments", []):
        text = str(segment.get("text", "")).strip()
        if not text:
            continue
        cues.append((float(segment["start"]), float(segment["end"]), text))
    return cues


def transcript_to_srt(payload: dict[str, Any]) -> str:
    lines: list[str] = []
    for index, (start, end, text) in enumerate(_subtitle_cues(payload), 1):
        lines.extend([str(index), f"{_srt_timestamp(start)} --> {_srt_timestamp(end)}", text, ""])
    if not lines:
        return ""
    return "\n".join(lines).rstrip() + "\n"


def transcript_to_vtt(payload: dict[str, Any]) -> str:
    lines = ["WEBVTT", ""]
    for start, end, text in _subtitle_cues(payload):
        lines.extend([f"{_vtt_timestamp(start)} --> {_vtt_timestamp(end)}", text, ""])
    return "\n".join(lines).rstrip() + "\n"


def transcript_to_txt(payload: dict[str, Any]) -> str:
    text = str(payload.get("text", ""))
    return text if text.endswith("\n") else text + "\n"


def render_transcript(payload: dict[str, Any], output_format: str) -> str:
    if output_format == "srt":
        return transcript_to_srt(payload)
    if output_format == "vtt":
        return transcript_to_vtt(payload)
    if output_format == "txt":
        return transcript_to_txt(payload)
    raise MlxSttError(f"Unsupported output format: {output_format}")


def _cohere_segment(item: dict[str, Any], offset: float, *, align: bool) -> dict[str, Any] | None:
    text = str(item.get("text", "")).strip()
    if not text:
        return None
    segment = {
        "text": text,
        "start": round(float(item.get("start", offset)) + offset, 3),
        "end": round(float(item.get("end", offset)) + offset, 3),
    }
    if align:
        tokens = [
            {
                "text": str(word.get("word", "")),
                "start": round(float(word.get("start", 0.0)) + offset, 3),
                "end": round(float(word.get("end", 0.0)) + offset, 3),
            }
            for word in item.get("words", [])
            if str(word.get("word", "")).strip()
        ]
        if tokens:
            segment["tokens"] = tokens
    return segment


class TranscriptionEngine:
    def __init__(
        self,
        *,
        model_alias: str = DEFAULT_ASR_ALIAS,
        model_path: Path | None = None,
        aligner_path: Path | None = None,
        language: str = "Chinese",
        chunk_seconds: int = 120,
        verbose: bool = False,
        load_aligner: bool = True,
        preload: bool = True,
        transcript_mode: str = "verbatim",
    ) -> None:
        if chunk_seconds <= 0:
            raise MlxSttError("--chunk-seconds must be positive")
        if transcript_mode not in {"verbatim", "clean"}:
            raise MlxSttError("--transcript-mode must be 'verbatim' or 'clean'")

        self.model_alias = model_alias
        self.language = language
        self.chunk_seconds = chunk_seconds
        self.verbose = verbose
        self.asr_spec = ASR_MODELS[model_alias]
        self.aligner_spec = ALIGNER_MODELS[DEFAULT_ALIGNER_ALIAS]
        self.self_aligned = self.asr_spec.self_aligned
        self.transcript_mode = transcript_mode
        self.explicit_model_path = model_path
        self.explicit_aligner_path = aligner_path
        self.load_aligner = load_aligner
        self.resolved_model: Path | None = None
        self.resolved_aligner: Path | None = None
        self.asr = None
        self.aligner = None
        self._lock = threading.Lock()
        if preload:
            self.load()

    def load(self) -> None:
        with self._lock:
            self._load_locked()

    def unload_asr(self) -> None:
        with self._lock:
            self.asr = None
            try:
                import mlx.core as mx

                mx.clear_cache()
            except Exception:
                pass
            gc.collect()

    def _resolve_locked(self) -> None:
        if self.resolved_model is None:
            self.resolved_model = resolve_model(self.asr_spec, explicit_path=self.explicit_model_path, download=True)
        if self.resolved_aligner is None and self.load_aligner and not self.self_aligned:
            self.resolved_aligner = resolve_model(
                self.aligner_spec,
                explicit_path=self.explicit_aligner_path,
                download=True,
            )

    def _load_locked(self) -> None:
        self._resolve_locked()
        if self.asr is None:
            self.asr = load_stt_model(self.resolved_model)
        if self.aligner is None and self.resolved_aligner is not None:
            self.aligner = load_stt_model(self.resolved_aligner)
            install_align_patches()

    def transcribe(
        self,
        input_path: Path,
        *,
        align: bool = True,
        language: str | None = None,
        verbose: bool | None = None,
    ) -> dict[str, Any]:
        requested_language = canonical_language(
            language or self.language,
            self.asr_spec.languages,
            "ASR",
            self.asr_spec.language_codes,
        )
        if align and not self.load_aligner and self.aligner is None and not self.self_aligned:
            raise MlxSttError("Forced alignment was requested, but the aligner model is not loaded")
        with self._lock:
            return self._transcribe_locked(
                Path(input_path).expanduser(),
                align=align,
                language=requested_language,
                verbose=self.verbose if verbose is None else verbose,
            )

    def _transcribe_locked(
        self,
        input_path: Path,
        *,
        align: bool,
        language: str,
        verbose: bool,
    ) -> dict[str, Any]:
        with tempfile.TemporaryDirectory(prefix="mlx-stt-") as temporary_directory:
            temp_root = Path(temporary_directory)
            prepared = prepare_audio(input_path, temp_root)
            self._resolve_locked()

            started = time.monotonic()
            self._load_locked()
            segments: list[dict[str, Any]] = []
            texts: list[str] = []
            asr_seconds = 0.0
            asr_tokens = 0
            chunks = split_wav(prepared.path, temp_root / "chunks", target_seconds=self.chunk_seconds)
            for chunk_path, offset in chunks:
                if self.self_aligned:
                    language_code = (
                        self.asr_spec.language_codes.get(language, language)
                        if self.asr_spec.language_codes
                        else language
                    )
                    result = self.asr.generate(
                        str(chunk_path),
                        language=language_code,
                        transcript_mode=self.transcript_mode,
                        word_timestamps=align,
                        verbose=verbose,
                    )
                    texts.append(str(result.text))
                    asr_seconds += float(getattr(result, "total_time", 0.0) or 0.0)
                    asr_tokens += int(getattr(result, "total_tokens", 0) or 0)
                    for item in result.segments or []:
                        segment = _cohere_segment(item, offset, align=align)
                        if segment is not None:
                            segments.append(segment)
                    continue

                result = self.asr.generate(str(chunk_path), language=language, verbose=verbose)
                text = str(result.text)
                texts.append(text)
                asr_seconds += float(getattr(result, "total_time", 0.0) or 0.0)
                asr_tokens += int(getattr(result, "total_tokens", 0) or 0)
                if not text.strip():
                    continue

                if align and self.aligner is not None:
                    alignment = self.aligner.generate(str(chunk_path), text=text, language=language)
                    tokens = [
                        {
                            "text": item.text,
                            "start": round(float(item.start_time) + offset, 3),
                            "end": round(float(item.end_time) + offset, 3),
                        }
                        for item in alignment.items
                    ]
                    if tokens:
                        segments.append(
                            {
                                "text": text,
                                "start": tokens[0]["start"],
                                "end": tokens[-1]["end"],
                                "tokens": tokens,
                            }
                        )
                else:
                    segments.append(
                        {
                            "text": text,
                            "start": round(offset, 3),
                            "end": round(offset + duration_seconds(chunk_path), 3),
                        }
                    )

            elapsed = time.monotonic() - started
            return {
                "schema_version": 1,
                "text": "".join(texts),
                "language": output_language(language),
                "duration_seconds": duration_seconds(prepared.path),
                "elapsed_seconds": elapsed,
                "segments": segments,
                "metadata": {
                    "backend": "mlx-audio",
                    "model": self.asr_spec.repo_id,
                    "aligner": (
                        self.aligner_spec.repo_id
                        if align and not self.self_aligned
                        else None
                    ),
                    "alignment": align,
                    "asr_total_time": asr_seconds,
                    "asr_total_tokens": asr_tokens,
                    "chunk_count": len(chunks),
                    "input_converted": prepared.converted,
                    "transcript_mode": self.transcript_mode if self.self_aligned else None,
                },
            }


def transcribe_audio(
    *,
    input_path: Path,
    output_path: Path,
    model_alias: str = DEFAULT_ASR_ALIAS,
    model_path: Path | None = None,
    aligner_path: Path | None = None,
    align: bool = True,
    language: str = "Chinese",
    chunk_seconds: int = 120,
    verbose: bool = False,
    output_format: str | None = None,
    transcript_mode: str = "verbatim",
) -> dict[str, Any]:
    engine = TranscriptionEngine(
        model_alias=model_alias,
        model_path=model_path,
        aligner_path=aligner_path,
        language=language,
        chunk_seconds=chunk_seconds,
        verbose=verbose,
        load_aligner=align and not ASR_MODELS[model_alias].self_aligned,
        preload=False,
        transcript_mode=transcript_mode,
    )
    payload = engine.transcribe(input_path, align=align, language=language, verbose=verbose)
    output_path = Path(output_path).expanduser()
    resolved_format = infer_output_format(output_path, output_format)
    if resolved_format == "json":
        if str(output_path) == "-":
            json.dump(payload, sys.stdout, ensure_ascii=False, indent=2)
            sys.stdout.write("\n")
        else:
            write_json_atomic(output_path, payload)
    else:
        content = render_transcript(payload, resolved_format)
        if str(output_path) == "-":
            sys.stdout.write(content)
        else:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(content, encoding="utf-8")
    return payload
