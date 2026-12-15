from __future__ import annotations

import gc
import os
import threading
from pathlib import Path
from typing import Any

from .errors import MlxSttError
from .models import (
    ALIGNER_LANGUAGES,
    ALIGNER_MODELS,
    ASR_MODELS,
    DEFAULT_ALIGNER_ALIAS,
    DEFAULT_ASR_ALIAS,
    ModelSpec,
    canonical_language,
    resolve_model,
)
from .tokenizers import install_align_patches
from .transcribe import TranscriptionEngine, load_stt_model

GIB = 1024**3


class InsufficientMemoryError(MlxSttError):
    pass


def physical_memory_bytes() -> int | None:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, ValueError, OSError):
        return None
    if pages <= 0 or page_size <= 0:
        return None
    return pages * page_size


def parse_memory_budget(value: str | None, physical_bytes: int | None) -> int:
    if value is None or not value.strip():
        if physical_bytes is None:
            return 8 * GIB
        return int(physical_bytes * 0.75)

    text = value.strip()
    try:
        if text.endswith("%"):
            fraction = float(text[:-1]) / 100.0
            if physical_bytes is None:
                raise MlxSttError("--memory-budget percentage requires detectable physical memory")
            if not 0 < fraction <= 1:
                raise MlxSttError("--memory-budget percentage must be between 0 and 100")
            return int(physical_bytes * fraction)

        multiplier = GIB
        normalized = text.upper()
        for suffix, scale in (("GIB", GIB), ("GB", 10**9), ("G", GIB), ("MIB", 1024**2), ("MB", 10**6), ("M", 1024**2)):
            if normalized.endswith(suffix):
                multiplier = scale
                normalized = normalized[: -len(suffix)].strip()
                break
        amount = float(normalized)
    except ValueError as exc:
        raise MlxSttError(f"Invalid --memory-budget value: {value!r}") from exc

    if amount <= 0:
        raise MlxSttError("--memory-budget must be positive")
    return int(amount * multiplier)


class ServingEngine:
    def __init__(
        self,
        *,
        allowed_aliases: list[str] | tuple[str, ...] | None = None,
        default_alias: str = DEFAULT_ASR_ALIAS,
        model_paths: dict[str, Path] | None = None,
        aligner_path: Path | None = None,
        language: str = "Chinese",
        chunk_seconds: int = 120,
        memory_budget_bytes: int | None = None,
        verbose: bool = False,
        transcript_mode: str = "verbatim",
    ) -> None:
        aliases = list(allowed_aliases) if allowed_aliases else [default_alias]
        if not aliases:
            raise MlxSttError("At least one serve model is required")
        seen: set[str] = set()
        self.allowed_aliases: list[str] = []
        for alias in aliases:
            if alias not in ASR_MODELS:
                raise MlxSttError(f"Unknown ASR model alias: {alias}")
            if alias not in seen:
                seen.add(alias)
                self.allowed_aliases.append(alias)
        if default_alias not in seen:
            raise MlxSttError(f"Default model {default_alias!r} is not in the allowed model list")

        self._allowed_aliases = frozenset(self.allowed_aliases)
        self.default_alias = default_alias
        self.language = language
        self.chunk_seconds = chunk_seconds
        self.verbose = verbose
        self.transcript_mode = transcript_mode
        self.model_paths = dict(model_paths or {})
        self.aligner_path = aligner_path
        self.memory_budget_bytes = (
            memory_budget_bytes
            if memory_budget_bytes is not None
            else parse_memory_budget(None, physical_memory_bytes())
        )

        self._lock = threading.Lock()
        self._counter = 0
        self._aligner: Any | None = None
        self._resolved_aligner: Path | None = None
        self._aligner_spec: ModelSpec = ALIGNER_MODELS[DEFAULT_ALIGNER_ALIAS]
        self._engines: dict[str, TranscriptionEngine] = {}
        self._loaded: dict[str, bool] = {alias: False for alias in self.allowed_aliases}
        self._last_used: dict[str, int] = {alias: 0 for alias in self.allowed_aliases}
        for alias in self.allowed_aliases:
            self._engines[alias] = TranscriptionEngine(
                model_alias=alias,
                model_path=self.model_paths.get(alias),
                language=language,
                chunk_seconds=chunk_seconds,
                verbose=verbose,
                load_aligner=False,
                preload=False,
                transcript_mode=transcript_mode,
            )

    @property
    def aligner_loaded(self) -> bool:
        return self._aligner is not None

    def _touch(self, alias: str) -> None:
        self._counter += 1
        self._last_used[alias] = self._counter

    def _estimated_asr_bytes(self, alias: str) -> int:
        return int(ASR_MODELS[alias].estimated_runtime_memory_gb * GIB)

    def _estimated_aligner_bytes(self) -> int:
        return int(self._aligner_spec.estimated_runtime_memory_gb * GIB)

    def _current_estimate(self) -> int:
        total = self._estimated_aligner_bytes() if self._aligner is not None else 0
        total += sum(self._estimated_asr_bytes(alias) for alias, loaded in self._loaded.items() if loaded)
        return total

    def _evict_lru_locked(self, *, protected: str | None = None) -> str | None:
        candidates = [
            (self._last_used[alias], alias)
            for alias, loaded in self._loaded.items()
            if loaded and alias != protected
        ]
        if not candidates:
            return None
        _stamp, alias = min(candidates)
        engine = self._engines[alias]
        engine.unload_asr()
        self._loaded[alias] = False
        gc.collect()
        return alias

    def _ensure_aligner_locked(self) -> None:
        if self._aligner is not None:
            return
        if self._resolved_aligner is None:
            self._resolved_aligner = resolve_model(
                self._aligner_spec,
                explicit_path=self.aligner_path,
                download=True,
            )
        self._aligner = load_stt_model(self._resolved_aligner)
        install_align_patches()
        for engine in self._engines.values():
            engine.aligner = self._aligner

    def _ensure_asr_locked(self, alias: str) -> TranscriptionEngine:
        engine = self._engines[alias]
        if self._loaded[alias]:
            self._touch(alias)
            return engine

        needed = self._estimated_asr_bytes(alias)
        if self._current_estimate() + needed > self.memory_budget_bytes:
            while self._current_estimate() + needed > self.memory_budget_bytes:
                evicted = self._evict_lru_locked()
                if evicted is None:
                    raise InsufficientMemoryError(
                        f"Not enough memory budget to load {alias}; "
                        f"estimated need {needed / GIB:.1f} GiB, budget {self.memory_budget_bytes / GIB:.1f} GiB"
                    )
        engine.load()
        self._loaded[alias] = True
        self._touch(alias)
        if self._aligner is not None:
            engine.aligner = self._aligner
        return engine

    def resolve_model_alias(self, value: str | None) -> str:
        if value is None or not value.strip():
            return self.default_alias
        normalized = value.strip()
        if normalized.lower() == "default":
            return self.default_alias

        allowed_ids: dict[str, str] = {}
        known_ids: set[str] = set()
        for spec in ASR_MODELS.values():
            keys = (spec.alias, spec.alias.removesuffix("-8bit"), spec.repo_id)
            for key in keys:
                known_ids.add(key.lower())
                if spec.alias in self._allowed_aliases:
                    allowed_ids[key.lower()] = spec.alias
        resolved = allowed_ids.get(normalized.lower())
        if resolved is not None:
            return resolved
        if normalized.lower() in known_ids:
            raise MlxSttError(
                f"Model {normalized!r} is not allowed by this server. "
                f"Allowed models: {', '.join(self.allowed_aliases)}"
            )
        raise MlxSttError(f"Unsupported local model {normalized!r}")

    def transcribe(
        self,
        model_alias: str,
        input_path: Path,
        *,
        align: bool = True,
        language: str | None = None,
    ) -> dict[str, Any]:
        if model_alias not in self._engines:
            raise MlxSttError(f"Model {model_alias!r} is not allowed by this server")
        spec = ASR_MODELS[model_alias]
        with self._lock:
            if align:
                effective_language = language or self.language
                if effective_language:
                    canonical = canonical_language(
                        effective_language, spec.languages, "ASR", spec.language_codes
                    )
                    if not spec.self_aligned and canonical not in ALIGNER_LANGUAGES:
                        raise MlxSttError(
                            f"Language {canonical!r} is not supported by the forced aligner; "
                            "use segment-level timing or a supported language"
                        )
                if not spec.self_aligned:
                    self._ensure_aligner_locked()
            engine = self._ensure_asr_locked(model_alias)
            try:
                return engine.transcribe(
                    Path(input_path).expanduser(),
                    align=align,
                    language=language,
                )
            finally:
                self._touch(model_alias)

    def load(self) -> None:
        with self._lock:
            if any(not ASR_MODELS[alias].self_aligned for alias in self.allowed_aliases):
                self._ensure_aligner_locked()
            self._ensure_asr_locked(self.default_alias)

    def model_infos(self) -> list[dict[str, Any]]:
        infos = []
        for alias in self.allowed_aliases:
            spec = ASR_MODELS[alias]
            infos.append(
                {
                    "alias": alias,
                    "repo_id": spec.repo_id,
                    "approximate_download": spec.approximate_download,
                    "estimated_runtime_memory_gb": spec.estimated_runtime_memory_gb,
                    "loaded": self._loaded[alias],
                    "default": alias == self.default_alias,
                }
            )
        return infos

    def health_info(self) -> dict[str, Any]:
        return {
            "default_model": self.default_alias,
            "allowed_models": list(self.allowed_aliases),
            "loaded_models": [alias for alias, loaded in self._loaded.items() if loaded],
            "alignment": self._aligner is not None,
            "memory_budget_bytes": self.memory_budget_bytes,
        }
