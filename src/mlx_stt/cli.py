from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from pathlib import Path

from . import __version__
from .errors import MlxSttError
from .models import (
    ALIGNER_LANGUAGES,
    ALIGNER_MODELS,
    ASR_MODELS,
    DEFAULT_ASR_ALIAS,
    all_model_specs,
    canonical_language,
    configured_model_root,
    directory_size,
    find_local_model,
    format_bytes,
    install_targets,
    resolve_model,
)


def _apply_external_pythonpath() -> None:
    raw = os.environ.get("MLX_STT_PYTHONPATH")
    if not raw:
        return
    for entry in raw.split(os.pathsep):
        candidate = Path(entry).expanduser()
        if candidate.is_dir():
            resolved = str(candidate.resolve())
            if resolved not in sys.path:
                sys.path.append(resolved)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mlx-stt",
        description="Local speech-to-text for macOS Apple Silicon using MLX and Qwen3-ASR.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    transcribe = subparsers.add_parser("transcribe", help="transcribe an audio file")
    transcribe.add_argument("input", type=Path, help="input audio; 16 kHz mono PCM WAV is used directly")
    transcribe.add_argument("-o", "--output", type=Path, required=True, help="output path, or '-' for stdout")
    transcribe.add_argument(
        "--format",
        dest="output_format",
        choices=("json", "srt", "vtt", "txt"),
        help="output format (default: json, or inferred from the -o file extension)",
    )
    transcribe.add_argument("--language", default="Chinese", help="language for the ASR model (default: Chinese)")
    transcribe.add_argument("--model", choices=sorted(ASR_MODELS), default=DEFAULT_ASR_ALIAS, help="ASR model alias")
    transcribe.add_argument("--model-path", type=Path, help="local ASR model directory")
    transcribe.add_argument("--aligner-path", type=Path, help="local forced-aligner model directory")
    transcribe.add_argument(
        "--align",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="enable forced alignment and token timestamps (default: disabled)",
    )
    transcribe.add_argument("--chunk-seconds", type=int, default=120, help=argparse.SUPPRESS)
    transcribe.add_argument("--verbose", action="store_true", help="show mlx-audio progress while transcribing")
    transcribe.add_argument(
        "--transcript-mode",
        choices=("verbatim", "clean"),
        default="verbatim",
        help="Cohere Transcribe output mode (default: verbatim)",
    )
    transcribe.set_defaults(handler=command_transcribe)

    serve = subparsers.add_parser("serve", help="run an OpenAI-compatible local transcription API")
    serve.add_argument("--host", default="127.0.0.1", help="host interface to bind (default: 127.0.0.1)")
    serve.add_argument("--port", type=int, default=8080, help="port to bind (default: 8080)")
    serve.add_argument("--language", default="Chinese", help="default language for the ASR model")
    serve.add_argument(
        "--model",
        action="append",
        default=[],
        help="ASR model alias, short name, or repo ID to allow; repeat or comma-separate for multiple models",
    )
    serve.add_argument(
        "--model-path",
        action="append",
        default=[],
        help="local ASR model directory; use alias=/path when allowing multiple models",
    )
    serve.add_argument("--aligner-path", type=Path, help="local forced-aligner model directory")
    serve.add_argument(
        "--memory-budget",
        help="memory budget for loaded models, e.g. 12GB, 8GiB, or 75%% (default: 75%% of physical memory)",
    )
    serve.add_argument("--api-key", help="require this Bearer token; defaults to MLX_STT_API_KEY when set")
    serve.add_argument(
        "--log-level",
        default="info",
        choices=("critical", "error", "warning", "info", "debug", "trace"),
        help="uvicorn log level (default: info)",
    )
    serve.add_argument("--chunk-seconds", type=int, default=120, help=argparse.SUPPRESS)
    serve.add_argument(
        "--transcript-mode",
        choices=("verbatim", "clean"),
        default="verbatim",
        help="Cohere Transcribe output mode (default: verbatim)",
    )
    serve.set_defaults(handler=command_serve)

    models = subparsers.add_parser("models", help="inspect or download model weights")
    model_subparsers = models.add_subparsers(dest="models_command", required=True)

    models_list = model_subparsers.add_parser("list", help="list known models and local installation status")
    models_list.add_argument("--json", action="store_true", help="write machine-readable JSON")
    models_list.set_defaults(handler=command_models_list)

    install_choices = sorted(ASR_MODELS) + sorted(ALIGNER_MODELS) + ["default", "all"]
    models_install = model_subparsers.add_parser("install", help="download model weights into the configured cache")
    models_install.add_argument("model", choices=install_choices, help="model alias, 'default', or 'all'")
    models_install.set_defaults(handler=command_models_install)

    probe = subparsers.add_parser("probe", help="check MLX and Metal availability without loading model weights")
    probe.set_defaults(handler=command_probe)
    return parser


def command_probe(_args: argparse.Namespace) -> int:
    try:
        import mlx.core as mx
    except Exception as exc:
        raise MlxSttError(f"MLX could not be imported: {exc}") from exc

    metal_available = bool(mx.metal.is_available())
    if metal_available and hasattr(mx, "device_info"):
        device_info = mx.device_info()
    elif metal_available:
        device_info = mx.metal.device_info()
    else:
        device_info = {}
    try:
        mlx_version = package_version("mlx")
    except PackageNotFoundError:
        mlx_version = "unknown"
    payload = {
        "mlx_version": mlx_version,
        "metal_available": metal_available,
        "device": device_info.get("device_name"),
        "python": platform.python_version(),
        "frozen": bool(getattr(sys, "frozen", False)),
    }
    print(json.dumps(payload, ensure_ascii=False))
    return 0 if metal_available else 1


def command_models_list(args: argparse.Namespace) -> int:
    root = configured_model_root()
    rows = []
    for spec in all_model_specs():
        path = find_local_model(spec, root)
        rows.append(
            {
                "alias": spec.alias,
                "kind": spec.kind,
                "repo_id": spec.repo_id,
                "approximate_download": spec.approximate_download,
                "installed": path is not None,
                "path": str(path) if path is not None else None,
                "size": format_bytes(directory_size(path)) if path is not None else None,
            }
        )
    if args.json:
        print(json.dumps({"cache_root": str(root), "models": rows}, ensure_ascii=False, indent=2))
        return 0

    print(f"cache root: {root}")
    for row in rows:
        status = row["size"] if row["installed"] else f"not installed (~{row['approximate_download']})"
        print(f"{row['alias']:36} {row['kind']:15} {status}")
        if row["path"]:
            print(f"  {row['path']}")
    return 0


def command_models_install(args: argparse.Namespace) -> int:
    root = configured_model_root()
    root.mkdir(parents=True, exist_ok=True)
    specs = install_targets(args.model)
    for spec in specs:
        print(f"Ensuring {spec.repo_id} ({spec.approximate_download}) in {root}", file=sys.stderr)
        path = resolve_model(spec, cache_root=root, download=True)
        print(f"{spec.alias}: {path}")
    return 0


def _model_tokens(values: list[str] | None) -> list[str]:
    tokens: list[str] = []
    for value in values or []:
        for part in str(value).split(","):
            token = part.strip()
            if token:
                tokens.append(token)
    return tokens


def _canonical_asr_alias(token: str, aliases) -> str | None:
    lookup: dict[str, str] = {}
    for alias in aliases:
        spec = ASR_MODELS[alias]
        for key in (spec.alias, spec.alias.removesuffix("-8bit"), spec.repo_id):
            lookup[key.lower()] = alias
    return lookup.get(token.strip().lower())


def parse_serve_models(values: list[str] | None) -> list[str]:
    tokens = _model_tokens(values) or [DEFAULT_ASR_ALIAS]
    aliases: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        alias = _canonical_asr_alias(token, ASR_MODELS)
        if alias is None:
            raise MlxSttError(f"Unknown ASR model alias: {token}")
        if alias not in seen:
            seen.add(alias)
            aliases.append(alias)
    return aliases


def parse_model_paths(values: list[str] | None, allowed_aliases: list[str]) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for raw in values or []:
        text = str(raw).strip()
        if not text:
            continue
        if "=" in text:
            alias_token, path_text = text.split("=", 1)
            alias = _canonical_asr_alias(alias_token, allowed_aliases)
            if alias is None:
                raise MlxSttError(f"--model-path alias is not in the allowed model list: {alias_token.strip()}")
        else:
            if len(allowed_aliases) != 1:
                raise MlxSttError("--model-path without alias= requires exactly one allowed --model")
            alias = allowed_aliases[0]
            path_text = text
        path_value = path_text.strip()
        if not path_value:
            raise MlxSttError("--model-path requires a model directory")
        if alias in paths:
            raise MlxSttError(f"Duplicate --model-path for {alias}")
        paths[alias] = Path(path_value).expanduser()
    return paths


def command_serve(args: argparse.Namespace) -> int:
    if not 1 <= args.port <= 65535:
        raise MlxSttError("--port must be between 1 and 65535")

    from .audio import ffmpeg_executable
    from .server import serve
    from .serving import ServingEngine, parse_memory_budget, physical_memory_bytes

    if ffmpeg_executable() is None:
        print(
            "mlx-stt: warning: ffmpeg was not found; only 16 kHz mono PCM WAV input can be processed. "
            "Install ffmpeg with `brew install ffmpeg` to support MP3, M4A and other audio formats.",
            file=sys.stderr,
        )

    allowed_aliases = parse_serve_models(args.model)
    default_alias = DEFAULT_ASR_ALIAS if DEFAULT_ASR_ALIAS in allowed_aliases else allowed_aliases[0]
    language = canonical_language(
        args.language, ASR_MODELS[default_alias].languages, "ASR", ASR_MODELS[default_alias].language_codes
    )
    model_paths = parse_model_paths(args.model_path, allowed_aliases)
    memory_budget_bytes = parse_memory_budget(args.memory_budget, physical_memory_bytes())
    engine = ServingEngine(
        allowed_aliases=allowed_aliases,
        default_alias=default_alias,
        model_paths=model_paths,
        aligner_path=args.aligner_path,
        language=language,
        chunk_seconds=args.chunk_seconds,
        memory_budget_bytes=memory_budget_bytes,
        transcript_mode=args.transcript_mode,
    )
    engine.load()
    serve(
        engine,
        host=args.host,
        port=args.port,
        api_key=args.api_key or os.environ.get("MLX_STT_API_KEY") or None,
        log_level=args.log_level,
    )
    return 0


def command_transcribe(args: argparse.Namespace) -> int:
    from .transcribe import transcribe_audio

    spec = ASR_MODELS[args.model]
    language = canonical_language(args.language, spec.languages, "ASR", spec.language_codes)
    align = bool(args.align)
    if align and not spec.self_aligned and language not in ALIGNER_LANGUAGES:
        raise MlxSttError(
            f"Language {language!r} is not supported by the forced aligner; "
            f"omit --align or choose one of: {', '.join(ALIGNER_LANGUAGES)}"
        )
    transcribe_audio(
        input_path=args.input,
        output_path=args.output,
        model_alias=args.model,
        model_path=args.model_path,
        aligner_path=args.aligner_path,
        align=align,
        language=language,
        chunk_seconds=args.chunk_seconds,
        verbose=args.verbose,
        output_format=args.output_format,
        transcript_mode=args.transcript_mode,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    _apply_external_pythonpath()
    args = build_parser().parse_args(argv)
    try:
        return int(args.handler(args))
    except MlxSttError as exc:
        print(f"mlx-stt: error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("mlx-stt: interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
