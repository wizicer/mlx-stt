# mlx-stt

Local speech-to-text for Apple Silicon Macs, producing text and token-level timestamps.

[![CI](https://github.com/wizicer/mlx-stt/actions/workflows/ci.yml/badge.svg)](https://github.com/wizicer/mlx-stt/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/wizicer/mlx-stt)](https://github.com/wizicer/mlx-stt/releases)
[![Platform](https://img.shields.io/badge/platform-macOS%20arm64-black)](#requirements)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

[English](README.md) · [简体中文](README.zh-CN.md)

`mlx-stt` is built on MLX, mlx-audio, Qwen3-ASR, and Qwen3-ForcedAligner. Audio is processed only on your Mac and is never uploaded.

## Supported languages

The default ASR model supports 30 languages:

Chinese, English, Cantonese, Arabic, German, French, Spanish, Portuguese, Indonesian, Italian, Korean, Russian, Thai, Vietnamese, Japanese, Turkish, Hindi, Malay, Dutch, Swedish, Danish, Finnish, Polish, Czech, Filipino, Persian, Greek, Romanian, Hungarian, Macedonian.

Precise token/character timestamps use Qwen3-ForcedAligner, which currently supports 11 languages:

Chinese, Cantonese, English, German, Spanish, French, Italian, Portuguese, Russian, Korean, Japanese.

The CLI and API default to Chinese. Pass `--language` or the API `language` field to select another supported language. For languages outside the aligner list, use `--no-align` or request segment-level timing only.

## Why mlx-stt

This project started with a practical evaluation. I initially expected to use an existing library because speech-to-text seemed like a mature capability, but during the search and testing I found that existing options struggled to provide the right combination of speed, accuracy, size, and word-level timestamps.

I first preferred a small Rust implementation, but existing Rust options were constrained in complete end-to-end performance. I ultimately chose an MLX-based solution: reasonably sized, fastest in this comparison, highly accurate, and able to produce stable token-level timestamps.

## Performance comparison

On an Apple M5 / 24 GB machine, using the same 4 minute 37 second Chinese audio clip with models already downloaded:

| Solution | Transcription only | Transcription + word timestamps | CER |
|---|---:|---:|---:|
| **[mlx-stt](https://github.com/wizicer/mlx-stt)** | **16.58 s** | **20.39 s** | **0.84%** |
| [OneAsr](https://github.com/eclipse005/OneAsr) | — | 52.48 s | 1.40% |
| [QwenASR](https://github.com/huanglizhuo/QwenASR) Rust CPU | 32.17 s | 54.85 s | 0.98% |
| [qwen3-asr-wgpu](https://github.com/eclipse005/qwen3-asr-wgpu) | — | 55.75 s | 0.84% |
| [OpenASR](https://github.com/QuintinShaw/openasr) 1.7B q8 | — | 162.32 s* | 12.50% |
| [second-state qwen3_asr_rs](https://github.com/second-state/qwen3_asr_rs) | 138.03 s | — | 1.40% |
| [qwen3-asr-rs](https://github.com/alan890104/qwen3-asr-rs) Candle | 212.68 s | — | 0.84% |

<small>
The test audio is 276.874 seconds long. Times are serial-test medians and exclude the first model download.
“—” means the option was not tested or does not support that mode. OpenASR returns segment-level timing rather than strict word-level timestamps.
See <a href="benchmark.md">benchmark.md</a> for the complete test conditions. The benchmark document is currently written in Chinese.
</small>

## Features

- Multilingual speech-to-text with structured JSON output
- Optional token-level start/end timestamps for subtitles, editing, and retrieval
- Installed through Homebrew without polluting the system Python environment
- OpenAI-compatible local HTTP API
- Models are downloaded once and are not re-downloaded during upgrades
- Non-WAV audio can be converted automatically when `ffmpeg` is installed

## Requirements

- A Mac with Apple Silicon
- macOS 15 or later (arm64)
- About 3.75 GB free disk space for the first default-model download
- Optional: install `ffmpeg` to support MP3, M4A, and other non-WAV inputs

## Installation

```bash
brew install wizicer/tap/mlx-stt
```

Homebrew adds `wizicer/tap` automatically on the first installation.

Verify the installation:

```bash
mlx-stt --version
mlx-stt probe
```

## Quick start

```bash
mlx-stt transcribe input.wav -o result.json
```

The default models are downloaded automatically on first use. Later transcription runs do not download them again.

If you only need text and segments, without token-level timestamps:

```bash
mlx-stt transcribe input.wav -o result.json --no-align
```

`--no-align` skips the timestamp model, uses less download space, and is usually faster.

For MP3, M4A, or audio extracted from video, install `ffmpeg` first:

```bash
brew install ffmpeg
mlx-stt transcribe input.mp3 -o result.json
```

## Local API

Start the OpenAI-compatible local transcription service:

```bash
mlx-stt serve
```

The service listens on `127.0.0.1:8080` by default. If `ffmpeg` is missing at startup, `mlx-stt` prints a warning immediately; in that state it can only process 16 kHz mono PCM WAV input directly. `/health` also reports `ffmpeg_available`.

By default, the server allows and loads the 1.7B model. Allow multiple models with `--model`; repeat the flag or use comma-separated values:

```bash
mlx-stt serve --model qwen3-asr-1.7b-8bit --model qwen3-asr-0.6b-8bit
```

The default model is `qwen3-asr-1.7b-8bit` when it is allowed; otherwise the first allowed model is used. Clients can select an allowed model by passing its alias, short name, Hugging Face repo ID, or `default` in the request `model` field. OpenAI compatibility names such as `whisper-1` also resolve to the default model.

Models are loaded on demand. `/v1/models` lists allowed models and whether each one is currently loaded, and `/health` reports `allowed_models`, `loaded_models`, and `memory_budget_bytes`. The server shares one forced aligner across ASR models. It estimates model memory and evicts least-recently-used ASR models when needed to stay within `--memory-budget`; the default budget is 75% of physical memory and accepts values such as `12GB`, `8GiB`, or `75%`. If no loaded model can satisfy a request, the API returns HTTP 503 with `code: insufficient_memory`.

For multiple local model directories, map each path to an alias:

```bash
mlx-stt serve \
  --model qwen3-asr-1.7b-8bit --model qwen3-asr-0.6b-8bit \
  --model-path qwen3-asr-0.6b-8bit=/path/to/Qwen3-ASR-0.6B-8bit
```

The simplest request does not require a model name and uses the server's configured default model:

```bash
curl http://127.0.0.1:8080/v1/audio/transcriptions \
  -F file=@audio.wav
```

For precise token/character-level timing, add the standard OpenAI `timestamp_granularities[]=word` parameter to the same endpoint:

```bash
curl http://127.0.0.1:8080/v1/audio/transcriptions \
  -F file=@audio.wav \
  -F response_format=verbose_json \
  -F 'timestamp_granularities[]=word'
```

The OpenAI SDK method still requires a `model` argument. Pass `default` to use the server's configured model:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
result = client.audio.transcriptions.create(
    file=open("audio.wav", "rb"),
    model="default",
    response_format="verbose_json",
    timestamp_granularities=["word"],
)
print(result.text)
print(result.words)
```

Transcription requests are processed serially to avoid multiple model inference jobs using too much memory at once. Use `--api-key` or `MLX_STT_API_KEY` to require Bearer-token authentication. `json`, `text`, and `verbose_json` responses are supported. Streaming, SRT/VTT, and diarization are not supported yet.

## Output

The output file contains the complete transcript, segments, and optional token-level timestamps. Example structure (excerpt):

```json
{
  "text": "complete transcript text",
  "duration_seconds": 12.0,
  "segments": [
    {
      "text": "segment text",
      "start": 0.0,
      "end": 3.2,
      "tokens": [
        {
          "text": "word",
          "start": 0.0,
          "end": 0.2
        }
      ]
    }
  ]
}
```

You can also write directly to stdout:

```bash
mlx-stt transcribe input.wav -o -
```

## Common commands

```bash
# Inspect the model cache
mlx-stt models list

# Download the default models in advance
mlx-stt models install default

# Use the smaller 0.6B ASR model
mlx-stt transcribe input.wav --model qwen3-asr-0.6b-8bit -o result.json

# Show transcription progress
mlx-stt transcribe input.wav -o result.json --verbose
```

## Faster model downloads

If the first model download is slow, enable a mirror before downloading:

```bash
export HF_ENDPOINT=https://hf-mirror.com
mlx-stt models install default
```

## Privacy

- Audio is never uploaded; transcription and timestamp alignment run locally
- The software has no telemetry or cloud transcription service
- Network access is only used to download model weights
- `brew uninstall` does not remove the downloaded model cache

<details>
<summary>Advanced: custom model cache location</summary>

By default, models are stored in the shared Hugging Face cache. You can use a separate cache directory:

```bash
export MLX_STT_MODEL_DIR=/path/to/model-cache
mlx-stt models install default
```

For an existing local model directory, pass it directly:

```bash
mlx-stt transcribe input.wav \
  --model-path /path/to/Qwen3-ASR-1.7B-8bit \
  --aligner-path /path/to/Qwen3-ForcedAligner-0.6B-8bit \
  -o result.json
```

</details>

<details>
<summary>Development and release</summary>

Development environment:

```bash
git clone git@github.com:wizicer/mlx-stt.git
cd mlx-stt
uv sync --locked --extra dev
uv run pytest
```

Build a release artifact:

```bash
uv sync --locked --extra build
uv run python scripts/build_release.py --macos-target 15
uv run python scripts/smoke_release.py dist/mlx-stt-0.2.0-macos15-arm64.tar.gz --skip-probe
```

On a macOS 26 build machine, use `--macos-target 26`. The MLX Metal wheel must
match the macOS target, so artifacts are built separately on the matching macOS
runners.

Pushing a `v*` tag that matches `pyproject.toml` triggers GitHub Actions to build,
smoke-test, and publish a Release.

</details>

## License

[MIT](LICENSE)
