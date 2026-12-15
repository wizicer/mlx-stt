# mlx-stt

[![CI](https://github.com/wizicer/mlx-stt/actions/workflows/ci.yml/badge.svg)](https://github.com/wizicer/mlx-stt/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/wizicer/mlx-stt)](https://github.com/wizicer/mlx-stt/releases)
[![Platform](https://img.shields.io/badge/platform-macOS%20arm64-black)](#安装)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

[English](README.md) · [简体中文](README.zh-CN.md)

在 Apple Silicon Mac 上本地运行的语音转文字：文本、分段和 token/字级时间戳，并提供 OpenAI 兼容的本地 API。

`mlx-stt` 基于 MLX、mlx-audio、Qwen3-ASR 和 Qwen3-ForcedAligner。音频只在你的 Mac 上处理，不会上传。我选择 MLX 是因为 Rust 方案无法同时满足速度、体积和时间戳的组合；它在下面的对比中是最快的。

## 安装

- 搭载 Apple Silicon 的 Mac
- macOS 15 或更高版本（arm64）
- 默认模型首次下载约 3.75 GB，请预留至少 4 GB 磁盘空间
- 可选：安装 `ffmpeg` 以支持 MP3、M4A 等非 WAV 输入

```bash
brew install wizicer/tap/mlx-stt
mlx-stt --version
mlx-stt probe
```

首次安装时 Homebrew 会自动添加 `wizicer/tap`。`probe` 会检查 MLX/Metal 是否可用，不会下载模型。

## 快速开始

```bash
mlx-stt transcribe input.wav -o result.json
```

<p><img src="docs/assets/mlx-stt-demo.gif" alt="mlx-stt 终端演示" width="720"></p>

首次运行会自动下载默认模型；下载完成后，后续转写复用 Hugging Face 缓存。

token/字级时间戳默认关闭；需要时加 `--align`：

```bash
mlx-stt transcribe input.wav -o result.json --align
```

MP3、M4A、视频音轨等非 WAV 输入可以先安装 `ffmpeg`：

```bash
brew install ffmpeg
mlx-stt transcribe input.mp3 -o result.json
```

本地 API：

```bash
mlx-stt serve
curl http://127.0.0.1:8080/v1/audio/transcriptions -F file=@audio.wav
```

## 性能对比

在 Apple M5 / 24 GB 上，使用同一段 4 分 37 秒中文语音测试，模型已预先下载：

| 方案 | 仅转写 | 转写＋逐字时间戳 | CER |
|---|---:|---:|---:|
| **[mlx-stt](https://github.com/wizicer/mlx-stt)** | **16.58 秒** | **20.39 秒** | **0.84%** |
| [OneAsr](https://github.com/eclipse005/OneAsr) | — | 52.48 秒 | 1.40% |
| [QwenASR](https://github.com/huanglizhuo/QwenASR) Rust CPU | 32.17 秒 | 54.85 秒 | 0.98% |
| [qwen3-asr-wgpu](https://github.com/eclipse005/qwen3-asr-wgpu) | — | 55.75 秒 | 0.84% |
| [OpenASR](https://github.com/QuintinShaw/openasr) 1.7B q8 | — | 162.32 秒* | 12.50% |
| [second-state qwen3_asr_rs](https://github.com/second-state/qwen3_asr_rs) | 138.03 秒 | — | 1.40% |
| [qwen3-asr-rs](https://github.com/alan890104/qwen3-asr-rs) Candle | 212.68 秒 | — | 0.84% |

<small>
测试音频长 276.874 秒；时间为串行测试中位数，不包含首次模型下载。
“—”表示该方案未测或不支持。OpenASR 输出为 segment 级时间，不是严格逐字时间戳。
完整测试条件见 <a href="benchmark.zh-CN.md">benchmark.zh-CN.md</a>（English: <a href="benchmark.md">benchmark.md</a>）。
</small>

## 支持的语言

默认 ASR 模型支持 30 种语言：中文、英语、粤语、阿拉伯语、德语、法语、西班牙语、葡萄牙语、印尼语、意大利语、韩语、俄语、泰语、越南语、日语、土耳其语、印地语、马来语、荷兰语、瑞典语、丹麦语、芬兰语、波兰语、捷克语、菲律宾语、波斯语、希腊语、罗马尼亚语、匈牙利语、马其顿语。

精确 token/字级时间戳使用 Qwen3-ForcedAligner，目前支持 11 种语言：中文、粤语、英语、德语、西班牙语、法语、意大利语、葡萄牙语、俄语、韩语、日语。

CLI 和 API 默认使用中文。可以通过 `--language` 或 API 的 `language` 字段选择其他支持的语言。不在对齐模型支持列表中的语言，建议省略 `--align`，或在 API 中只请求 segment 级别的时间。

还支持两个 Cohere Transcribe 模型：`cohere-transcribe-2.0-8bit`（下载约 2.3 GB）和 `cohere-transcribe-2.0-nano-8bit`（约 0.56 GB）。它们支持 14 种语言（阿拉伯语、德语、希腊语、英语、西班牙语、法语、意大利语、日语、韩语、荷兰语、波兰语、葡萄牙语、越南语、中文）以及 `Auto` 自动检测，并原生输出词级时间戳，不需要 Qwen 对齐模型。`--align` 对应其内置词级时间戳；`--transcript-mode clean` 可请求清理后的转写文本而非逐字稿。

日文和韩文的逐词时间戳依赖可选分词包，默认不打包。日文优先使用 `nagisa`，首次使用时会自动下载（约 50–70 MB）到 `~/.mlx-stt/tokenizers`，下载不可用时回退到内置轻量分词；韩文在有 `soynlp` 时使用它，否则用空白分词。可用 `MLX_STT_TOKENIZER_HOME` 更换缓存目录，用 `MLX_STT_PIP_INDEX_URL` 指定包镜像。

## 命令

- [`transcribe`](#transcribe)：音频文件转写（JSON/SRT/VTT/TXT）
- [`serve`](#serve)：OpenAI 兼容的本地 HTTP API
- [`models`](#models)：查看或下载模型权重
- [`probe`](#probe)：检查 MLX/Metal 环境

### transcribe

```bash
mlx-stt transcribe input.wav -o result.json
mlx-stt transcribe input.wav -o result.srt
mlx-stt transcribe input.wav -o -
mlx-stt transcribe input.wav --model qwen3-asr-0.6b-8bit -o result.json
mlx-stt transcribe input.wav --align -o result.json
mlx-stt transcribe input.wav --verbose -o result.json
```

常用选项：`--language`（默认 `Chinese`；会按 ASR 支持语言校验）、`--format`（`json`、`srt`、`vtt` 或 `txt`；省略时按 `-o` 扩展名推断）、`--model`、`--model-path`、`--aligner-path`、`--align`/`--no-align`（token 时间戳；默认关闭）、`--transcript-mode`（`verbatim` 或 `clean`；仅 Cohere 模型）和 `--verbose`。首次运行会下载 ASR 模型；`--align` 还会额外下载对齐模型，磁盘占用更大。

### serve

```bash
mlx-stt serve
mlx-stt serve --model qwen3-asr-1.7b-8bit --model qwen3-asr-0.6b-8bit
mlx-stt serve --host 0.0.0.0 --port 8080 --api-key "$MLX_STT_API_KEY"
```

Endpoints：

```text
GET  /health
GET  /v1/models
POST /v1/audio/transcriptions
```

服务默认监听 `127.0.0.1:8080`。启动时如果未检测到 `ffmpeg`，会立即在终端输出警告；此时只能直接处理 16 kHz mono PCM WAV 输入。`/health` 中的 `ffmpeg_available` 也会显示检测结果。

默认情况下，服务允许并加载 1.7B 模型。可以通过多次 `--model` 或逗号分隔来允许多个模型。默认模型是 `qwen3-asr-1.7b-8bit`（如果它在允许列表中）；否则使用第一个允许的模型。客户端可以在请求的 `model` 字段中传入 alias、短名称、Hugging Face repo ID 或 `default` 来选择允许的模型；`whisper-1` 等 OpenAI 兼容名称也会映射到默认模型。

模型按需加载。`/v1/models` 会列出允许的模型以及当前是否已加载；`/health` 会返回 `allowed_models`、`loaded_models` 和 `memory_budget_bytes`。所有 ASR 模型共享同一个 forced aligner；Cohere Transcribe 模型原生输出词级时间戳，不使用该对齐器。服务会根据 `--memory-budget` 估算模型内存，并在需要时按 LRU 淘汰 ASR 模型；默认预算为物理内存的 75%，也支持 `12GB`、`8GiB`、`75%` 等写法。如果内存预算不足以加载任何模型，请求会返回 HTTP 503 和 `code: insufficient_memory`。

多个本地模型目录可以使用 `alias=/path` 形式指定：

```bash
mlx-stt serve \
  --model qwen3-asr-1.7b-8bit --model qwen3-asr-0.6b-8bit \
  --model-path qwen3-asr-0.6b-8bit=/path/to/Qwen3-ASR-0.6B-8bit
```

最简单的请求不需要传模型名，会使用服务启动时的默认模型：

```bash
curl http://127.0.0.1:8080/v1/audio/transcriptions \
  -F file=@audio.wav
```

如果需要精确到 token/字级的时间线，不需要额外 endpoint，在同一个转写 endpoint 上增加 OpenAI 标准的 `timestamp_granularities[]=word` 参数即可：

```bash
curl http://127.0.0.1:8080/v1/audio/transcriptions \
  -F file=@audio.wav \
  -F response_format=verbose_json \
  -F 'timestamp_granularities[]=word'
```

OpenAI SDK 的方法签名仍要求提供 `model` 参数；传 `default` 即可使用服务端默认模型：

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

转写请求默认串行处理，避免多个模型推理任务同时占用过多内存。可以用 `--api-key` 或 `MLX_STT_API_KEY` 启用 Bearer token 校验；只有设置 API key 时才建议把 `--host` 改成 `0.0.0.0`。当前支持 `json`、`text` 和 `verbose_json` 响应；暂不支持 streaming、SRT/VTT 或说话人分离。

### models

```bash
mlx-stt models list
mlx-stt models install default
```

`models install default` 会提前下载 ASR 和对齐模型。如果首次下载较慢，可以先启用镜像：

```bash
export HF_ENDPOINT=https://hf-mirror.com
mlx-stt models install default
```

### probe

```bash
mlx-stt probe
```

输出 MLX 版本、Metal 是否可用、设备、Python 版本以及是否为冻结二进制。

## 输出

输出文件包含完整文本、分段和可选 token/字级时间戳。结构示例（节选）：

```json
{
  "text": "完整转写文本",
  "duration_seconds": 12.0,
  "segments": [
    {
      "text": "分段文本",
      "start": 0.0,
      "end": 3.2,
      "tokens": [
        {
          "text": "字",
          "start": 0.0,
          "end": 0.2
        }
      ]
    }
  ]
}
```

也可以直接输出到终端：

```bash
mlx-stt transcribe input.wav -o -
```

## 隐私

- 音频不会上传，转写和时间戳对齐都在本地完成
- 软件没有遥测或云端转写服务
- 网络访问只用于下载模型权重
- `brew uninstall` 不会删除已下载的模型缓存

<details>
<summary>高级：自定义模型缓存位置</summary>

默认情况下，模型会放在 Hugging Face 共享缓存中。也可以指定独立缓存目录：

```bash
export MLX_STT_MODEL_DIR=/path/to/model-cache
mlx-stt models install default
```

已有本地模型目录时，可以直接指定：

```bash
mlx-stt transcribe input.wav \
  --model-path /path/to/Qwen3-ASR-1.7B-8bit \
  --aligner-path /path/to/Qwen3-ForcedAligner-0.6B-8bit \
  --align -o result.json
```

</details>

<details>
<summary>开发与发布</summary>

开发环境：

```bash
git clone git@github.com:wizicer/mlx-stt.git
cd mlx-stt
uv sync --locked --extra dev
uv run pytest
```

构建 release artifact：

```bash
uv sync --locked --extra build
uv run python scripts/build_release.py --macos-target 15
uv run python scripts/smoke_release.py dist/mlx-stt-0.4.0-macos15-arm64.tar.gz
```

在 macOS 26 构建机上应使用 `--macos-target 26`。MLX Metal wheel 与 macOS target
必须匹配，因此需要在对应版本的 macOS runner 上分别构建 artifact。

推送与 `pyproject.toml` 版本一致的 `v*` tag 会触发 GitHub Actions 自动构建、冒烟验证并发布 Release。

</details>

## License

[MIT](LICENSE)
