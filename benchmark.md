# Benchmark

This document records a comparison between `mlx-stt` and several Qwen3-ASR 1.7B implementations on the same Chinese audio clip.

## Test conditions

- Date: 2026-11-26
- Machine: Apple M5 / 24 GB / macOS 26
- State: plugged in, system idle, solutions run serially
- Audio: 276.874 seconds of Chinese speech, 16 kHz / mono / PCM WAV
- Recording scenario: recorded while walking outdoors, with roadside ambient noise
- Reference text: based on an early recognition result and manually proofread by the author
- Models: downloaded before testing; model download time is excluded
- Timing: process start through output file write, including model load, recognition, optional alignment, and result writing
- Rounds: each solution ran 1–3 times ordered by duration; the table shows medians, with single runs noted

## Results

| Solution | Transcription only | Transcription + word timestamps | CER | Peak memory |
|---|---:|---:|---:|---:|
| [mlx-stt](https://github.com/wizicer/mlx-stt) 0.1.1 | 16.58 s (15.30 / 16.58 / 19.98) | 20.39 s (18.90 / 20.39 / 25.39) | 0.84% | 5.14 / 7.36 GB |
| Original Python MLX test adapter | 17.42 s (15.95 / 17.42 / 21.34) | 21.11 s (19.63 / 21.11 / 26.40) | 0.84% | 5.13 / 7.36 GB |
| [OneAsr](https://github.com/eclipse005/OneAsr) | — | 52.48 s (51.49 / 53.48) | 1.40% | 4.62 GB |
| [QwenASR](https://github.com/huanglizhuo/QwenASR) Rust CPU | 32.17 s (30.24 / 32.17 / 38.48) | 54.85 s (1 run) | 0.98% | 4.41 / 6.58 GB |
| [qwen3-asr-wgpu](https://github.com/eclipse005/qwen3-asr-wgpu) | — | 55.75 s (53.79 / 57.71) | 0.84% | 6.41 GB |
| [OpenASR](https://github.com/QuintinShaw/openasr) 1.7B q8 | — | 162.32 s (156.08 / 168.57)* | 12.50% | 0.92 GB |
| [second-state qwen3_asr_rs](https://github.com/second-state/qwen3_asr_rs) | 138.03 s (1 run, 3 segments total) | — | 1.40% | 18.27 GB |
| [qwen3-asr-rs](https://github.com/alan890104/qwen3-asr-rs) Candle | 212.68 s (1 run) | — | 0.84% | 17.32 GB |

"—" means the solution was not tested or does not support that mode. The two peak-memory values correspond to transcription-only and transcription+alignment; a single value indicates the peak for the corresponding mode.

\* OpenASR returns segment-level timing, not strict word-level timestamps.

## Interpretation

- In this test, `mlx-stt` is the fastest complete solution: one command produces local Chinese transcription and word-level timestamps.
- `mlx-stt` is close to the original Python MLX test adapter, indicating the packaged Homebrew version has no obvious performance loss.
- `mlx-stt`, wgpu, and Candle all reached 0.84% CER on this sample, but the latter two lack a complete word-timestamp pipeline or require significantly more memory.
- QwenASR Rust CPU accuracy is close to the top tier, but its full alignment pipeline is much slower than the MLX solutions.

## Limitations

- Only one 4m37s Chinese clip was tested; this does not represent all languages, audio lengths, or noise environments.
- The reference text was proofread from an early recognition result, so CER is better suited to relative comparison on the same audio.
- There is no human-annotated word-level timestamp ground truth; this test compares text CER only and does not quantify timestamp error.
- The solutions differ in model precision, quantization, audio chunking, and output capabilities, so differences cannot be simply attributed to programming language or CPU/GPU.
- System temperature and load noticeably affect absolute times; the table comes from the same idle test window.

## Additional validation

On Apple M4 / 16 GB / macOS 15.3.1, `mlx-stt` 0.1.1 completed validation with the same sample: transcription-only median 34.81 s, transcription+word-timestamps median 73.14 s, CER 0.84%. This result verifies macOS 15 compatibility and output consistency and is not directly compared with the M5 results.

## Cohere Transcribe 2.0

`mlx-stt` 0.4.0 adds two Cohere Transcribe models with natively generated word-level timestamps (no separate aligner). Measured on Apple M4 / 16 GB / macOS 15.3.1 with the same 276.874 s Chinese clip, 3 timed rounds after warmup; timing includes model load and output writing.

| Model | Transcription only | Transcription + word timestamps | CER | Peak memory |
|---|---:|---:|---:|---:|
| cohere-transcribe-2.0-8bit | 8.00 s (7.99 / 8.00 / 8.01) | 8.35 s (8.34 / 8.35 / 8.36) | 2.39% | 3.96 / 4.61 GB |
| cohere-transcribe-2.0-nano-8bit | 2.77 s (2.73 / 2.77 / 2.89) | 3.11 s (3.08 / 3.11 / 3.18) | 5.20% | 1.77 / 2.42 GB |

Word timestamps add only ~0.3–0.4 s because they come from the model itself. On this noisy outdoor recording, Qwen3-ASR remains more accurate (0.84% CER on M5, ~16–21 s on M4) while Cohere trades accuracy for speed: the 2.0 model is roughly 2× faster and the nano roughly 6× faster than the Qwen pipeline on the same machine.
