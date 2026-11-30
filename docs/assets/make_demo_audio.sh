#!/bin/sh
set -eu

say -v Tingting -o /tmp/mlx-stt-demo.aiff "你好，我是 mlx-stt。这是一个在 Apple Silicon Mac 上本地运行的语音转文字工具，支持逐字时间戳。"
ffmpeg -y -v error -i /tmp/mlx-stt-demo.aiff -ar 16000 -ac 1 -c:a pcm_s16le demo.wav
rm -f /tmp/mlx-stt-demo.aiff
