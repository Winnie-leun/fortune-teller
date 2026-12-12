#!/usr/bin/env bash
# 打课程要求的压缩包：只含 source_code 和 application，不含权重和演示视频。
set -euo pipefail
cd "$(dirname "$0")"
OUT="${1:-fortune-teller-submit.zip}"
rm -f "$OUT"
zip -r "$OUT" source_code application \
  -x '*__pycache__*' '*.pyc' '*/*.venv/*' '*.venv/*' \
  -x 'source_code/outputs/*' 'source_code/data/raw/*' \
  -x '*.safetensors' '*.bin' '*.pt' '*.gguf' '*.ckpt'
echo "已写出 $OUT"
