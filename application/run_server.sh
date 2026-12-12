#!/usr/bin/env bash
# 启动占卜网页。AutoDL 自定义服务默认看 6006；本机演示用 PORT=8000 HOST=127.0.0.1。
set -euo pipefail
cd "$(dirname "$0")"

if command -v python >/dev/null 2>&1; then
  PY=python
else
  PY=python3
fi

if ! "$PY" -c "import fastapi, uvicorn, jinja2" >/dev/null 2>&1; then
  "$PY" -m pip install fastapi "uvicorn[standard]" jinja2 -i https://pypi.tuna.tsinghua.edu.cn/simple
fi

if [[ -n "${FORTUNE_MODEL_PATH:-}" ]]; then
  if ! "$PY" -c "import torch, transformers" >/dev/null 2>&1; then
    echo "已设置 FORTUNE_MODEL_PATH，但这份环境里没有 torch / transformers。"
    echo "请在 AutoDL 的 PyTorch 镜像里先跑 source_code/run_train.sh，或只安装 transformers、peft、accelerate，不要重装 torch。"
    exit 1
  fi
else
  echo "FORTUNE_MODEL_PATH 未设置，以 demo mode 启动。页面会标明没有加载模型。"
fi

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-6006}"
echo "打开 http://${HOST}:${PORT}"
exec "$PY" -m uvicorn main:app --host "$HOST" --port "$PORT"
