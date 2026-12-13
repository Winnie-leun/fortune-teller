#!/usr/bin/env bash
# 在 AutoDL GPU 实例上：准备数据、QLoRA 微调、合并、画图。
# 权重和 Hugging Face 缓存写到数据盘，避免系统盘被 7B 模型撑满。
set -euo pipefail
cd "$(dirname "$0")"

if command -v python >/dev/null 2>&1; then
  PY=python
else
  PY=python3
fi

STORE="/root/autodl-tmp"
if [[ ! -d "$STORE" ]]; then
  STORE="$(pwd)/outputs"
fi
mkdir -p "$STORE/hf" "$STORE/fortune" data/raw
export HF_HOME="$STORE/hf"
export HUGGINGFACE_HUB_CACHE="$STORE/hf/hub"
export TRANSFORMERS_CACHE="$STORE/hf/transformers"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export TOKENIZERS_PARALLELISM=false
export WANDB_DISABLED=true
export PYTHONUNBUFFERED=1

if ! "$PY" -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
  echo "没有检测到 CUDA。请换 AutoDL 的 PyTorch 镜像，不要在 Mac 上跑训练。"
  exit 1
fi

# 镜像自带 torch 2.5.1+cu124。PyPI 上更新的 torch 会把它卸掉，并和镜像里的 torchvision 冲突。
TORCH_VER="$("$PY" -c "import torch; print(torch.__version__)")"
if [[ "$TORCH_VER" != "2.5.1+cu124" ]]; then
  echo "当前 torch 是 $TORCH_VER，正在装回 2.5.1+cu124。"
  "$PY" -m pip uninstall -y torch torchvision triton cuda-toolkit cuda-bindings cuda-pathfinder \
    nvidia-cublas nvidia-cuda-cupti nvidia-cuda-nvrtc nvidia-cuda-runtime nvidia-cudnn-cu13 \
    nvidia-cufft nvidia-cufile nvidia-cusolver nvidia-cusparse nvidia-cusparselt-cu13 \
    nvidia-nccl-cu13 nvidia-nvjitlink nvidia-nvshmem-cu13 nvidia-nvtx nvidia-cuda-cccl \
    >/dev/null 2>&1 || true
  "$PY" -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
fi

"$PY" -m pip install -r requirements.txt \
  -c constraints-torch.txt \
  -i https://pypi.tuna.tsinghua.edu.cn/simple

CSV="${1:-}"
if [[ -z "$CSV" ]]; then
  CSV=""
  while IFS= read -r found; do
    CSV="$found"
    break
  done < <(find data/raw -type f -name '*.csv')
fi
if [[ -z "$CSV" ]]; then
  echo "没有找到 CSV。把 Kaggle shahp7575/horoscopes 解压到 source_code/data/raw/ 后再运行。"
  exit 1
fi
if [[ "$(basename "$CSV")" == "sample_horoscopes.csv" ]]; then
  echo "sample_horoscopes.csv 只用于本地检查，不能当作正式训练集。"
  exit 1
fi

EPOCHS="${EPOCHS:-1}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
LORA_DIR="$STORE/fortune/lora"
MERGED_DIR="$STORE/fortune/merged"

"$PY" build_sft_data.py --csv "$CSV" --out-dir data --write-dpo
if [[ -n "${MAX_STEPS:-}" ]]; then
  "$PY" train_sft.py --model "$BASE_MODEL" --output "$LORA_DIR" --epochs "$EPOCHS" --max-steps "$MAX_STEPS"
else
  "$PY" train_sft.py --model "$BASE_MODEL" --output "$LORA_DIR" --epochs "$EPOCHS"
fi
"$PY" merge_lora.py --adapter "$LORA_DIR" --output "$MERGED_DIR"
"$PY" visualize.py --train data/sft_train.jsonl --val data/sft_val.jsonl \
  --loss "$LORA_DIR/loss_history.json" --out figures

if [[ "${COMPARE:-0}" == "1" ]]; then
  "$PY" visualize.py --train data/sft_train.jsonl --val data/sft_val.jsonl --out figures \
    --compare --base-model "$BASE_MODEL" --tuned-model "$MERGED_DIR" \
    || echo "微调前后对照没画成。模型已经保存，可以稍后单独重跑 visualize.py --compare。"
fi

if [[ "${SKIP_EVAL:-0}" != "1" ]]; then
  "$PY" evaluate.py --val data/sft_val.jsonl --out figures --model "$MERGED_DIR" --limit 30 \
    || echo "评估没跑完。模型已经保存，可以稍后重跑 evaluate.py。"
fi

echo
echo "合并后的模型: $MERGED_DIR"
echo "下一步:"
echo "  FORTUNE_MODEL_PATH=$MERGED_DIR bash ../application/run_server.sh"
echo "可选 DPO（SFT 已经能交作业的话可以不做）:"
echo "  $PY train_dpo.py --model $BASE_MODEL --adapter $LORA_DIR --output $STORE/fortune/lora-dpo"
echo "如果 loss 曲线末尾还在明显下降，把满意的目录拷走后，用 EPOCHS=2 bash run_train.sh 再训一轮。"
