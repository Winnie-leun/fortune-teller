#!/usr/bin/env python3
"""把 LoRA adapter 合并进基座，存成网页可以直接加载的完整模型目录。

合并使用 fp16 / bf16，不能在 4-bit 权重上 merge。7B 大约需要 16GB 内存或一张 24GB 显卡。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="合并 LoRA 到完整模型")
    parser.add_argument("--adapter", required=True, help="train_sft.py 保存的 adapter 目录")
    parser.add_argument("--base", default="", help="不填则读 adapter_config.json 里的基座名")
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    adapter = Path(args.adapter)
    config_path = adapter / "adapter_config.json"
    if not config_path.exists():
        raise SystemExit(f"{adapter} 里没有 adapter_config.json。请把 --adapter 指到 LoRA 目录。")
    adapter_config = json.loads(config_path.read_text(encoding="utf-8"))
    base = args.base or adapter_config.get("base_model_name_or_path")
    if not base:
        raise SystemExit("adapter 配置里没有基座模型名，请用 --base 指定。")

    token_source = adapter if (adapter / "tokenizer_config.json").exists() else base
    tokenizer = AutoTokenizer.from_pretrained(token_source, use_fast=True)
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    print(f"加载基座 {base} ，dtype={dtype}")
    model = AutoModelForCausalLM.from_pretrained(
        base,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else "cpu",
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(model, adapter)
    merged = model.merge_and_unload()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(output, safe_serialization=True)
    tokenizer.save_pretrained(output)
    size = sum(path.stat().st_size for path in output.rglob("*") if path.is_file())
    print(f"合并完成: {output}")
    print(f"大约 {size / 1e9:.2f} GB。不要把这个目录放进课程提交压缩包。")
    print("网页启动: FORTUNE_MODEL_PATH=%s bash ../application/run_server.sh" % output)


if __name__ == "__main__":
    main()
