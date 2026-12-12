#!/usr/bin/env python3
"""可选的 DPO。先跑完 SFT，再把 SFT adapter 传给 --adapter。

chosen 是原运势，rejected 是别的星座的运势。这一步对齐“回答要扣住这个人的星座”，
不是从零开始做偏好学习。时间不够可以整段跳过，SFT 已经满足课程对深度学习的要求。
"""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="QLoRA DPO")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--adapter", default="", help="SFT adapter 目录。建议接在 SFT 后面继续训。")
    parser.add_argument("--data", default="data/dpo.jsonl")
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--max-prompt-length", type=int, default=768)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def keep_fields(cls, values: dict) -> dict:
    fields = set(getattr(cls, "__dataclass_fields__", {}))
    kept, dropped = {}, []
    for key, value in values.items():
        if key in fields:
            kept[key] = value
        else:
            dropped.append(key)
    if dropped:
        print("当前版本没有这些字段，已跳过:", ", ".join(dropped))
    return kept


def main() -> None:
    args = parse_args()
    if not Path(args.data).exists():
        raise SystemExit(f"找不到 {args.data}。先运行: python build_sft_data.py --csv <文件> --write-dpo")
    try:
        import torch
    except ImportError as exc:
        raise SystemExit("没有安装 PyTorch。请在 AutoDL GPU 上运行。") from exc
    if not torch.cuda.is_available():
        raise SystemExit("没有可用的 CUDA。")

    from datasets import load_dataset
    from peft import LoraConfig, PeftModel, TaskType, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
    from trl import DPOConfig, DPOTrainer

    set_seed(args.seed)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset("json", data_files=args.data, split="train")
    if args.limit > 0:
        dataset = dataset.select(range(min(args.limit, len(dataset))))

    token_source = args.model
    if args.adapter and Path(args.adapter, "tokenizer_config.json").exists():
        token_source = args.adapter
    tokenizer = AutoTokenizer.from_pretrained(token_source, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    load_kwargs = {
        "quantization_config": quant_config,
        "device_map": "auto",
        "torch_dtype": compute_dtype,
    }
    try:
        base_model = AutoModelForCausalLM.from_pretrained(
            args.model, attn_implementation="sdpa", **load_kwargs
        )
    except (TypeError, ValueError):
        base_model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
    base_model.config.use_cache = False
    base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)

    peft_config = None
    if args.adapter:
        model = PeftModel.from_pretrained(base_model, args.adapter, is_trainable=True)
    else:
        model = base_model
        peft_config = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        )

    use_bf16 = torch.cuda.is_bf16_supported()
    config_values = {
        "output_dir": str(output_dir),
        "num_train_epochs": args.epochs,
        "learning_rate": args.lr,
        "beta": args.beta,
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "warmup_ratio": 0.03,
        "lr_scheduler_type": "cosine",
        "bf16": use_bf16,
        "fp16": not use_bf16,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "optim": "paged_adamw_8bit",
        "logging_steps": 10,
        "save_strategy": "steps",
        "save_steps": 200,
        "save_total_limit": 2,
        "save_only_model": True,
        "report_to": "none",
        "seed": args.seed,
        "remove_unused_columns": False,
        "max_length": args.max_length,
        "max_prompt_length": args.max_prompt_length,
        "max_completion_length": 256,
    }
    if args.max_steps > 0:
        config_values["max_steps"] = args.max_steps
    config = DPOConfig(**keep_fields(DPOConfig, config_values))

    signature = inspect.signature(DPOTrainer.__init__).parameters
    trainer_kwargs = {"model": model, "args": config, "train_dataset": dataset}
    if "processing_class" in signature:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in signature:
        trainer_kwargs["tokenizer"] = tokenizer
    if "ref_model" in signature:
        trainer_kwargs["ref_model"] = None
    elif "model_ref" in signature:
        trainer_kwargs["model_ref"] = None
    if peft_config is not None and "peft_config" in signature:
        trainer_kwargs["peft_config"] = peft_config
    trainer = DPOTrainer(**trainer_kwargs)

    try:
        trainer.train()
    except KeyboardInterrupt:
        print("收到中断。正在保存当前 adapter。")
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(output_dir)
    (output_dir / "loss_history.json").write_text(
        json.dumps(trainer.state.log_history, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"DPO adapter 已保存到 {output_dir}")


if __name__ == "__main__":
    main()
