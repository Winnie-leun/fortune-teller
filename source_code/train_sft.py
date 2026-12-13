#!/usr/bin/env python3
"""用 4-bit QLoRA 对 Qwen2.5-7B-Instruct 做星座运势指令微调。

在 AutoDL 的 GPU 镜像里运行。Mac 上缺少 bitsandbytes 和 CUDA，不能在这里开训。
LoRA 目标模块、秩和缩放按课程项目约定：r=16, alpha=32, dropout=0.05，
q_proj / k_proj / v_proj / o_proj。
"""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="QLoRA SFT")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--train", default="data/sft_train.jsonl")
    parser.add_argument("--val", default="data/sft_val.jsonl")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--adapter",
        default="",
        help="已有 LoRA 目录。在这份权重上继续训，不再新建一层 LoRA。",
    )
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=768)
    parser.add_argument("--limit", type=int, default=0, help="只取前 N 条做冒烟测试，0 表示全量")
    parser.add_argument("--val-limit", type=int, default=200)
    parser.add_argument("--max-steps", type=int, default=0, help="大于 0 时提前停止，用来确认脚本能跑")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--assistant-only-loss",
        action="store_true",
        help="只在助手回复上计算损失。当前 trl 不支持该字段时会自动跳过。",
    )
    return parser.parse_args()


def keep_fields(cls, values: dict) -> dict:
    fields = set(getattr(cls, "__dataclass_fields__", {}))
    kept = {}
    dropped = []
    for key, value in values.items():
        if key in fields:
            kept[key] = value
        else:
            dropped.append(key)
    if dropped:
        print("当前版本没有这些字段，已跳过:", ", ".join(dropped))
    return kept


def render_text(dataset, tokenizer):
    def _render(batch):
        texts = [
            tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            for messages in batch["messages"]
        ]
        return {"text": texts}

    return dataset.map(_render, batched=True, remove_columns=dataset.column_names)


def count_trainable(model) -> tuple[int, int]:
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    total = sum(param.numel() for param in model.parameters())
    return trainable, total


def main() -> None:
    args = parse_args()
    try:
        import torch
    except ImportError as exc:
        raise SystemExit("没有安装 PyTorch。请在 AutoDL 的 PyTorch 镜像里运行。") from exc
    if not torch.cuda.is_available():
        raise SystemExit("没有可用的 CUDA。QLoRA 需要在 AutoDL GPU 上训练，不要在 Mac 上跑这个脚本。")
    try:
        import bitsandbytes  # noqa: F401
    except ImportError as exc:
        raise SystemExit("缺少 bitsandbytes，无法做 4-bit QLoRA。") from exc

    from datasets import load_dataset
    from peft import LoraConfig, PeftModel, TaskType, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
    from trl import SFTConfig, SFTTrainer

    set_seed(args.seed)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    files = {"train": args.train}
    if Path(args.val).exists():
        files["validation"] = args.val
    dataset = load_dataset("json", data_files=files)
    if args.limit > 0:
        dataset["train"] = dataset["train"].select(range(min(args.limit, len(dataset["train"]))))

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_ds = render_text(dataset["train"], tokenizer)
    eval_ds = None
    if "validation" in dataset and len(dataset["validation"]) > 0:
        eval_ds = render_text(dataset["validation"], tokenizer)
        if args.val_limit > 0 and len(eval_ds) > args.val_limit:
            eval_ds = eval_ds.shuffle(seed=args.seed).select(range(args.val_limit))
    print("一条套好 chat template 的训练文本（前 600 字）:")
    print(train_ds[0]["text"][:600])
    print(f"train={len(train_ds)} eval={0 if eval_ds is None else len(eval_ds)}")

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
        model = AutoModelForCausalLM.from_pretrained(
            args.model, attn_implementation="sdpa", **load_kwargs
        )
    except (TypeError, ValueError):
        model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    peft_config = None
    if args.adapter:
        adapter_dir = Path(args.adapter)
        if not (adapter_dir / "adapter_config.json").exists():
            raise SystemExit(f"{adapter_dir} 里没有 adapter_config.json。")
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=True)
        print(f"从已有 adapter 继续训练: {args.adapter}")
    else:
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
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "warmup_ratio": 0.03,
        "lr_scheduler_type": "cosine",
        "weight_decay": 0.01,
        "max_grad_norm": 0.3,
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
        # 必须丢掉原始 text 列。留下字符串时，默认 collator 会把它当成 token 去 pad。
        "remove_unused_columns": True,
        "dataloader_num_workers": 0,
        "dataset_text_field": "text",
        "packing": False,
    }
    sft_fields = set(getattr(SFTConfig, "__dataclass_fields__", {}))
    if "max_length" in sft_fields:
        config_values["max_length"] = args.max_length
    elif "max_seq_length" in sft_fields:
        config_values["max_seq_length"] = args.max_length
    if args.max_steps > 0:
        config_values["max_steps"] = args.max_steps
    if eval_ds is not None:
        if "eval_strategy" in sft_fields:
            config_values["eval_strategy"] = "steps"
        elif "evaluation_strategy" in sft_fields:
            config_values["evaluation_strategy"] = "steps"
        config_values["eval_steps"] = 200
    if args.assistant_only_loss and "assistant_only_loss" in sft_fields:
        config_values["assistant_only_loss"] = True
    config = SFTConfig(**keep_fields(SFTConfig, config_values))

    trainer_signature = inspect.signature(SFTTrainer.__init__).parameters
    trainer_kwargs = {
        "model": model,
        "args": config,
        "train_dataset": train_ds,
    }
    if peft_config is not None:
        trainer_kwargs["peft_config"] = peft_config
    if eval_ds is not None:
        trainer_kwargs["eval_dataset"] = eval_ds
    if "processing_class" in trainer_signature:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_signature:
        trainer_kwargs["tokenizer"] = tokenizer
    if "dataset_text_field" in trainer_signature:
        trainer_kwargs["dataset_text_field"] = "text"
    if "max_seq_length" in trainer_signature:
        trainer_kwargs["max_seq_length"] = args.max_length
    trainer = SFTTrainer(**trainer_kwargs)

    trainable, total = count_trainable(trainer.model)
    ratio = 100 * trainable / total if total else 0
    print(f"可训练参数: {trainable:,} / {total:,} ({ratio:.4f}%)")
    run_config = vars(args).copy()
    run_config.update(
        {
            "trainable_params": trainable,
            "total_params": total,
            "trainable_percent": round(ratio, 4),
            "lora_r": 16,
            "lora_alpha": 32,
            "lora_dropout": 0.05,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
            "quantization": "4-bit nf4",
        }
    )
    (output_dir / "run_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    try:
        trainer.train()
    except KeyboardInterrupt:
        print("收到中断。正在保存当前 adapter，请再等一会儿，不要立刻关窗口。")
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            print("显存不够。用 --max-length 512 重跑，batch size 保持 1。")
        raise

    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(output_dir)
    history = trainer.state.log_history
    (output_dir / "loss_history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"adapter 和 tokenizer 已保存到 {output_dir}")


if __name__ == "__main__":
    main()
