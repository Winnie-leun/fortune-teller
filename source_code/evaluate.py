#!/usr/bin/env python3
"""验证集上的 distinct-n、可选困惑度，以及一份人工评分表。

不传 --model 时只统计参考答案的多样性，Mac 上也能跑。
传入合并后的模型目录时，再计算生成结果的 distinct-n 和困惑度。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def distinct_n(texts: list[str], n: int) -> float:
    grams = []
    for text in texts:
        tokens = text.lower().split()
        grams.extend(tuple(tokens[i : i + n]) for i in range(0, len(tokens) - n + 1))
    if not grams:
        return 0.0
    return len(set(grams)) / len(grams)


def reference_of(row: dict) -> str:
    for message in row.get("messages", []):
        if message.get("role") == "assistant":
            return message.get("content", "")
    return ""


def user_of(row: dict) -> str:
    for message in row.get("messages", []):
        if message.get("role") == "user":
            return message.get("content", "")
    return ""


def perplexity(model, tokenizer, rows: list[dict]) -> float | None:
    import torch

    token_total = 0
    nll_sum = 0.0
    for row in rows:
        text = tokenizer.apply_chat_template(
            row["messages"], tokenize=False, add_generation_prompt=False
        )
        encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        if encoded["input_ids"].shape[-1] < 2:
            continue
        device = next(model.parameters()).device
        encoded = {key: value.to(device) for key, value in encoded.items()}
        labels = encoded["input_ids"]
        with torch.inference_mode():
            loss = model(**encoded, labels=labels).loss
        tokens = int(labels.numel())
        nll_sum += float(loss.item()) * tokens
        token_total += tokens
    if token_total == 0:
        return None
    return math.exp(nll_sum / token_total)


def write_sheet(path: Path, rows: list[dict], outputs: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "id",
                "sign",
                "category",
                "user",
                "reference",
                "model_output",
                "fluency_1to5",
                "relevance_1to5",
                "persona_1to5",
                "notes",
            ]
        )
        for index, (row, output) in enumerate(zip(rows, outputs), start=1):
            writer.writerow(
                [
                    index,
                    row.get("sign", ""),
                    row.get("category", ""),
                    user_of(row),
                    reference_of(row),
                    output,
                    "",
                    "",
                    "",
                    "",
                ]
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="评估生成质量并导出人工评分表")
    parser.add_argument("--val", default="data/sft_val.jsonl")
    parser.add_argument("--out", default="figures")
    parser.add_argument("--model", default="", help="合并后的模型目录。不填则只评估参考文本。")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--sheet", type=int, default=20, help="人工评分表行数")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    val_path = Path(args.val)
    if not val_path.exists():
        raise SystemExit(f"找不到 {val_path}")
    rows = load_jsonl(val_path)[: args.limit]
    if not rows:
        raise SystemExit("验证集是空的。")
    references = [reference_of(row) for row in rows]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "split": "val",
        "n": len(rows),
        "reference_distinct_1": round(distinct_n(references, 1), 4),
        "reference_distinct_2": round(distinct_n(references, 2), 4),
        "reference_avg_words": round(sum(len(text.split()) for text in references) / len(references), 2),
        "model_distinct_1": None,
        "model_distinct_2": None,
        "perplexity": None,
        "perplexity_scope": "full chat template, including the prompt",
    }
    outputs = [""] * len(rows)
    if args.model:
        from infer_util import generate_reply, load_causal_lm

        model, tokenizer = load_causal_lm(args.model)
        outputs = []
        for row in rows:
            prompt = [message for message in row["messages"] if message["role"] != "assistant"]
            outputs.append(generate_reply(model, tokenizer, prompt, max_new_tokens=180))
        report["model_distinct_1"] = round(distinct_n(outputs, 1), 4)
        report["model_distinct_2"] = round(distinct_n(outputs, 2), 4)
        report["perplexity"] = perplexity(model, tokenizer, rows)
        if report["perplexity"] is not None:
            report["perplexity"] = round(report["perplexity"], 4)

    sheet_rows = rows[: args.sheet]
    sheet_outputs = outputs[: args.sheet]
    sheet_path = out_dir / "human_rating_sheet.csv"
    write_sheet(sheet_path, sheet_rows, sheet_outputs)
    report["human_rating_sheet"] = str(sheet_path)
    report_path = out_dir / "eval_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
