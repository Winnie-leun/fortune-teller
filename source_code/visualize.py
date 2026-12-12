#!/usr/bin/env python3
"""画出语料分布、词云、训练 loss，以及微调前后的回答对照。

没有 loss 文件或模型时，仍然会保存语料图。对照图只在传入 --compare 时生成。
"""

from __future__ import annotations

import argparse
import json
import re
import textwrap
from collections import Counter
from pathlib import Path

SIGN_ORDER = [
    "Aries",
    "Taurus",
    "Gemini",
    "Cancer",
    "Leo",
    "Virgo",
    "Libra",
    "Scorpio",
    "Sagittarius",
    "Capricorn",
    "Aquarius",
    "Pisces",
]
CATEGORY_ORDER = ["General", "Love", "Career", "Money", "Health", "Family"]
STOP = {
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "with", "your", "you",
    "is", "are", "be", "it", "that", "this", "as", "at", "by", "from", "will", "today",
    "day", "may", "might", "not", "but", "if", "so", "we", "i", "me", "my", "our", "do",
    "does", "did", "have", "has", "was", "were", "been", "their", "they", "them", "what",
    "when", "who", "how", "about", "into", "than", "then", "just", "more", "one", "also",
}


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def assistant_text(row: dict) -> str:
    for message in row.get("messages", []):
        if message.get("role") == "assistant":
            return message.get("content", "")
    return ""


def ordered(counter: Counter, preferred: list[str]) -> list[str]:
    labels = [name for name in preferred if name in counter or name in preferred]
    # 应用里的类别即使计数为 0 也留在图上，这样能看见 Money 在语料中缺失。
    seen = set(labels)
    labels.extend(sorted(key for key in counter if key not in seen))
    return labels


def save_bars(labels, values, title, path, rotate=0) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(labels, values, color="#3d4c8a")
    ax.set_title(title)
    ax.set_ylabel("Count")
    if rotate:
        ax.tick_params(axis="x", rotation=rotate)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_corpus(rows: list[dict], out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    categories = Counter(row.get("category", "Unknown") for row in rows)
    signs = Counter(row.get("sign", "Unknown") for row in rows)
    cat_labels = ordered(categories, CATEGORY_ORDER)
    sign_labels = ordered(signs, SIGN_ORDER)
    save_bars(
        cat_labels,
        [categories.get(label, 0) for label in cat_labels],
        "Horoscopes by concern",
        out_dir / "category_distribution.png",
    )
    save_bars(
        sign_labels,
        [signs.get(label, 0) for label in sign_labels],
        "Horoscopes by sun sign",
        out_dir / "sign_distribution.png",
        rotate=30,
    )

    lengths = [len(assistant_text(row).split()) for row in rows]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(lengths, bins=20, color="#b8860b", edgecolor="white")
    ax.set_title("Reading length in words")
    ax.set_xlabel("Words")
    ax.set_ylabel("Readings")
    fig.tight_layout()
    fig.savefig(out_dir / "length_histogram.png", bbox_inches="tight")
    plt.close(fig)

    matrix = []
    for sign in SIGN_ORDER:
        matrix.append(
            [
                sum(1 for row in rows if row.get("sign") == sign and row.get("category") == category)
                for category in CATEGORY_ORDER
            ]
        )
    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(matrix, cmap="YlOrBr")
    ax.set_xticks(range(len(CATEGORY_ORDER)), CATEGORY_ORDER)
    ax.set_yticks(range(len(SIGN_ORDER)), SIGN_ORDER)
    ax.set_title("Sign × concern")
    peak = max((value for row in matrix for value in row), default=0)
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            color = "white" if peak and value > peak * 0.6 else "#1a1408"
            ax.text(j, i, str(value), ha="center", va="center", fontsize=8, color=color)
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out_dir / "sign_category_heatmap.png", bbox_inches="tight")
    plt.close(fig)

    tokens = []
    for row in rows:
        tokens.extend(re.findall(r"[a-zA-Z']+", assistant_text(row).lower()))
    counted = Counter(token for token in tokens if token not in STOP and len(token) > 2)
    top = counted.most_common(20)
    if top:
        fig, ax = plt.subplots(figsize=(8, 6))
        words, counts = zip(*top)
        ax.barh(list(reversed(words)), list(reversed(counts)), color="#3d4c8a")
        ax.set_title("Most common content words")
        fig.tight_layout()
        fig.savefig(out_dir / "top_tokens.png", bbox_inches="tight")
        plt.close(fig)

    try:
        from wordcloud import WordCloud

        cloud = WordCloud(
            width=1200,
            height=700,
            background_color="#f7f4ee",
            colormap="cividis",
            stopwords=STOP,
        ).generate(" ".join(tokens))
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.imshow(cloud, interpolation="bilinear")
        ax.axis("off")
        ax.set_title("Horoscope word cloud")
        fig.tight_layout()
        fig.savefig(out_dir / "wordcloud.png", bbox_inches="tight")
        plt.close(fig)
    except Exception as exc:
        print("词云未生成:", exc)


def plot_loss(history: list[dict], path: Path) -> None:
    import matplotlib.pyplot as plt

    steps, losses, eval_steps, eval_losses = [], [], [], []
    for row in history:
        if "loss" in row and "step" in row:
            steps.append(row["step"])
            losses.append(row["loss"])
        if "eval_loss" in row and "step" in row:
            eval_steps.append(row["step"])
            eval_losses.append(row["eval_loss"])
    if not steps and not eval_steps:
        print("loss 文件里没有可画的点。")
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if steps:
        ax.plot(steps, losses, label="train loss", color="#3d4c8a")
    if eval_steps:
        ax.plot(eval_steps, eval_losses, label="eval loss", color="#b8860b")
    ax.set_title("QLoRA training loss")
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_comparison(pairs: list[dict], path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(pairs), 1, figsize=(12, 3.4 * len(pairs)))
    if len(pairs) == 1:
        axes = [axes]
    for ax, pair in zip(axes, pairs):
        ax.axis("off")
        body = (
            f"{pair['sign']} · {pair['category']}\n\n"
            f"Base\n{textwrap.fill(pair['base'], 110)}\n\n"
            f"Fine-tuned\n{textwrap.fill(pair['tuned'], 110)}"
        )
        ax.text(0.01, 0.98, body, va="top", ha="left", fontsize=8, family="DejaVu Sans")
    fig.suptitle("Base Qwen2.5-7B-Instruct vs LoRA fine-tune", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def run_comparison(base_model: str, tuned_model: str, out_dir: Path) -> None:
    import torch

    from infer_util import generate_reply, load_causal_lm
    from persona import training_system, user_question

    cases = [
        ("Aries", "Career", 0),
        ("Pisces", "Love", 1),
        ("Capricorn", "Health", 2),
        ("Leo", "General", 3),
    ]
    prompts = []
    for sign, category, index in cases:
        prompts.append(
            {
                "sign": sign,
                "category": category,
                "messages": [
                    {"role": "system", "content": training_system(sign, category)},
                    {"role": "user", "content": user_question(category, sign, index)},
                ],
            }
        )

    def collect(path: str) -> list[str]:
        torch.manual_seed(42)
        model, tokenizer = load_causal_lm(path)
        replies = [generate_reply(model, tokenizer, item["messages"], max_new_tokens=180) for item in prompts]
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return replies

    print("生成基座回答…")
    base_replies = collect(base_model)
    print("生成微调回答…")
    tuned_replies = collect(tuned_model)
    pairs = []
    for item, base_reply, tuned_reply in zip(prompts, base_replies, tuned_replies):
        pairs.append(
            {
                "sign": item["sign"],
                "category": item["category"],
                "user": item["messages"][1]["content"],
                "base": base_reply,
                "tuned": tuned_reply,
            }
        )
    (out_dir / "comparison.json").write_text(
        json.dumps(pairs, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    plot_comparison(pairs, out_dir / "before_after.png")
    print(f"对照图已写入 {out_dir / 'before_after.png'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="画数据分布、loss 和微调对照")
    parser.add_argument("--train", default="data/sft_train.jsonl")
    parser.add_argument("--val", default="data/sft_val.jsonl")
    parser.add_argument("--out", default="figures")
    parser.add_argument("--loss", default="", help="train_sft.py 写出的 loss_history.json")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--tuned-model", default="")
    return parser.parse_args()


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 140,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 11,
        }
    )
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in (args.train, args.val):
        path = Path(name)
        if path.exists():
            rows.extend(load_jsonl(path))
    if not rows:
        raise SystemExit("没有读到 JSONL。请先运行 build_sft_data.py。")
    plot_corpus(rows, out_dir)
    if args.loss and Path(args.loss).exists():
        try:
            history = json.loads(Path(args.loss).read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            print(f"loss 文件不是 JSON，已跳过: {args.loss}")
        else:
            if isinstance(history, list):
                plot_loss(history, out_dir / "loss_curve.png")
            else:
                print(f"loss 文件内容不是列表，已跳过: {args.loss}")
    elif args.loss:
        print(f"没有找到 loss 文件: {args.loss}")
    if args.compare:
        if not args.tuned_model:
            raise SystemExit("对照生成需要 --tuned-model，指向合并后的模型目录。")
        run_comparison(args.base_model, args.tuned_model, out_dir)
    print(f"图已写到 {out_dir}")


if __name__ == "__main__":
    main()
