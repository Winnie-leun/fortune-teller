#!/usr/bin/env python3
"""把星座运势 CSV 收成指令微调用的 chat JSONL。

Kaggle `shahp7575/horoscopes` 的列名若和预期不一致，改下面的 COL_MAP，
或在命令行传入 --col-sign / --col-category / --col-horoscope。
脚本会先把表头规范化，再按候选名自动探测。
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

# 手动列名映射。值写成 CSV 里的原始表头即可，脚本会做大小写和空格规范化。
# 留空表示自动探测。
COL_MAP = {
    # "sign": "zodiac",
    # "category": "topic",
    # "horoscope": "text",
}

SIGN_KEYS = ["sign", "zodiac", "sun_sign", "star_sign", "zodiac_sign"]
CATEGORY_KEYS = ["category", "type", "topic", "area", "focus"]
TEXT_KEYS = ["horoscope", "text", "content", "description", "prediction", "reading"]

SIGNS = [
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
SIGN_CANON = {name.lower(): name for name in SIGNS}

# 语料类别和网页下拉框不是同一套词。这里把 Horoscope.com 的 5 类收成应用的关注领域。
# birthday 写成 Family，因为生日运势讲的是个人生活和身边的人；Money 在这份语料里没有稳定标签。
CATEGORY_MAP = {
    "general": "General",
    "daily": "General",
    "love": "Love",
    "dating": "Love",
    "romance": "Love",
    "relationship": "Love",
    "relationships": "Love",
    "career": "Career",
    "work": "Career",
    "job": "Career",
    "money": "Money",
    "finance": "Money",
    "finances": "Money",
    "wealth": "Money",
    "wellness": "Health",
    "health": "Health",
    "family": "Family",
    "birthday": "Family",
}

REJECT_FALLBACK = (
    "Today is ordinary. Nothing in particular stands out, and there is no sign worth naming."
)


def normalize_header(name: str) -> str:
    name = (name or "").replace("\ufeff", "").strip().lower()
    return re.sub(r"[\s\-]+", "_", name)


def clean_text(text: str) -> str:
    text = (text or "").replace("\u00a0", " ").replace("\u200b", "")
    return re.sub(r"\s+", " ", text).strip()


def normalize_sign(value: str) -> str | None:
    return SIGN_CANON.get(" ".join((value or "").strip().lower().split()))


def normalize_category(value: str) -> tuple[str, str]:
    source = " ".join((value or "").strip().lower().split())
    if not source:
        return "", ""
    return CATEGORY_MAP.get(source, source[:1].upper() + source[1:]), source


def pick_column(headers: list[str], explicit: str, candidates: list[str], label: str) -> str:
    if explicit:
        wanted = normalize_header(explicit)
        if wanted not in headers:
            raise SystemExit(
                f"找不到{label}列 {explicit!r}。CSV 表头是: {', '.join(headers)}"
            )
        return wanted
    for name in candidates:
        if name in headers:
            return name
    raise SystemExit(
        f"没能自动识别{label}列。请在 COL_MAP 或命令行里指定。CSV 表头是: {', '.join(headers)}"
    )


def read_rows(csv_path: Path) -> list[dict[str, str]]:
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            with csv_path.open(newline="", encoding=encoding) as handle:
                sample = handle.read(4096)
                handle.seek(0)
                try:
                    dialect = csv.Sniffer().sniff(sample, delimiters=",\t;")
                except csv.Error:
                    dialect = csv.excel
                reader = csv.DictReader(handle, dialect=dialect)
                rows = []
                for raw in reader:
                    item = {}
                    for key, value in raw.items():
                        if not key:
                            continue
                        item[normalize_header(key)] = value or ""
                    if any(part.strip() for part in item.values()):
                        rows.append(item)
                return rows
        except UnicodeError as exc:
            last_error = exc
    raise SystemExit(f"无法读取 {csv_path}: {last_error}")


def split_rows(rows: list[dict], val_ratio: float, seed: int) -> tuple[list[dict], list[dict]]:
    """按类别分层留出验证集。每个至少有 2 条的类别都会留出 1 条，其余大约按 val_ratio。"""
    rng = random.Random(seed)
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["category"]].append(row)
    train: list[dict] = []
    val: list[dict] = []
    for items in grouped.values():
        rng.shuffle(items)
        if len(items) == 1:
            train.extend(items)
            continue
        n_val = int(round(len(items) * val_ratio))
        n_val = min(max(n_val, 1), len(items) - 1)
        val.extend(items[:n_val])
        train.extend(items[n_val:])
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            payload = {
                "messages": [
                    {"role": "system", "content": row["system"]},
                    {"role": "user", "content": row["user"]},
                    {"role": "assistant", "content": row["assistant"]},
                ],
                "sign": row["sign"],
                "category": row["category"],
                "source_category": row["source_category"],
            }
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def write_dpo(path: Path, train_rows: list[dict], seed: int) -> int:
    """chosen 是原运势，rejected 是另一条星座的运势。偏好方向是“扣题”而不是“更华丽”。"""
    if len(train_rows) < 2:
        print("训练集少于 2 条，跳过 DPO 数据。")
        return 0
    rng = random.Random(seed)
    donors = train_rows[:]
    rng.shuffle(donors)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(train_rows):
            donor = donors[index % len(donors)]
            if donor["assistant"] == row["assistant"]:
                donor = donors[(index + 1) % len(donors)]
            rejected = donor["assistant"] if donor["assistant"] != row["assistant"] else REJECT_FALLBACK
            payload = {
                "prompt": [
                    {"role": "system", "content": row["system"]},
                    {"role": "user", "content": row["user"]},
                ],
                "chosen": [{"role": "assistant", "content": row["assistant"]}],
                "rejected": [{"role": "assistant", "content": rejected}],
            }
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
            count += 1
    return count


def build(
    csv_path: Path,
    out_dir: Path,
    val_ratio: float = 0.1,
    seed: int = 42,
    min_chars: int = 40,
    write_dpo_file: bool = False,
    col_map: dict | None = None,
) -> dict:
    from persona import training_system, user_question

    col_map = dict(COL_MAP if col_map is None else col_map)
    raw_rows = read_rows(csv_path)
    if not raw_rows:
        raise SystemExit(f"{csv_path} 里没有数据行。")
    headers = sorted({key for row in raw_rows for key in row})
    sign_col = pick_column(headers, col_map.get("sign", ""), SIGN_KEYS, "星座")
    category_col = pick_column(headers, col_map.get("category", ""), CATEGORY_KEYS, "类别")
    text_col = pick_column(headers, col_map.get("horoscope", ""), TEXT_KEYS, "运势正文")
    print(f"使用列: sign={sign_col}, category={category_col}, horoscope={text_col}")
    print("CSV 表头:", ", ".join(headers))

    kept: list[dict] = []
    dropped_empty = 0
    dropped_short = 0
    dropped_sign = 0
    dropped_category = 0
    for raw in raw_rows:
        sign = normalize_sign(raw.get(sign_col, ""))
        category, source_category = normalize_category(raw.get(category_col, ""))
        text = clean_text(raw.get(text_col, ""))
        if sign is None:
            dropped_sign += 1
            continue
        if not category:
            dropped_category += 1
            continue
        if not text:
            dropped_empty += 1
            continue
        if len(text) < min_chars:
            dropped_short += 1
            continue
        kept.append(
            {
                "sign": sign,
                "category": category,
                "source_category": source_category,
                "assistant": text,
            }
        )

    for index, row in enumerate(kept):
        row["system"] = training_system(row["sign"], row["category"])
        row["user"] = user_question(row["category"], row["sign"], index)

    if not kept:
        raise SystemExit("清洗后没有剩下任何样本。请检查列名映射和最短长度。")

    train_rows, val_rows = split_rows(kept, val_ratio, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "sft_train.jsonl"
    val_path = out_dir / "sft_val.jsonl"
    write_jsonl(train_path, train_rows)
    write_jsonl(val_path, val_rows)

    dpo_count = 0
    if write_dpo_file:
        dpo_count = write_dpo(out_dir / "dpo.jsonl", train_rows, seed)

    stats = {
        "csv": str(csv_path),
        "columns": {"sign": sign_col, "category": category_col, "horoscope": text_col},
        "raw_rows": len(raw_rows),
        "kept": len(kept),
        "train": len(train_rows),
        "val": len(val_rows),
        "dropped_unknown_sign": dropped_sign,
        "dropped_missing_category": dropped_category,
        "dropped_empty": dropped_empty,
        "dropped_short": dropped_short,
        "min_chars": min_chars,
        "by_category": dict(Counter(row["category"] for row in kept)),
        "by_source_category": dict(Counter(row["source_category"] for row in kept)),
        "by_sign": dict(Counter(row["sign"] for row in kept)),
        "dpo_rows": dpo_count,
        "train_path": str(train_path),
        "val_path": str(val_path),
    }
    (out_dir / "sft_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    preview = train_rows[0]
    print(json.dumps({key: stats[key] for key in ("raw_rows", "kept", "train", "val", "by_category", "by_sign")}, ensure_ascii=False, indent=2))
    print("--- 第一条训练样本 ---")
    print("system:", preview["system"])
    print("user:", preview["user"])
    print("assistant:", preview["assistant"][:180])
    return stats


CHAT_QUESTION = re.compile(
    r"what is the (?P<topic>[a-z]+) horoscope for (?P<sign>[a-z]+)\b",
    re.IGNORECASE,
)


def load_sft_rows(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            by_role = {message["role"]: message["content"] for message in item["messages"]}
            rows.append(
                {
                    "system": by_role["system"],
                    "user": by_role["user"],
                    "assistant": by_role["assistant"],
                    "sign": item.get("sign", ""),
                    "category": item.get("category", ""),
                    "source_category": item.get("source_category", ""),
                }
            )
    return rows


def rows_from_horoscope_chat(csv_path: Path, min_chars: int = 40) -> tuple[list[dict], dict]:
    """把 chloeliu/horoscope-chat 收成和 Kaggle 样本相同的 system/user/assistant。"""
    from persona import training_system

    raw_rows = read_rows(csv_path)
    if not raw_rows:
        raise SystemExit(f"{csv_path} 里没有数据行。")
    headers = sorted({key for row in raw_rows for key in row})
    question_col = next((name for name in ("instruction", "prompt", "question") if name in headers), "")
    answer_col = next(
        (name for name in ("response", "output", "answer", "completion", "horoscope") if name in headers),
        "",
    )
    if not question_col and not answer_col:
        raise SystemExit(f"认不出 horoscope-chat 的列。表头是: {', '.join(headers)}")

    kept: list[dict] = []
    dropped_parse = 0
    dropped_sign = 0
    dropped_short = 0
    seen_answers: set[str] = set()
    for raw in raw_rows:
        blob = clean_text(raw.get(question_col, "")) if question_col else ""
        answer = clean_text(raw.get(answer_col, "")) if answer_col else ""
        if question_col == answer_col:
            answer = ""
        matched = CHAT_QUESTION.search(blob)
        if matched is None and "response:" in blob.lower():
            blob, _, embedded = re.split(r"response:\s*", blob, maxsplit=1, flags=re.IGNORECASE)
            matched = CHAT_QUESTION.search(blob)
            if not answer:
                answer = clean_text(embedded)
        if matched is None:
            dropped_parse += 1
            continue
        sign = normalize_sign(matched.group("sign"))
        if sign is None:
            dropped_sign += 1
            continue
        topic = matched.group("topic").lower()
        category, source = normalize_category(topic)
        if len(answer) < min_chars or answer in seen_answers:
            dropped_short += 1
            continue
        seen_answers.add(answer)
        kept.append(
            {
                "sign": sign,
                "category": category,
                "source_category": f"horoscope-chat:{source}",
                "system": training_system(sign, category),
                "user": f"What is the {topic} horoscope for {sign} today?",
                "assistant": answer,
            }
        )
    stats = {
        "chat_raw": len(raw_rows),
        "chat_kept": len(kept),
        "chat_dropped_parse": dropped_parse,
        "chat_dropped_sign": dropped_sign,
        "chat_dropped_short_or_dup": dropped_short,
        "chat_by_category": dict(Counter(row["category"] for row in kept)),
    }
    return kept, stats


def mix_horoscope_chat(
    chat_csv: Path,
    existing_train: Path,
    existing_val: Path,
    out_dir: Path,
    val_ratio: float = 0.1,
    seed: int = 42,
    min_chars: int = 40,
) -> dict:
    """旧的 Kaggle 样本全部保留，再并入 horoscope-chat，打乱后写成 mix 文件。"""
    if not existing_train.exists():
        raise SystemExit(f"找不到已有训练集 {existing_train}")
    old_train = load_sft_rows(existing_train)
    old_val = load_sft_rows(existing_val) if existing_val.exists() else []
    known = {row["assistant"] for row in old_train + old_val}
    fresh, chat_stats = rows_from_horoscope_chat(chat_csv, min_chars=min_chars)
    fresh = [row for row in fresh if row["assistant"] not in known]
    chat_train, chat_val = split_rows(fresh, val_ratio, seed) if fresh else ([], [])
    rng = random.Random(seed)
    train_rows = old_train + chat_train
    val_rows = old_val + chat_val
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "sft_train_mix.jsonl"
    val_path = out_dir / "sft_val_mix.jsonl"
    write_jsonl(train_path, train_rows)
    write_jsonl(val_path, val_rows)
    stats = {
        **chat_stats,
        "chat_new": len(fresh),
        "old_train": len(old_train),
        "old_val": len(old_val),
        "train": len(train_rows),
        "val": len(val_rows),
        "by_category": dict(Counter(row["category"] for row in train_rows + val_rows)),
        "train_path": str(train_path),
        "val_path": str(val_path),
    }
    (out_dir / "mix_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    preview = next(
        (row for row in train_rows + val_rows if str(row["source_category"]).startswith("horoscope-chat:")),
        None,
    )
    if preview is not None:
        print("--- 一条 horoscope-chat 样本 ---")
        print("system:", preview["system"])
        print("user:", preview["user"])
        print("assistant:", preview["assistant"][:180])
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="把星座 CSV 转成 SFT / DPO JSONL")
    parser.add_argument("--csv", default="", help="Kaggle horoscopes CSV 路径")
    parser.add_argument("--horoscope-chat", default="", help="chloeliu/horoscope-chat 的 CSV，和已有 JSONL 混合")
    parser.add_argument("--existing-train", default="data/sft_train.jsonl")
    parser.add_argument("--existing-val", default="data/sft_val.jsonl")
    parser.add_argument("--out-dir", default="data")
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-chars", type=int, default=40)
    parser.add_argument("--write-dpo", action="store_true")
    parser.add_argument("--col-sign", default="")
    parser.add_argument("--col-category", default="")
    parser.add_argument("--col-horoscope", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    if args.horoscope_chat:
        mix_horoscope_chat(
            Path(args.horoscope_chat),
            Path(args.existing_train),
            Path(args.existing_val),
            Path(args.out_dir),
            val_ratio=args.val_ratio,
            seed=args.seed,
            min_chars=args.min_chars,
        )
        return
    if not args.csv:
        raise SystemExit("请传入 --csv，或用 --horoscope-chat 混合已有 JSONL。")
    overrides = dict(COL_MAP)
    if args.col_sign:
        overrides["sign"] = args.col_sign
    if args.col_category:
        overrides["category"] = args.col_category
    if args.col_horoscope:
        overrides["horoscope"] = args.col_horoscope
    build(
        Path(args.csv),
        Path(args.out_dir),
        val_ratio=args.val_ratio,
        seed=args.seed,
        min_chars=args.min_chars,
        write_dpo_file=args.write_dpo,
        col_map=overrides,
    )


if __name__ == "__main__":
    main()
