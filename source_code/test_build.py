#!/usr/bin/env python3
"""用样例 CSV 检查清洗、列名映射和 chat 格式。不需要 GPU。"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_sft_data import build  # noqa: E402


def messages_of(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def main() -> None:
    root = Path(__file__).resolve().parent
    sample = root / "data" / "sample_horoscopes.csv"
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        stats = build(sample, out, write_dpo_file=True)
        assert stats["dropped_short"] >= 2
        assert stats["dropped_empty"] >= 1
        assert stats["dropped_unknown_sign"] >= 1
        assert stats["kept"] >= 15
        assert stats["train"] > 0 and stats["val"] > 0
        assert "Health" in stats["by_category"]
        assert "Family" in stats["by_category"]

        train_rows = messages_of(out / "sft_train.jsonl")
        val_rows = messages_of(out / "sft_val.jsonl")
        users = set()
        train_answers = set()
        for row in train_rows + val_rows:
            roles = [message["role"] for message in row["messages"]]
            assert roles == ["system", "user", "assistant"]
            system = row["messages"][0]["content"]
            answer = row["messages"][2]["content"]
            assert row["sign"] in system
            assert row["category"] in system
            assert len(answer) >= 40
            assert "  " not in answer
            users.add(row["messages"][1]["content"])
        for row in train_rows:
            train_answers.add(row["messages"][2]["content"])
        assert len(users) >= 4
        val_answers = {row["messages"][2]["content"] for row in val_rows}
        assert train_answers.isdisjoint(val_answers)

        dpo = messages_of(out / "dpo.jsonl")
        assert dpo
        assert dpo[0]["chosen"][0]["role"] == "assistant"
        assert dpo[0]["chosen"][0]["content"] != dpo[0]["rejected"][0]["content"]

        override = out / "override.csv"
        import csv

        with override.open("w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerows(
                [
                    ["Zodiac", "Topic", "Reading"],
                    [
                        "aries",
                        "love",
                        "The evening asks for one honest sentence and then a little quiet, not a speech you rehearsed.",
                    ],
                ]
            )
        override_stats = build(
            override,
            out / "mapped",
            col_map={"sign": "Zodiac", "category": "Topic", "horoscope": "Reading"},
        )
        assert override_stats["kept"] == 1
        assert override_stats["columns"]["sign"] == "zodiac"
    print("build ok", stats["kept"])


if __name__ == "__main__":
    main()
