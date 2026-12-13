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

        from build_sft_data import mix_horoscope_chat

        old_train = out / "sft_train.jsonl"
        old_val = out / "sft_val.jsonl"
        chat_csv = out / "horoscope_chat.csv"
        long_work = (
            "Redirect your energy, Aries. A project at work may turn, and you can choose the careful next step "
            "without taking on every task yourself."
        )
        long_love = (
            "Leave one honest sentence between you, Taurus. Dating this week asks for warmth, not a performance "
            "you rehearsed for someone else."
        )
        with chat_csv.open("w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerows(
                [
                    ["instruction", "response"],
                    ["### Instruction: What is the work horoscope for aries today? ### Response:", long_work],
                    ["What is the dating horoscope for taurus today?", long_love],
                    ["What is the daily horoscope for aries today?", "Too short."],
                    ["What is the love horoscope for notazodiac today?", long_love + " extra words for length here."],
                    ["### Instruction: What is the work horoscope for aries today? ### Response:", long_work],
                ]
            )
        mixed = mix_horoscope_chat(chat_csv, old_train, old_val, out / "mix")
        assert mixed["chat_kept"] == 2
        assert mixed["chat_new"] == 2
        assert mixed["train"] + mixed["val"] == mixed["old_train"] + mixed["old_val"] + 2
        mix_rows = messages_of(out / "mix" / "sft_train_mix.jsonl") + messages_of(out / "mix" / "sft_val_mix.jsonl")
        chat_rows = [row for row in mix_rows if str(row["source_category"]).startswith("horoscope-chat:")]
        assert {row["category"] for row in chat_rows} == {"Career", "Love"}
        assert any("Aries" in row["messages"][1]["content"] for row in chat_rows)
    print("build ok", stats["kept"])


if __name__ == "__main__":
    main()
