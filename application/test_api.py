#!/usr/bin/env python3
"""Demo mode 下的接口检查。需要 httpx（Starlette TestClient 的依赖）。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.pop("FORTUNE_MODEL_PATH", None)
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi.testclient import TestClient  # noqa: E402

import main  # noqa: E402


def main_check() -> None:
    client = TestClient(main.app)

    page = client.get("/")
    assert page.status_code == 200
    assert "form-view" in page.text
    assert "Lyra" in page.text
    assert client.get("/static/style.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["demo_mode"] is True

    started = client.post(
        "/start",
        json={
            "name": "Maya",
            "gender": "female",
            "birth": "2000-03-25",
            "concern": "Love",
        },
    )
    assert started.status_code == 200, started.text
    body = started.json()
    assert body["mode"] == "demo"
    assert body["profile"]["sign"] == "Aries"
    assert body["profile"]["element"] == "Fire"
    assert "Maya" in body["reply"]
    assert "an Aries" in body["reply"]
    sid = body["session_id"]

    chat = client.post("/chat", json={"sid": sid, "message": "purple telescope"})
    assert chat.status_code == 200, chat.text
    assert "purple telescope" in chat.json()["reply"]
    assert "an Aries" in chat.json()["reply"]

    again = client.post("/chat", json={"sid": sid, "message": "What about next week?"})
    assert again.status_code == 200

    missing = client.post("/chat", json={"sid": "not-a-session", "message": "Hello"})
    assert missing.status_code == 404
    assert "error" in missing.json()

    empty = client.post(
        "/start",
        json={"name": "   ", "gender": "Female", "birth": "2000-03-25", "concern": "Love"},
    )
    assert empty.status_code == 400

    future = client.post(
        "/start",
        json={"name": "Maya", "gender": "Female", "birth": "2027-01-01", "concern": "Love"},
    )
    assert future.status_code == 400

    nonsense = client.post(
        "/start",
        json={"name": "Maya", "gender": "Female", "birth": "1990-02-31", "concern": "Sports"},
    )
    assert nonsense.status_code == 400

    tagged = client.post(
        "/start",
        json={
            "name": "<b>Maya</b>",
            "gender": "Female",
            "birth": "2000-12-25",
            "concern": "Career",
        },
    )
    assert tagged.status_code == 200
    assert tagged.json()["profile"]["sign"] == "Capricorn"
    assert "a Capricorn" in tagged.json()["reply"]
    assert "<b>Maya</b>" in tagged.json()["reply"]
    print("api ok")


if __name__ == "__main__":
    main_check()
