"""出生日期 → 太阳星座、元素、模式。这是表单对象变成模型输入之前的结构化表示。"""

from __future__ import annotations

# 每个元组是该星座的最后一天。12 月 22 日之后落到末尾的摩羯座。
_CUTOFFS = [
    ((1, 19), "Capricorn"),
    ((2, 18), "Aquarius"),
    ((3, 20), "Pisces"),
    ((4, 19), "Aries"),
    ((5, 20), "Taurus"),
    ((6, 20), "Gemini"),
    ((7, 22), "Cancer"),
    ((8, 22), "Leo"),
    ((9, 22), "Virgo"),
    ((10, 22), "Libra"),
    ((11, 21), "Scorpio"),
    ((12, 21), "Sagittarius"),
]

ELEMENTS = {
    "Aries": "Fire",
    "Leo": "Fire",
    "Sagittarius": "Fire",
    "Taurus": "Earth",
    "Virgo": "Earth",
    "Capricorn": "Earth",
    "Gemini": "Air",
    "Libra": "Air",
    "Aquarius": "Air",
    "Cancer": "Water",
    "Scorpio": "Water",
    "Pisces": "Water",
}

MODALITIES = {
    "Aries": "Cardinal",
    "Cancer": "Cardinal",
    "Libra": "Cardinal",
    "Capricorn": "Cardinal",
    "Taurus": "Fixed",
    "Leo": "Fixed",
    "Scorpio": "Fixed",
    "Aquarius": "Fixed",
    "Gemini": "Mutable",
    "Virgo": "Mutable",
    "Sagittarius": "Mutable",
    "Pisces": "Mutable",
}


def sun_sign(month: int, day: int) -> str:
    for (end_month, end_day), name in _CUTOFFS:
        if (month, day) <= (end_month, end_day):
            return name
    return "Capricorn"


def chart_from_date(month: int, day: int) -> dict[str, str]:
    sign = sun_sign(month, day)
    return {"sign": sign, "element": ELEMENTS[sign], "modality": MODALITIES[sign]}


def _self_check() -> None:
    assert sun_sign(1, 19) == "Capricorn"
    assert sun_sign(1, 20) == "Aquarius"
    assert sun_sign(2, 18) == "Aquarius"
    assert sun_sign(2, 19) == "Pisces"
    assert sun_sign(3, 20) == "Pisces"
    assert sun_sign(3, 21) == "Aries"
    assert sun_sign(4, 19) == "Aries"
    assert sun_sign(4, 20) == "Taurus"
    assert sun_sign(7, 22) == "Cancer"
    assert sun_sign(7, 23) == "Leo"
    assert sun_sign(12, 21) == "Sagittarius"
    assert sun_sign(12, 22) == "Capricorn"
    assert chart_from_date(3, 25)["element"] == "Fire"
    print("zodiac ok")


if __name__ == "__main__":
    _self_check()
