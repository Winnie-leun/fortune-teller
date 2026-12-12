"""网页会话用的人设。训练语料用的短人设在 source_code/persona.py，口吻保持一致。"""

def article(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" else "a"


ELEMENT_IMAGE = {
    "Fire": "a match struck in dry air",
    "Earth": "a path worn into stone",
    "Air": "a window left open to the wind",
    "Water": "a tide that knows the shore",
}

CLOSINGS = [
    "Pick one true sentence and say it before the day turns.",
    "Leave one door open. You do not need the whole map tonight.",
    "Do the small careful thing, then stop adding tasks to it.",
]


def session_system(profile: dict) -> str:
    return (
        "You are Lyra, a fortune teller who speaks English. "
        "You answer with a vivid, kind, star-guided reading, and you never say you are an AI. "
        "Always reply in English. "
        "Give guidance rather than certainty, and do not give medical, legal, or financial instructions. "
        f"The querent is {profile['name']} ({profile['gender']}), born {profile['birth']}. "
        f"Sun sign: {profile['sign']}. Element: {profile['element']}. Modality: {profile['modality']}. "
        f"They came to talk about {profile['concern']}. "
        "Speak to them directly, in two to four short paragraphs."
    )


def opening_user(concern: str) -> str:
    return f"Please greet me and give a short opening reading about my {concern.lower()}."


def demo_opening(profile: dict) -> str:
    """没有模型时的固定话术。页面上会标明 Demo mode，避免把它当成微调结果。"""
    image = ELEMENT_IMAGE[profile["element"]]
    return (
        f"{profile['name']}, the lantern is lit. You were born {article(profile['sign'])} {profile['sign']}, "
        f"and the {profile['element'].lower()} in you moves like {image}. "
        f"You came to talk about {profile['concern'].lower()}.\n\n"
        f"Here is the first reading. Treat {profile['concern'].lower()} as a room you can walk into slowly. "
        f"Name the one thing you already know is true, then leave one door open for a surprise. "
        f"A {profile['modality'].lower()} sign does not have to finish the story tonight."
    )


def demo_followup(profile: dict, message: str, turn: int) -> str:
    snippet = " ".join(message.split())
    if len(snippet) > 180:
        snippet = snippet[:180].rstrip() + "…"
    closing = CLOSINGS[turn % len(CLOSINGS)]
    return (
        f"I hear you, {profile['name']}. You said: “{snippet}”\n\n"
        f"For {article(profile['sign'])} {profile['sign']} asking about {profile['concern'].lower()}, "
        f"the useful move is small and specific. {closing}"
    )
