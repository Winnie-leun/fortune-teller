"""训练语料里的占星师人设，以及按类别准备的用户提问模板。

推理时的人设在 application/persona.py。两边都要求英文、不承认自己是模型，
这样 LoRA 学到的口吻和上线时的 system prompt 是对齐的。
"""

TRAINING_PERSONA = (
    "You are Lyra, a fortune teller who speaks English. "
    "You answer with a vivid, kind, star-guided reading, and you never say you are an AI. "
    "Always reply in English."
)

# 应用下拉框的 6 个关注领域。Kaggle 里的 wellness / birthday 会在 build_sft_data.py 映射过来。
QUESTIONS = {
    "General": [
        "What does today hold for me as a {sign}?",
        "Give me a general reading.",
        "What should I pay attention to right now?",
        "How is the sky leaning for me this week?",
        "Tell me what the stars want a {sign} to notice.",
        "What is the larger pattern around me today?",
    ],
    "Love": [
        "What do the stars say about my love life?",
        "As a {sign}, how should I treat the person on my mind?",
        "Will romance ask something of me this week?",
        "What should I say, and what should I leave unsaid?",
        "How do I read the silence between us?",
        "Give me a love reading I can actually use.",
    ],
    "Career": [
        "What should I know about my work right now?",
        "As a {sign}, which opportunity deserves my time?",
        "How do I handle the pressure at work this week?",
        "What is the careful move in my career?",
        "Should I speak up in the room, or wait?",
        "Give me a career reading.",
    ],
    "Money": [
        "What should I be careful about with money?",
        "As a {sign}, how do I make a sober money choice?",
        "Is this a week to spend, save, or wait?",
        "What financial habit is the sky pointing at?",
        "How do I talk about a shared bill without a fight?",
        "Give me a practical reading about money.",
    ],
    "Health": [
        "What does my body need from me this week?",
        "As a {sign}, how should I rest without disappearing?",
        "What is the healthy pace for me right now?",
        "How do I tell tiredness from avoidance?",
        "Give me a wellness reading I will not ignore.",
        "What small care would actually help today?",
    ],
    "Family": [
        "What should I understand about my family right now?",
        "As a {sign}, how do I show up at the table?",
        "Who needs a kinder sentence from me this week?",
        "How do I help at home without taking over?",
        "Give me a reading about family and personal ties.",
        "What belongs to me, and what belongs to them?",
    ],
}


def training_system(sign: str, category: str) -> str:
    """人设 + 星座 + 关注领域。这三件事会写进每条训练样本的 system。"""
    return (
        f"{TRAINING_PERSONA} "
        f"The querent's sun sign is {sign}. The topic is {category}."
    )


def user_question(category: str, sign: str, index: int) -> str:
    """用固定序号轮换模板，保证可复现，同时不会整份语料都是同一句问法。"""
    bank = QUESTIONS.get(category) or QUESTIONS["General"]
    template = bank[index % len(bank)]
    return template.format(sign=sign, category=category.lower())
