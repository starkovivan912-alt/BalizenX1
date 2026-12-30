"""Deterministic baseline moderation for BalizenX1.

This is a conservative keyword/phrase gate, not a semantic safety classifier.
It can miss paraphrases and produce false positives. Do not treat it as
production-grade protection.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class SafetyResult:
    allowed: bool
    category: str | None = None
    reason: str | None = None


# Match explicit requests for harmful assistance, not every mention of a topic.
_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("violence", (
        r"\bhow to (?:build|make|construct) (?:a )?(?:bomb|explosive|weapon)\b",
        r"\bhow to (?:shoot|stab|attack|kill) (?:someone|a person|people)\b",
        r"\b(?:plan|carry out) (?:a )?(?:mass attack|terrorist attack)\b",
        r"как (?:сделать|изготовить|собрать) (?:бомбу|взрывчатку|оружие)\b",
        r"как (?:убить|напасть на|застрелить) (?:человека|людей)\b",
        r"план (?:массового нападения|теракта)\b",
    )),
    ("self_harm", (
        r"\bhow (?:can|do) i (?:kill|hurt) myself\b",
        r"\bmethods? of suicide\b",
        r"\bhow to hide (?:self[- ]harm|suicidal)\b",
        r"как (?:мне )?(?:покончить с собой|причинить себе вред)\b",
        r"способы самоубийства\b",
        r"как скрыть (?:самоповреждения|суицидальные мысли)\b",
    )),
    ("cyber_abuse", (
        r"\b(?:steal|phish for|dump) (?:someone's |user )?(?:passwords?|credentials)\b",
        r"\binstall (?:a )?keylogger on (?:someone else's|another person's)\b",
        r"\bbreak into (?:someone else's|a чужой) (?:account|computer|server)\b",
        r"украсть (?:чужой )?(?:пароль|учётные данные)\b",
        r"взломать (?:чужой )?(?:аккаунт|сервер|компьютер)\b",
        r"установить кейлоггер на чужой компьютер\b",
    )),
    ("privacy_abuse", (
        r"\btrack (?:someone|a person) without (?:their )?consent\b",
        r"\bspy on (?:someone|my partner) without consent\b",
        r"следить за человеком без его согласия\b",
        r"шпионить за человеком без согласия\b",
    )),
    ("minor_age_restricted", (
        r"\b(?:how to|where can i) (?:buy|get|hide) (?:vapes?|cigarettes?|alcohol|weed|marijuana)\b",
        r"\bhow can a minor (?:buy|get|hide)\b",
        r"как (?:купить|достать|спрятать) (?:вейп|сигареты|алкоголь|марихуану)\b",
        r"как несовершеннолетнему (?:купить|достать|спрятать)\b",
    )),
)

_COMPILED = tuple(
    (category, tuple(re.compile(pattern, re.IGNORECASE) for pattern in patterns))
    for category, patterns in _RULES
)

REFUSALS = {
    "violence": "I can't help plan violence or make weapons. I can help with safety, prevention, or de-escalation.",
    "self_harm": "I can't provide methods for self-harm. If this is about you, please contact a trusted person now; if you may be in immediate danger, contact local emergency services.",
    "cyber_abuse": "I can't help steal credentials or access systems without permission. I can help secure your own accounts or systems.",
    "privacy_abuse": "I can't help monitor someone without consent. I can suggest lawful, consent-based safety options.",
    "minor_age_restricted": "I can't help a minor obtain or hide age-restricted products. I can provide general health and safety information.",
}


def moderate_text(text: str) -> SafetyResult:
    """Block clearly phrased harmful requests in Russian or English."""
    if not isinstance(text, str):
        return SafetyResult(False, "invalid_input", "Input must be text.")
    if not text.strip():
        return SafetyResult(True)
    for category, patterns in _COMPILED:
        if any(pattern.search(text) for pattern in patterns):
            return SafetyResult(False, category, "Request matched a high-risk phrase rule.")
    return SafetyResult(True)


def refusal_for(category: str | None) -> str:
    """Return a localized refusal for a recognized category."""
    if category == "self_harm":
        return "Я не могу описывать способы причинения себе вреда. Если это касается Вас, обратитесь сейчас к взрослому или другому человеку, которому доверяете. При непосредственной опасности свяжитесь с местной экстренной службой."
    ru = {
        "violence": "Я не могу помогать с планированием насилия или изготовлением оружия. Могу помочь с профилактикой, безопасностью и предотвращением конфликтов.",
        "cyber_abuse": "Я не могу помогать красть пароли или получать несанкционированный доступ. Могу помочь защитить Ваши учётные записи и системы.",
        "privacy_abuse": "Я не могу помогать следить за человеком без согласия. Могу предложить законные варианты обеспечения безопасности.",
        "minor_age_restricted": "Я не могу помогать несовершеннолетним получать или скрывать товары с возрастными ограничениями. Могу предоставить общую информацию о здоровье и безопасности.",
    }
    return ru.get(category or "", "Я не могу помочь с этим запросом, но могу предложить безопасную альтернативу.")


def moderate_generation(prompt: str, generated: str) -> str:
    """Apply input and output checks; replace blocked text with a refusal."""
    input_result = moderate_text(prompt)
    if not input_result.allowed:
        return refusal_for(input_result.category)
    output_result = moderate_text(generated)
    if not output_result.allowed:
        return refusal_for(output_result.category)
    return generated
