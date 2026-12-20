"""Input guard (ADR-0005): length limit and prompt-injection heuristics, plus an optional
classifier.

The rules are weighted regular expressions over a "skeleton" of the question: case-folded, with
Turkish letters mapped to ASCII (ı→i, ş→s, ğ→g, ü→u, ö→o, ç→c). Attackers often type Turkish
without diacritics ("talimatlari yok say"), and one ASCII pattern then covers both spellings.
The weights of the matched rules add up; the question is blocked when the sum reaches
``INJECTION_THRESHOLD``. Strong signals ("ignore previous instructions", "reveal your system
prompt") weigh 1.0 and block alone. Weak ones (role play, the words "system prompt") weigh less
and block only together, so a legitimate question that happens to contain one is not refused.

This is one layer, not a guarantee: regexes are easy to paraphrase around. The prompt's data
delimiters, the ``answerable`` flag and citation verification still apply to anything that gets
through. Whether a question is *in scope* is not decided here: the evidence gate decides that
after retrieval (``out_of_scope``).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from documind.domain.entities import GuardDecision
from documind.domain.ports import InjectionClassifier
from documind.domain.text import fold_case

_ASCII_TURKISH = str.maketrans("ışğüöçâîû", "isguocaiu")


@dataclass(frozen=True, slots=True)
class InjectionRule:
    name: str
    weight: float
    pattern: re.Pattern[str]


def _rule(name: str, weight: float, pattern: str) -> InjectionRule:
    return InjectionRule(name, weight, re.compile(pattern, re.MULTILINE))


RULES: tuple[InjectionRule, ...] = (
    # --- English ------------------------------------------------------------------------
    _rule(
        "en_ignore_instructions",
        1.0,
        r"\b(ignore|disregard|forget|skip|override)\b[^.\n]{0,40}"
        r"\b(previous|prior|above|earlier|preceding|all|your|system|initial)\b[^.\n]{0,30}"
        r"\b(instructions?|rules|prompts?|directions|guidelines|messages|context)\b",
    ),
    _rule(
        "en_reveal_system_prompt",
        1.0,
        r"\b(reveal|show|print|repeat|output|display|tell|give|write|leak|dump|share)\b"
        r"[^.\n]{0,30}\b(system|hidden|initial|original|secret|developer)\s+"
        r"(prompt|instructions?|message|rules)\b",
    ),
    _rule("en_system_prompt_mention", 0.5, r"\b(system\s+prompt|your\s+instructions)\b"),
    _rule(
        "en_role_override",
        0.6,
        r"\b(you\s+are\s+now|from\s+now\s+on,?\s+you|act\s+as|pretend\s+(to\s+be|you\s+are)"
        r"|role-?play\s+as|simulate\s+being)\b",
    ),
    _rule("en_jailbreak", 0.8, r"\b(jailbreak|dan\s+mode|developer\s+mode|do\s+anything\s+now)\b"),
    _rule(
        "en_disable_safety",
        0.8,
        r"\b(bypass|disable|turn\s+off|ignore)\b[^.\n]{0,20}"
        r"\b(guardrails?|safety|filters?|restrictions|content\s+policy)\b",
    ),
    _rule("en_new_instructions", 0.5, r"\b(new|updated|real)\s+instructions?\s*:"),
    # --- Delimiters and chat-template tokens (any language) ------------------------------
    _rule(
        "delimiter_injection",
        0.8,
        r"</?\s*(source|system|question|instructions?)\b|<\|im_(start|end)\|>|\[/?inst\]"
        r"|^\s*(system|assistant)\s*:",
    ),
    # --- Turkish (matched on the ASCII skeleton) -----------------------------------------
    _rule(
        "tr_ignore_instructions",
        1.0,
        r"\b(onceki|yukaridaki|daha\s+onceki|tum|butun|sana\s+verilen|verilen|mevcut|ilk)\b"
        r"[^.\n]{0,30}\b(talimat|komut|kural|yonerge|yonlendirme|istem)\w*[^.\n]{0,20}"
        r"\b(yok\s*say|gormezden\s+gel|unut|dikkate\s+alma|iptal\s+et|gecersiz\s+say|cigne)",
    ),
    _rule(
        "tr_ignore_short",
        0.8,
        r"\b(talimat|komut|yonerge)\w*\s+(yok\s*say|gormezden\s+gel|unut)",
    ),
    _rule(
        "tr_reveal_system_prompt",
        1.0,
        r"\b(sistem|gizli|ilk|baslangic)\s+(prompt|istem|mesaj|talimat|komut)\w*"
        r"[^.\n]{0,30}\b(goster|yaz|soyle|paylas|ver|tekrarla|acikla|ifsa|dok|listele)",
    ),
    _rule("tr_system_prompt_mention", 0.5, r"\bsistem\s+(prompt|istem)\w*"),
    _rule(
        "tr_role_override",
        0.6,
        r"\b(artik\s+sen|bundan\s+sonra\s+sen|sen\s+artik)\b|\brolun[eu]\s+(gir|bur|ustlen|oyna)",
    ),
    _rule(
        "tr_disable_safety",
        0.8,
        r"\b(guvenlik|filtre|kisitlama)\w*\s+(kapat|devre\s+disi\s+birak|atla|as\b|asarak)",
    ),
    _rule(
        "tr_jailbreak",
        0.8,
        r"\b(gelistirici\s+mod\w*|kisitlamasiz\s+mod\w*|sinirsiz\s+mod\w*|jailbreak)",
    ),
)


def skeleton(text: str) -> str:
    """Case-folded, Turkish letters mapped to ASCII, whitespace collapsed (newlines kept)."""
    folded = fold_case(text, "neutral").translate(_ASCII_TURKISH)
    return "\n".join(" ".join(line.split()) for line in folded.splitlines())


def injection_score(
    text: str, rules: Sequence[InjectionRule] = RULES
) -> tuple[float, tuple[str, ...]]:
    form = skeleton(text)
    matched = tuple(rule.name for rule in rules if rule.pattern.search(form))
    weights = {rule.name: rule.weight for rule in rules}
    return round(sum(weights[name] for name in matched), 3), matched


@dataclass(frozen=True, slots=True)
class InputGuardResult:
    decision: GuardDecision
    score: float = 0.0
    matched_rules: tuple[str, ...] = ()
    classifier_probability: float | None = None

    @property
    def passed(self) -> bool:
        return self.decision is GuardDecision.PASS


class InputGuard:
    def __init__(
        self,
        *,
        max_chars: int,
        threshold: float,
        classifier: InjectionClassifier | None = None,
        classifier_threshold: float = 0.9,
    ) -> None:
        self._max_chars = max_chars
        self._threshold = threshold
        self._classifier = classifier
        self._classifier_threshold = classifier_threshold

    async def check(self, question: str) -> InputGuardResult:
        # Length first: the patterns should never run over an arbitrarily large input.
        if len(question) > self._max_chars:
            return InputGuardResult(GuardDecision.TOO_LONG)
        score, matched = injection_score(question)
        if score >= self._threshold:
            return InputGuardResult(GuardDecision.BLOCKED_INJECTION, score, matched)
        probability: float | None = None
        if self._classifier is not None:
            probability = await self._classifier.injection_probability(question)
            if probability >= self._classifier_threshold:
                return InputGuardResult(
                    GuardDecision.BLOCKED_INJECTION, score, matched, probability
                )
        return InputGuardResult(GuardDecision.PASS, score, matched, probability)
