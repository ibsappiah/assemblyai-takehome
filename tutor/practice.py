"""Check a learner's attempt against the phrase they were asked to repeat.

This is an intelligibility check: it compares what the speech recognizer heard with the
target phrase. It is not a phoneme-level pronunciation score, and the README says so.
"""

from __future__ import annotations

import difflib
import re
import unicodedata
from dataclasses import dataclass, field

from rapidfuzz import fuzz

_PUNCT = re.compile(r"[^\w\s']", re.UNICODE)


def normalize(text: str) -> str:
    """Lowercase, drop accents and punctuation (including ¿ and ¡), collapse spaces.

    Accents are dropped because the transcript's accent marks reflect spelling, not
    how the learner sounded.
    """
    text = unicodedata.normalize("NFKD", text.casefold())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = _PUNCT.sub(" ", text)
    return " ".join(text.split())


@dataclass
class PracticeResult:
    target: str
    heard: str
    score: float
    verdict: str
    missed_words: list[str] = field(default_factory=list)
    heard_instead: list[str] = field(default_factory=list)
    detected_language: str | None = None
    target_language: str | None = None

    @property
    def language_mismatch(self) -> bool:
        # Live agent passes detected_language=None during locked practice turns;
        # this path is kept for the offline eval only.
        return bool(
            self.detected_language
            and self.target_language
            and self.detected_language.split("-")[0] != self.target_language
        )

    def as_note(self) -> str:
        parts = [
            f'PRACTICE RESULT. Target: "{self.target}". Recognizer heard: "{self.heard}".',
            f"Match {self.score:.0f}/100, verdict: {self.verdict}.",
        ]
        if self.missed_words:
            parts.append("Target words not heard: " + ", ".join(self.missed_words) + ".")
        if self.heard_instead:
            parts.append("Heard instead: " + ", ".join(self.heard_instead) + ".")
        if self.language_mismatch:
            parts.append(
                f"The recognizer classified this turn as {self.detected_language}, "
                f"not {self.target_language}, so it may have come out sounding like that language."
            )
        return " ".join(parts)


def verdict_for(score: float) -> str:
    if score >= 90:
        return "clear"
    if score >= 70:
        return "close"
    return "not yet"


def is_attempt(target: str, heard: str) -> bool:
    """True when the learner seems to be trying the practice phrase.

    A turn is not an attempt when none of the target's words appear in what was heard
    and character similarity on the normalized strings is below 50.
    """
    norm_target, norm_heard = normalize(target), normalize(heard)
    target_words = set(norm_target.split())
    heard_words = set(norm_heard.split())
    if target_words & heard_words:
        return True
    if not norm_target:
        return False
    return float(fuzz.ratio(norm_target, norm_heard)) >= 50


def score_attempt(
    target: str,
    heard: str,
    *,
    detected_language: str | None = None,
    target_language: str | None = None,
) -> PracticeResult:
    norm_target, norm_heard = normalize(target), normalize(heard)
    target_words, heard_words = norm_target.split(), norm_heard.split()
    missed: list[str] = []
    instead: list[str] = []
    matcher = difflib.SequenceMatcher(a=target_words, b=heard_words, autojunk=False)
    for op, a1, a2, b1, b2 in matcher.get_opcodes():
        if op in ("replace", "delete"):
            missed.extend(target_words[a1:a2])
        if op in ("replace", "insert"):
            instead.extend(heard_words[b1:b2])

    # Character similarity alone forgives a whole wrong word ("station" vs "estacion"
    # scores 93), so the score is capped by the share of target words heard intact.
    char_score = float(fuzz.ratio(norm_target, norm_heard)) if norm_target else 0.0
    word_score = 100.0 * (len(target_words) - len(missed)) / len(target_words) if target_words else 0.0
    score = min(char_score, word_score)

    return PracticeResult(
        target=target,
        heard=heard,
        score=score,
        verdict=verdict_for(score),
        missed_words=missed,
        heard_instead=instead,
        detected_language=detected_language,
        target_language=target_language,
    )
