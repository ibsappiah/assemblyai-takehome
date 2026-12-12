"""Runtime configuration, read from environment variables (see .env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

# Languages the demo is tested with. AssemblyAI's streaming STT covers 32 languages and
# its TTS covers more than these five, but these are the safest overlap of both.
LANGUAGE_NAMES: dict[str, str] = {
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
}

LLM_GATEWAY_URL = "https://llm-gateway.assemblyai.com/v1"


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default


def _list_env(name: str) -> list[str]:
    raw = os.environ.get(name, "")
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass
class TutorConfig:
    target_lang: str = "es"
    base_lang: str = "en"
    stt_model: str = "assemblyai-stt-3-7-realtime-agent"
    llm_model: str = "claude-haiku-4-5-20251001"
    tts_model: str = "assemblyai-tts-1-1"
    base_voice: str | None = None
    target_voice: str | None = None
    # Turn silence for normal conversation vs. while the learner is attempting a phrase.
    min_turn_silence_ms: int = 100
    max_turn_silence_ms: int = 1000
    practice_max_turn_silence_ms: int = 2000
    keyterms: list[str] = field(default_factory=list)
    log_dir: str = "logs"

    @property
    def target_name(self) -> str:
        return language_name(self.target_lang)

    @property
    def base_name(self) -> str:
        return language_name(self.base_lang)

    @property
    def stt_language_codes(self) -> list[str]:
        return [self.base_lang, self.target_lang]


def language_name(code: str) -> str:
    return LANGUAGE_NAMES.get(code.lower(), code)


def normalize_lang(code: str) -> str:
    code = code.strip().lower().replace("_", "-").split("-")[0]
    if code not in LANGUAGE_NAMES or code == "en":
        supported = ", ".join(c for c in LANGUAGE_NAMES if c != "en")
        raise ValueError(f"Unsupported target language {code!r}. Use one of: {supported}")
    return code


def load_config() -> TutorConfig:
    return TutorConfig(
        target_lang=normalize_lang(os.environ.get("TARGET_LANG", "es")),
        stt_model=os.environ.get("STT_MODEL", TutorConfig.stt_model),
        llm_model=os.environ.get("LLM_MODEL", TutorConfig.llm_model),
        tts_model=os.environ.get("TTS_MODEL", TutorConfig.tts_model),
        base_voice=os.environ.get("BASE_VOICE") or None,
        target_voice=os.environ.get("TARGET_VOICE") or None,
        min_turn_silence_ms=_int_env("MIN_TURN_SILENCE_MS", TutorConfig.min_turn_silence_ms),
        max_turn_silence_ms=_int_env("MAX_TURN_SILENCE_MS", TutorConfig.max_turn_silence_ms),
        practice_max_turn_silence_ms=_int_env(
            "PRACTICE_MAX_TURN_SILENCE_MS", TutorConfig.practice_max_turn_silence_ms
        ),
        keyterms=_list_env("KEYTERMS"),
        log_dir=os.environ.get("LOG_DIR", "logs"),
    )
