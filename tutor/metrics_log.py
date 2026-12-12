"""Append one JSON line per conversation turn, so latency and language can be measured."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class TurnLog:
    def __init__(self, log_dir: str, *, session_name: str | None = None) -> None:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        name = session_name or time.strftime("session-%Y%m%d-%H%M%S")
        self.path = Path(log_dir) / f"{name}.jsonl"

    def write(self, record: dict[str, Any]) -> None:
        record = {"ts": time.time(), **record}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    def message(
        self,
        *,
        role: str,
        text: str | None,
        interrupted: bool,
        metrics: dict[str, Any],
        language: str | None = None,
        target_language: str | None = None,
    ) -> None:
        self.write(
            {
                "type": "message",
                "role": role,
                "text": text,
                "interrupted": interrupted,
                "language": language,
                "target_language": target_language,
                "metrics": dict(metrics),
            }
        )
