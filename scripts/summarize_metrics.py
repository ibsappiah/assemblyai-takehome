"""Summarize turn logs written by agent.py.

Usage:
    python -m scripts.summarize_metrics                # newest log in logs/
    python -m scripts.summarize_metrics logs/*.jsonl   # several sessions together
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

USER_FIELDS = ("transcription_delay", "end_of_turn_delay")
AGENT_FIELDS = ("llm_node_ttft", "tts_node_ttfb")


def load_records(paths: list[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    k = (len(ordered) - 1) * pct / 100
    lo, hi = int(k), min(int(k) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def voice_to_voice(messages: list[dict[str, Any]]) -> list[float]:
    """Seconds from the user stopping speaking to the agent starting to speak."""
    out: list[float] = []
    last_user_stop: float | None = None
    for msg in messages:
        metrics = msg.get("metrics") or {}
        if msg.get("role") == "user":
            last_user_stop = metrics.get("stopped_speaking_at")
        elif msg.get("role") == "assistant" and last_user_stop is not None:
            start = metrics.get("started_speaking_at")
            if start is not None and start >= last_user_stop:
                out.append(start - last_user_stop)
            last_user_stop = None
    return out


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    messages = [r for r in records if r.get("type") == "message"]
    users = [m for m in messages if m.get("role") == "user"]
    agents = [m for m in messages if m.get("role") == "assistant"]

    latency: dict[str, dict[str, float]] = {}

    def add(name: str, values: list[float]) -> None:
        if values:
            latency[name] = {
                "n": len(values),
                "p50_ms": round(percentile(values, 50) * 1000),
                "p95_ms": round(percentile(values, 95) * 1000),
            }

    for field in USER_FIELDS:
        add(field, [m["metrics"][field] for m in users if field in (m.get("metrics") or {})])
    for field in AGENT_FIELDS:
        add(field, [m["metrics"][field] for m in agents if field in (m.get("metrics") or {})])
    add("voice_to_voice", voice_to_voice(messages))

    practice = [r for r in records if r.get("type") == "practice_result"]
    skipped = [r for r in records if r.get("type") == "practice_skipped"]
    lang_mismatch = sum(
        1
        for p in practice
        if p.get("detected_language")
        and p.get("target_language")
        and p["detected_language"].split("-")[0] != p["target_language"]
    )
    return {
        "user_turns": len(users),
        "agent_turns": len(agents),
        "interrupted_agent_turns": sum(1 for m in agents if m.get("interrupted")),
        "user_languages": dict(Counter(m.get("language") or "unknown" for m in users)),
        "latency": latency,
        "practice_attempts": len(practice),
        "practice_skipped": len(skipped),
        "practice_verdicts": dict(Counter(p.get("verdict") for p in practice)),
        "practice_mean_score": round(statistics.mean(p["score"] for p in practice), 1)
        if practice
        else None,
        "practice_language_mismatches": lang_mismatch,
    }


def print_summary(summary: dict[str, Any]) -> None:
    print(f"User turns: {summary['user_turns']}   Agent turns: {summary['agent_turns']}")
    print(f"Agent turns interrupted by the user: {summary['interrupted_agent_turns']}")
    print(f"Languages detected on user turns: {summary['user_languages']}")
    print("\nLatency (ms)")
    for name, row in summary["latency"].items():
        print(f"  {name:<22} p50 {row['p50_ms']:>6}   p95 {row['p95_ms']:>6}   n={row['n']}")
    print(f"\nPractice attempts: {summary['practice_attempts']}  verdicts: {summary['practice_verdicts']}")
    print(f"Practice turns skipped (not an attempt): {summary['practice_skipped']}")
    print(f"Mean match score: {summary['practice_mean_score']}")
    print(f"Attempts transcribed as a language other than the target: {summary['practice_language_mismatches']}")


def main(argv: list[str]) -> int:
    paths = [Path(a) for a in argv]
    if not paths:
        logs = sorted(Path("logs").glob("*.jsonl"))
        if not logs:
            print("No logs found in logs/. Run the agent first.")
            return 1
        paths = [logs[-1]]
    print("Reading: " + ", ".join(str(p) for p in paths) + "\n")
    print_summary(summarize(load_records(paths)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
