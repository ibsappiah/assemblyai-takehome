"""Run a folder of labeled clips through AssemblyAI streaming STT and score the results.

This is the harness for the customer's technical evaluation: the same clips, the same
metrics, run against each provider. Only the AssemblyAI adapter is written here; the
current provider's adapter plugs into `TRANSCRIBERS` with the same signature.

Manifest CSV columns:
    path                 WAV file, 16 kHz, mono, 16-bit PCM
    reference            what was actually said
    expected_languages   languages that may appear, joined by |, e.g. en|es
    category             free label, e.g. code_switch, learner_attempt, hesitant
    expected_turns       optional: how many turns the clip should produce (1 for one attempt)

Convert other audio with:  ffmpeg -i in.m4a -ar 16000 -ac 1 -sample_fmt s16 out.wav

Usage:
    python -m eval.stt_eval eval/manifest.csv --language-codes en,es --out eval/results.csv
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import statistics
import time
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import urlencode

from dotenv import load_dotenv

from tutor.practice import normalize

STREAMING_URL = "wss://streaming.assemblyai.com/v3/ws"
SAMPLE_RATE = 16000
CHUNK_MS = 50
TRAILING_SILENCE_S = 2.5


@dataclass
class Clip:
    path: str
    reference: str
    expected_languages: list[str]
    category: str = ""
    expected_turns: int | None = None


@dataclass
class ClipResult:
    path: str
    category: str
    reference: str
    hypothesis: str
    wer: float
    turns: int
    expected_turns: int | None
    extra_turns: int
    languages: list[str] = field(default_factory=list)
    wrong_language: bool = False
    final_latency_ms: float | None = None
    error: str = ""


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Word-level edit distance over the reference length, after normalization."""
    ref, hyp = normalize(reference).split(), normalize(hypothesis).split()
    if not ref:
        return 0.0 if not hyp else 1.0
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1] / len(ref)


def read_manifest(path: Path) -> list[Clip]:
    clips = []
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            audio = Path(row["path"])
            if not audio.is_absolute():
                audio = (path.parent / audio).resolve()
            turns = (row.get("expected_turns") or "").strip()
            clips.append(
                Clip(
                    path=str(audio),
                    reference=row["reference"],
                    expected_languages=[
                        c.strip() for c in (row.get("expected_languages") or "").split("|") if c.strip()
                    ],
                    category=row.get("category", ""),
                    expected_turns=int(turns) if turns else None,
                )
            )
    return clips


def read_pcm(path: str) -> bytes:
    with wave.open(path, "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (SAMPLE_RATE, 1, 2):
            raise ValueError(
                f"{path} must be 16 kHz mono 16-bit PCM; convert it with ffmpeg (see the docstring)"
            )
        return w.readframes(w.getnframes())


def score_clip(clip: Clip, finals: list[dict], latency_ms: float | None, error: str = "") -> ClipResult:
    hypothesis = " ".join(t.get("transcript", "") for t in finals).strip()
    languages = [t.get("language_code") for t in finals if t.get("language_code")]
    wrong = bool(
        clip.expected_languages
        and any(lang.split("-")[0] not in clip.expected_languages for lang in languages)
    )
    extra = max(0, len(finals) - clip.expected_turns) if clip.expected_turns else 0
    return ClipResult(
        path=clip.path,
        category=clip.category,
        reference=clip.reference,
        hypothesis=hypothesis,
        wer=round(word_error_rate(clip.reference, hypothesis), 4),
        turns=len(finals),
        expected_turns=clip.expected_turns,
        extra_turns=extra,
        languages=languages,
        wrong_language=wrong,
        final_latency_ms=latency_ms,
        error=error,
    )


async def transcribe_assemblyai(clip: Clip, args: argparse.Namespace) -> ClipResult:
    import aiohttp

    params: dict[str, str | int] = {
        "sample_rate": SAMPLE_RATE,
        "encoding": "pcm_s16le",
        "speech_model": args.model,
        "language_detection": "true",
    }
    if args.language_codes:
        params["language_codes"] = json.dumps(args.language_codes)
    if args.keyterms:
        params["keyterms_prompt"] = json.dumps(args.keyterms)
    if args.max_turn_silence:
        params["max_turn_silence"] = args.max_turn_silence
    if args.min_turn_silence:
        params["min_turn_silence"] = args.min_turn_silence

    pcm = read_pcm(clip.path)
    chunk = SAMPLE_RATE * 2 * CHUNK_MS // 1000
    finals: list[dict] = []
    speech_end: float | None = None
    last_final_at: float | None = None

    headers = {"Authorization": os.environ["ASSEMBLYAI_API_KEY"]}
    url = f"{STREAMING_URL}?{urlencode(params)}"
    async with aiohttp.ClientSession() as http, http.ws_connect(url, headers=headers) as ws:

        async def send_audio() -> None:
            nonlocal speech_end
            silence = b"\x00" * chunk
            for i in range(0, len(pcm), chunk):
                await ws.send_bytes(pcm[i : i + chunk])
                await asyncio.sleep(CHUNK_MS / 1000)  # real time, so turn detection behaves
            speech_end = time.monotonic()
            for _ in range(int(TRAILING_SILENCE_S * 1000 / CHUNK_MS)):
                await ws.send_bytes(silence)
                await asyncio.sleep(CHUNK_MS / 1000)
            await ws.send_str(json.dumps({"type": "Terminate"}))

        sender = asyncio.create_task(send_audio())
        try:
            async for msg in ws:
                if msg.type != aiohttp.WSMsgType.TEXT:
                    if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                        break
                    continue
                data = json.loads(msg.data)
                if data.get("type") == "Turn" and data.get("end_of_turn"):
                    finals.append(data)
                    last_final_at = time.monotonic()
                elif data.get("type") == "Termination":
                    break
                elif data.get("type") == "Error" or "error" in data:
                    return score_clip(clip, finals, None, error=json.dumps(data)[:300])
        finally:
            sender.cancel()

    latency = None
    if speech_end and last_final_at and last_final_at >= speech_end:
        latency = round((last_final_at - speech_end) * 1000)
    return score_clip(clip, finals, latency)


TRANSCRIBERS = {"assemblyai": transcribe_assemblyai}


def report(results: list[ClipResult]) -> None:
    ok = [r for r in results if not r.error]
    print(f"\nClips: {len(results)}  errors: {len(results) - len(ok)}")
    by_cat: dict[str, list[ClipResult]] = {}
    for r in ok:
        by_cat.setdefault(r.category or "all", []).append(r)
    for cat, rows in sorted(by_cat.items()):
        lat = [r.final_latency_ms for r in rows if r.final_latency_ms is not None]
        print(
            f"  {cat:<18} n={len(rows):<4} mean WER {statistics.mean(r.wer for r in rows):.3f}"
            f"   wrong-language {sum(r.wrong_language for r in rows)}"
            f"   extra turns {sum(r.extra_turns for r in rows)}"
            + (f"   final latency p50 {statistics.median(lat):.0f} ms" if lat else "")
        )


async def run(args: argparse.Namespace) -> list[ClipResult]:
    transcribe = TRANSCRIBERS[args.provider]
    results = []
    for clip in read_manifest(Path(args.manifest)):
        try:
            result = await transcribe(clip, args)
        except Exception as exc:  # noqa: BLE001  (keep going, record the failure)
            result = score_clip(clip, [], None, error=f"{type(exc).__name__}: {exc}")
        print(f"{Path(clip.path).name}: WER {result.wer:.3f}  heard: {result.hypothesis!r} {result.error}")
        results.append(result)
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("manifest")
    p.add_argument("--provider", default="assemblyai", choices=sorted(TRANSCRIBERS))
    p.add_argument("--model", default="assemblyai-stt-3-7-realtime-agent")
    p.add_argument("--language-codes", type=lambda s: [c for c in s.split(",") if c], default=[])
    p.add_argument("--keyterms", type=lambda s: [c for c in s.split(",") if c], default=[])
    p.add_argument("--max-turn-silence", type=int, default=0)
    p.add_argument("--min-turn-silence", type=int, default=0)
    p.add_argument("--out", default="eval/results.csv")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = parse_args(argv)
    if args.provider == "assemblyai" and not os.environ.get("ASSEMBLYAI_API_KEY"):
        print("ASSEMBLYAI_API_KEY is not set. Add it to your local .env.")
        return 1
    results = asyncio.run(run(args))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(results[0]).keys()) if results else ["path"])
        writer.writeheader()
        for r in results:
            row = asdict(r)
            row["languages"] = "|".join(r.languages)
            writer.writerow(row)
    report(results)
    print(f"\nPer-clip results: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
