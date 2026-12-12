"""Split the LLM's tagged reply into base-language and target-language segments.

The LLM wraps target-language text in <t>...</t>. AssemblyAI TTS takes the language as a
parameter (it does not detect it), so each segment is sent to a TTS voice in the right
language: English explanations sound English, and the phrase sounds native.

Some gateway models (notably gemma-4-31b) write tool invocations as text tags like
<call:start_practice phrase="hola"/> or <call:start_practice{phrase: "hola"}> instead of
using the tools API. Those must never reach TTS (empty/non-speech audio crashes the
session), and we recover the side effects by parsing them out of the stream.
"""

from __future__ import annotations

import re
from collections.abc import AsyncIterable, AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any

OPEN_TAG = "<t>"
CLOSE_TAG = "</t>"
_SENTENCE_END = re.compile(r"[.!?;:](?=\s)|\n")
_T_TAG = re.compile(r"</?t>")
# Tool tags some models invent instead of structured tool_calls. Gemma has used both
# <call:name phrase="x"/> and <call:name{phrase: "x"}> — accept either shape.
_CALL_TAG = re.compile(r"<call:([A-Za-z_][\w]*)\s*([^>]*)/?>", re.IGNORECASE)
_CALL_ATTR = re.compile(r'([A-Za-z_][\w]*)\s*[:=]\s*"([^"]*)"')
# Any leftover angle-bracket markup after <t> handling (never speakable).
_OTHER_TAG = re.compile(r"<[^>]+>")

OnCall = Callable[[str, dict[str, str]], Any]


@dataclass(frozen=True)
class Segment:
    target: bool  # True when this text is in the target language
    text: str


@dataclass(frozen=True)
class CallDirective:
    name: str
    args: dict[str, str]


def parse_call_tags(text: str) -> list[CallDirective]:
    """Pull invented <call:name .../> tool tags out of model text."""
    return [
        CallDirective(m.group(1), _attrs(m.group(2))) for m in _CALL_TAG.finditer(text)
    ]


def strip_call_tags(text: str) -> str:
    return _CALL_TAG.sub(" ", text)


def _attrs(raw: str) -> dict[str, str]:
    return {m.group(1): m.group(2) for m in _CALL_ATTR.finditer(raw)}


def _partial_markup_suffix(buf: str) -> int:
    """Length of a trailing unfinished tag (a '<' with no matching '>' yet).

    Holding only a short known prefix is not enough: once the model has emitted
    `<call:start_pract` the unfinished markup sits in the middle of the suffix and
    must stay buffered until `/>` arrives.
    """
    lt = buf.rfind("<")
    if lt < 0:
        return 0
    after = buf[lt:]
    if ">" in after:
        return 0
    return len(after)


def _clean(text: str) -> str:
    """Drop tags and extra spaces. Punctuation-only leftovers (". ") are not worth a TTS call."""
    text = _T_TAG.sub(" ", text)
    text = _CALL_TAG.sub(" ", text)
    text = _OTHER_TAG.sub(" ", text)
    text = " ".join(text.split())
    return text if any(ch.isalnum() for ch in text) else ""


async def filter_call_tags(
    chunks: AsyncIterable[str],
    on_call: OnCall | None = None,
) -> AsyncIterator[str]:
    """Remove <call:...> tags from a stream; optionally run a callback for each one."""
    buf = ""
    async for chunk in chunks:
        buf += chunk
        while True:
            match = _CALL_TAG.search(buf)
            if not match:
                break
            if on_call is not None:
                result = on_call(match.group(1), _attrs(match.group(2)))
                if isinstance(result, Awaitable):
                    await result
            before = buf[: match.start()]
            buf = buf[match.end() :]
            if before:
                yield before
        hold = _partial_markup_suffix(buf)
        if hold:
            ready, buf = buf[:-hold], buf[-hold:]
        else:
            ready, buf = buf, ""
        if ready:
            yield ready
    if buf:
        # Flush: strip any complete tags left; drop a dangling partial.
        for match in list(_CALL_TAG.finditer(buf)):
            if on_call is not None:
                result = on_call(match.group(1), _attrs(match.group(2)))
                if isinstance(result, Awaitable):
                    await result
        tail = _CALL_TAG.sub("", buf)
        hold = _partial_markup_suffix(tail)
        if hold:
            tail = tail[:-hold]
        if tail:
            yield tail


async def split_segments(chunks: AsyncIterable[str]) -> AsyncIterator[Segment]:
    """Stream segments out as soon as they are complete.

    Base-language text is released at sentence ends so speech can start before the LLM
    finishes. Target-language text is released when its closing tag arrives.
    """
    buf = ""
    in_target = False

    async for chunk in chunks:
        buf += chunk
        while True:
            if in_target:
                end = buf.find(CLOSE_TAG)
                if end < 0:
                    break
                text = _clean(buf[:end])
                if text:
                    yield Segment(True, text)
                buf = buf[end + len(CLOSE_TAG) :]
                in_target = False
                continue

            # Drop complete invented tool tags first. Their internal punctuation
            # (e.g. {phrase: "..."}) must not count as a sentence boundary.
            cleaned = _CALL_TAG.sub(" ", buf)
            if cleaned != buf:
                buf = cleaned
                continue

            start = buf.find(OPEN_TAG)
            if start >= 0:
                text = _clean(buf[:start])
                if text:
                    yield Segment(False, text)
                buf = buf[start + len(OPEN_TAG) :]
                in_target = True
                continue

            # No tag in sight: release whole sentences, keep anything that may be a tag.
            hold = _partial_markup_suffix(buf)
            searchable = buf[: len(buf) - hold] if hold else buf
            last_end = None
            for match in _SENTENCE_END.finditer(searchable):
                last_end = match.end()
            if last_end:
                text = _clean(buf[:last_end])
                if text:
                    yield Segment(False, text)
                buf = buf[last_end:]
            break

    text = _clean(buf)
    if text:
        yield Segment(in_target, text)


def strip_tags(text: str) -> str:
    """Remove language and invented call tags for display, keeping spacing natural."""
    text = _T_TAG.sub("", text)
    text = _CALL_TAG.sub("", text)
    return text


async def strip_tags_stream(chunks: AsyncIterable[str]) -> AsyncIterator[str]:
    """Remove tags from a text stream even when a tag is split across chunks."""
    pending = ""
    async for chunk in chunks:
        pending += chunk
        hold = _partial_markup_suffix(pending)
        ready, pending = (pending[:-hold], pending[-hold:]) if hold else (pending, "")
        ready = strip_tags(ready)
        if ready:
            yield ready
    if pending:
        # Drop a dangling partial tag; strip complete ones.
        hold = _partial_markup_suffix(pending)
        tail = strip_tags(pending[:-hold] if hold else pending)
        if tail:
            yield tail
