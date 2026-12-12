"""Language tutor voice agent on AssemblyAI.

Pipeline: microphone -> AssemblyAI streaming STT (assemblyai-stt-3-7-realtime-agent)
-> LLM Gateway (OpenAI-compatible) -> AssemblyAI TTS -> speaker, orchestrated by
LiveKit Agents (turn handling, barge-in).

Run locally:  python agent.py console
Pick a language: TARGET_LANG=fr python agent.py console
"""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterable

from dotenv import load_dotenv
from livekit import rtc
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    ModelSettings,
    RunContext,
    cli,
    function_tool,
    llm,
)
from livekit.plugins import assemblyai, openai, silero

from tutor.config import LLM_GATEWAY_URL, TutorConfig, language_name, load_config, normalize_lang
from tutor.metrics_log import TurnLog
from tutor.practice import is_attempt, score_attempt
from tutor.prompts import GREETING_INSTRUCTIONS, build_instructions
from tutor.segments import filter_call_tags, split_segments, strip_tags_stream

load_dotenv()
logger = logging.getLogger("language-tutor")


def build_stt(cfg: TutorConfig) -> assemblyai.STT:
    kwargs = {}
    if cfg.keyterms:
        kwargs["keyterms_prompt"] = cfg.keyterms
    return assemblyai.STT(
        model=cfg.stt_model,
        # Steer toward the two languages in play here; practice turns lock to the
        # target language only. The model still code-switches and reports
        # language_code per turn when both codes are set.
        language_codes=cfg.stt_language_codes,
        language_detection=True,
        min_turn_silence=cfg.min_turn_silence_ms,
        max_turn_silence=cfg.max_turn_silence_ms,
        **kwargs,
    )


def build_tts(cfg: TutorConfig, *, language: str, voice: str | None) -> assemblyai.TTS:
    kwargs = {"voice": voice} if voice else {}
    # AssemblyAI TTS does not detect language: it speaks the language it is given.
    return assemblyai.TTS(model=cfg.tts_model, language=language, **kwargs)


class Tutor(Agent):
    def __init__(
        self,
        cfg: TutorConfig,
        *,
        stt: assemblyai.STT,
        base_tts: assemblyai.TTS,
        target_tts: assemblyai.TTS,
        turn_log: TurnLog,
    ) -> None:
        super().__init__(instructions=build_instructions(cfg))
        self.cfg = cfg
        self._stt = stt
        self._base_tts = base_tts
        self._target_tts = target_tts
        self._turn_log = turn_log
        self.practice_phrase: str | None = None
        self.last_user_language: str | None = None

    # ---- tools the LLM can call -------------------------------------------------

    def _begin_practice(self, phrase: str) -> None:
        phrase = phrase.strip()
        if not phrase:
            return
        self.practice_phrase = phrase
        # Learners pause mid-attempt. Give them more silence before the turn ends.
        # Deliberately NOT adding the phrase to keyterms: boosting it would make a poor
        # attempt transcribe as correct and hide the mistake we want to catch.
        # Lock the recognizer to the target language for this one turn. With both
        # languages enabled, a short phrase inside an English conversation tends to be
        # tagged (and spelled) as English. Locked, the attempt is heard as the target.
        self._stt.update_options(
            max_turn_silence=self.cfg.practice_max_turn_silence_ms,
            language_codes=[self.cfg.target_lang],
        )
        self._turn_log.write({"type": "practice_start", "phrase": phrase, "stt_locked": True})

    async def _switch_target_language(self, language_code: str) -> str | None:
        try:
            code = normalize_lang(language_code)
        except ValueError as exc:
            return str(exc)
        self.cfg.target_lang = code
        self._stt.update_options(language_codes=self.cfg.stt_language_codes)
        self._target_tts.update_options(language=code, voice=None)
        await self.update_instructions(build_instructions(self.cfg))
        self._turn_log.write({"type": "language_switch", "target_language": code})
        return None

    async def _on_text_call(self, name: str, args: dict[str, str]) -> None:
        """Recover when the model writes a tool call as text instead of tool_calls."""
        key = name.lower()
        if key == "start_practice":
            self._begin_practice(args.get("phrase", ""))
        elif key == "set_target_language":
            code = args.get("language_code") or args.get("language") or ""
            if code:
                await self._switch_target_language(code)
        else:
            logger.warning("Ignoring unknown text tool tag: %s %s", name, args)

    @function_tool
    async def start_practice(self, context: RunContext, phrase: str) -> str:
        """Call this right before asking the learner to repeat a phrase.

        Args:
            phrase: The exact target-language phrase the learner should say, without tags.
        """
        self._begin_practice(phrase)
        return "Practice is ready. Now ask the learner to repeat the phrase."

    @function_tool
    async def set_target_language(self, context: RunContext, language_code: str) -> str:
        """Switch the language being taught.

        Args:
            language_code: Two-letter code of the new language, for example es, fr, de, it or pt.
        """
        err = await self._switch_target_language(language_code)
        if err:
            return err
        return (
            f"Switched to {language_name(self.cfg.target_lang)}. "
            f"Continue teaching in {language_name(self.cfg.target_lang)}."
        )

    # ---- pipeline hooks -----------------------------------------------------------

    async def on_user_turn_completed(
        self, turn_ctx: llm.ChatContext, new_message: llm.ChatMessage
    ) -> None:
        if not self.practice_phrase:
            return
        heard = new_message.text_content or ""
        target = self.practice_phrase
        if not is_attempt(target, heard):
            self.practice_phrase = None
            self._stt.update_options(
                max_turn_silence=self.cfg.max_turn_silence_ms,
                language_codes=self.cfg.stt_language_codes,
            )
            self._turn_log.write(
                {"type": "practice_skipped", "target": target, "heard": heard}
            )
            return
        # The recognizer was locked to the target language for this turn, so its
        # language tag says nothing about the attempt. The match score is the signal.
        result = score_attempt(
            target,
            heard,
            detected_language=None,
            target_language=self.cfg.target_lang,
        )
        self.practice_phrase = None
        self._stt.update_options(
            max_turn_silence=self.cfg.max_turn_silence_ms,
            language_codes=self.cfg.stt_language_codes,
        )
        turn_ctx.add_message(role="system", content=result.as_note())
        self._turn_log.write(
            {
                "type": "practice_result",
                "target": result.target,
                "heard": result.heard,
                "score": result.score,
                "verdict": result.verdict,
                "detected_language": result.detected_language,
                "target_language": result.target_language,
            }
        )

    async def tts_node(
        self, text: AsyncIterable[str], model_settings: ModelSettings
    ) -> AsyncIterable[rtc.AudioFrame]:
        """Speak each segment with a voice in its own language."""
        # Strip invented <call:...> tags (and apply their side effects) before TTS.
        speakable = filter_call_tags(text, on_call=self._on_text_call)
        async for segment in split_segments(speakable):
            if not segment.text.strip():
                continue
            tts = self._target_tts if segment.target else self._base_tts
            try:
                async with tts.synthesize(segment.text) as stream:
                    async for audio in stream:
                        yield audio.frame
            except Exception:
                # Empty/non-speech leftovers must not tear down the whole session.
                logger.exception("TTS failed for segment %r; skipping", segment.text)

    async def transcription_node(
        self, text: AsyncIterable[str], model_settings: ModelSettings
    ) -> AsyncIterable[str]:
        """Hide language tags and invented call tags from the on-screen transcript."""
        async for chunk in strip_tags_stream(filter_call_tags(text)):
            yield chunk


server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    cfg = load_config()
    if not os.environ.get("ASSEMBLYAI_API_KEY"):
        raise RuntimeError("ASSEMBLYAI_API_KEY is not set. Copy .env.example to .env and add it.")

    turn_log = TurnLog(cfg.log_dir)
    stt = build_stt(cfg)
    base_tts = build_tts(cfg, language=cfg.base_lang, voice=cfg.base_voice)
    target_tts = build_tts(cfg, language=cfg.target_lang, voice=cfg.target_voice)

    session = AgentSession(
        stt=stt,
        llm=openai.LLM(
            model=cfg.llm_model,
            base_url=LLM_GATEWAY_URL,
            api_key=os.environ["ASSEMBLYAI_API_KEY"],
        ),
        tts=base_tts,
        vad=silero.VAD.load(),
        # AssemblyAI's model decides end of turn; VAD is only used for barge-in.
        turn_handling={"turn_detection": "stt"},
    )
    tutor = Tutor(cfg, stt=stt, base_tts=base_tts, target_tts=target_tts, turn_log=turn_log)

    @session.on("user_input_transcribed")
    def _on_transcript(ev) -> None:
        if ev.is_final and ev.language:
            tutor.last_user_language = str(ev.language)

    @session.on("conversation_item_added")
    def _on_item(ev) -> None:
        item = ev.item
        if getattr(item, "type", None) != "message":
            return
        turn_log.message(
            role=item.role,
            text=item.text_content,
            interrupted=item.interrupted,
            metrics=item.metrics or {},
            language=tutor.last_user_language if item.role == "user" else None,
            target_language=cfg.target_lang,
        )

    logger.info("Logging turns to %s", turn_log.path)
    await session.start(agent=tutor, room=ctx.room)
    await session.generate_reply(
        instructions=GREETING_INSTRUCTIONS.format(target=cfg.target_name)
    )


if __name__ == "__main__":
    cli.run_app(server)
