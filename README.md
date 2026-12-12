# Language tutor voice agent on AssemblyAI

A reference voice agent for a language-learning product: the learner asks how to say
something in another language, the agent teaches the phrase, has them repeat it, and gives
feedback based on what it heard. Built entirely on AssemblyAI (speech-to-text, LLM Gateway,
text-to-speech) with LiveKit Agents handling turn-taking and interruptions.

Video walkthrough: https://drive.google.com/drive/folders/1pZ6RNtZ1_s8G6_eFn21sFAs6Qxjy0s1C?usp=sharing

## Quick start

Needs Python 3.10 or newer and a microphone. On macOS, allow your terminal to use the
microphone the first time it asks.

```bash
cd assemblyai-takehome
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then put your ASSEMBLYAI_API_KEY in .env
python agent.py console       # talk to it in the terminal
```

Teach a different language: `TARGET_LANG=fr python agent.py console` (es, fr, de, it or pt).
The agent can also switch mid-conversation if you ask it to ("let's do French now").

After a session, see latency and language stats:

```bash
python -m scripts.summarize_metrics
```

Run the unit tests (no API key needed): `python -m pytest -q`

## How it's built

```
mic ──► AssemblyAI streaming STT ──► LLM Gateway ──► AssemblyAI TTS ──► speaker
        assemblyai-stt-3-7-          (OpenAI-         English voice +
        realtime-agent               compatible)      target-language voice
              ▲                           │
              └── turn silence raised ◄───┘  start_practice tool
                  while the learner repeats
```

| File | What it does |
|---|---|
| `agent.py` | The LiveKit agent: wires STT, LLM and TTS, defines the tutor's tools and pipeline hooks, logs every turn. |
| `tutor/prompts.py` | Tutor instructions: teach one phrase, break it into syllables, ask for a repeat, tag target-language text. |
| `tutor/segments.py` | Splits the LLM's streamed reply into English and target-language segments so each is spoken by a voice in its own language. |
| `tutor/practice.py` | Compares the learner's attempt with the target phrase and writes a note the LLM uses for feedback. |
| `tutor/metrics_log.py` | Writes one JSON line per turn to `logs/`. |
| `scripts/summarize_metrics.py` | p50/p95 latency, detected languages, interruptions, practice results. |
| `eval/stt_eval.py` | Runs labeled clips through streaming STT and scores them; the harness for a customer evaluation (see EVAL.md). |

One AssemblyAI API key covers all three services.

## Key decisions

**Speech-to-text model.** `assemblyai-stt-3-7-realtime-agent`, AssemblyAI's model built for
voice agents: it decides end of turn itself and handles code-switching natively. For this
product code-switching is the core requirement: "how do you say *gare* in English?" puts two
languages in one sentence.

**Steering the language, and locking it during practice.** STT gets `language_codes=[en, <target>]`. During a practice turn, recognition is locked to the target language, because a short phrase inside an English conversation tended to be tagged and spelled as English. It switches back after the attempt, and the match score, not the language tag, decides the result. Trade-off: locking to the target language can bias a wrong word toward the target spelling, the same risk as keyterm boosting. A false-accept test (see EVAL.md) is how I'd measure it.

**More patience while the learner practices.** Normal conversation uses a 1,000 ms maximum
turn silence. When the agent asks the learner to repeat a phrase, the `start_practice` tool
raises it to 2,000 ms, then drops it back after the attempt. Learners pause mid-phrase;
cutting them off is the fastest way to make a tutor feel bad.

**Not boosting the practice phrase.** Keyterm prompting would make a poor attempt
transcribe as the correct phrase and hide the mistake the tutor is supposed to catch. So
the practice phrase is deliberately left out of `keyterms_prompt`. Keyterms are available
(`KEYTERMS` in `.env`) for things like proper nouns, where boosting helps.

**A voice per language.** AssemblyAI TTS speaks the language it is told to; it does not
detect it. The LLM wraps target-language text in `<t>…</t>`, and `tts_node` sends each
segment to the right voice, so explanations sound English and the phrase sounds native.
English segments are released at sentence ends so speech starts before the LLM finishes.
Trade-off: each segment is its own synthesis call, which adds a little latency between
segments.

**Honest feedback.** The practice check compares what the recognizer heard with the target
(accents and punctuation ignored, score capped by the share of words heard intact). It is an
intelligibility check, "would a listener understand you", not a phoneme-level pronunciation
score, and the tutor is told not to claim more than that.

**Not scoring non-attempts.** Early logs showed the agent scoring anything said after a phrase, like 'slower please', as a failed attempt. A turn that shares no words with the phrase and has low character similarity now counts as moving on; it is logged as practice_skipped and reported separately. Trade-off: a very poor attempt with no words in common gets no feedback; the tutor just moves on.

**LLM.** LLM Gateway, set to `gemma-4-31b` with `LLM_MODEL`. The code default is
`claude-haiku-4-5-20251001`, but this account cannot call that model (the gateway returns
"Your account does not have access to this LLM Gateway model" for Claude, GPT, and Gemini).
`gemma-4-31b` is a model the key can actually use; `qwen3.5-4b-32k-fast` is the other one
that accepted a request. Replies are kept to two or three sentences because long spoken turns
make practice feel slow.

## Measured results

Measured with gemma-4-31b on LLM Gateway.

| Metric | p50 | p95 | n |
|---|---|---|---|
| Transcription delay | 211 | 1497 | 14 |
| End of turn delay | 501 | 1498 | 14 |
| LLM time to first token | 684 | 1851 | 14 |
| TTS time to first audio | 63 | 115 | 14 |
| Voice to voice | 1475 | 2867 | 14 |

Practice: 3 attempts, all clear; 2 turns that weren't attempts were skipped.

Caught mistakes (earlier sessions):
- "La cuenta, por favor" heard as "La punch at forward": not yet, 25. Retry: clear, 100.
- "Cuánto cuesta" across three tries: 0, 50, then 79 (close).

These ran with the lock on: "La punch at forward" shows a wrong attempt was not forced into Spanish spelling, which partly answers the locking trade-off.

Small sample: 14 turns and 3 attempts in the final run. The measured p95 was 2,867 ms. I'd propose p95 voice-to-voice under 3 seconds as a starting target to agree with the customer, and the margin is thin.

## Configuration

All settings live in `.env` (see `.env.example`): target language, model names, voices,
turn silence values and keyterms.

## Limitations and next steps

- Pronunciation scoring at the phoneme level, which STT alone cannot give.
- Pipelining TTS segments so the next one synthesizes while the current one plays.
- A web client (LiveKit's Agents Playground works with `python agent.py dev`).
- Learner-specific turn silence, learned from how long each learner tends to pause.
- More languages: AssemblyAI streaming STT covers 32; check TTS coverage per language.

## Evaluation plan

See [EVAL.md](EVAL.md) for how this agent would be evaluated against the customer's current
provider.
