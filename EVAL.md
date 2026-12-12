# Winning the technical evaluation

The customer runs a language-learning voice agent on another provider and is deciding
whether to switch. The goal is a fair, fast evaluation on their own audio, with success
criteria agreed before any testing starts.

## 1. Discovery

- What goes wrong today? For this product, the likely failures are foreign words written as
  English, learners cut off mid-attempt, and replies that arrive too slowly to feel like a
  conversation.
- Which languages, how many learner minutes a month, and what they pay per minute across
  STT, LLM and TTS.
- Who signs off on the decision, and what would make them say no.

## 2. Agree on success criteria first

Written thresholds the customer signs off on, for example: code-switched WER at or below
the incumbent's, premature cut-offs on hesitant learners cut by half, p95 voice-to-voice
latency under a target, cost per learner minute no higher than today. Measure the
incumbent's baseline on the same clips first. Plan a two-week proof of concept with
owners, exit criteria agreed in advance, and a decision date.

## 3. Test on their audio

200 to 500 anonymized clips from real sessions, with reference transcripts, in three groups:

| Group | What it tests |
|---|---|
| Code-switching | English speakers asking about foreign words and phrases |
| Learner attempts | Learners repeating target-language phrases, including poor attempts |
| Hesitant speech | Long pauses mid-phrase, restarts, accented speech |

## 4. Metrics

| Metric | Why it matters here |
|---|---|
| False-accept rate | How often a deliberately wrong attempt comes back as correct; the product's worst failure |
| WER on code-switched turns | The core of the product: two languages in one sentence |
| Target-phrase accuracy | Did the foreign words come out right, in the right language |
| Wrong-language rate | Foreign words transcribed as English break the lesson |
| Extra turns on hesitant clips | Each extra turn is a learner cut off mid-attempt |
| End-of-turn and voice-to-voice latency, p50 and p95 | Practice has to feel like a conversation |
| Native-speaker rating of the tutor's TTS per language | The tutor must model the phrase correctly |
| Cost per learner minute | STT, LLM and TTS together |

`eval/stt_eval.py` computes the STT metrics for a manifest of clips (WER, wrong-language
turns, extra turns, latency from end of speech to final transcript). `scripts/summarize_metrics.py`
gives the live agent's latency and practice results.

## 5. Run it side by side

Same clips, same LLM, same prompt, so only the speech layer changes. Run AssemblyAI twice:
at defaults, and tuned for this product (language steering, turn silence, keyterms where
they help). Tuning is part of what the Applied AI Engineer brings, and showing both keeps
the comparison honest.

AssemblyAI's published benchmarks (for example 6.67% WER on code-switched audio) are the
vendor's own numbers. They are a reason to run the test, not a substitute for it.

## 6. Low-risk migration

- The swap is small: LiveKit and Pipecat both have AssemblyAI plugins, and this repo is a
  working reference.
- Run shadow traffic on a slice of real sessions and compare the metrics above.
- Roll out by percentage, with the incumbent kept as a fallback until the numbers hold.
