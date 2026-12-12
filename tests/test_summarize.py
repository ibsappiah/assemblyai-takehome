from scripts.summarize_metrics import percentile, summarize, voice_to_voice


def _records():
    return [
        {"type": "message", "role": "user", "language": "en",
         "metrics": {"stopped_speaking_at": 10.0, "end_of_turn_delay": 0.2, "transcription_delay": 0.1}},
        {"type": "message", "role": "assistant", "interrupted": False,
         "metrics": {"started_speaking_at": 10.9, "llm_node_ttft": 0.4, "tts_node_ttfb": 0.15}},
        {"type": "message", "role": "user", "language": "es",
         "metrics": {"stopped_speaking_at": 20.0, "end_of_turn_delay": 0.3}},
        {"type": "message", "role": "assistant", "interrupted": True,
         "metrics": {"started_speaking_at": 21.1}},
        {"type": "practice_result", "score": 80.0, "verdict": "close",
         "detected_language": "en", "target_language": "es"},
        {"type": "practice_skipped", "target": "hola", "heard": "Can we switch?"},
    ]


def test_percentile():
    assert percentile([1, 2, 3, 4], 50) == 2.5


def test_voice_to_voice():
    assert [round(v, 2) for v in voice_to_voice(_records())] == [0.9, 1.1]


def test_summarize():
    s = summarize(_records())
    assert s["user_turns"] == 2 and s["agent_turns"] == 2
    assert s["interrupted_agent_turns"] == 1
    assert s["user_languages"] == {"en": 1, "es": 1}
    assert s["latency"]["voice_to_voice"]["n"] == 2
    assert s["practice_language_mismatches"] == 1
    assert s["practice_attempts"] == 1
    assert s["practice_skipped"] == 1
    assert s["practice_verdicts"] == {"close": 1}
    assert s["practice_mean_score"] == 80.0
