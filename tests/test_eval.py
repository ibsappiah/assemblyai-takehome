from eval.stt_eval import Clip, score_clip, word_error_rate


def test_wer():
    assert word_error_rate("dónde está la estación", "donde esta la station") == 0.25
    assert word_error_rate("hola", "hola") == 0.0


def test_score_clip_flags_wrong_language_and_extra_turns():
    clip = Clip(path="x.wav", reference="me gustaría un café", expected_languages=["es"], expected_turns=1)
    finals = [
        {"transcript": "me gustaría", "language_code": "es"},
        {"transcript": "un coffee", "language_code": "en"},
    ]
    r = score_clip(clip, finals, 300)
    assert r.extra_turns == 1
    assert r.wrong_language
    assert r.wer == 0.25
