from tutor.practice import is_attempt, normalize, score_attempt


def test_normalize_drops_accents_and_spanish_punctuation():
    assert normalize("¿Dónde está la estación?") == "donde esta la estacion"


def test_clear_attempt():
    r = score_attempt("¿Dónde está la estación?", "donde esta la estacion", target_language="es")
    assert r.verdict == "clear"
    assert r.missed_words == []


def test_word_came_out_in_english():
    r = score_attempt(
        "¿Dónde está la estación?",
        "Donde esta la station?",
        detected_language="en",
        target_language="es",
    )
    assert r.verdict in ("close", "not yet")
    assert r.missed_words == ["estacion"]
    assert r.heard_instead == ["station"]
    assert r.language_mismatch
    assert "station" in r.as_note()


def test_empty_attempt():
    r = score_attempt("gracias", "")
    assert r.verdict == "not yet"
    assert r.score == 0


def test_is_attempt_rejects_side_questions():
    assert not is_attempt("cuanto cuesta", "Can we switch to French?")
    assert not is_attempt("cuanto cuesta", "Wait, can we, can we, um, does, um, slower?")
    assert not is_attempt("cuanto cuesta", "Okay, thanks.")
    assert not is_attempt(
        "donde esta el tren",
        "How do I say where? How do I ask for where's the bathroom?",
    )


def test_is_attempt_accepts_near_misses():
    assert is_attempt("cuanto cuesta", "Cuando te cuesta.")
    assert is_attempt("cuanto cuesta", "Intención está.")
    assert is_attempt("donde esta el baño", "¿Dónde está el baño?")
