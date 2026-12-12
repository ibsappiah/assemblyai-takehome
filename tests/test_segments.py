import asyncio

from tutor.segments import (
    CallDirective,
    Segment,
    filter_call_tags,
    parse_call_tags,
    split_segments,
    strip_tags,
    strip_tags_stream,
)


async def _agen(chunks):
    for c in chunks:
        yield c


def _split(chunks):
    async def run():
        return [s async for s in split_segments(_agen(chunks))]

    return asyncio.run(run())


def _strip(chunks):
    async def run():
        return "".join([c async for c in strip_tags_stream(_agen(chunks))])

    return asyncio.run(run())


def test_simple_reply():
    assert _split(["In Spanish you say <t>buenos días</t>. Try it!"]) == [
        Segment(False, "In Spanish you say"),
        Segment(True, "buenos días"),
        Segment(False, "Try it!"),
    ]


def test_tags_split_across_chunks():
    chunks = ["You say <", "t>dón", "de está</", "t>. Now you."]
    assert _split(chunks) == [
        Segment(False, "You say"),
        Segment(True, "dónde está"),
        Segment(False, "Now you."),
    ]


def test_base_text_released_at_sentence_end_before_stream_ends():
    async def run():
        out = []

        async def gen():
            yield "Great job. "
            # by now the first sentence should already be released
            assert out == [Segment(False, "Great job.")]
            yield "Next one."

        async for s in split_segments(gen()):
            out.append(s)
        return out

    assert asyncio.run(run()) == [Segment(False, "Great job."), Segment(False, "Next one.")]


def test_unclosed_target_flushes_as_target():
    assert _split(["Say <t>gracias"]) == [Segment(False, "Say"), Segment(True, "gracias")]


def test_no_tags():
    assert _split(["Hello there. How are you?"]) == [
        Segment(False, "Hello there."),
        Segment(False, "How are you?"),
    ]


def test_strip_tags():
    assert strip_tags("Say <t>hola</t> now") == "Say hola now"
    assert _strip(["Say <", "t>ho", "la</", "t> now"]) == "Say hola now"


def test_parse_call_tags():
    text = 'Tip.\n\n<call:start_practice phrase="hola"/> Now you try!'
    assert parse_call_tags(text) == [CallDirective("start_practice", {"phrase": "hola"})]


def test_parse_call_tags_brace_form():
    # gemma-4-31b sometimes emits this instead of self-closing attr tags
    text = (
        'In French you say Où sont les toilettes.\n\n'
        '<call:start_practice{phrase: "Où sont les toilettes"}>\n'
        "Now you try."
    )
    assert parse_call_tags(text) == [
        CallDirective("start_practice", {"phrase": "Où sont les toilettes"})
    ]


def test_call_tag_stripped_from_tts_segments():
    text = 'The h is silent.\n\n<call:start_practice phrase="hola"/> Now you try!'
    assert _split([text]) == [
        Segment(False, "The h is silent."),
        Segment(False, "Now you try!"),
    ]


def test_brace_call_tag_stripped_from_tts_segments():
    text = (
        'For the sound of les, keep your tongue flat.\n\n'
        '<call:start_practice{phrase: "Où sont les toilettes"}>\n'
        "Now you try. Please repeat Où sont les toilettes."
    )
    # One chunk: sentence splitter releases through the last mid-buffer boundary,
    # so the tip and "Now you try." land in one segment. The call tag must be gone.
    assert _split([text]) == [
        Segment(False, "For the sound of les, keep your tongue flat. Now you try."),
        Segment(False, "Please repeat Où sont les toilettes."),
    ]


def test_call_tag_alone_yields_no_segment():
    assert _split(['<call:start_practice phrase="hola"/>']) == []
    assert _split(['<call:start_practice{phrase: "hola"}>']) == []


def test_filter_call_tags_invokes_callback_across_chunks():
    seen = []

    async def run():
        chunks = ['Say it. <call:start_pract', 'ice phrase="buenos días"/> Go.']
        out = []
        async for piece in filter_call_tags(_agen(chunks), on_call=lambda n, a: seen.append((n, a))):
            out.append(piece)
        return "".join(out)

    assert asyncio.run(run()) == "Say it.  Go."
    assert seen == [("start_practice", {"phrase": "buenos días"})]


def test_filter_call_tags_brace_form_across_chunks():
    seen = []

    async def run():
        chunks = [
            "Now you try. <call:start_practice{",
            'phrase: "Où sont les toilettes"}>',
            " Please repeat.",
        ]
        out = []
        async for piece in filter_call_tags(_agen(chunks), on_call=lambda n, a: seen.append((n, a))):
            out.append(piece)
        return "".join(out)

    assert asyncio.run(run()) == "Now you try.  Please repeat."
    assert seen == [("start_practice", {"phrase": "Où sont les toilettes"})]


def test_strip_hides_call_tags():
    assert strip_tags('<call:start_practice phrase="hola"/> Now you try!') == " Now you try!"
    assert _strip(['<call:start_pract', 'ice phrase="hola"/> Try!']) == " Try!"
    assert (
        strip_tags('<call:start_practice{phrase: "Où sont les toilettes"}> Now you try!')
        == " Now you try!"
    )
