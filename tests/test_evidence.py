"""Independent evidence checks for weak first-pass matches."""

from contextlib import closing

import pytest

from aero.lab import Lab
from aero.models import Chunk, Evidence, QueryConfig
from aero.workflow import assess, snippets


def hit(text, name="record", *, visual=False, source="ocr"):
    return Evidence(
        chunk=Chunk(
            id=name,
            document_id=name,
            filename=name,
            version=1,
            page=3,
            text=text,
            modality="image" if visual else "text",
            asset_id="view.png" if visual else None,
            metadata={"text_source": source} if visual else {},
        ),
        scores={"dense": 0.31},
    )


def test_paraphrase_keeps_only_the_supporting_sentence_and_its_provenance():
    question = "What keeps the library windows from fogging up?"
    sentence = "A coating prevents condensation on the library windows."
    evidence = hit(f"Renovation report. {sentence} The archive opens in May.")
    hits = [hit("The library windows face south.", "unrelated"), evidence]
    assert not assess(question, hits)[0]
    selected, reason = assess(question, hits, refine=True)
    assert "sentence" in reason
    assert len(selected) == 1 and selected[0].chunk.text == sentence
    assert selected[0].chunk.page == 3 and selected[0].chunk.id == evidence.chunk.id
    assert "archive" in evidence.chunk.text
    assert "unrelated" not in snippets(question, selected)
    assert not assess(question, hits + [hit(sentence, "duplicate")], refine=True)[0]


@pytest.mark.parametrize(
    ("question", "text"),
    [
        ("What keeps the library windows from fogging up?", "The library windows face south."),
        (
            "What keeps the library windows from fogging up?",
            "The library has a coating. Those windows face south.",
        ),
        (
            "What lowers noise from the workshop motor?",
            "Rubber mounts increase sound from the workshop motor.",
        ),
        ("What lowers noise from the workshop motor?", "The workshop motor does not dampen sound."),
        (
            "What lets visitors touch the display while it is closed?",
            "The transparent cover allows visitors to see the display without opening it.",
        ),
        ("What is the warranty fee for pump KP-53?", "The serial number of pump KP-53 is VX-25."),
        (
            "What lowers noise from the workshop motor XR-12?",
            "Rubber mounts dampen sound from the workshop motor.",
        ),
        ("Who designed the library windows?", "The library windows face south."),
    ],
)
def test_no_rescue_for_missing_or_contradictory_evidence(question, text):
    for score in (0.31, 0.85):
        candidate = hit(text)
        candidate.scores["dense"] = score
        assert not assess(question, [candidate], refine=True)[0]


def test_visual_requires_the_field_and_subject_in_one_recognized_image():
    question = "Which platform appears on the Northgate photo?"
    image = hit("Northgate station. Platform Violet.", visual=True)
    selected, reason = assess(question, [image], refine=True)
    assert selected == [image] and "visual" in reason
    for hits in (
        [hit("Northgate station.", visual=True), hit("Platform Violet.", visual=True)],
        [hit(image.chunk.text)],
        [hit(image.chunk.text, visual=True, source="filename")],
        [image, hit("Northgate platform blue.", "alt", visual=True)],
    ):
        assert not assess(question, hits, refine=True)[0]


def test_retry_cannot_reenable_unsupported_action(tmp_path):
    path = tmp_path / "service.txt"
    path.write_text("Rubber mounts increase sound from the workshop motor.")
    with closing(Lab(tmp_path / "test-db")) as lab:
        assert lab.ingest(path).stage == "ready"
        for mode in ("E7", "E8"):
            result = lab.query(
                QueryConfig(question="What lowers noise from the workshop motor?", mode=mode)
            )
            assert result.status == "abstained"
            assert [step["decision"] for step in result.attempts] == ["retry", "abstain"]
            assert not result.citations


def test_truncation_keeps_distinct_terms_within_the_top_paper():
    from aero.workflow import _complementary_text, context

    question = "What did the archive keep in folders for the coastal survey?"
    title = hit("Coastal survey in the archive. " * 20)
    repeated = hit("The coastal survey was updated. " * 20)
    detail = hit("The archive kept sketches in folders.")
    hits = [title, repeated, detail]
    selected = context(_complementary_text(question, hits), 700)
    assert selected[:2] == [title, detail]
    assert "sketches" in snippets(question, selected)
    detail.chunk.document_id = "other"
    assert _complementary_text(question, hits) == hits
    assert _complementary_text("Table 1. " + question, hits) == hits


def test_keep_nearby_settings_with_the_named_experiment():
    question = "Which learning rate and batch size did run PX-3 use?"
    first = "Run PX-3 used a learning rate of 0.4."
    next_setting = "The batch size was 12."
    evidence = hit(first + " Trials used default hardware. " + next_setting + " More notes." * 25)
    unrelated = hit("The batch size was 18.", "second")
    quote = snippets(question, [evidence, unrelated])
    assert first in quote and next_setting in quote and "18" not in quote
    for split in ("\n", " Another experiment PX-8 started. "):
        evidence.chunk.text = first + split + next_setting + " More notes." * 25
        assert next_setting not in snippets(question, [evidence])
