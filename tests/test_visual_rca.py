"""Score visual grounding separately from exact text and routing."""

import pymupdf as pdf
import pytest

from aero.models import Chunk, Evidence, QueryResult
from evaluation.visual_fixtures import PROBES, build
from evaluation.visual_rca import grade, summarize


def result(text, refs=("a",), *, status="answered"):
    hits = [
        Evidence(
            chunk=Chunk(
                id=name,
                document_id=name,
                filename=name + ".pdf",
                version=1,
                page=1,
                asset_id=name + ".png" if name != "c" else None,
                text="Apples 42 27. Pears 9 6. Inspect or Wrap.",
            )
        )
        for name in "abc"
    ]
    return QueryResult(
        index_version=1,
        model="test",
        answer=text,
        status=status,
        citations=list(refs),
        evidence=hits,
    )


def test_ordered_exact_values_require_a_real_figure_citation():
    ok = grade(result("42,27. [a]"), "42, 27", ["a"])
    assert ok["selected"] and ok["exact"] and ok["cited"] and ok["passed"]
    for answer in ("27, 42 [a]", "42, 27 and 6 [a]", "142, 27 [a]", "42, 27"):
        bad = grade(result(answer), "42, 27", ["a"])
        assert bad["terms_visible"] and not bad["passed"]
    assert not grade(result("6 [a]", status="invalid"), "6", ["a"])["passed"]
    assert grade(result("“Inspect” [a] (a.pdf, p. 1)"), "Inspect", ["a"])["passed"]
    assert not grade(result("Inspect or Wrap [a]"), "Inspect", ["a"])["passed"]
    assert not grade(result("2 [a]"), "2", ["a"])["terms_visible"]


@pytest.mark.parametrize("refs", [(), ("b",), ("c",), ("a", "b")])
def test_missing_wrong_or_extra_source_fails(refs):
    r = result("6 " + " ".join(f"[{ref}]" for ref in refs), refs)
    outcome = grade(r, "6", ["a"])
    assert outcome["exact"] and not outcome["passed"]


def test_vision_must_receive_the_target_not_merely_retrieve_it():
    r = result("6 [a]")
    assert not grade(r, "6", ["a"], vision=True)["passed"]
    r.images_sent = 1
    assert grade(r, "6", ["a"], vision=True)["passed"]
    r.evidence.reverse()
    assert not grade(r, "6", ["a"], vision=True)["passed"]


def test_paired_pdfs_change_pixels_and_reference_but_preserve_text(tmp_path):
    for v in (0, 1):
        folder = tmp_path / str(v)
        folder.mkdir()
        build(folder, v)
    for probe in PROBES:
        images = []
        for v in (0, 1):
            with pdf.open(tmp_path / str(v) / probe.paper) as doc:
                page = doc[probe.page - 1]
                assert page.get_text().strip() == probe.caption
                (image,) = page.get_image_info(hashes=True)
                images.append(image["digest"])
        assert images[0] != images[1] and probe.answers[0] != probe.answers[1]


def test_one_correct_variant_cannot_pass_a_pair():
    probe = PROBES[0]
    rows = []
    for v in (0, 1):
        r = result("42, 27 [a]")
        rows.append(
            dict(
                variant=v,
                mode="E7",
                provider="local",
                kind=probe.kind,
                indexed=True,
                top5=True,
                result=r.model_dump(),
                **grade(r, probe.answers[v], ["a"]),
            )
        )
    report = summarize(rows)["E7"]
    assert report["passed"] == 1 and report["pairs_passed"] == 0
    rows[1]["passed"] = True
    assert summarize(rows)["E7"]["pairs_passed"] == 1
