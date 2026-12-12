"""Structured table regressions use generated documents, never private source material."""

from contextlib import closing

import pymupdf
import pytest

from aero.lab import Lab
from aero.models import Evidence, QueryConfig
from aero.parser import parse
from aero.tables import compare_counts, focus_rows


def report(path):
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((40, 50), "Outside the table, maple has 999 votes.")
        page.insert_text((40, 105), "Table 12. Votes by tree")
        for y in (112, 134, 218):
            page.draw_line((40, y), (540, y))
        for y, row in [
            (126, ["Group", "Count", "Descriptors", "Tree label"]),
            (150, ["G 10", "1,017", "oak (0.1), maple (0.2)", "pine"]),
            (167, ["G 1", "41", "oak (0.9)", "oak"]),
            (183, ["", "", "and maple (0.1)", ""]),
            (204, ["G 11", "53", "maple (1.0)", "maple"]),
        ]:
            for x, cell in zip((45, 115, 200, 415), row, strict=True):
                if cell:
                    page.insert_text((x, y), cell, fontsize=9)
        page.insert_text((40, 255), "The table above records votes.")
        doc.save(path)


def extract(tmp_path):
    path = tmp_path / "leaf.pdf"
    report(path)
    chunks, *_ = parse(path, "fixture", 1, tmp_path, lambda *_: None)
    return [c for c in chunks if c.metadata.get("table_number") == "12"]


def test_native_header_wrap_and_exact_row_key(tmp_path):
    (table,) = extract(tmp_path)
    assert table.page == 1 and table.bbox == pytest.approx([40, 112, 540, 218])
    assert table.metadata["caption"] == "Table 12. Votes by tree"
    assert table.metadata["header"] == ["Group", "Count", "Descriptors", "Tree label"]
    assert table.metadata["rows"][1] == ["G 1", "41", "oak (0.9) and maple (0.1)", "oak"]
    assert "999" not in table.text
    hit = Evidence(chunk=table)
    (target,) = focus_rows("What is the count for G 1 in Table 12?", [hit])
    assert target.chunk.id == table.id and target.chunk.text.startswith("Table 12.")
    assert "G 10" not in target.chunk.text and "G 11" not in target.chunk.text
    assert target.chunk.metadata["rows"] == [table.metadata["rows"][1]]
    assert len(table.metadata["rows"]) == 3
    assert focus_rows("G 1 from Table 1", [hit]) == [hit]


QUESTION = 'Which tree got more votes in Table 12, "oak" or "maple"? Calculate the difference.'


def test_counts_across_chunks_use_labels_and_bypass_generation(tmp_path, monkeypatch):
    monkeypatch.setenv("AERO_CHUNK_TOKENS", "20")
    monkeypatch.setenv("AERO_OVERLAP_TOKENS", "2")
    path = tmp_path / "leaf.pdf"
    report(path)
    with closing(Lab(tmp_path / "lab")) as lab:
        assert lab.ingest(path).stage == "ready"
        for mode in ("E7", "E8"):
            streamed = []
            res = lab.query(
                QueryConfig(question=QUESTION, provider="ollama", mode=mode), streamed.append
            )
            assert res.status == "answered" and res.model == "local/table-counts"
            assert "53 − 41 = 12" in res.answer and "1,017" not in res.answer
            assert "".join(streamed) == res.answer
            assert all(
                e.chunk.origin.source_sha256 == lab.documents()[0].content_hash
                for e in res.evidence
            )
            assert len(res.citations) == 2 and set(res.citations) == {
                e.chunk.id for e in res.evidence
            }
        assert lab.query(QueryConfig(question=QUESTION, top_k=1)).status == "abstained"
        # Simulate an older catalog and verify a one-time same-file refresh.
        lab.documents()[0].parser_version = 1
        assert lab.ingest(path).index_version == 2
        assert lab.ingest(path).index_version == 2


def test_count_guards_and_numeric_format(tmp_path):
    (table,) = extract(tmp_path)
    assert (
        "1,017 − 41 = 976" in compare_counts(QUESTION.replace('"maple"', '"pine"'), [table]).answer
    )
    assert compare_counts(QUESTION.replace("difference", "percentage difference"), [table]) is None
    assert compare_counts(QUESTION.replace("12", "13"), [table]) is None
    other = table.model_copy(update={"document_id": "other"})
    assert not compare_counts(QUESTION, [table, other]).answer
    assert not compare_counts(QUESTION.replace('"oak"', '"elm"'), [table]).answer
    rows = table.metadata["rows"]
    rows[1][1] = "53"
    assert "equal" in compare_counts(QUESTION, [table]).answer
    rows[1][1] = "53 kg"
    assert not compare_counts(QUESTION, [table]).answer
    rows[1][1] = "40"
    rows.append(rows[1])
    assert not compare_counts(QUESTION, [table]).answer
