"""Structured table regressions use generated documents, never private source material."""

from contextlib import closing

import pymupdf
import pytest

from aero.lab import Lab
from aero.models import Chunk, Evidence, QueryConfig
from aero.parser import parse
from aero.tables import compare_counts, focus_rows, missing_field
from aero.workflow import snippets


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


def grid_report(path):
    with pymupdf.open() as doc:
        for left, title in ((40, "Table 3. Ranking metrics"), (320, "Table 8. Other scores")):
            page = doc.new_page()
            page.insert_text((left, 95), title, fontsize=9)
            for y in (104, 124, 144, 164):
                page.draw_line((left, y), (left + 200, y))
            for x in (left, left + 100, left + 200):
                page.draw_line((x, 104), (x, 164))
            for y, row in [
                (118, ("Metric", "Mean")),
                (138, ("Recall@10", "0.456")),
                (158, ("MRR@1", "0.281")),
            ]:
                for x, cell in zip((left + 5, left + 105), row, strict=True):
                    page.insert_text((x, y), cell, fontsize=9)
        doc.save(path)


def test_detected_grids_keep_adjacent_captions_and_refuse_unsupported_fields(tmp_path):
    path = tmp_path / "scores.pdf"
    grid_report(path)
    with closing(Lab(tmp_path / "lab")) as lab:
        assert lab.ingest(path).stage == "ready"
        assert lab.documents()[0].parser_version == 10
        grids = {c.metadata["table_number"]: c for c in lab.chunks() if c.modality == "table"}
        assert set(grids) == {"3", "8"}
        assert grids["3"].text.startswith("Table 3. Ranking metrics — Metric")
        assert [cell for cell in grids["3"].metadata["header"] if cell] == ["Metric", "Mean"]
        assert len(grids["3"].metadata["rows"]) == 2
        assert grids["8"].metadata["caption"] == "Table 8. Other scores"
        for mode in ("E7", "E8"):

            def ask(field, mode=mode):
                return lab.query(
                    QueryConfig(question=f"What is the {field} in Table 3?", mode=mode)
                )

            res = ask("mean Recall@10")
            assert res.status == "answered" and "0.456" in res.answer
            assert grids["3"].id in res.citations
            for field in ("mean Recall@100", "median Recall@10", "MRR@10"):
                res = ask(field)
                assert res.status == "abstained" and "matching table evidence" in res.reason


def test_grid_caption_clips_joined_cells_and_rejects_non_captions():
    from aero.pdf_tables import grid_caption

    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((40, 80), "Table 12a", fontsize=8)
        page.insert_text((40, 90), "Comparison of scores", fontsize=8)
        page.insert_text((40, 110), "Metric", fontsize=8)
        grid = (40, 98, 270, 170)
        joined = [(pymupdf.Rect(40, 71, 270, 170), "Table 12a\nComparison of scores\nMetric")]
        assert grid_caption(page, joined, grid) == {
            "table_number": "12a",
            "caption": "Table 12a Comparison of scores",
        }
        label = (pymupdf.Rect(40, 70, 115, 83), "Table 4. Costs")
        nearby = pymupdf.Rect(40, 84, 130, 95)
        for blocks in (
            [(nearby, "Table 4 shows the results.")],
            [(pymupdf.Rect(40, 45, 185, 65), "Table 4. Costs")],
            [(pymupdf.Rect(315, 80, 420, 95), "Table 4. Costs")],
            [label, (nearby, "Table 5. Expenses")],
            [label, (pymupdf.Rect(160, 70, 250, 83), "Table 5. Expenses")],
            [label, (nearby, "Unrelated paragraph")],
        ):
            assert grid_caption(page, blocks, grid) is None


def test_numbered_tables_keep_row_groups_and_distinguish_shared_numbers():
    def hit(n, label):
        return Evidence(
            chunk=Chunk(
                id=str(n) * 24,
                document_id=str(n),
                filename=f"{n}.pdf",
                version=1,
                page=2,
                text=f"Table 4. Results — Model | Task | Score\n{label} | A | 21\n | B | 18",
                modality="table",
                metadata={"table_number": "4", "rows": [[label, "A", "21"], ["", "B", "18"]]},
            )
        )

    north = hit(1, "North model")
    south = hit(2, "South system")
    other = hit(3, "Unrelated")
    prose = Evidence(
        chunk=other.chunk.model_copy(
            update={"text": "See Table 4 for the score.", "modality": "text", "metadata": {}}
        )
    )
    q = "In Table 4 what score did the North model get for task B?"
    chosen = focus_rows(q, [prose, north, other])
    assert chosen[0] == north
    answer = snippets(q, chosen)
    assert "North model" in answer and "B | 18" in answer and "Unrelated" not in answer
    comparison = snippets("Compare North model and South system scores in Table 4.", [north, south])
    assert north.chunk.id in comparison and south.chunk.id in comparison


def test_metric_guard_reads_only_the_visible_named_grid():
    def hit(number, text):
        return Evidence(
            chunk=Chunk(
                id="a" * 24,
                document_id="x",
                filename="x.pdf",
                version=1,
                modality="table",
                text=text,
                metadata={"table_number": number, "rows": [["Recall@100", "99"]]},
            )
        )

    hits = [hit("2", "Recall @ 10 | 56"), hit("3", "Recall@100 | 99")]
    assert not missing_field("What is Recall@10 in Table 2?", hits)
    assert missing_field("What is Recall@100 in Table 2?", hits)
    assert not missing_field("Compute the median of scores in Table 2.", hits)


@pytest.mark.parametrize("offset,split", [(0, True), (5, False)])
def test_stacked_numeric_rows_need_shared_printed_lines(offset, split):
    from aero.pdf_tables import _aligned_rows

    with pymupdf.open() as doc:
        page = doc.new_page()
        cells = [(40, 60, 170, 112), (170, 60, 240, 112), (240, 60, 310, 112)]
        stacked = ["Orchard (small)\nOrchard", "0.12\n0.36", "0.24\n0.62"]
        for col, value in enumerate(stacked):
            for line, part in enumerate(value.splitlines()):
                y = 76 + line * 16 + (offset if col == 2 else 0)
                page.insert_text((cells[col][0] + 2, y), part, fontsize=9)
        result = _aligned_rows(page, cells, stacked)
        if split:
            assert result == [["Orchard (small)", "0.12", "0.24"], ["Orchard", "0.36", "0.62"]]
        else:
            assert result == [stacked]
        for unsafe in (
            ["Wrapped name", *stacked[1:]],
            [stacked[0], None, stacked[2]],
            [stacked[0], "0.12\n0.36", "0.24\n0.99"],
        ):
            assert _aligned_rows(page, cells, unsafe) == [unsafe]


def test_long_numbered_table_preserves_named_method_in_small_prompts():
    from aero.tables import compact_grids

    rows = [[f"Other-{i}", "The measurement is an approximation."] for i in range(40)]
    rows.append(["SUN-LAB", "North garden"])
    header = "Table 5 Locations — Method | Location"
    grid = Chunk(
        id="b" * 24,
        document_id="doc",
        filename="doc.pdf",
        version=1,
        modality="table",
        metadata={"table_number": "5", "rows": rows, "header": ["Method", "Location"]},
        text="\n".join([header, *[" | ".join(r) for r in rows]]),
    )
    hit = Evidence(chunk=grid)
    q = "Which location is listed in Table 5 for method SUN-LAB?"
    (one,) = compact_grids(q, [hit])
    assert one.chunk.text == header + "\nSUN-LAB | North garden"
    assert one.chunk.id == grid.id and len(grid.metadata["rows"]) == 41
    assert not compact_grids(q.replace("5", "7"), [hit])
    rows.append(["SUN-LAB", "South garden"])
    assert compact_grids(q, [hit]) == [hit]


def test_variant_note_must_explain_the_grid_on_the_same_page():
    from aero.tables import compact_grids

    caption = "Table 2 Sample accuracy with and without filtering."
    grid = Chunk(
        id="a" * 24,
        document_id="doc",
        filename="doc.pdf",
        version=1,
        page=5,
        modality="table",
        metadata={
            "caption": caption,
            "table_number": "2",
            "rows": [["Raw", "0.21"], ["New", "0.45"]],
        },
        text=caption + "\nRaw | 0.21\nNew | 0.45",
    )
    note = "Table 2 compares the two groups. Accuracy is 0.45 with filtering and 0.21 without."
    prose = grid.model_copy(
        update={"id": "b" * 24, "modality": "text", "metadata": {}, "text": note + " See Table 3."}
    )
    q = "What was the sample accuracy with filtering in Table 2?"
    hit = Evidence(chunk=grid)

    def choose(**changes):
        return compact_grids(q, [hit, Evidence(chunk=prose.model_copy(update=changes))])

    assert choose()[1].chunk.text == note
    assert choose(document_id="foreign") == choose(page=6) == choose(version=2) == [hit]
    assert choose(text=note.replace("0.45", "0.77")) == [hit]
    assert choose(text=note.replace("Table 2", "Table 20")) == [hit]
