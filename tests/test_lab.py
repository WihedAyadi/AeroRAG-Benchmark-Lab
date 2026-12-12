from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
from pydantic import ValidationError

from aero.lab import Lab
from aero.models import QueryConfig
from aero.workflow import citations


@pytest.fixture()
def lab(tmp_path):
    owner = Lab(tmp_path / "lab")
    yield owner
    owner.close()


def test_atomic_while_ingesting(lab, tmp_path):
    path = tmp_path / "manifest.txt"
    path.write_text("Museum register [24]. Stand PX-21 is Lilac.")
    assert lab.ingest(path).stage == "ready"
    assert lab.ingest(path).index_version == 1
    stage = Event()
    release = Event()

    def hold(event):
        if event.stage == "index":
            stage.set()
            assert release.wait(15)

    query = QueryConfig(question="What is the color of stand PX-21?")
    path.write_text("Stand PX-21 is Green.")
    with ThreadPoolExecutor() as pool:
        job = pool.submit(lab.ingest, path, hold)
        assert stage.wait(10)
        try:
            before = lab.query(query)
            assert before.index_version == 1 and "Lilac" in before.answer
        finally:
            release.set()
        assert job.result().stage == "ready"
    after = lab.query(query)
    assert "Green" in after.answer and after.index_version == 2
    assert not set(before.citations) & set(after.citations)
    assert "Lilac" not in str(after.evidence)
    path.write_bytes(b"")
    assert lab.ingest(path).stage == "error"
    assert lab.query(query).index_version == 2
    lab.delete(lab.documents()[0].id)
    assert lab.query(query).evidence == []
    assert "lilac" not in (lab.root / "index/graph.json").read_text().lower()


def test_recover(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("Record [12] confirms the Junco showcase is open.")
    first = Lab(tmp_path / "lab")
    first.ingest(path)
    first.close()
    second = Lab(tmp_path / "lab")
    try:
        for mode in ("E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"):
            res = second.query(QueryConfig(question="Is the Junco showcase open?", mode=mode))
            assert res.status == "answered" and res.index_version == 1
            assert res.citations == [second.chunks()[0].id]
            assert not citations(res.answer + " [unknown]", res.evidence)[1]
    finally:
        second.close()


def test_correction_bounds(lab):
    with pytest.raises(ValidationError):
        QueryConfig(question="test", retry_limit=3)
    for n in range(3):
        res = lab.query(QueryConfig(question="Where is the Indigo planet?", retry_limit=n))
        assert res.status == "abstained"
        assert len(res.attempts) == n + 1
        assert res.timings["search_ms"] >= res.timings["first_search_ms"]
    assert lab.query(QueryConfig(mode="E0", question="test")).status == "unavailable"


def test_missing_field_and_short_revisions(lab, tmp_path):
    path = tmp_path / "objects.csv"
    path.write_text("asset,shape\nTK-912,oval\n")
    lab.ingest(path)
    res = lab.query(QueryConfig(question="What is the width of asset TK-912?"))
    assert res.status == "abstained"
    for revision, shape in [("C", "circle"), ("D", "square")]:
        file = tmp_path / f"record-{revision}.txt"
        file.write_text(f"Inventory revision {revision}. The Zebu display uses a {shape}.")
        lab.ingest(file)
    res = lab.query(
        QueryConfig(
            question="Compare the Zebu display shapes from inventory revision C to the latest version."
        )
    )
    assert "conflicting" in res.answer and len(res.citations) == 2
    assert "square" in res.answer and "circle" in res.answer
    assert lab.query(QueryConfig(question="Who invented the Zebu display?")).status == "abstained"
