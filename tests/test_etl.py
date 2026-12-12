"""Check staging, provenance and publication using only generated documents."""

from contextlib import closing
from hashlib import sha256
from pathlib import Path

import pytest
from PIL import Image

from aero import etl, parser
from aero.lab import Lab
from aero.models import QueryConfig


def test_import_repeat_replace_delete_and_restart(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_bytes('item,name,notes\r\nLB-10,"Cafe\u0301, Noir",\r\n'.encode())
    root = tmp_path / "library"
    with closing(Lab(root)) as lab:
        events = []
        first = lab.ingest(path, events.append)
        assert list(dict.fromkeys(e.phase for e in events)) == ["extract", "transform", "load"]
        assert first.outcome == "indexed" and first.modality_counts == {"table": 1}
        assert all(first.timings[k + "_ms"] >= 0 for k in ("extract", "transform", "load"))
        (chunk,) = lab.chunks()
        assert chunk.metadata["rows"] == [["LB-10", "Café, Noir", ""]]
        assert "Café, Noir" in chunk.text
        assert chunk.origin.source_sha256 == sha256(path.read_bytes()).hexdigest()
        assert chunk.origin.record == 1 and chunk.origin.method == "native"
        assert (lab.sources / chunk.origin.source_sha256).read_bytes() == path.read_bytes()
        repeat = lab.ingest(path)
        assert repeat.outcome == "unchanged" and repeat.index_version == 1
        assert "load_ms" not in repeat.timings
        alias = tmp_path / "alias.csv"
        alias.write_bytes(path.read_bytes())
        rejected = lab.ingest(alias)
        assert rejected.phase == "extract" and "already indexed" in rejected.error
        assert len(lab.documents()) == 1

        path.write_text("item,name,notes\nLB-10,Rose,\n")
        changed = lab.ingest(path)
        assert changed.outcome == "replaced" and changed.document_version == 2
        (new,) = lab.chunks()
        assert new.id != chunk.id and new.origin.source_sha256 != chunk.origin.source_sha256
        assert "Café" not in new.text
    with closing(Lab(root)) as lab:
        assert lab.chunks() == [new]
        lab.delete(first.document_id)
        assert not lab.documents() and not lab.chunks()
        assert not lab.query(QueryConfig(question="What is the name for LB-10?")).evidence
        assert lab.ingest(path).document_version == 3


@pytest.mark.parametrize(
    ("data", "phase"),
    [
        ('item,weight\nA,"unterminated', "extract"),
        ("item,weight\nA,2 kg,extra", "transform"),
        ("item,weight\nA", "transform"),
        ("item,weight\nA,\x00", "transform"),
        (",\nA,2 kg", "transform"),
    ],
)
def test_malformed_csv_preserves_original(tmp_path, data, phase):
    path = tmp_path / "manifest.csv"
    path.write_text("item,weight\nA,1 kg")
    with closing(Lab(tmp_path / "library")) as lab:
        assert lab.ingest(path).outcome == "indexed"
        initial = lab.chunks()
        path.write_text(data)
        event = lab.ingest(path)
        assert event.outcome == "failed" and event.phase == phase
        assert event.document_version == event.index_version == 1
        assert lab.chunks() == initial
        assert len(list(lab.sources.iterdir())) == 1


def test_catalog_commit_failure_rolls_back_every_new_file(tmp_path, monkeypatch):
    path = tmp_path / "map.png"
    root = tmp_path / "library"
    monkeypatch.setattr(parser._Parser, "read_visual", lambda *a, **kw: ("Bay Delta", {}))

    def files():
        return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}

    with closing(Lab(root)) as lab:
        Image.new("RGB", (30, 30), "red").save(path)
        assert lab.ingest(path).stage == "ready"
        before = files()
        initial = lab.chunks()
        Image.new("RGB", (30, 30), "blue").save(path)
        replace = Path.replace

        def interrupt(src, target):
            if target == root / "catalog.json":
                assert len(list(lab.assets.iterdir())) == 2
                raise OSError("Simulated storage failure")
            return replace(src, target)

        with monkeypatch.context() as patch:
            patch.setattr(Path, "replace", interrupt)
            failed = lab.ingest(path)
        assert failed.phase == "load" and failed.outcome == "failed"
        assert files() == before and lab.chunks() == initial
        assert lab.state.version == 1
    with closing(Lab(root)) as lab:
        assert lab.chunks() == initial
        assert lab.ingest(path).document_version == 2


def test_visual_integrity_and_chart_labels(tmp_path):
    name = sha256(b"chart").hexdigest() + ".png"
    record = etl.Record(
        "Day = 12",
        "image",
        1,
        "",
        asset_id=name,
        metadata={
            "text_source": "ocr",
            "bar_chart": {"series": ["Day", "Night"], "rows": [["East", "12"]]},
        },
    )

    def transform():
        return etl.transform([record], 1, tmp_path / "chart.pdf", "fixture", 1, tmp_path, "0" * 64)

    (tmp_path / name).write_bytes(b"changed")
    with pytest.raises(ValueError, match="corrupted visual"):
        transform()
    (tmp_path / name).write_bytes(b"chart")
    with pytest.raises(ValueError, match="series labels"):
        transform()
    record.metadata["bar_chart"]["rows"][0].append("19")
    (chart,) = transform()
    assert chart.origin.method == "ocr" and chart.asset_id == name
    record.page = 2
    with pytest.raises(ValueError, match="source page"):
        transform()


def test_shared_visual_is_reused_and_checked_before_publication(tmp_path, monkeypatch):
    # Different source encodings produce the same canonical PNG.
    monkeypatch.setattr(parser._Parser, "read_visual", lambda *a, **kw: ("Bay Delta", {}))
    image = Image.new("RGB", (100, 100), "red")
    first, second = tmp_path / "one.png", tmp_path / "two.png"
    image.save(first, compress_level=0)
    image.save(second, compress_level=9)
    assert first.read_bytes() != second.read_bytes()
    with closing(Lab(tmp_path / "library")) as lab:
        assert lab.ingest(first).outcome == "indexed"
        (asset,) = lab.assets.iterdir()
        original = asset.read_bytes()
        asset.write_bytes(b"corrupted")
        event = lab.ingest(second)
        assert event.phase == "load" and event.outcome == "failed"
        assert len(list(lab.sources.iterdir())) == 1
        asset.write_bytes(original)
        assert lab.ingest(second).outcome == "indexed"
        assert len(list(lab.assets.iterdir())) == 1
        lab.delete(lab.documents()[0].id)
        assert (lab.assets / lab.chunks()[0].asset_id).read_bytes() == original
