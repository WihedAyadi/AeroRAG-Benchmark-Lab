"""Exercise the same catalog, grouping and model format used by the offline trainer."""

import hashlib
import json
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from aero.figure_reviews import Review
from aero.lab import Catalog
from aero.models import Chunk, Document
from evaluation.train_visual import estimator, export, features, predict, samples, train


def library(root):
    state = Catalog(review_version=4)
    assets = root / "assets"
    assets.mkdir()
    for i in range(3):
        doc = str(i)
        state.docs[doc] = Document(
            id=doc,
            filename=doc,
            version=1,
            content_hash=f"paper-{doc}",
            mime="application/pdf",
            source="file",
            created_at="",
            pages=1,
            chunks=2,
        )
        for label, color in [("Line chart", "white"), ("Bar chart", "navy")]:
            key = f"{i}-{label}"
            buf = BytesIO()
            Image.new("RGB", (90 + i, 80), color).save(buf, format="PNG")
            asset = hashlib.sha256(buf.getvalue()).hexdigest() + ".png"
            (assets / asset).write_bytes(buf.getvalue())
            state.chunks.append(
                Chunk(
                    id=key,
                    document_id=doc,
                    filename=doc,
                    version=1,
                    text="",
                    modality="image",
                    asset_id=asset,
                )
            )
            state.reviews[key] = Review(
                label=label, suggestion="Other", reviewed_at="today", revision=1
            )
    return state


def test_train_uses_only_active_reviews_and_never_updates_catalog(tmp_path):
    state = library(tmp_path)
    state.reviews.pop(state.chunks[-1].id)
    state.reviews[state.chunks[-2].id] = state.reviews[state.chunks[-2].id].model_copy(
        update={"label": "Matrix"}
    )
    catalog = tmp_path / "catalog.json"
    snapshot = state.model_dump_json()
    catalog.write_text(snapshot)
    folder = tmp_path / "run"
    report = train(tmp_path, folder)
    assert report == json.loads((folder / "report.json").read_text())
    assert report["provenance"] == "human-reviews" and report["review_version"] == 4
    assert report["supplied_labels"] == 5 and report["unique_eligible_images"] == 4
    assert report["held_out_groups"] == 2 and report["excluded_types"] == ["Matrix"]
    assert report["metrics"]["accuracy"] == 1
    assert catalog.read_text() == snapshot
    model = json.loads((folder / "model.json").read_text())
    scores = predict(model, (tmp_path / "assets" / state.chunks[0].asset_id).read_bytes())
    assert max(scores, key=scores.get) == "Line chart"
    with pytest.raises(FileExistsError):
        train(tmp_path, folder)


def test_shared_assets_join_papers_and_conflicts_fail(tmp_path):
    state = library(tmp_path)
    labels = {k: r.label for k, r in state.reviews.items()}
    state.chunks[2].asset_id = state.chunks[0].asset_id
    rows, _ = samples(state, labels)
    assert len(rows) == 5 and rows[1][2] == rows[2][2] != rows[-1][2]
    with pytest.raises(ValueError, match="independent"):
        samples(state, {k: v for k, v in labels.items() if not k.startswith("2-")})
    labels[state.chunks[2].id] = "Screenshot"
    with pytest.raises(ValueError, match="Conflicting"):
        samples(state, labels)


def test_pilot_is_separate_and_assets_must_match(tmp_path):
    state = library(tmp_path)
    mapping = tmp_path / "pilot.json"
    mapping.write_text(json.dumps({k: r.label for k, r in state.reviews.items()}))
    state.reviews.clear()
    (tmp_path / "catalog.json").write_text(state.model_dump_json())
    folder = tmp_path / "run"
    with pytest.raises(ValueError, match="independent"):
        train(tmp_path, folder)
    assert not folder.exists()
    assert train(tmp_path, folder, mapping)["provenance"] == "external-pilot"
    (tmp_path / "assets" / state.chunks[0].asset_id).write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        train(tmp_path, tmp_path / "other", mapping)


@pytest.mark.parametrize("count", [2, 3])
def test_export_matches_sklearn(tmp_path, count):
    state = library(tmp_path)
    blobs = [(tmp_path / "assets" / c.asset_id).read_bytes() for c in state.chunks]
    x = np.stack([features(blob) for blob in blobs])
    labels = ["Bar chart", "Line chart", "Other"][:count]
    fit = estimator().fit(x, [labels[i % count] for i in range(len(x))])
    model = json.loads(json.dumps(export(fit, "external-pilot")))
    actual = [list(predict(model, blob).values()) for blob in blobs]
    np.testing.assert_allclose(actual, fit.predict_proba(x))


def test_holdout_rejects_same_paper_and_duplicate_assets(tmp_path):
    from evaluation.visual_holdout import split

    state = library(tmp_path)
    train = {c.id: state.reviews[c.id].label for c in state.chunks[:4]}
    test = {c.id: state.reviews[c.id].label for c in state.chunks[4:]}
    left, right = split(state, train, test)
    assert len(left) == 4 and len(right) == 2
    with pytest.raises(ValueError, match="both sides"):
        split(state, train, {state.chunks[0].id: "Bar chart"})
    with pytest.raises(ValueError, match="unseen"):
        split(state, train, {state.chunks[4].id: "Screenshot"})
    state.chunks[4].asset_id = state.chunks[0].asset_id
    with pytest.raises(ValueError, match="Duplicate image"):
        split(state, train, test)


def test_holdout_reloads_heads_without_fitting_test_data(tmp_path, monkeypatch):
    from evaluation import visual_holdout as holdout

    state = library(tmp_path)
    (tmp_path / "catalog.json").write_text(state.model_dump_json())
    train = {c.id: state.reviews[c.id].label for c in state.chunks[:4]}
    test = {c.id: state.reviews[c.id].label for c in state.chunks[4:]}
    monkeypatch.setattr(holdout.encoders, "load", lambda path, name: features)
    first = holdout.compare(tmp_path, train, test, tmp_path, tmp_path / "a")
    other = {key: "Bar chart" for key in test}
    second = holdout.compare(tmp_path, train, other, tmp_path, tmp_path / "b")
    assert first["scores"]["pixels"]["accuracy"] == 1.0
    assert second["scores"]["dino"]["accuracy"] == 0.5
    blob = (tmp_path / "assets" / state.chunks[-1].asset_id).read_bytes()
    for name in ("pixels", "clip", "dino", "siglip"):
        path = f"{name}.json"
        assert (tmp_path / "a" / path).read_bytes() == (tmp_path / "b" / path).read_bytes()
        model = json.loads((tmp_path / "a" / path).read_text())
        scores = holdout.predict(tmp_path, model, blob)
        assert max(scores, key=scores.get) == first["predictions"][-1][name]
    model["sha256"] = "different"
    with pytest.raises(ValueError, match="Encoder mismatch"):
        holdout.predict(tmp_path, model, blob)


def test_encoder_inputs_and_bad_download(tmp_path, monkeypatch):
    from evaluation import visual_encoders as encoders

    buf = BytesIO()
    Image.new("RGBA", (100, 20), (50, 70, 10, 0)).save(buf, format="PNG")
    for spec in encoders.ENCODERS.values():
        x = encoders.preprocess(buf.getvalue(), spec)
        assert x.dtype == np.float32 and x.shape == (1, 3, spec.size, spec.size)
        np.testing.assert_allclose(x[0, :, 0, 0], (1 - np.asarray(spec.mean)) / spec.std)
    monkeypatch.setattr(encoders, "urlopen", lambda *args, **kwargs: BytesIO(b"wrong"))
    with pytest.raises(ValueError, match="checksum"):
        encoders.fetch(tmp_path)
    assert not list(tmp_path.iterdir())
