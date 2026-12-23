import json
from collections import Counter
from copy import deepcopy

import numpy as np
import pytest
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from evaluation import step20, train_visual, visual_prompts
from evaluation import visual_cascade as vc
from evaluation.routing_audit import digest


def synthetic():
    rows = [
        {
            "id": f"p{p}-{i}",
            "paper": f"p{p}",
            "split": "development",
            "label": c,
            "caption": "",
            "sha256": f"{p}-{i}",
            "pixels": i,
        }
        for p in range(6)
        for i, c in enumerate(vc.CLASSES)
    ]
    vectors = {
        k: np.eye(width, dtype=np.float32)[[r["pixels"] for r in rows]]
        for k, width in [("dino", vc.DINO), ("siglip", vc.SIGLIP)]
    }
    return rows, vectors


@pytest.fixture(scope="module")
def trained():
    rows, vectors = synthetic()
    with threadpool_limits(limits=1):
        return vc.fit(rows, vectors)


def test_compiled_head_and_paper_weighting():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(18, 10))
    labels = np.array(vc.CLASSES * 3)
    fit = train_visual.estimator().fit(x, labels)
    head = vc.linear_head(fit)
    p = softmax(x @ np.asarray(head["weights"]).T + head["bias"], axis=1)
    assert np.allclose(p, fit.predict_proba(x))
    scores = rng.normal(size=(18, 6))
    papers = [str(i) for i in range(18)]
    a = vc.calibrate({"test": scores}, labels, papers)
    b = vc.calibrate({"test": np.vstack([scores, scores[0]])}, [*labels, labels[0]], [*papers, "0"])
    assert a == pytest.approx(b)


def test_all_folds_are_paper_disjoint_and_replay_is_frozen(trained):
    model, search = trained
    assert Counter(p for fold in search["folds"] for p in fold) == Counter(
        f"p{i}" for i in range(6)
    )
    assert len(search["trials"]) == 40
    assert vc.metrics(search["decisions"])["correct"] == 36
    assert vc.select(search["trials"]) == search["selected_index"]
    rows, vectors = synthetic()
    frozen = json.loads(json.dumps(model))
    test = [dict(r, split="test", id=f"new-{i}", paper="new") for i, r in enumerate(rows[:6])]

    def get(name):
        return lambda i: vectors[name][i]

    report = step20.replay(frozen, test, get)
    assert report["summary"]["selected"]["correct"] == 6
    assert frozen == model
    assert report["model_sha256"] == digest(model)
    changed = [dict(r, label=vc.CLASSES[0]) for r in test]
    logs = step20.replay(frozen, changed, get)["decisions"]
    for name, events in logs.items():
        for a, b in zip(events, report["decisions"][name], strict=True):
            assert all(
                a[k] == b[k] for k in ("action", "prediction", "confidence", "encoder_calls")
            )
    with pytest.raises(ValueError, match="overlap"):
        step20.replay(frozen, [dict(test[0], paper="p2")], get)
    with pytest.raises(ValueError, match="test papers"):
        step20.replay(frozen, rows, get)
    with pytest.raises(ValueError, match="development"):
        vc.fit(rows + test, vectors)
    with pytest.raises(ValueError, match="Repeated"):
        vc.fit(rows + [rows[0]], vectors)


def test_early_exit_avoids_second_encoder_and_review_charges_both(trained):
    model = deepcopy(trained[0])
    model["policy"] = {"early_exit": 0.95, "review_below": 0.6}
    model["heads"]["fast"]["bias"] = [1000.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    model["fusion"]["fast"]["image"] = 1.0
    router = vc.Cascade(model, visual_prompts.load())
    calls = []

    def encode(name):
        calls.append(name)
        return np.zeros(vc.DINO if name == "dino" else vc.SIGLIP)

    assert router.predict(encode)["prediction"] == vc.CLASSES[0]
    assert calls == ["dino"]
    model["heads"]["fast"]["bias"] = [0.0] * 6
    model["heads"]["joint"]["bias"] = [0.0] * 6
    router = vc.Cascade(model, visual_prompts.load())
    answer = router.predict(encode)
    assert calls == ["dino", "dino", "siglip"]
    assert answer["prediction"] is None and answer["action"] == "review"
    assert vc.outcome(synthetic()[0][0], answer)["reward"] == pytest.approx(-0.22)
    assert router.predict(encode, mode="automatic")["prediction"] is not None
    assert router.predict(encode, "flowchart", mode="uncaptioned") == answer
    with pytest.raises(ValueError, match="Unknown"):
        router.predict(encode, mode="bogus")
    with pytest.raises(ValueError, match="embedding"):
        router.predict(lambda _: np.full(vc.DINO, np.nan))


def test_threshold_boundaries_and_ties():
    assert vc.early_exit(np.array([0.95, 0.05]), 0.95)
    assert not vc.early_exit(np.array([1.0, 0.0]), 1.0)
    assert vc.decide(np.array([0.6, 0.4]), False, 0.6)["prediction"] == vc.CLASSES[0]
    trials = [
        {"paper_utility": 0.2, "encoder_calls": n, "review": r}
        for n, r in [(12, 0), (11, 2), (11, 1)]
    ]
    assert vc.select(trials) == 2


def test_artifact_and_cache_integrity(trained, tmp_path, monkeypatch):
    model, search = deepcopy(trained)
    rows, vectors = synthetic()
    papers = [{"id": f"p{i}", "split": "development"} for i in range(6)]
    model["corpus_sha256"] = digest([papers, rows])
    search["model_sha256"] = digest(model)
    step20.validate_run(model, search, papers, rows)
    model["fusion"]["fast"]["image"] = 100.0
    with pytest.raises(ValueError, match="disagree"):
        step20.validate_run(model, search, papers, rows)
    with pytest.raises(ValueError, match="fusion"):
        vc.Cascade(model, visual_prompts.load())
    model["classes"].reverse()
    with pytest.raises(ValueError, match="mismatch"):
        vc.Cascade(model, visual_prompts.load())
    path = tmp_path / "cache.npz"
    monkeypatch.setattr(step20.step19, "encode", lambda *a: vectors)
    step20.development_vectors(rows, None, path)
    monkeypatch.setattr(step20.step19, "encode", lambda *a: pytest.fail("cache should be reused"))
    values = step20.development_vectors(rows, None, path)
    assert all(np.array_equal(values[k], vectors[k]) for k in vectors)
    with pytest.raises(ValueError, match="Cache"):
        step20.development_vectors(rows[::-1], None, path)
    with pytest.raises(ValueError, match="development"):
        step20.development_vectors([dict(rows[0], split="test")], None, path)
    with np.load(path, allow_pickle=False) as data:
        arrays = dict(data)
    arrays["siglip"][0, 0] = 2.0
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="Modified"):
        step20.development_vectors(rows, None, path)
