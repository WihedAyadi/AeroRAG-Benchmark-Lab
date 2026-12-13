import pytest

from evaluation.routing_audit import diagnose, digest


def test_agreement_can_be_wrong():
    row = {
        "id": "f",
        "label": "Flowchart",
        "dino": "Architecture",
        "siglip": "Architecture",
        "clip": "Flowchart",
        "pixels": "Table",
        "rules": "Unclassified",
    }
    stats = diagnose([row], {"f": "Flowchart"})
    assert stats["shared_errors"] == [row] and not stats["disagreements"]
    assert stats["confusions"]["clip"] == []
    assert digest([{"a": 1}, {"b": 2}]) != digest([{"b": 2}, {"a": 1}])
    with pytest.raises(ValueError):
        diagnose([row, row], {"f": "Flowchart"})
    with pytest.raises(ValueError):
        diagnose([row], {"f": "Architecture"})


def test_blend_and_out_of_fold_predictions():
    import numpy as np

    from evaluation.visual_ensemble import blend, infer

    scores = {"dino": {"A": 0.8, "B": 0.2}, "siglip": {"A": 0.2, "B": 0.8}}
    assert blend(scores, "Unclassified") == {"A": 0.5, "B": 0.5}
    assert blend(scores, "B") == pytest.approx({"A": 0.45, "B": 0.55})
    labels = np.array(["A", "B"] * 3)
    x = np.array([0, 1] * 4).reshape(-1, 1)
    result = infer(x, labels, [1, 1, 2, 2, 3, 3])
    x[-1] = 1000
    assert result[:-1] == infer(x, labels, [1, 1, 2, 2, 3, 3])[:-1]
    assert len(result) == 8 and result[0]["A"] > 0.5


def test_temperature_uses_development_only():
    from evaluation.calibration import METHODS, adjust, calibrate

    scores = {m: {"A": 0.99, "B": 0.01} for m in METHODS}
    a, b = ({"label": label, "scores": scores} for label in ("A", "B"))
    data = {"reference_sha256": "test", "development": [a, a, b], "test": [a]}
    result = calibrate(data)
    assert result["temperatures"]["hybrid"] > 1
    assert (
        result["development"]["hybrid"]["scaled"]["log_loss"]
        < result["development"]["hybrid"]["raw"]["log_loss"]
    )
    data["test"] = [b]
    assert calibrate(data)["temperatures"] == result["temperatures"]
    with pytest.raises(ValueError):
        adjust({"A": -1, "B": 2}, 1)


def test_bandit_keeps_evaluation_frozen():
    import numpy as np

    from evaluation.visual_bandit import METHODS, reward, run, train

    row = {
        "id": "f",
        "paper": "paper",
        "rule": "A",
        "scores": {m: {"A": 0.98, "B": 0.02} for m in METHODS},
        "label": "A",
    }
    temps = dict.fromkeys(METHODS, 1)
    policy, log = train([row], temps)
    assert len(log) == 1 and log[0]["reward"] == pytest.approx(0.98)
    a, b = policy.a.copy(), policy.b.copy()
    correct = run(policy, row, temps)
    wrong = run(policy, dict(row, label="B"), temps)
    assert correct["action"] == wrong["action"] and wrong["reward"] == pytest.approx(-2.02)
    assert np.array_equal(a, policy.a) and np.array_equal(b, policy.b)
    assert reward(None, None, "B") == -0.2 and reward("A", 0.8, "B") == -1


def test_replay_counts_review_as_deferred_and_reports_all_seeds():
    from evaluation.calibration import METHODS
    from evaluation.policy_replay import evaluate

    row = {
        "paper": "p",
        "id": "x",
        "rule": "Unclassified",
        "label": "A",
        "scores": {m: {"A": 0.65, "B": 0.35} for m in METHODS},
    }
    ref = digest([{"x": "A"}, {"y": "B"}])
    data = {
        "reference_sha256": ref,
        "development": [row],
        "test": [dict(row, id="y", paper="q", label="B")],
    }
    cal = {"reference_sha256": ref, "temperatures": dict.fromkeys(METHODS, 1)}
    report = evaluate(data, cal)
    assert len(report["sensitivity"]) == 20
    assert report["summary"]["threshold"]["automatic_accuracy"] is None
    assert report["summary"]["threshold"]["review"] == 1
    assert report["summary"]["hybrid"]["mean_reward"] == pytest.approx(-1.02)
    assert report["summary"]["rules"]["mean_reward"] == pytest.approx(-0.20)
    data["test"][0]["label"] = "A"
    with pytest.raises(ValueError, match="Reference split"):
        evaluate(data, cal)


def test_rag_policy_uses_state_averages_and_charges_retries():
    from evaluation.rag_policy import choose, fit

    def sample(v):
        return {
            "initial": "general",
            "decline": -0.5,
            "outcomes": {
                mode: {
                    "state": mode,
                    "status": "answered",
                    "citations": ["x"],
                    "value": v if mode == "E2" else 1,
                }
                for mode in ("E2", "E4", "E7")
            },
        }

    q = fit([sample(1), sample(-1)])
    assert q["E2"]["accept"] == 0
    assert q["general"]["E2"] == pytest.approx(0.92)
    assert choose(q, "general") == "E4"
    assert choose(q, "unknown") == "E7"


def test_rag_runtime_falls_back_and_never_accepts_without_citations():
    from aero.models import QueryResult
    from evaluation.rag_policy import route

    asked = []

    def lookup(mode):
        asked.append(mode)
        return QueryResult(
            answer="example",
            status="answered",
            citations=["id"] if mode == "E7" else [],
            index_version=2,
            model="local",
        )

    q = {"general": {"E2": 1}, "general/E2/unsupported/low": {"accept": 1}}
    result, path = route(q, "Where is it?", lookup)
    assert path == asked == ["E2", "E7"] and result.citations == ["id"]
    q["general/E2/unsupported/low"] = {"decline": 1}
    declined, path = route(q, "Where is it?", lookup)
    assert path == ["E2", "decline"] and declined.status == "abstained" and not declined.citations
