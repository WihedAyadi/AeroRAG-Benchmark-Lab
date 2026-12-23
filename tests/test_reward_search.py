import pytest

from evaluation.calibration import METHODS
from evaluation.reward_search import evaluate, fit_router, optimize, paper_utility
from evaluation.visual_bandit import DEFAULT, Reward, reward, run, train


def item(i):
    return {
        "id": str(i),
        "paper": f"p{i}",
        "label": "A",
        "rule": "A",
        "scores": {m: {"A": 0.88, "B": 0.12} for m in METHODS},
    }


def test_incentives_change_training_but_never_the_comparison_scale():
    spec = Reward(2, 3, 0.45)
    temps = dict.fromkeys(METHODS, 1.0)
    wrong = dict(item(1), label="B")
    policy, log = train([wrong], temps, incentives=spec)
    assert policy.b[0] == pytest.approx(-2)
    assert log[0]["reward"] == pytest.approx(-1.02)
    assert run(policy, item(2), temps)["reward"] == pytest.approx(-0.22)
    assert reward("A", 0.9, "B", spec) == -3
    for values in [(1, 0.5, 0), (1, 2, 1), (1, float("inf"), 0)]:
        with pytest.raises(ValueError):
            Reward(*values)


def test_search_uses_complete_disjoint_papers_and_breaks_ties_with_baseline():
    a, b, c, d = map(item, range(4))
    folds = [([a, b], [c, d]), ([c, d], [a, b])]
    best, report = optimize(folds)
    assert best == DEFAULT and report["selected_index"] == 0 and len(report["trials"]) == 18
    model = fit_router([a, b, c], best)
    before = repr(model)
    results = [evaluate(model, [r])[1]["optimized"][0] for r in (d, dict(d, label="B"))]
    assert results[0]["action"] == results[1]["action"]
    assert results[0]["reward"] != results[1]["reward"] and before == repr(model)
    with pytest.raises(ValueError, match="Incomplete"):
        optimize(folds[:1])
    with pytest.raises(ValueError, match="Inconsistent"):
        optimize([folds[0]] * 2)
    with pytest.raises(ValueError, match="overlap"):
        optimize([([a], [dict(b, paper="p0")])])
    with pytest.raises(ValueError, match="Repeated"):
        evaluate(model, [a])


def test_papers_receive_equal_weight():
    events = [{"paper": "a", "reward": 1}] * 5 + [{"paper": "b", "reward": -1}]
    assert paper_utility(events) == 0
