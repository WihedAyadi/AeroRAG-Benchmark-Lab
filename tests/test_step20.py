from collections import Counter
from pathlib import Path

from evaluation import paper_corpus, step20, visual_prompts
from evaluation import visual_cascade as vc
from evaluation.routing_audit import read

RUN = Path(__file__).resolve().parents[1] / "results" / "step20"


def test_published_cascade_is_bound_to_development_and_selection():
    papers, figures = paper_corpus.manifest()
    model, search = (read(RUN / f"{name}.json") for name in ("model", "search"))
    step20.validate_run(model, search, papers, figures)
    vc.Cascade(model, visual_prompts.load())
    development = {p["id"] for p in papers if p["split"] == "development"}
    assert len(search["folds"]) == 5
    assert Counter(p for fold in search["folds"] for p in fold) == Counter(development)
    event_ids = [(e["id"], e["paper"], e["label"]) for e in search["decisions"]]
    assert event_ids == [
        (f["id"], f["paper"], f["label"]) for f in figures if f["paper"] in development
    ]
    assert len(event_ids) == 84
    assert search["trials"][search["selected_index"]] == {
        **model["policy"],
        **vc.metrics(search["decisions"]),
    }
    assert set(search["controls"]) == set(vc.SOURCES)


def test_frozen_regression_recomputes_all_decisions_and_paired_results():
    from evaluation.cascade_benchmark import compare
    from evaluation.routing_audit import digest

    papers, figures = paper_corpus.manifest()
    test = {p["id"] for p in papers if p["split"] == "test"}
    wanted = [(f["id"], f["paper"], f["label"]) for f in figures if f["paper"] in test]
    model = read(RUN / "model.json")
    report = read(RUN / "regression.json")
    baseline = read(RUN.parent / "step19" / "test.json")
    comparison = read(RUN / "comparison.json")
    assert report["papers"] == len(test) == 15
    assert report["model_sha256"] == digest(model)
    assert comparison["reports_sha256"] == [digest(baseline), digest(report)]
    assert set(report["decisions"]) == set(vc.MODES)
    for name, events in report["decisions"].items():
        assert [(e["id"], e["paper"], e["label"]) for e in events] == wanted
        for event in events:
            assert event["encoder_calls"] in (1, 2)
            assert event["reward"] == vc.outcome(event, event)["reward"]
            assert (event["prediction"] is None) == (event["action"] == "review")
        assert report["summary"][name] == vc.metrics(events)
        for label, counts in report["confusion"][name].items():
            assert (
                Counter(e["prediction"] or "review" for e in events if e["label"] == label)
                == counts
            )
    selected = report["decisions"]["selected"]
    for name, values in comparison["paired_utility"].items():
        assert values == compare(baseline["decisions"][name], selected)
    assert comparison["order"] == [k for k, _, _ in wanted]
    for name, stats in comparison["timing"].items():
        assert len(stats["samples_ms"]) == len(wanted) * comparison["repeats"]
        assert min(stats["samples_ms"]) > 0
        count = (
            2 * len(wanted) if name == "step19" else report["summary"]["selected"]["encoder_calls"]
        )
        assert stats["encoder_calls_per_pass"] == count
