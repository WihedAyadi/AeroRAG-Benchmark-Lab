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
