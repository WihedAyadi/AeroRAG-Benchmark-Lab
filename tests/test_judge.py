"""Real RAGAS scoring. Provider responses in this file are test doubles only."""

import asyncio
import json

import pytest

from evaluation.judge import Judge, evaluate

SAMPLE = {
    "mode": "E5",
    "id": "sample",
    "question": "What is the label?",
    "reference": "The label is AC.",
    "answer": "The label is AC.",
    "status": "answered",
    "contexts": ["The label is AC.", "Other"],
    "retrieved_ids": ["x", "z"],
    "relevant_ids": ["x", "y"],
    "answerable": True,
}


def test_ragas_local_coverage():
    rows = [
        SAMPLE,
        dict(SAMPLE, mode="E0", retrieved_ids=[], contexts=[]),
        dict(SAMPLE, mode="E2", status="abstained", retrieved_ids=[], contexts=[]),
        dict(SAMPLE, mode="E3", answerable=False, relevant_ids=[]),
    ]
    report = asyncio.run(evaluate(rows))
    assert report["provider"] is None and report["estimated_usd"] == 0
    first, baseline, empty, unknown = [item["scores"] for item in report["rows"]]
    assert first["id_recall"] == first["id_precision"] == 0.5
    assert first["semantic_similarity"] == pytest.approx(1)
    assert first["faithfulness"] == "pending"
    assert (
        baseline["id_recall"] == baseline["context_precision"] == baseline["faithfulness"] == "na"
    )
    assert empty["id_recall"] == 0 and empty["id_precision"] == "na"
    assert set(unknown.values()) == {"na"}
    assert report["coverage"]["id_recall"]["mean"] == 0.25


def test_metric_wiring_with_mock_provider():
    statement = {"statement": "The label is AC.", "reason": "direct", "verdict": 1}
    answers = {
        "Verification": {"verdict": 1, "reason": "direct"},
        "ContextRecallClassifications": {
            "classifications": [{"statement": "AC", "reason": "direct", "attributed": 1}]
        },
        "StatementGeneratorOutput": {"statements": ["The label is AC."]},
        "NLIStatementOutput": {"statements": [statement]},
        "ResponseRelevanceOutput": {"question": SAMPLE["question"], "noncommittal": 0},
        "ClaimDecompositionOutput": {"claims": ["The label is AC."]},
    }

    def request(provider, prompt):
        assert provider == "openai"
        schema, _ = json.JSONDecoder().raw_decode(prompt.split("JSON Schema:\n")[1])
        return {
            "answer": json.dumps(answers[schema["title"]]),
            "model": "test-double",
            "tokens": {"input": 5, "output": 2},
            "estimated_usd": 0.01,
            "actual_usd": None,
        }

    report = asyncio.run(evaluate([SAMPLE], Judge("openai", request), "char_wb"))
    assert all(m["n"] == 1 for m in report["coverage"].values()), report["rows"][0]["errors"]
    calls = report["successful_calls"]
    assert calls > 5
    assert report["estimated_usd"] == pytest.approx(calls * 0.01)
    assert report["tokens"]["input"] == 5 * calls
    assert report["actual_usd"] is None


def test_failure_halts_provider_without_changing_local_metrics():
    requests = []

    def blocked(provider, prompt):
        requests.append(provider)
        raise RuntimeError("redacted")

    report = asyncio.run(evaluate([SAMPLE, SAMPLE], Judge("mistral", blocked), "char_wb"))
    assert requests == ["mistral"]
    assert report["stopped"] == "RuntimeError"
    assert report["coverage"]["id_precision"]["n"] == 2
    assert report["coverage"]["context_precision"]["errors"] == 1
    assert report["coverage"]["context_precision"]["pending"] == 1
    assert report["coverage"]["context_precision"]["mean"] is None
    assert "redacted" not in json.dumps(report)
