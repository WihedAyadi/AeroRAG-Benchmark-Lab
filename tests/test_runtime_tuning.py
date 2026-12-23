import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from evaluation import llama_tune as tune
from evaluation.local_compare import interleave, summarize


def measurements():
    base = {
        "n_threads": 4,
        "n_ubatch": 128,
        "n_batch": 512,
        "flash_attn": 1,
        "build_commit": "abc",
        "build_number": 123,
        "cpu_info": "cpu",
        "gpu_info": "",
        "model_type": "gguf",
        "model_n_params": 1,
    }
    return [
        {**base, "n_prompt": 256, "n_gen": 0, "samples_ns": [10_000_000, 20_000_000]},
        {**base, "n_prompt": 0, "n_gen": 24, "samples_ns": [5_000_000, 15_000_000]},
    ]


def test_llama_tuner_measures_both_stages_and_builds_private_command():
    rows, _ = tune.summarize(measurements(), [4], [128], "on", 256, 24, 2)
    assert rows[0]["estimated_ms"] == 25
    assert rows[0]["decode_tps"] == 2400
    assert tune.choose([{"estimated_ms": 33}, *rows]) == rows[0]
    args = tune.server_flags(rows[0], 0)
    for key, value in [
        ("-ngl", "0"),
        ("-t", "4"),
        ("-ub", "128"),
        ("-fa", "on"),
        ("--host", "127.0.0.1"),
        ("-np", "1"),
    ]:
        assert args[args.index(key) + 1] == value


def test_llama_tuner_rejects_missing_duplicate_or_nonfinite_data():
    a, b = measurements()
    for rows in (
        [a],
        [a, a, b],
        [a, {**b, "samples_ns": [1, float("nan")]}],
        [a, {**b, "n_threads": 2}],
        [a, {**b, "flash_attn": 0}],
        [a, {**b, "n_batch": 1024}],
    ):
        with pytest.raises(ValueError):
            tune.summarize(rows, [4], [128], "on", 256, 24, 2)


def test_comparison_counts_all_answers_and_times_only_shared_model_calls():
    row = {
        "generated": True,
        "success": True,
        "status": "answered",
        "wall_ms": 23,
        "ttft_ms": 18,
        "tokens": {"output": 5},
    }
    abstain = {**row, "generated": False, "status": "abstained", "wall_ms": 1}
    result = summarize(
        [
            {
                "id": "a",
                "arms": {"llama_cpp": row, "ollama": {**row, "wall_ms": 30, "success": False}},
            },
            {"id": "b", "arms": {"llama_cpp": abstain, "ollama": abstain}},
        ]
    )
    assert result["paired_model_calls"] == 1
    assert result["results"]["llama_cpp"]["model_request_p50_ms"] == 23
    assert result["relative_to"]["ollama"]["paired_median_saved_ms"] == 7
    assert result["results"]["ollama"]["failed_ids"] == ["a"]
    cases = [SimpleNamespace(category=n) for n in ["x", "x", "x", "y", "y", "z"]]
    assert [c.category for c in interleave(cases)] == ["x", "y", "z", "x", "y", "x"]


def test_published_tuning_command_matches_fastest_estimate():
    data = json.loads(Path("results/step23/llama.json").read_text())
    trials = data["trials"]
    assert len(trials) == data["thread_trials"] + 5
    winner = trials[data["selected"]]
    assert tune.choose(trials) == winner
    assert tune.server_flags(winner, data["gpu_layers"]) == data["server_flags"]
    for row in trials:
        assert len(row["prompt_ms"]) == len(row["decode_ms"]) == data["repeats"]
        assert row["estimated_ms"] == pytest.approx(
            1000 * data["prompt_tokens"] / row["prompt_tps"]
            + 1000 * data["generated_tokens"] / row["decode_tps"]
        )


def test_published_comparison_reproduces_raw_question_totals():
    report = json.loads(Path("results/step23/comparison.json").read_text())
    samples = report["measurements"]
    assert len(samples) == 26
    assert {r["id"] for r in samples} == {f"Q{i:02d}" for i in range(1, 27)}
    for row in samples:
        assert set(row["arms"]) == {"ollama", "llama_baseline", "llama_cpp"}
        assert len(bytes.fromhex(row["evidence_sha256"])) == 32
        assert len({v["generated"] for v in row["arms"].values()}) == 1
        for arm in row["arms"].values():
            if arm["generated"]:
                assert 0 < arm["ttft_ms"] <= arm["wall_ms"]
                assert arm["tokens"]["input"] > 0 and arm["tokens"]["output"] > 0
    for key, value in summarize(samples).items():
        assert value == report[key]
