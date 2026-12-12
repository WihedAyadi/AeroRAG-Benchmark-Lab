"""Run RAGAS on a completed benchmark. Use local metrics unless a judge is requested."""

import argparse
import asyncio
import hashlib
import json
import math
import os
import statistics
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.outputs import Generation, LLMResult
from sklearn.feature_extraction.text import HashingVectorizer

# Disable analytics before RAGAS initializes its background batcher.
os.environ["RAGAS_DO_NOT_TRACK"] = "true"
from ragas.dataset_schema import SingleTurnSample
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms import BaseRagasLLM
from ragas.metrics import (
    FactualCorrectness,
    Faithfulness,
    IDBasedContextPrecision,
    IDBasedContextRecall,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
    ResponseRelevancy,
    SemanticSimilarity,
)
from ragas.run_config import RunConfig

LOCAL_METRICS = {"id_precision", "id_recall", "semantic_similarity"}


class LocalEmbeddings(BaseRagasEmbedding):
    """Support the modern similarity and legacy relevancy interfaces in 0.3.9."""

    def __init__(self, backend):
        if backend == "minilm":
            from aero.embedding import ENGINE, encode

            self.name, self.transform = ENGINE, encode
        else:
            vectorizer = HashingVectorizer(
                analyzer="char_wb", ngram_range=(3, 5), alternate_sign=False, n_features=16384
            )
            self.name = "HashingVectorizer/char_wb/3-5/16384"
            self.transform = lambda texts: vectorizer.transform(texts).toarray()

    def embed_text(self, text, **kwargs):
        return self.embed_documents([text])[0]

    async def aembed_text(self, text, **kwargs):
        return self.embed_text(text)

    embed_query = embed_text

    def embed_documents(self, texts):
        return self.transform(texts).tolist()


class Judge(BaseRagasLLM):
    """Route all completions, including parser repairs, through the provider ledger."""

    def __init__(self, provider, request):
        super().__init__(run_config=RunConfig(max_retries=1))
        self.provider = provider
        self.request = request
        self.calls = []
        self.stopped = None

    def generate_text(self, prompt, n=1, **kwargs):
        generations = []
        for _ in range(n):
            if self.stopped:
                raise RuntimeError("Judge stopped")
            try:
                reply = self.request(self.provider, prompt.to_string())
            except Exception as exc:
                # Stop all further spending after any provider or budget failure.
                self.stopped = type(exc).__name__
                raise
            self.calls.append(
                {k: reply[k] for k in ("model", "tokens", "estimated_usd", "actual_usd")}
            )
            generations.append(Generation(text=reply["answer"]))
        return LLMResult(generations=[generations])

    async def agenerate_text(self, prompt, **kwargs):
        # This CLI owns the event loop. Serialize calls even within compound metrics.
        return self.generate_text(prompt, **kwargs)

    def is_finished(self, response):
        return all(g.text.strip() for g in response.generations[0])


def metric_suite(judge, embeddings):
    return {
        "id_precision": IDBasedContextPrecision(),
        "id_recall": IDBasedContextRecall(),
        "semantic_similarity": SemanticSimilarity(embeddings=embeddings),
        "context_precision": LLMContextPrecisionWithReference(llm=judge),
        "context_recall": LLMContextRecall(llm=judge),
        "faithfulness": Faithfulness(llm=judge),
        "response_relevancy": ResponseRelevancy(llm=judge, embeddings=embeddings),
        "factual_correctness": FactualCorrectness(llm=judge),
    }


def excluded(metric, row):
    if not row["answerable"] or row["status"] in {"error", "unavailable"}:
        return True
    if metric in {
        "faithfulness",
        "response_relevancy",
        "factual_correctness",
        "semantic_similarity",
    }:
        if row["status"] != "answered":
            return True
        if metric != "faithfulness":
            return False
    if row["mode"] == "E0":
        return True
    if metric == "id_recall":
        return False
    if metric == "id_precision":
        return not row["retrieved_ids"]
    return not row["contexts"]


async def score_row(row, metrics, judge):
    sample = SingleTurnSample(
        user_input=row["question"],
        response=row["answer"],
        reference=row["reference"],
        retrieved_contexts=row["contexts"],
        retrieved_context_ids=row["retrieved_ids"],
        reference_context_ids=row["relevant_ids"],
    )
    scores, errors = {}, {}
    start = len(judge.calls) if judge else 0
    for name, metric in metrics.items():
        if excluded(name, row):
            scores[name] = "na"
        elif name not in LOCAL_METRICS and (judge is None or judge.stopped):
            scores[name] = "pending"
        else:
            try:
                value = float(await metric.single_turn_ascore(sample))
                if not math.isfinite(value):
                    raise ArithmeticError("Nonfinite metric")
                scores[name] = value
            except Exception as exc:  # noqa: BLE001 - isolate metric failures for coverage
                scores[name] = "error"
                errors[name] = type(exc).__name__
    return {
        "id": row["id"],
        "mode": row["mode"],
        "scores": scores,
        "errors": errors,
        "calls": judge.calls[start:] if judge else [],
    }


def summarize(rows):
    stats = {}
    for metric in rows[0]["scores"]:
        entries = [r["scores"][metric] for r in rows]
        measured = [x for x in entries if isinstance(x, float)]
        counts = Counter(x for x in entries if isinstance(x, str))
        stats[metric] = {
            "mean": statistics.fmean(measured) if measured else None,
            "n": len(measured),
            "na": counts["na"],
            "pending": counts["pending"],
            "errors": counts["error"],
        }
    return stats


async def evaluate(rows, judge=None, embedding="minilm"):
    if not rows:
        raise ValueError("No selected query rows")
    embeddings = LocalEmbeddings(embedding)
    metrics = metric_suite(judge, embeddings)
    results = [await score_row(row, metrics, judge) for row in rows]
    calls = judge.calls if judge else []
    costs = {}
    for key in ("estimated_usd", "actual_usd"):
        values = [c[key] for c in calls]
        costs[key] = None if None in values or (judge and judge.stopped) else sum(values)
    return {
        "ragas": version("ragas"),
        "provider": judge.provider if judge else None,
        "models": sorted({c["model"] for c in calls}),
        "embedding": embeddings.name,
        "multimodal": "unsupported (text and ID metrics only)",
        "stopped": judge.stopped if judge else None,
        "successful_calls": len(calls),
        "calls_with_tokens": sum(bool(c["tokens"]) for c in calls),
        "tokens": dict(sum((Counter(c["tokens"]) for c in calls), Counter())),
        **costs,
        "coverage": summarize(results),
        "by_mode": {
            m: summarize([r for r in results if r["mode"] == m])
            for m in sorted({r["mode"] for r in results})
        },
        "rows": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", nargs="?", type=Path, default=Path("results/latest/queries.jsonl")
    )
    parser.add_argument("--provider", choices=["openai", "mistral"])
    parser.add_argument("--embedding", choices=["minilm", "char_wb"], default="minilm")
    parser.add_argument("--mode")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")
    raw = args.source.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if args.mode:
        rows = [row for row in rows if row["mode"] == args.mode]
    if not rows:
        parser.error("no matching rows")
    adapter = None
    if args.provider:
        load_dotenv()
        from aero.providers import judge

        adapter = Judge(args.provider, judge)
    report = asyncio.run(evaluate(rows[: args.limit], adapter, args.embedding))
    report["source_sha256"] = hashlib.sha256(raw).hexdigest()
    report["selection"] = {"mode": args.mode, "limit": args.limit}
    out = args.source.with_name("ragas-judge.json" if adapter else "ragas.json")
    out.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(out, json.dumps(report["coverage"], indent=2))
    if any(m["errors"] for m in report["coverage"].values()):
        raise SystemExit(f"Metric failures recorded in {out}: {report['stopped'] or 'see rows'}")


if __name__ == "__main__":
    main()
