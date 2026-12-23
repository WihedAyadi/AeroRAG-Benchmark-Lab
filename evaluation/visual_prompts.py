"""Rebuild the six fixed SigLIP 2 text directions for the offline visual router."""

import argparse
import re
from pathlib import Path

import numpy as np
import onnxruntime as ort

from evaluation.routing_audit import digest, read, save
from evaluation.visual_encoders import ENCODERS, check, fetch_asset

ROOT = Path(__file__).parent / "data" / "step20" / "prototypes.json"
SOURCE = ENCODERS["siglip"].url.rsplit("/", 1)[0]
FILES = {
    "tokenizer.model": "61a7b147390c64585d6c3543dd6fc636906c9af3865a5548f27f31aee1d4c8e2",
    "text.onnx": "3cf1137e1c9b9a73dda692d66dd0b2b95988b85b6bc3d4347c87f3b2ee485039",
}

PROMPTS = {
    "Architecture": [
        "a system architecture diagram",
        "a block diagram of hardware or software components connected to each other",
        "an academic figure showing the architecture of a neural network with multiple modules and layers",
        "a schematic illustration of the structure of a machine learning model",
        "a technical diagram of a system with labeled modules and connections",
    ],
    "Bar chart": [
        "a bar chart",
        "a bar graph with colored horizontal or vertical bars of different lengths",
        "grouped bars comparing quantitative results in a scientific paper",
        "a statistical plot showing a series of solid rectangular columns",
        "a scientific bar chart with a legend and axis labels",
    ],
    "Flowchart": [
        "a flowchart",
        "a workflow diagram showing the steps in a process connected by arrows",
        "a flow diagram of a sequence of tasks from start to finish",
        "a scientific illustration of a data processing pipeline with stages",
        "a flow chart with arrows showing what happens next",
    ],
    "Line chart": [
        "a line chart",
        "a line graph of one or more continuous curves on axes",
        "a scientific plot of time series with connected data points",
        "colored lines connecting measurements on a graph with a legend",
        "a chart showing numerical trends with solid and dashed lines",
    ],
    "Network diagram": [
        "a network diagram",
        "a knowledge graph with entities represented as nodes connected by labeled edges",
        "a directed graph showing relationships between nodes",
        "a diagram of a tree or graph with connected circles and arrows",
        "a network visualization showing links between entities",
    ],
    "Scatter plot": [
        "a scatter plot",
        "a scatterplot showing separate colored dots on x and y axes",
        "a point cloud of individual measurements on a chart",
        "a statistical graph of unconnected data points scattered over the x y plane",
        "a scientific scatter diagram illustrating the correlation between two variables",
    ],
}

CLASSES = tuple(sorted(PROMPTS))
WIDTH = ENCODERS["siglip"].width


# Limit context to the start of the caption. A caption can support multiple
# classes and receives a learned weight, never a hard override.
CUES = {
    "Architecture": r"architecture|framework|block diagram|network structure|model structure|schematic|modules?|encoders?|decoders?",
    "Bar chart": r"bar (?:charts?|graphs?|plots?)|histograms?|bars",
    "Flowchart": r"flow ?charts?|workflows?|pipelines?|process(?:es)?|procedures?|methodology|steps?|stages?|flow diagrams?",
    "Line chart": r"line (?:graphs?|charts?|plots?)|curves?|time series",
    "Network diagram": r"network diagrams?|knowledge graph|edges?|nodes?|entities|relations?|connectivity|trees?|dag",
    "Scatter plot": r"scatter ?(?:plots?|graphs?|diagrams?)|t ?sne|umap|point clouds?|correlation|coordinates?",
}


def caption_votes(caption):
    text = re.sub(r"^(?:figure|fig\.?)\s*\d+[.:]\s*", "", caption[:350].casefold())
    text = re.sub(r"[\s‐‑–-]+", " ", text)[:160]
    return np.array([bool(re.search(rf"\b(?:{CUES[c]})\b", text)) for c in CLASSES], dtype=float)


def configuration():
    return {
        "classes": list(CLASSES),
        "prompts_sha256": digest(PROMPTS),
        "vision_sha256": ENCODERS["siglip"].sha256,
        "files": FILES,
    }


def load(path=ROOT):
    artifact = read(path)
    if artifact["source"] != configuration():
        raise ValueError("Prompt or encoder mismatch")
    vectors = np.asarray(artifact["directions"], dtype=float)
    if vectors.shape != (len(CLASSES), WIDTH) or not np.allclose(
        np.linalg.norm(vectors, axis=1), 1, atol=1e-6
    ):
        raise ValueError("Invalid visual prototypes")
    return vectors


def build(weights, fetch):
    # SentencePiece is only needed to regenerate this small checked-in artifact.
    import sentencepiece

    weights.mkdir(parents=True, exist_ok=True)
    for filename, expected in FILES.items():
        if fetch:
            fetch_asset(weights / filename, f"{SOURCE}/{filename}", expected)
        else:
            check(weights / filename, expected)
    tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(weights / "tokenizer.model"))
    texts = [s for name in CLASSES for s in PROMPTS[name]]
    ids = np.full((len(texts), 64), tokenizer.pad_id(), dtype=np.int64)
    for i, text in enumerate(texts):
        tokens = tokenizer.encode(text)[:63] + [tokenizer.eos_id()]
        ids[i, : len(tokens)] = tokens
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    ort.disable_telemetry_events()
    session = ort.InferenceSession(
        str(weights / "text.onnx"), options, providers=["CPUExecutionProvider"]
    )
    output = session.run(None, {session.get_inputs()[0].name: ids})[0].astype(float)
    groups = np.split(output, np.cumsum([len(PROMPTS[name]) for name in CLASSES])[:-1])
    means = np.stack([group.mean(axis=0) for group in groups])
    directions = means / np.linalg.norm(means, axis=1, keepdims=True)
    return {"source": configuration(), "directions": directions.round(8).tolist()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, default=Path(".aero/models/visual"))
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    save(args.output, build(args.weights, args.fetch))
    print("Visual prototype SHA-256", digest(load(args.output).tolist()))
