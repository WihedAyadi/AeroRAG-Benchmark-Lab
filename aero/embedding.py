"""CPU sentence embeddings. Window long passages instead of dropping their tail."""

from functools import lru_cache
from threading import Lock

import numpy as np
import onnxruntime as ort
from cachetools import LRUCache
from tokenizers import Tokenizer

from .weights import ROOT, verified

ENGINE = "all-MiniLM-L6-v2@c9745ed/ONNX-fp32/mean-256"
_lock = Lock()


@lru_cache(maxsize=1)
def _model():
    if not verified():
        raise RuntimeError("Missing or damaged model. Run python -m aero.weights")
    tokenizer = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=256)
    tokenizer.no_padding()
    ort.disable_telemetry_events()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    session = ort.InferenceSession(
        str(ROOT / "model.onnx"), opts, providers=["CPUExecutionProvider"]
    )
    return tokenizer, session


def _batch(texts):
    tok, model = _model()
    windows = []
    for i, text in enumerate(texts):
        enc = tok.encode(text)
        windows.extend((i, w.ids) for w in [enc, *enc.overflowing])
    sums = np.zeros((len(texts), 384), np.float32)
    windows.sort(key=lambda item: len(item[1]))
    for start in range(0, len(windows), 16):
        batch = windows[start : start + 16]
        ids = np.zeros((len(batch), len(batch[-1][1])), np.int64)
        mask = np.zeros_like(ids)
        for j, (_, row) in enumerate(batch):
            ids[j, : len(row)] = row
            mask[j, : len(row)] = 1
        hidden = model.run(
            None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        )[0]
        for j, (i, row) in enumerate(batch):
            sums[i] += hidden[j, : len(row)].sum(axis=0)
    return sums / np.maximum(np.linalg.norm(sums, axis=1, keepdims=True), 1e-12)


_cache = LRUCache(maxsize=8192)


def encode(texts: list[str]) -> np.ndarray:
    if not texts:
        return np.empty((0, 384), np.float32)
    with _lock:
        found = {t: _cache[t] for t in texts if t in _cache}
    missing = list(dict.fromkeys(t for t in texts if t not in found))
    if missing:
        new = dict(zip(missing, _batch(missing), strict=True))
        with _lock:
            _cache.update(new)
        found.update(new)
    return np.stack([found[t] for t in texts])
