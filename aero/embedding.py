"""CPU sentence embeddings. Window long passages instead of dropping their tail."""

import os
from functools import lru_cache
from hashlib import sha256
from threading import Lock

import numpy as np
import onnxruntime as ort
from cachetools import LRUCache
from tokenizers import Tokenizer

from .weights import ROOT, verified

ENGINE = "all-MiniLM-L6-v2@c9745ed/ONNX-fp32/mean-256"
_lock = Lock()


def settings():
    """Read at startup. Only the execution policy changes, never the embedding format."""
    threads = os.getenv("AERO_ONNX_THREADS", "2")
    spin = os.getenv("AERO_ONNX_SPIN", "1")
    if (
        not threads.isascii()
        or not threads.isdecimal()
        or len(threads) > 3
        or not 1 <= int(threads) <= 256
    ):
        raise ValueError("AERO_ONNX_THREADS must be an integer from 1 to 256")
    if spin not in ("0", "1"):
        raise ValueError("AERO_ONNX_SPIN must be 0 or 1")
    return int(threads), int(spin)


@lru_cache(maxsize=1)
def _model():
    return new_session(*settings())


def new_session(threads, spin):
    if not verified():
        raise RuntimeError("Missing or damaged model. Run python -m aero.weights")
    tokenizer = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=256)
    tokenizer.no_padding()
    ort.disable_telemetry_events()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.add_session_config_entry("session.intra_op.allow_spinning", str(spin))
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    session = ort.InferenceSession(
        str(ROOT / "model.onnx"), opts, providers=["CPUExecutionProvider"]
    )
    return tokenizer, session


def _batch(texts, *, session=None):
    tok, model = session if session is not None else _model()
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
    keys = [sha256((ENGINE + "\0" + text).encode()).digest() for text in texts]
    with _lock:
        found = {key: _cache[key] for key in keys if key in _cache}
    missing = {k: t for k, t in zip(keys, texts, strict=True) if k not in found}
    if missing:
        new = dict(zip(missing, _batch(list(missing.values())), strict=True))
        with _lock:
            _cache.update(new)
        found.update(new)
    return np.stack([found[key] for key in keys])


def passage_vectors(texts, directory):
    """Restore exactly one ordered snapshot. Never unpickle a cache file."""
    path = directory / "passages.bin"
    key = sha256(ENGINE.encode())
    for text in texts:
        key.update(sha256(text.encode()).digest())
    if path.is_file() and path.stat().st_size == 64 + len(texts) * 384 * 4:
        raw = path.read_bytes()
        if raw[:32] == key.digest() and raw[32:64] == sha256(raw[64:]).digest():
            return np.frombuffer(raw, dtype="<f4", offset=64).reshape(-1, 384).copy()
    vectors = encode(texts)
    raw = vectors.astype("<f4", copy=False).tobytes()
    tmp = directory / "passages.tmp"
    tmp.write_bytes(key.digest() + sha256(raw).digest() + raw)
    tmp.replace(path)
    return vectors
