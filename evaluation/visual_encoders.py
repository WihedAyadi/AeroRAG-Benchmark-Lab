"""Checksum-pinned, CPU-only image features for the optional visual benchmark."""

import hashlib
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort
from PIL import Image


@dataclass(frozen=True)
class Encoder:
    url: str
    sha256: str
    size: int
    width: int
    mean: tuple[float, ...]
    std: tuple[float, ...]


ENCODERS = {
    "dino": Encoder(
        "https://github.com/yichuSpace/yichu-expert-components/releases/download/expert-onnx-v1/dinov2-small.onnx",
        "f22797eabf810a75e41de68d378541ebea372122b25c4ce3ef25ff618250c20a",
        224,
        384,
        (0.485, 0.456, 0.406),
        (0.229, 0.224, 0.225),
    ),
    "clip": Encoder(
        "https://github.com/seanyao/filmroll-models/releases/download/models-v1/vit-b-16.img.fp32.onnx",
        "2fa65b2a5e3f5c7c16a26a88d361f7ae42545e233cf53121c1bc81a1055b301f",
        224,
        512,
        (0.48145466, 0.4578275, 0.40821073),
        (0.26862954, 0.26130258, 0.27577711),
    ),
    "siglip": Encoder(
        "https://github.com/arbaaz360/siglip2-base-onnx/releases/download/models-siglip2-base-v3/vision.onnx",
        "25c1825ef9c20d4f3ab5d20910afacf96f40496827264c28385f45d82ce00e60",
        256,
        768,
        (0.5,) * 3,
        (0.5,) * 3,
    ),
}


def check(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Wrong checksum for {path.name}")


def fetch(weights, names=None):
    weights.mkdir(parents=True, exist_ok=True)
    for name in ENCODERS if names is None else names:
        spec = ENCODERS[name]
        fetch_asset(weights / f"{name}.onnx", spec.url, spec.sha256)


def fetch_asset(dest, url, expected):
    """Stream the pinned file and verify it before publishing a local copy."""
    weights = dest.parent
    if dest.exists():
        check(dest, expected)
        return
    with NamedTemporaryFile(dir=weights, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        with urlopen(url, timeout=180) as source, path.open("wb") as f:
            while block := source.read(1024**2):
                f.write(block)
                if f.tell() > 400 * 1024**2:
                    raise ValueError("Encoder file too large")
        check(path, expected)
        path.replace(dest)
    finally:
        path.unlink(missing_ok=True)


def preprocess(blob, spec):
    with Image.open(BytesIO(blob), formats=["PNG", "JPEG"]) as im:
        if im.width * im.height > 10_000_000:
            raise ValueError("Image exceeds 10 million pixels")
        canvas = Image.new("RGBA", im.size, "white")
        canvas.alpha_composite(im.convert("RGBA"))
        # Retain the full plot, including labels and legends along the edges.
        pixels = canvas.convert("RGB").resize((spec.size, spec.size), Image.Resampling.BICUBIC)
        x = (np.asarray(pixels) / 255 - spec.mean) / spec.std
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32)


def load(weights, name):
    spec = ENCODERS[name]
    path = weights / f"{name}.onnx"
    check(path, spec.sha256)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    ort.disable_telemetry_events()
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    key = session.get_inputs()[0].name

    def encode(blob):
        value = session.run(None, {key: preprocess(blob, spec)})[0]
        vector = value[0, 0] if name == "dino" else value[0]
        norm = np.linalg.norm(vector)
        if vector.shape != (spec.width,) or not np.isfinite(norm) or norm == 0:
            raise ValueError(f"Invalid embedding from {name}")
        return vector / norm

    return encode
