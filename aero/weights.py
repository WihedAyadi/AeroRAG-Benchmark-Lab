"""Fetch a pinned data-only distribution, without installing or running npm code."""

import base64
import hashlib
import tarfile
import tempfile
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1] / ".aero" / "models" / "minilm-c9745ed"
URL = "https://registry.npmjs.org/@xcidos/genesis-memory-model/-/genesis-memory-model-0.1.0-alpha.1.tgz"
SRI = "kCEWeIgZnHWzmU7MYVce9bKRDC5QzHGzRWHYZy2palhJkWkDPb1pVPmablxciyDZxkrre9nk+QcGz1HL3WvZSA=="
FILES = {"model.onnx": "package/onnx/model.onnx", "tokenizer.json": "package/tokenizer.json"}

HASHES = {
    "model.onnx": "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
}


def verified():
    return all(
        (ROOT / name).is_file() and hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest
        for name, digest in HASHES.items()
    )


def install():
    if verified():
        print("Verified MiniLM and tokenizer")
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile() as f:
        digest = hashlib.sha512()
        with urlopen(URL, timeout=90) as response:
            while block := response.read(1024 * 1024):
                digest.update(block)
                f.write(block)
        if digest.digest() != base64.b64decode(SRI):
            raise ValueError("MiniLM archive checksum mismatch")
        f.seek(0)
        with tarfile.open(fileobj=f, mode="r:gz") as tar:
            for name, member in FILES.items():
                data = tar.extractfile(member).read()
                if hashlib.sha256(data).hexdigest() != HASHES[name]:
                    raise ValueError(f"Unexpected {name}")
                tmp = ROOT / (name + ".tmp")
                tmp.write_bytes(data)
                tmp.replace(ROOT / name)


if __name__ == "__main__":
    install()
