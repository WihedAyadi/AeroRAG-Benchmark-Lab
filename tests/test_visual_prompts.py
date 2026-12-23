import hashlib
from io import BytesIO

import numpy as np
import pytest

from evaluation import visual_encoders as enc
from evaluation import visual_prompts as prompts
from evaluation.routing_audit import read, save


def test_prototypes_are_pinned_finite_and_in_label_order(tmp_path):
    directions = prompts.load()
    assert directions.shape == (6, enc.ENCODERS["siglip"].width)
    assert np.allclose(np.linalg.norm(directions, axis=1), 1)
    assert set(prompts.CLASSES) == prompts.CUES.keys()
    artifact = read(prompts.ROOT)
    artifact["source"]["classes"].reverse()
    save(tmp_path / "wrong.json", artifact)
    with pytest.raises(ValueError, match="mismatch"):
        prompts.load(tmp_path / "wrong.json")
    artifact["source"] = prompts.configuration()
    artifact["directions"][0] = [0] * prompts.WIDTH
    save(tmp_path / "empty.json", artifact)
    with pytest.raises(ValueError, match="prototypes"):
        prompts.load(tmp_path / "empty.json")


def test_caption_cues_can_abstain_or_support_several_interpretations():
    def cues(text):
        return {k for k, v in zip(prompts.CLASSES, prompts.caption_votes(text), strict=True) if v}

    assert not cues("")
    assert not cues("processing and stagecraft " + "X" * 170 + " workflow")
    assert cues("FIG. 4: T-SNE scatterplot") == {"Scatter plot"}
    assert cues("Figure 1. Block diagram of the processing pipeline") == {
        "Architecture",
        "Flowchart",
    }


def test_download_rejects_modified_file_before_publishing(tmp_path, monkeypatch):
    fake = tmp_path / "text.onnx"
    monkeypatch.setattr(enc, "urlopen", lambda *a, **kw: BytesIO(b"content"))
    with pytest.raises(ValueError, match="checksum"):
        enc.fetch_asset(fake, "unused", "bad")
    assert not list(tmp_path.iterdir())
    enc.fetch_asset(fake, "unused", hashlib.sha256(b"content").hexdigest())
    assert fake.read_bytes() == b"content"
