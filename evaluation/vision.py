"""Optional local Ollama check with identical prompts and mirrored arrow images."""

import io
import re
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf
from dotenv import load_dotenv
from PIL import Image, ImageDraw

from aero import ollama
from aero.lab import Lab
from aero.models import QueryConfig

QUESTION = (
    "In Figure 6, which direction does the blue arrow point? Give the direction and a citation."
)


def diagram(path, direction):
    image = Image.new("RGB", (800, 600), "white")
    ImageDraw.Draw(image).polygon(
        [(70, 210), (480, 210), (480, 85), (745, 300), (480, 515), (480, 390), (70, 390)],
        fill="#1346aa",
    )
    if direction == "left":
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    output = io.BytesIO()
    image.save(output, format="PNG")
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_image(pymupdf.Rect(30, 60, 530, 435), stream=output.getvalue())
        page.insert_text((30, 455), "Figure 6. A single blue arrow.")
        doc.save(path)


def check(lab, path):
    cfg = QueryConfig(question=QUESTION, provider="ollama_vision", mode="E8")
    prompts = set()
    passed = True
    for direction in ("right", "left"):
        diagram(path, direction)
        if lab.ingest(path).stage != "ready":
            raise RuntimeError("Could not index the diagram.")
        result = lab.query(cfg)
        prompts.add(ollama.prompt(cfg.question, result.evidence))
        directions = set(re.findall(r"\b(?:right|left|up|down)\b", result.answer.lower()))
        ok = (
            result.status == "answered"
            and result.images_sent == 1
            and directions == {direction}
            and any(e.chunk.asset_id and e.chunk.id in result.citations for e in result.evidence)
        )
        print("PASS" if ok else "FAIL", direction, result.model, result.answer, flush=True)
        passed &= ok
    if len(prompts) != 1:
        raise RuntimeError("The text evidence differed between images.")
    return passed


def main():
    load_dotenv()
    if not ollama.installed(vision=True):
        raise SystemExit("Set AERO_OLLAMA_VISION_MODEL to an installed local vision tag.")
    with TemporaryDirectory() as tmp, closing(Lab(Path(tmp) / "index")) as lab:
        if not check(lab, Path(tmp) / "diagram.pdf"):
            raise SystemExit("Review the visual answers above.")


if __name__ == "__main__":
    main()
