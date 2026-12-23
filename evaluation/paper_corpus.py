"""Fetch and verify the locked Step 19 paper corpus, then render reference crops."""

import argparse
import hashlib
import re
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pymupdf as pdf
from PIL import Image
from scipy.fft import dctn
from sklearn.model_selection import train_test_split

from aero.figure_reviews import LABELS
from aero.figure_types import classify
from aero.models import Chunk
from evaluation.routing_audit import read

DATA = Path(__file__).parent / "data" / "step19"
ROOT = Path(".aero/step19")
BY = "https://creativecommons.org/licenses/by/4.0/"
RAW = "https://raw.githubusercontent.com/"
PMLR = RAW + "mlresearch/mlresearch.github.io/f77706d604cdbc2f87035177122de4fa7a62bcaf/"
POLICY = {
    "faq.html": "afde516ffff769e3d5a72502644974a7dcdc0db631a6d6e8e320ef75f07d403b",
    "pmlr-license-agreement.pdf": "3a3eac0ebdded57660c12c59028c5429b6d2b328be2c6fde534a104438444c31",
}


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def normalize(s):
    return "".join(c for c in unicodedata.normalize("NFKD", s.casefold()) if c.isalnum())


def manifest():
    papers = read(DATA / "papers.json")
    figures = read(DATA / "figures.json")
    validate(papers, figures)
    return papers, figures


def validate(papers, figures):
    for field in ("id", "article", "title", "sha256", "text_sha256", "source"):
        values = [normalize(p[field]) for p in papers]
        if not all(values) or len(set(values)) != len(values):
            raise ValueError(f"Missing or duplicate paper {field}")
    if len(papers) != 50 or any(p["license"] != "CC-BY-4.0" for p in papers):
        raise ValueError("Expected 50 CC BY 4.0 papers")
    for p in papers:
        key = p["id"]
        if not re.fullmatch(r"joss\.\d{5}|v\d+-[a-z0-9-]+", key):
            raise ValueError("Unsafe paper ID")
        repo = (
            "openjournals/joss-papers"
            if key.startswith("joss.")
            else "mlresearch/" + key.split("-")[0]
        )
        for url in (p["source"], p["metadata"]):
            if (
                not re.fullmatch(re.escape(RAW + repo) + r"/[0-9a-f]{40}/[\w./-]+", url)
                or ".." in url
            ):
                raise ValueError(f"Unpinned source for {key}")
    ordered = sorted(papers, key=lambda p: p["id"])
    _, test = train_test_split(
        [p["id"] for p in ordered],
        test_size=15,
        stratify=[p["topic"] for p in ordered],
        random_state=42,
    )
    if any(p["split"] != ("test" if p["id"] in test else "development") for p in papers):
        raise ValueError("Unexpected holdout membership")
    if {f["paper"] for f in figures} != {p["id"] for p in papers}:
        raise ValueError("Every paper must have a reference")
    for field in ("id", "sha256"):
        if len({f[field] for f in figures}) != len(figures):
            raise ValueError(f"Duplicate figure {field}")
    if any(f["label"] not in LABELS or f["id"] != f"{f['paper']}-{f['num']}" for f in figures):
        raise ValueError("Invalid figure reference")


def sources(root, papers):
    for name, checksum in POLICY.items():
        yield root / name, PMLR + name, checksum
    for p in papers:
        yield root / (p["id"] + ".pdf"), p["source"], p["sha256"]
        yield root / (p["id"] + ".meta"), p["metadata"], p["metadata_sha256"]


def verified(path, checksum):
    if path.is_symlink() or not path.is_file() or sha(blob := path.read_bytes()) != checksum:
        raise ValueError(f"Missing or modified {path}")
    return blob


def fetch(item):
    path, url, checksum = item
    if path.exists():
        verified(path, checksum)
        return
    with urlopen(url, timeout=60) as response:
        blob = response.read(40_000_000)
    if sha(blob) != checksum:
        raise ValueError(f"Unexpected publisher bytes for {path.name}")
    with path.open("xb") as stream:
        stream.write(blob)


def check_policy(root):
    faq, agreement = (verified(root / name, checksum) for name, checksum in POLICY.items())
    with pdf.open(stream=agreement, filetype="pdf") as doc:
        terms = " ".join(doc[0].get_text().split())
    if (
        b"pmlr-license-agreement.pdf" not in faq
        or "creativecommons.org/licenses/by/4.0/legalcode" not in terms
    ):
        raise ValueError("Missing PMLR publication agreement")


def check_license(paper, metadata, first):
    key = paper["id"]
    # JOSS prints the article grant before Summary. The body may separately
    # license software or data (e.g. SunPeek's dataset is CC BY-SA).
    notice = re.split(r"\bSummary\b", first, maxsplit=1)[0] if key.startswith("joss.") else first
    if paper["license"] != "CC-BY-4.0" or re.search(
        r"all rights reserved|cc[ -]by[ -](?:nc|nd|sa)\b|creativecommons.org/licenses/by-",
        notice,
        re.IGNORECASE,
    ):
        raise ValueError(f"Conflicting license for {key}")
    if key.startswith("joss."):
        article = ET.fromstring(metadata)
        link = article.find(".//permissions/license")
        if (
            link is None
            or link.get("{http://www.w3.org/1999/xlink}href") != BY
            or article.findtext('.//article-id[@pub-id-type="doi"]') != "10.21105/" + key
            or "Creative Commons Attribution 4.0 International License" not in notice
        ):
            raise ValueError(f"Missing CC BY article license for {key}")
        evidence = "article"
    else:
        volume, slug = key.split("-", 1)
        fields = dict(
            re.findall(r"^(id|volume|pdf|publisher): (.+)$", metadata.decode(), re.MULTILINE)
        )
        if (
            fields.get("publisher") != "PMLR"
            or fields.get("id") != slug
            or fields.get("volume", "").strip("'") != volume[1:]
            or not fields.get("pdf", "").endswith(f"/{slug}/{slug}.pdf")
            or not paper["source"].endswith(f"/{slug}/{slug}.pdf")
        ):
            raise ValueError(f"Missing PMLR publication record for {key}")
        evidence = (
            "article" if "creativecommons.org/licenses/by/4.0/" in first else "publisher agreement"
        )
    if paper["evidence"] != evidence:
        raise ValueError(f"Unverified license basis for {key}")


def crop(page, fig):
    box = pdf.Rect(fig["box"])
    if box.is_empty or not page.rect.contains(box) or 4 * box.get_area() > 10_000_000:
        raise ValueError("Invalid crop")
    pix = page.get_pixmap(clip=box, matrix=pdf.Matrix(2, 2), alpha=False)
    blob = pix.tobytes("png")
    if sha(blob) != fig["sha256"]:
        raise ValueError(f"Changed figure {fig['id']}")
    # Match the published caption independently of the AI reference.
    prefix = re.compile(rf"^(?:Figure|Fig\.)\s*{fig['num']}[.:]\s+")
    caption = next(
        (" ".join(b[4].split()) for b in page.get_text("blocks") if prefix.match(b[4])), ""
    )
    if not caption:
        raise ValueError(f"Caption not found for {fig['id']}")
    chunk = Chunk(
        id=fig["id"],
        document_id=fig["paper"],
        filename=fig["paper"] + ".pdf",
        version=1,
        text="",
        modality="image",
        metadata={"caption": caption[:350]},
    )
    rule = classify(chunk, {}, None)[0]
    image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    array = np.asarray(image.convert("L").resize((32, 32)))
    coeff = dctn(array, norm="ortho")[:8, :8]
    return blob, rule, coeff > np.median(coeff), caption[:350]


def prepare(root):
    papers, figures = manifest()
    check_policy(root)
    by_paper = defaultdict(list)
    for f in figures:
        by_paper[f["paper"]].append(f)
    rows = []
    fingerprints = {}
    for p in papers:
        key = p["id"]
        meta = verified(root / (key + ".meta"), p["metadata_sha256"])
        blob = verified(root / (key + ".pdf"), p["sha256"])
        with pdf.open(stream=blob, filetype="pdf") as doc:
            text = " ".join(page.get_text() for page in doc)
            if (
                len(doc) != p["pdf_pages"]
                or normalize(p["title"]) not in normalize(text[:3000])
                or sha(normalize(text).encode()) != p["text_sha256"]
            ):
                raise ValueError(f"Paper content mismatch for {key}")
            check_license(p, meta, " ".join(doc[0].get_text().split()))
            for f in by_paper[key]:
                if not 1 <= f["page"] <= len(doc):
                    raise ValueError("Invalid page")
                pixels, rule, signature, caption = crop(doc[f["page"] - 1], f)
                for old, other in fingerprints.items():
                    if np.count_nonzero(signature != other) < 9:
                        raise ValueError(f"Inspect similar figures {old} and {f['id']}")
                fingerprints[f["id"]] = signature
                rows.append(
                    {**f, "rule": rule, "pixels": pixels, "caption": caption, "split": p["split"]}
                )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    papers, _ = manifest()
    if args.fetch:
        args.root.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(fetch, sources(args.root, papers)))
    rows = prepare(args.root)
    print("Verified papers", dict(Counter(p["split"] for p in papers)))
    print("License evidence", dict(Counter(p["evidence"] for p in papers)))
    print("Unique crops", dict(Counter(r["split"] for r in rows)))
