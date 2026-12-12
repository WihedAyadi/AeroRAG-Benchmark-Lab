"""Synthetic benchmark questions, now a regression set after initial error review. Fixed reference values checked against source chunks."""

import re

from aero.models import BenchmarkCase, Chunk

# Gold locators are filename + exact normalized evidence fragment, never retriever output.
CASES = [
    ("identifier", "What is the serial number of fan AX-410?", "SN-731", {"fan.md": "SN-731"}),
    ("identifier", "Which housing pairs with fan AX-410?", "HX-240", {"fan.md": "HX-240"}),
    ("identifier", "Which bench is assigned to fan AX-410?", "BR-62", {"fan.md": "BR-62"}),
    (
        "identifier",
        "Where is crate CR-135 destined?",
        "Gallery Rose",
        {"transfer.txt": "Gallery Rose"},
    ),
    (
        "semantic",
        "What reduces sound from the exhibit fan?",
        "Cork lining",
        {"materials.txt": "Cork lining"},
    ),
    (
        "semantic",
        "What lets visitors view the display while it is closed?",
        "transparent cover",
        {"materials.txt": "transparent cover"},
    ),
    (
        "semantic",
        "Where can I find the linen wraps?",
        "Locker Birch",
        {"storage.txt": "Locker Birch"},
    ),
    ("semantic", "What is the Lark rotor made of?", "paper", {"lark.pdf": "paper rotor"}),
    ("semantic", "When did the Lark exhibition open?", "June", {"lark.pdf": "June"}),
    (
        "multi-hop",
        "Which team owns the bench assigned to fan AX-410?",
        "Solstice",
        {"fan.md": "BR-62", "bench.txt": "BR-62 belongs to the Solstice team"},
    ),
    (
        "multi-hop",
        "What mass is listed for the housing paired with fan AX-410?",
        "62 g",
        {"fan.md": "HX-240", "parts.csv": "62 g"},
    ),
    (
        "multi-hop",
        "Where is the Meridian crate going according to its transfer note?",
        "Gallery Rose",
        {"dispatch.pdf": "CR-135", "transfer.txt": "Gallery Rose"},
    ),
    ("table", "What mass is listed for housing HX-240?", "62 g", {"parts.csv": "62 g"}),
    ("table", "What is the mass of panel PN-360?", "48 g", {"parts.csv": "48 g"}),
    ("table", "Which finish is listed for plate PL-205?", "satin", {"parts.csv": "satin"}),
    (
        "image",
        "Which bay is printed on the Kestrel diagram?",
        "Bay Delta",
        {"map.png": "Bay Delta"},
    ),
    (
        "image",
        "Which lane is shown on the Kestrel diagram?",
        "Lane Amber",
        {"map.png": "Lane Amber"},
    ),
    ("image", "Which zone appears in the Kestrel image?", "Zone Coral", {"map.png": "Zone Coral"}),
    (
        "scan",
        "What is the Meridian crate identifier on the dispatch scan?",
        "CR-135",
        {"dispatch.pdf": "CR-135"},
    ),
    ("scan", "Which packing list is on the dispatch scan?", "Violet", {"dispatch.pdf": "Violet"}),
    (
        "conflict",
        "Which two Juniper exhibit labels appear in catalog revisions A and B?",
        "Copper | Indigo",
        {"catalog-a.txt": "Copper", "catalog-b.txt": "Indigo"},
    ),
    (
        "update",
        "Where is the Zephyr exhibit crate held now?",
        "Depot East",
        {"status.txt": "Depot East"},
    ),
    ("unanswerable", "What is the warranty fee for fan AX-410?", "", {}),
    ("unanswerable", "Who designed the Lark rotor?", "", {}),
    ("unanswerable", "Where is the Borealis telescope?", "", {}),
    ("unanswerable", "What is the price of panel PN-360?", "", {}),
]


def contains(text: str, phrase: str) -> bool:
    """Match complete values, allowing whitespace and case differences only."""
    normalized = " ".join(text.casefold().split())
    return bool(re.search(r"(?<![\w-])" + re.escape(phrase.casefold()) + r"(?![\w-])", normalized))


class LabeledCase(BenchmarkCase):
    """Map every required chunk to its reference value or linking phrase."""

    support_fragments: dict[str, str]


def resolve(chunks: list[Chunk], definitions=CASES, *, prefix="Q") -> list[LabeledCase]:
    cases = []
    for n, (category, question, reference, sources) in enumerate(definitions, 1):
        matches = []
        for name, fragment in sources.items():
            found = [
                chunk
                for chunk in chunks
                if chunk.filename == name and contains(chunk.text, fragment)
            ]
            if len(found) != 1:
                raise ValueError(
                    f"{prefix}{n:02} needs exactly one match for {name} / {fragment!r}, found {len(found)}. Check OCR and segmentation."
                )
            matches.extend(found)
        if reference and not all(
            any(contains(c.text, value) for c in matches) for value in reference.split(" | ")
        ):
            raise ValueError(f"{prefix}{n:02} missing reference answer in evidence")
        modality = next((c.modality for c in matches if c.modality != "text"), "text")
        if category in ("scan", "image", "table") and category != modality:
            raise ValueError(f"{prefix}{n:02} requires {category} evidence, got {modality}")
        locations = [c.filename + (f" p.{c.page}" if c.page else "") for c in matches]
        cases.append(
            LabeledCase(
                support_fragments={c.id: sources[c.filename] for c in matches},
                id=f"{prefix}{n:02}",
                question=question,
                reference=reference,
                relevant=[c.id for c in matches],
                category=category,
                answerable=bool(sources),
                expected="answered" if sources else "abstained",
                modality=modality,
                provenance="Synthetic Kite exhibits / "
                + (", ".join(locations) or "absent from corpus"),
            )
        )
    return cases
