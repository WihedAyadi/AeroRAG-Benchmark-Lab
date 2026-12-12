"""A second synthetic Kite collection, separate from the reviewed regression documents."""

from .corpus import _card

DOCUMENTS = {
    "lantern.md": """# Lantern exhibit
Lantern LT-812 has serial number SN-935.
Lantern LT-812 travels in crate CX-715.""",
    "shipping.txt": "Crate CX-715 is destined for Gallery Pine.",
    "labels.csv": """label,mass,finish
label LB-610,34 g,bronze
label LB-620,51 g,silver
label LB-630,46 g,ivory""",
    "acoustics.txt": "A felt curtain dampens echoes in the listening room.",
    "staging.txt": "Spare frames for the Iris exhibit are stored in Cabinet Ash.",
}

CASES = [
    (
        "identifier",
        "What is the serial number of lantern LT-812?",
        "SN-935",
        {"lantern.md": "SN-935"},
    ),
    (
        "semantic",
        "Where are spare Iris frames kept?",
        "Cabinet Ash",
        {"staging.txt": "Cabinet Ash"},
    ),
    ("table", "What mass is listed for label LB-620?", "51 g", {"labels.csv": "51 g"}),
    ("table", "What finish is listed for label LB-630?", "ivory", {"labels.csv": "ivory"}),
    (
        "image",
        "Which gate is printed on the Heron diagram?",
        "Gate Birch",
        {"heron.png": "Gate Birch"},
    ),
    ("image", "Which hall is shown on the Heron diagram?", "Hall Ruby", {"heron.png": "Hall Ruby"}),
    (
        "semantic",
        "What reduces echoes in the listening room?",
        "felt curtain",
        {"acoustics.txt": "felt curtain"},
    ),
    (
        "multi-hop",
        "Which gallery is the crate carrying lantern LT-812 destined for?",
        "Gallery Pine",
        {"lantern.md": "CX-715", "shipping.txt": "Gallery Pine"},
    ),
    ("unanswerable", "Who designed lantern LT-812?", "", {}),
    ("unanswerable", "What is the price of label LB-610?", "", {}),
]


def build(directory):
    directory.mkdir()
    for name, text in DOCUMENTS.items():
        (directory / name).write_text(text + "\n", encoding="utf-8")
    (directory / "heron.png").write_bytes(_card(["Heron diagram", "Gate Birch", "Hall Ruby"]))
