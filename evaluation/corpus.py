"""Generate the original, fictional Kite exhibit records. No external data."""

from pathlib import Path

import pymupdf as pdf

OLD = "Synthetic status. The Zephyr exhibit crate is held at Depot West."
TEXT = {
    "fan.md": """# Synthetic exhibit manifest
The serial number of fan AX-410 is SN-731.
The Kestrel exhibit pairs fan AX-410 with housing HX-240.
Fan AX-410 is assigned to bench BR-62.""",
    "bench.txt": """Synthetic bench register. Bench BR-62 belongs to the Solstice team.
The Solstice team stores its exhibit records in Archive North.""",
    "materials.txt": """Synthetic materials brief. Cork lining muffles noise from the exhibit fan.
The transparent cover allows visitors to see the display without opening it.""",
    "parts.csv": """component,mass,finish
housing HX-240,62 g,matte
panel PN-360,48 g,gloss
plate PL-205,35 g,satin""",
    "catalog-a.txt": "Synthetic catalog revision A. The Juniper exhibit label is Copper.",
    "catalog-b.txt": "Synthetic catalog revision B. The Juniper exhibit label is Indigo.",
    "status.txt": "Synthetic status. The Zephyr exhibit crate is held at Depot East.",
    "transfer.txt": "Synthetic transfer note. The destination of crate CR-135 is Gallery Rose.",
    "storage.txt": "Synthetic inventory. The linen wraps are stored in Locker Birch.",
}


def _card(lines: list[str]) -> bytes:
    # Base-14 fonts avoid dependencies on the host font inventory.
    with pdf.open() as card:
        page = card.new_page(width=600, height=240)
        for i, line in enumerate(lines):
            page.insert_text((36, 56 + i * 65), line, fontname="hebo", fontsize=29)
        return page.get_pixmap(matrix=pdf.Matrix(2, 2)).tobytes("png")


def build(directory: Path):
    """Write the latest version to a new or empty directory."""
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError(f"Choose an empty demo folder: {directory}")
    for name, body in TEXT.items():
        (directory / name).write_text(body + "\n", encoding="utf-8")
    (directory / "map.png").write_bytes(
        _card(
            [
                "Kestrel diagram (synthetic)",
                "Bay Delta    --->    Zone Coral",
                "Lane Amber",
            ]
        )
    )
    with pdf.open() as doc:
        page = doc.new_page(width=600, height=240)
        page.insert_image(
            page.rect,
            stream=_card(
                [
                    "Synthetic dispatch scan",
                    "Meridian crate CR-135",
                    "Packing list: Violet",
                ]
            ),
        )
        doc.save(directory / "dispatch.pdf", no_new_id=True)
    with pdf.open() as doc:
        for line in ("The Lark display uses a paper rotor.", "The Lark exhibit opened in June."):
            page = doc.new_page()
            page.insert_text((50, 65), "Synthetic museum notes", fontsize=16)
            page.insert_text((50, 100), line, fontsize=13)
        doc.save(directory / "lark.pdf", no_new_id=True)
