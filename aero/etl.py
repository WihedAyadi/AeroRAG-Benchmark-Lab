"""Turn extracted records into validated, traceable search chunks before publication."""

import math
import re
from dataclasses import dataclass, field
from hashlib import file_digest, sha256
from pathlib import Path
from unicodedata import normalize

from .models import Chunk, Origin


@dataclass
class Record:
    text: str
    modality: str
    page: int | None
    section: str
    bbox: list[float] | None = None
    asset_id: str | None = None
    metadata: dict = field(default_factory=dict)


def parser_version(path: Path) -> int:
    # Re-uploading a legacy document upgrades it once, without changing existing catalogs.
    ext = path.suffix.lower()
    if ext == ".pdf":
        return 12
    if ext in {".docx", ".png", ".jpg", ".jpeg"}:
        return 7
    return 2


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def canonical(text: str) -> str:
    if "\x00" in text:
        raise ValueError("Unexpected NUL in extracted text")
    return normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))


def _table(metadata, csv):
    header, rows = metadata.get("header"), metadata.get("rows")
    if not header or not isinstance(rows, list):
        raise ValueError("Missing table header or rows")
    if csv and not any(cell.strip() for cell in header):
        raise ValueError("CSV header is blank")
    if csv and any(len(row) != len(header) for row in rows):
        raise ValueError("CSV row width differs from the header. Keep missing cells empty.")

    # PDF merged cells may be None. Keep them distinct from empty CSV strings.
    def cells(row):
        return [canonical(cell) if cell is not None else None for cell in row]

    return {**metadata, "header": cells(header), "rows": [cells(row) for row in rows]}


def _check_visual(asset, assets, checked, suffix=".png"):
    if not isinstance(asset, str) or not re.fullmatch(r"[0-9a-f]{64}" + re.escape(suffix), asset):
        raise ValueError("Invalid visual asset reference")
    if asset not in checked:
        path = assets / asset
        if path.is_symlink() or not path.is_file() or checksum(path) != path.stem:
            raise ValueError("Missing or corrupted visual asset")
        checked.add(asset)


def transform(
    records, pages, path, document_id, version, assets, digest, *, original_id=None
) -> list[Chunk]:
    """Preserve record order, printed values and source locations across normalization."""
    if not records:
        raise ValueError("Empty document. No indexable content found.")
    chunks = []
    checked = set()
    for i, record in enumerate(records):
        text = canonical(record.text)
        if not text.strip():
            raise ValueError("Empty search record")
        if record.page is not None and not 1 <= record.page <= pages:
            raise ValueError("Invalid source page")
        if record.bbox is not None:
            box = record.bbox
            if (
                len(box) != 4
                or not all(map(math.isfinite, box))
                or box[0] >= box[2]
                or box[1] >= box[3]
            ):
                raise ValueError("Invalid source coordinates")
        asset = record.asset_id
        metadata = record.metadata
        if record.modality in {"image", "scan"}:
            _check_visual(asset, assets, checked)
            if "geometry_id" in metadata:
                _check_visual(metadata["geometry_id"], assets, checked, ".json")
            if "detail_id" in metadata:
                _check_visual(metadata["detail_id"], assets, checked)
            chart = metadata.get("bar_chart")
            if chart is not None and (
                not chart.get("series")
                or not chart.get("rows")
                or any(len(row) != 1 + len(chart["series"]) for row in chart["rows"])
            ):
                raise ValueError("Chart values do not match the series labels")
        elif asset is not None:
            raise ValueError("Unexpected asset on a non-visual record")
        if record.modality == "table":
            metadata = _table(metadata, path.suffix.lower() == ".csv")
        key = f"{document_id}:{version}:{i}:{text}:{asset}"
        chunks.append(
            Chunk(
                id=sha256(key.encode()).hexdigest()[:24],
                document_id=document_id,
                filename=path.name,
                version=version,
                text=text,
                page=record.page,
                section=canonical(record.section),
                modality=record.modality,
                bbox=record.bbox,
                asset_id=asset,
                metadata=metadata,
                origin=Origin(
                    original_id=original_id,
                    source_sha256=digest,
                    parser_version=parser_version(path),
                    record=i + 1,
                    method=metadata.get("text_source", "native"),
                ),
            )
        )
    return chunks
