"""Local document parsing. Input files are data, never paths to follow or instructions."""

import csv
import io
import os
import re
import shutil
from collections.abc import Callable, Iterable, Iterator
from hashlib import sha256
from itertools import groupby
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import docx
import pymupdf as pdf
import pytesseract
from docx.table import Table
from PIL import Image, ImageOps

from . import bar_charts, figures, spatial
from .elt import Chunking
from .etl import Record, checksum, transform
from .models import Chunk
from .pdf_figures import figure_regions
from .pdf_tables import grid_caption, grid_rows, ruled_tables

SUPPORTED = {".pdf", ".docx", ".txt", ".md", ".markdown", ".csv", ".png", ".jpg", ".jpeg"}
MAX_PIXELS = 16_000_000
MAX_BYTES = 32 * 1024**2
OCR_MISSING = (
    "OCR unavailable. Install tesseract-ocr and its English language pack, "
    "or set AERO_OCR_LANG to an installed language."
)


def segments(paragraphs: Iterable[str], target: int, overlap: int) -> Iterator[str]:
    """Pack paragraphs first. Only split inside a paragraph when it exceeds target."""
    if not 0 <= overlap < target <= 4096:
        raise ValueError("Require 0 <= AERO_OVERLAP_TOKENS < AERO_CHUNK_TOKENS <= 4096")
    current = []
    size = 0
    for paragraph in paragraphs:
        # Approximate whitespace tokens. Bound unbroken strings such as base64.
        words = re.findall(r"\S{1,128}", paragraph)
        if not words:
            continue
        if size and size + len(words) > target:
            yield "\n\n".join(current)
            carry = min(overlap, size, max(target - len(words), 0))
            current = [" ".join(" ".join(current).split()[-carry:])] if carry else []
            size = carry
        start = 0
        while len(words) - start > target:
            yield " ".join(words[start : start + target])
            start += target - overlap
        current.append(" ".join(words[start:]))
        size += len(words) - start
    if current:
        yield "\n\n".join(current)


class _Parser:
    def __init__(self, path, assets, progress, chunking):
        self.path = path
        self.assets = assets
        self.progress = progress
        self.target = chunking.chunk_tokens
        self.overlap = chunking.overlap
        self.records: list[Record] = []
        self.headings: dict[int, str] = {}
        self.page = None
        self.percent = 10
        self.warnings = []
        self.times = {"ocr_ms": 0.0, "segmentation_ms": 0.0, "image_ms": 0.0}
        self.paragraphs = []
        self.visuals = {}
        self.word_boxes = []
        self.stored = set()
        self.boundaries = {}
        self.total_chars = 0
        self.total_visual_bytes = 0

    def add(self, text, modality="text", **fields):
        self.total_chars += len(text)
        if self.total_chars > 8_000_000 or len(self.records) >= 5000:
            raise ValueError("Document exceeds text or chunk limit")
        self.records.append(
            Record(
                page=self.page,
                section=" / ".join(self.headings.values()),
                text=text,
                modality=modality,
                **fields,
            )
        )

    def flush(self):
        start = perf_counter()
        for text in segments(self.paragraphs, self.target, self.overlap):
            self.add(text)
        self.paragraphs.clear()
        self.times["segmentation_ms"] += (perf_counter() - start) * 1000

    def heading(self, level, title):
        self.flush()
        self.headings = {k: v for k, v in self.headings.items() if k < level}
        self.headings[level] = title[:250]
        self.paragraphs.append(title)

    def table(self, rows: Iterable[list], bbox=None, info=None):
        self.flush()
        start = perf_counter()
        rows = iter(rows)
        header = next(rows, [])
        if not header:
            return
        if len(header) > 500 or sum(len(x or "") for x in header) > 16000:
            raise ValueError("Table header is too large")
        batch = []
        info = info or {}
        prefix = info["caption"] + " — " if "caption" in info else ""
        formatted = [prefix + " | ".join(x or "" for x in header)]
        size = len(formatted[0].split())
        for row in rows:
            if len(row) > 500 or sum(len(x or "") for x in row) > 16000:
                raise ValueError("Table row is too large")
            line = " | ".join(x or "" for x in row)
            n = len(line.split())
            if batch and (size + n > self.target or len(batch) >= 100):
                self.add(
                    "\n".join(formatted),
                    "table",
                    bbox=bbox,
                    metadata={**info, "header": header, "rows": batch},
                )
                batch = []
                formatted = formatted[:1]
                size = len(formatted[0].split())
            batch.append(row)
            formatted.append(line)
            size += n
        if any(formatted):
            self.add(
                "\n".join(formatted),
                "table",
                bbox=bbox,
                metadata={**info, "header": header, "rows": batch},
            )
        self.times["segmentation_ms"] += (perf_counter() - start) * 1000

    def ocr(self, image, *, positions=False):
        if not shutil.which("tesseract"):
            if OCR_MISSING not in self.warnings:
                self.warnings.append(OCR_MISSING)
            return []
        self.progress("ocr", self.percent)
        start = perf_counter()
        try:
            data = pytesseract.image_to_data(
                image,
                config="--psm 11" if positions else "",
                lang=os.getenv("AERO_OCR_LANG", "eng"),
                output_type=pytesseract.Output.DICT,
                timeout=15,
            )
            words = [
                figures.Word(
                    word,
                    data["left"][i],
                    data["top"][i],
                    data["width"][i],
                    data["height"][i],
                    float(data["conf"][i]),
                    (data["block_num"][i], data["par_num"][i], data["line_num"][i]),
                )
                for i, word in enumerate(data["text"])
                if word.strip()
            ]
            self.word_boxes.extend(
                spatial.word_boxes(words, "sparse" if positions else "default", image.size)
            )
            if positions:
                return [(w.left + w.width / 2, w.y, w.confidence, w.text) for w in words]
            return words
        except pytesseract.TesseractError as exc:
            self.warnings.append(f"{OCR_MISSING} Page {self.page or 1}: {str(exc)[:200]}")
            return []
        except RuntimeError as exc:
            self.warnings.append(f"OCR failed on page {self.page or 1}: {str(exc)[:200]}")
            return []
        finally:
            self.times["ocr_ms"] += (perf_counter() - start) * 1000

    def read_visual(self, image, *, overlay):
        def sparse(im):
            return self.ocr(im, positions=True)

        if shutil.which("tesseract") and (chart := bar_charts.extract(image, sparse)):
            return bar_charts.describe(chart), {"bar_chart": chart}
        words = self.ocr(image)
        text = " ".join(w.text for w in words)
        if ranking := figures.ranking(words):
            return text, {"ranking": ranking}
        if words and (blocks := figures.diagram_blocks(image, sparse)):
            labels, colors = zip(*blocks, strict=True)
            return " | ".join(labels) + "\n" + text, {
                "diagram_labels": list(labels),
                "diagram_colors": list(colors),
            }
        if overlay and len(words) < 30:
            # Sparse vector lettering can be invisible to paragraph segmentation.
            labels = [
                s for _, _, conf, s in sparse(image) if conf >= 80 and any(c.isalnum() for c in s)
            ]
            if len(labels) > len(words):
                return " ".join(labels), {}
        # OCR restarts line numbers inside each paragraph and block. Keep
        # the complete key so adjacent label-value pairs stay on separate lines.
        return "\n".join(
            " ".join(w.text for w in row) for _, row in groupby(words, key=lambda w: w.line)
        ), {}

    def _write_asset(self, data, suffix):
        name = sha256(data).hexdigest() + suffix
        if name not in self.stored:
            self.total_visual_bytes += len(data)
            if self.total_visual_bytes > 256 * 1024**2:
                raise ValueError("Extracted images exceed 256 MiB")
            self.assets.mkdir(parents=True, exist_ok=True)
            (self.assets / name).write_bytes(data)
            self.stored.add(name)
        return name

    def visual(
        self,
        image,
        *,
        caption="",
        bbox=None,
        scan=False,
        layer="",
        overlay=False,
        geometry=None,
        detail=None,
    ):
        start = perf_counter()
        if image.width * image.height > MAX_PIXELS:
            raise ValueError("Image exceeds 16 MP limit")
        image = ImageOps.exif_transpose(image)
        if "A" in image.getbands() or "transparency" in image.info:
            background = Image.new("RGBA", image.size, "white")
            image = Image.alpha_composite(background, image.convert("RGBA"))
        image = image.convert("RGB")
        image.info.clear()
        buffer = io.BytesIO()
        image.save(buffer, format="PNG", compress_level=2)
        asset = self._write_asset(buffer.getvalue(), ".png")
        if asset not in self.visuals and len(self.visuals) >= 100:
            raise ValueError("Too many images (maximum 100)")
        self.times["image_ms"] += (perf_counter() - start) * 1000
        if layer:
            recognized, layout = layer, {}
            words = []
            self.visuals.setdefault(asset, None)
        else:
            if self.visuals.get(asset) is None:
                self.word_boxes = []
                recognized, layout = self.read_visual(image, overlay=overlay)
                # An empty paragraph pass need not mean there are no isolated labels.
                # Keep this fallback out of the searchable text and model prompt.
                if caption and not recognized and not overlay and not self.word_boxes:
                    self.ocr(image, positions=True)
                self.visuals[asset] = recognized, layout, self.word_boxes
            recognized, layout, words = self.visuals[asset]
        if not recognized and not caption:
            self.warnings.append(f"No searchable visual text on page {self.page or 1}.")
        source = "caption" if caption else "filename"
        if recognized:
            source = "native" if layer else "ocr"
        info = {"caption": caption, "text_source": source, **layout}
        start = perf_counter()
        extra = None
        if detail:
            png, mapping = detail
            info["detail_id"] = self._write_asset(png, ".png")
            extra = {**mapping, "detail_id": info["detail_id"]}
        if bbox and geometry is None:
            geometry = {"page_bbox": bbox}
        if asset not in self.boundaries:
            self.boundaries[asset] = spatial.boundaries(image)
        data = spatial.encode(asset, image.size, words, self.boundaries[asset], geometry, extra)
        if data:
            info["geometry_id"] = self._write_asset(data, ".json")
        self.times["image_ms"] += perf_counter() - start
        start = perf_counter()
        paragraphs = [caption, recognized] if caption or recognized else [self.path.stem]
        if source == "ocr" and not layout:
            paragraphs = [caption, *recognized.splitlines()]
        for text in segments(paragraphs, self.target, self.overlap):
            self.add(text, "scan" if scan else "image", asset_id=asset, bbox=bbox, metadata=info)
        self.times["segmentation_ms"] += (perf_counter() - start) * 1000

    def word(self):
        # Inspect the archive before allowing python-docx to inflate its contents.
        with ZipFile(self.path) as archive:
            files = archive.infolist()
            if len(files) > 2000 or sum(x.file_size for x in files) > 2 * MAX_BYTES:
                raise ValueError("DOCX decompression limits exceeded")
        document = docx.Document(self.path)
        for item in document.iter_inner_content():
            if isinstance(item, Table):
                self.table([c.text for c in row.cells] for row in item.rows)
                continue
            title = re.match(r"Heading (\d+)", item.style.name if item.style else "")
            if title:
                self.heading(int(title[1]), item.text)
            elif item.text.strip():
                self.paragraphs.append(item.text)
            for rid in item._p.xpath(".//a:blip/@r:embed"):
                self.flush()
                part = document.part.related_parts.get(rid)
                if part:
                    with Image.open(
                        io.BytesIO(part.blob), formats=["JPEG", "PNG", "GIF", "BMP"]
                    ) as im:
                        self.visual(im, caption=item.text)

    def plain(self):
        if self.path.stat().st_size > 8_000_000:
            raise ValueError("Text file exceeds 8 MB")
        with self.path.open(encoding="utf-8-sig", newline="") as source:
            if self.path.suffix.lower() == ".csv":
                try:
                    self.table(row for row in csv.reader(source, strict=True) if row)
                except csv.Error as exc:
                    raise ValueError(f"Malformed CSV: {exc}") from exc
                return
            markdown = self.path.suffix.lower() in {".md", ".markdown"}
            for line in source:
                if "\x00" in line:
                    raise ValueError("Expected UTF-8 text")
                if (
                    markdown
                    and self.paragraphs
                    and "|" in self.paragraphs[-1]
                    and "|" in line
                    and all(
                        re.fullmatch(r":?-{3,}:?", cell.strip())
                        for cell in line.strip().strip("|").split("|")
                    )
                ):
                    header = self.paragraphs.pop()
                    rows = [header]
                    for line in source:
                        if "|" not in line:
                            break
                        rows.append(line)
                    else:
                        line = ""
                    self.table(
                        [cell.strip() for cell in row.strip().strip("|").split("|")] for row in rows
                    )
                title = re.match(r"^(#{1,6})\s+(.+)", line)
                if title:
                    self.heading(len(title[1]), title[2].strip())
                elif line.strip():
                    self.paragraphs.append(line.strip())

    def pdf(self):
        with pdf.open(self.path, filetype="pdf") as document:
            if not document.is_pdf or document.needs_pass:
                raise ValueError("Expected an unencrypted PDF")
            if len(document) > 250:
                raise ValueError("PDF exceeds the 250-page limit")
            for i, page in enumerate(document):
                self.page = i + 1
                self.percent = 10 + int(48 * i / len(document))
                self.progress("parse", self.percent)
                self.pdf_page(page)
            return len(document)

    @staticmethod
    def render(page, box, scale=3):
        # Cap the raster dimensions before allocating a pixmap.
        scale = min(scale, 3000 / max(box.width, box.height))
        pix = page.get_pixmap(matrix=pdf.Matrix(scale, scale), clip=box, alpha=False)
        return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)

    def pdf_visual(
        self, page, box, caption, drawings, *, overlay, detail_scale, scan=False, layer=""
    ):
        # Preserve the existing OCR and inference pixels. Render the detail view
        # directly from the PDF, never by enlarging a small preview.
        limit = 3000 / max(box.width, box.height)
        scale = min(3, limit)
        geometry = spatial.pdf_geometry(page, box, drawings, scale)
        high = min(detail_scale, limit, 8)
        detail = None
        if high > scale:
            pix = page.get_pixmap(matrix=pdf.Matrix(high, high), clip=box, alpha=False)
            rect = (box * pdf.Matrix(scale, scale)).irect
            ratio = high / scale
            detail = (
                pix.tobytes("png"),
                {
                    "detail_size": [pix.width, pix.height],
                    "pixels_to_detail": [
                        ratio,
                        0,
                        0,
                        ratio,
                        rect.x0 * ratio - pix.x,
                        rect.y0 * ratio - pix.y,
                    ],
                },
            )
        self.visual(
            self.render(page, box),
            caption=caption,
            bbox=list(box),
            overlay=overlay,
            geometry=geometry,
            detail=detail,
            scan=scan,
            layer=layer,
        )

    def pdf_page(self, page):
        # Preserve the author's block order. Global y-sorting interleaves columns.
        blocks = [
            (pdf.Rect(*b[:4]), b[4].strip())
            for b in page.get_text("blocks")
            if b[6] == 0 and b[4].strip()
        ]
        layer = "\n".join(text for _, text in blocks)
        images = page.get_image_info()
        if len(images) > 500:
            raise ValueError("PDF contains too many images on one page")
        if any(x["width"] * x["height"] > MAX_PIXELS for x in images):
            raise ValueError("Embedded image exceeds 16 MP limit")
        area = page.rect.get_area()
        full = any(pdf.Rect(x["bbox"]).get_area() > area * 0.85 for x in images)
        drawings = page.get_drawings()
        if not layer and not images and not drawings:
            self.warnings.append(f"Skipped blank page {self.page}.")
            return
        if not layer or full:
            self.pdf_visual(
                page,
                page.rect,
                "",
                drawings,
                overlay=False,
                detail_scale=8 if drawings else 3,
                scan=True,
                layer=layer if len(layer) >= 40 else "",
            )
            if layer and len(layer) < 40:
                self.add(layer)
            return
        for _, text in blocks:
            heading = re.match(r"^(\d+(?:\.\d+)*)(?:\.|\s)\s*[A-Z][^\n]{1,100}$", text)
            if heading:
                self.heading(1 + heading[1].count("."), text)
            else:
                self.paragraphs.append(text)
        self.flush()
        # Native paragraphs remain available if layout inference drops a cell.
        tables = []
        if len(drawings) >= 3:
            try:
                tables.extend(ruled_tables(page, blocks, drawings))
                covered = [pdf.Rect(box) for _, box, _ in tables]
                tables.extend(
                    (
                        grid_rows(page, table),
                        list(table.bbox),
                        grid_caption(page, blocks, table.bbox),
                    )
                    for table in page.find_tables().tables
                    if table.row_count > 1
                    and table.col_count > 1
                    and not any(box.intersects(table.bbox) for box in covered)
                )
            except (RuntimeError, ValueError, IndexError, TypeError) as exc:
                self.warnings.append(
                    f"Page {self.page}: table detection failed ({type(exc).__name__})"
                )
            for rows, bbox, info in tables:
                self.table(rows, bbox, info)
        captions = [(b, t) for b, t in blocks if re.match(r"(?i)^fig(?:ure)?\.?\s*\d+", t)]
        grouped = set()
        for box, caption, indices in figure_regions(page, drawings, images, captions, tables):
            if not box.is_empty:
                density = max((images[i]["width"] / box.width for i in indices), default=8)
                self.pdf_visual(page, box, caption, drawings, overlay=True, detail_scale=density)
                grouped.update(indices)
        # Use native pixels for unrotated, opaque figures. For masks, page
        # rotations and inline images retain the composited appearance instead.
        for idx, image in enumerate(page.get_image_info(xrefs=True) if images else []):
            if idx in grouped:
                continue
            box = pdf.Rect(image["bbox"]) * page.rotation_matrix & page.rect
            if box.is_empty or box.get_area() < 200:
                continue
            below = [
                (b.y0 - box.y1, t)
                for b, t in captions
                if -5 <= b.y0 - box.y1 <= 75 and b.x0 < box.x1 and b.x1 > box.x0
            ]
            caption = min(below)[1] if below else ""
            # The embedded raster may be only the background. Some publishers
            # draw the labels and arrows separately as paths or text on top.
            raw_box = pdf.Rect(image["bbox"])
            overlay = any(raw_box.contains(d["rect"]) for d in drawings) or any(
                raw_box.contains(b) for b, _ in blocks
            )
            xref = image.get("xref")
            a, b, c, d, _, _ = image["transform"]
            if (
                xref
                and not overlay
                and not image.get("has-mask")
                and not page.rotation
                and not b
                and not c
                and a > 0
                and d > 0
            ):
                encoded = page.parent.extract_image(xref)
                if encoded and encoded["ext"] in {"png", "jpeg", "jpg"}:
                    with Image.open(io.BytesIO(encoded["image"]), formats=["JPEG", "PNG"]) as im:
                        self.visual(im, caption=caption, bbox=list(box))
                    continue
            density = max(image["width"] / box.width, image["height"] / box.height)
            self.pdf_visual(
                page,
                box,
                caption,
                drawings,
                overlay=overlay,
                detail_scale=8 if overlay else density,
            )


def extract(
    path: Path,
    assets: Path,
    progress: Callable[[str, int], None],
    *,
    chunking: Chunking | None = None,
):
    """Parse one document in the ingestion worker. PyMuPDF requires serialized use."""
    start = perf_counter()
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("File exceeds parser limit of 32 MiB")
    ext = path.suffix.lower()
    if ext not in SUPPORTED:
        raise ValueError("Unsupported file extension")
    parser = _Parser(path, assets, progress, chunking or Chunking())
    pages = 1
    progress("parse", 10)
    if ext == ".pdf":
        pages = parser.pdf()
    elif ext == ".docx":
        parser.word()
    elif ext in {".png", ".jpg", ".jpeg"}:
        with Image.open(path, formats=["PNG" if ext == ".png" else "JPEG"]) as image:
            parser.page = 1
            parser.visual(image)
    else:
        parser.plain()
    progress("segment", 60)
    parser.flush()
    times = parser.times
    times["parse_ms"] = (perf_counter() - start) * 1000 - sum(times.values())
    return parser.records, pages, parser.warnings, times


def parse(
    path: Path,
    document_id: str,
    version: int,
    assets: Path,
    progress: Callable[[str, int], None],
) -> tuple[list[Chunk], int, list[str], dict[str, float]]:
    """Convenience entry point for parsing without a library or search index."""
    records, pages, warnings, times = extract(path, assets, progress)
    chunks = transform(records, pages, path, document_id, version, assets, checksum(path))
    return chunks, pages, warnings, times
