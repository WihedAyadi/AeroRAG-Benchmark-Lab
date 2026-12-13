# Inspect a figure's spatial evidence

PDF parser v12 and image and DOCX parser v7 keep coordinates separately from searchable text. They preserve the existing image used by the model. The additional files help inspect extraction failures and test future spatial readers.

## In the application

1. For an older upload, open **Documents → Saved originals → Rebuild** or upload the original again. Existing libraries can still serve earlier assets.
2. Ask a question about a figure and open its citation. Use **Figure overlay** to switch between detected word boxes, straight lines, filled regions and PDF path bounds. Only available layers appear. Hover over a word for its OCR string and confidence.
3. **Open full resolution** shows a separate detailed rendering when available, otherwise the original indexed PNG. **Geometry JSON** downloads the coordinate data. The overlay uses the indexed PNG as its reference frame.

A boundary is an observation. A filled region can be a legend key or part of an overlapping shape. Text and arrowheads can split a single shape into several regions. Reading order alone cannot establish a connection. The parser does not assign chart series, count intersections or infer process direction here.

## Storage and coordinates

Each visual chunk retains its ordinary `asset_id`. Optional `metadata.geometry_id` and `metadata.detail_id` identify the spatial JSON and detail PNG. Read an active asset with `GET /assets/{id}`. The original, geometry and detail share the same checksum verification, publication, version tracking and retirement rules. Readers pin the files until they release their index snapshot. Only current assets are served by the API.

The files count toward the 256 MiB visual limit per document. The coordinates, OCR runs and drawing commands are outside the embedding text and generation prompts. Sending an image to a model still uses that provider's own image budget. Opening the detail view does not change model input.

### Geometry schema 1

All pixel boxes use `[left, top, right, bottom]` from the upper-left edge of the indexed image. Right and bottom are exclusive for raster crops. PDF paths can have fractional coordinates and zero width or height.

| Field | Interpretation |
| --- | --- |
| `asset_id`, `size` | Indexed image ID and pixel width and height |
| `words` | Tesseract text, confidence, box, block/paragraph/line key and default or sparse OCR mode. Multiple passes can overlap. OCR strings are capped at 256 characters per word. A scan with an existing text layer can skip OCR. |
| `lines` | Candidate horizontal and vertical dark runs, mapped back from a sample with a maximum side of 2,048 pixels |
| `regions` | Boxes and median RGB colors of approximately uniform, nonwhite interiors, sampled at up to 1,024 pixels per side |
| `page_bbox` | When available, the displayed PDF crop in page points |
| `pdf_to_pixels` | For rendered PDF crops, the affine mapping from unrotated PyMuPDF page coordinates into indexed pixels |
| `paths` | PDF drawings contained in the crop, in drawing order. Each retains its box, available fill and stroke colors, line width, closing flag and line, rectangle, quadrilateral or cubic commands in indexed pixels. The overlay displays bounding boxes. |
| `detail_id`, `detail_size`, `pixels_to_detail` | Optional larger PNG, its dimensions and the affine mapping from indexed to detail pixels |

For a matrix `[a,b,c,d,e,f]`, use `x' = a*x + c*y + e` and `y' = b*x + d*y + f`. For a crop, round the lower bounds down and the upper bounds up, then clip to the destination image. The translation accounts for fractional PDF clip edges.

Eligible embedded rasters keep their native pixels. For composited figures, the parser can render directly from the PDF at up to eight pixels per page point, targeting a maximum long edge of 3,000 pixels before pixel rounding. It skips redundant detail renders. Higher sampling cannot recover missing detail from a low-resolution source.

Geometry is bounded per visual to 2,000 OCR words, 512 straight runs, 128 filled regions, 1,024 paths and 10,000 drawing commands. Companion `*_truncated` flags signal collection limits. Paths crossing the crop boundary are excluded. Color and line heuristics can miss subtle strokes or produce extra candidates. Consult the source image before relying on a box.

## Verification

Use the [paired visual benchmark](visual_rca.md) to check the original image identity, selection and answer scores. Run `.venv/bin/python -m pytest -q tests/test_spatial.py tests/test_browser.py` for geometry, publication, retirement and preview checks. Private PDFs and their geometry remain outside the repository.

PDF parser v12 combines a captioned vector diagram with the small embedded images inside its frame. This keeps individual arrows and labels from appearing as separate search results. Two equally sized, aligned raster tiles can also share one crop when a sparse stroke continues across their seam. Independent panels separated by whitespace stay separate. Use **Documents → Saved originals → Rebuild** for older papers. Check the resulting crop against the PDF before labeling it, especially on pages with several panels or captions above the illustration.
