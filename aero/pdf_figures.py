"""Collect captioned artwork that has no single embedded PDF image."""

import pymupdf as pdf


def figure_regions(page, drawings, images, captions, tables):
    """Yield unambiguous regions just above printed captions on unrotated pages."""
    if not captions or page.rotation:
        return
    boxes = [pdf.Rect(image["bbox"]) for image in images]
    # Only group wide, tightly touching raster strips. Independent panels
    # and multi-column illustrations should keep their own assets.
    strips = sorted(
        (i for i, box in enumerate(boxes) if 0 < box.height <= box.width / 6),
        key=lambda i: boxes[i].y1,
        reverse=True,
    )
    vectors = []
    if 3 <= len(drawings) <= 2000 and not images:
        for box in page.cluster_drawings(drawings=drawings, x_tolerance=7, y_tolerance=7):
            if (
                box.width >= 80
                and box.height >= 45
                and not any(box.intersects(pdf.Rect(t)) for _, t, _ in tables)
            ):
                vectors.append(box)
    used = set()
    for label, caption in captions:

        def adjacent(box, label=label):
            return 0 <= label.y0 - box.y1 <= 24 and box.x0 <= (label.x0 + label.x1) / 2 <= box.x1

        candidates = [box for box in vectors if adjacent(box)]
        if len(candidates) == 1:
            box = candidates[0]
            yield (box + (-3, -3, 3, 3)) & page.rect, caption, ()
            continue
        stack = []
        for i in strips:
            if i in used:
                continue
            current = boxes[i]
            if not stack:
                if adjacent(current):
                    stack.append(i)
                continue
            prev = boxes[stack[-1]]
            if (
                abs(current.y1 - prev.y0) <= 1
                and abs(current.x0 - prev.x0) <= 1
                and abs(current.x1 - prev.x1) <= 1
            ):
                stack.append(i)
        if len(stack) >= 3:
            box = (boxes[stack[0]] | boxes[stack[-1]]) & page.rect
            if any(box.intersects(b) for b, _ in captions):
                continue
            used.update(stack)
            yield box, caption, stack
