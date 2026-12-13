"""Collect captioned artwork that has no single embedded PDF image."""

import pymupdf as pdf


def _joined_pair(page, boxes, images, label):
    """Require matching raster tiles and a sparse stroke crossing the seam."""
    if len(boxes) != 2:
        return None
    i, j = sorted(range(2), key=lambda k: boxes[k].y0)
    top, bottom = boxes[i], boxes[j]
    if not (
        80 <= top.width <= 2000
        and top.height >= 40
        and abs(top.x0 - bottom.x0) < 0.1
        and abs(top.x1 - bottom.x1) < 0.1
        and abs(top.height - bottom.height) < 1
        and abs(top.y1 - bottom.y0) < 0.1
        and images[i]["width"] == images[j]["width"]
        and abs(images[i]["height"] - images[j]["height"]) <= 1
        and 0 <= label.y0 - bottom.y1 <= 16
        and bottom.x0 <= (label.x0 + label.x1) / 2 <= bottom.x1
    ):
        return None
    strip = pdf.Rect(top.x0, top.y1 - 1.4, top.x1, top.y1 + 1.4)
    pix = page.get_pixmap(clip=strip, colorspace=pdf.csGRAY, alpha=False)
    if pix.height < 3 or pix.width < 80:
        return None
    pixels = pix.samples
    crossing = sum(max(pixels[x :: pix.stride]) < 225 for x in range(pix.width))
    if 2 <= crossing < pix.width / 4:
        return top | bottom
    return None


def _small_tiles(box, boxes):
    # Scattered embedded arrowheads and labels can straddle the frame.
    # Don't swallow a separate panel or full-size background.
    members = []
    for i, tile in enumerate(boxes):
        if not box.intersects(tile):
            continue
        if (
            tile.get_area() > 0.08 * box.get_area()
            or (box & tile).get_area() < 0.6 * tile.get_area()
        ):
            return ()
        members.append(i)
    return tuple(members) if len(members) >= 3 else ()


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
    if 3 <= len(drawings) <= 2000:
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
            members = _small_tiles(box, boxes)
            if not boxes or (members and not used.intersection(members)):
                used.update(members)
                yield (box + (-3, -3, 3, 3)) & page.rect, caption, members
                continue
        if (
            not used
            and (pair := _joined_pair(page, boxes, images, label)) is not None
            and not any(pair.intersects(b) for b, _ in captions)
        ):
            used.update((0, 1))
            yield pair & page.rect, caption, (0, 1)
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
