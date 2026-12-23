from collections import Counter

import pytest

from evaluation.paper_corpus import BY, check_license, manifest, validate, verified


def test_papers_and_crops_are_unique_and_split_by_document():
    papers, figures = manifest()
    by_paper = {p["id"]: p["split"] for p in papers}
    assert Counter(by_paper.values()) == {"development": 35, "test": 15}
    assert Counter(by_paper[f["paper"]] for f in figures) == {"development": 84, "test": 38}
    assert Counter(p["evidence"] for p in papers) == {"publisher agreement": 41, "article": 9}
    for field in ("title", "article", "sha256", "text_sha256"):
        with pytest.raises(ValueError, match="duplicate paper"):
            validate([dict(papers[0], **{field: papers[-1][field]}), *papers[1:]], figures)
    with pytest.raises(ValueError, match="Duplicate figure"):
        validate(papers, [*figures, figures[-1]])
    with pytest.raises(ValueError, match="holdout"):
        validate([dict(papers[0], split="test"), *papers[1:]], figures)
    with pytest.raises(ValueError, match="CC BY"):
        validate([dict(papers[0], license="CC-BY-NC-4.0"), *papers[1:]], figures)


def test_joss_requires_article_level_evidence():
    p = manifest()[0][0]
    data = f"""<article xmlns:xlink="http://www.w3.org/1999/xlink">
    <article-id pub-id-type="doi">10.21105/{p["id"]}</article-id>
    <permissions><license xlink:href="{BY}"/></permissions></article>"""
    notice = "Creative Commons Attribution 4.0 International License"
    check_license(p, data, notice + " Summary The dataset is CC-BY-SA.")
    with pytest.raises(ValueError):
        check_license(p, data.replace("by/", "by-nc/"), notice)
    with pytest.raises(ValueError):
        check_license(p, data, "CC BY-ND")
    with pytest.raises(ValueError):
        check_license(p, data, "Summary " + notice)


def test_pmlr_requires_publication_record_and_unchanged_download(tmp_path):
    p = next(p for p in manifest()[0] if p["evidence"] == "publisher agreement")
    volume, slug = p["id"].split("-", 1)
    meta = f"publisher: PMLR\nid: {slug}\nvolume: '{volume[1:]}'\npdf: {p['source']}".encode()
    check_license(p, meta, "")
    with pytest.raises(ValueError):
        check_license(p, meta, "All rights reserved")
    with pytest.raises(ValueError):
        check_license(p, b"publisher: PMLR", "")
    path = tmp_path / "paper.pdf"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError):
        verified(path, p["sha256"])
