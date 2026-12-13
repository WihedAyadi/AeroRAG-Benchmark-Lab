"""Human decisions on individual figure occurrences in the active library."""

from collections import Counter
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field

from .models import Chunk

Label = Literal[
    "Architecture",
    "Bar chart",
    "Box plot",
    "Flowchart",
    "Line chart",
    "Matrix",
    "Network diagram",
    "Pie chart",
    "Scatter plot",
    "Screenshot",
    "Venn diagram",
    "Table",
    "Photograph",
    "Page scan",
    "Decorative",
    "Other",
]
LABELS = get_args(Label)


class ReviewEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: Label | None
    expected_revision: int = Field(strict=True, ge=0)


class Review(BaseModel):
    model_config = ConfigDict(frozen=True)
    label: Label
    suggestion: str
    reviewed_at: str
    revision: int


def _identity(chunk: Chunk):
    return (chunk.page, chunk.modality, chunk.asset_id, chunk.bbox, chunk.metadata.get("caption"))


def retained_reviews(state, doc_id, doc, chunks):
    """Only carry decisions across an unambiguous rebuild of the same source bytes."""
    reviews = state.reviews.copy()
    if not reviews:
        return reviews
    previous = [c for c in state.chunks if c.document_id == doc_id and c.asset_id]
    old = {_identity(c): reviews.pop(c.id) for c in previous if c.id in reviews}
    if old and doc and state.docs[doc_id].content_hash == doc.content_hash:
        before = Counter(map(_identity, previous))
        after = Counter(_identity(c) for c in chunks if c.asset_id)
        for c in chunks:
            key = _identity(c)
            if key in old and before[key] == after[key] == 1:
                reviews[c.id] = old[key]
    return reviews
