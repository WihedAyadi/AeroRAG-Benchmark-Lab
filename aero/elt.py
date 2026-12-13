"""ELT source registry. A source revision and a searchable version have different lifetimes."""

import os
from typing import Annotated
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .models import Chunk, Document


class Chunking(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    chunk_tokens: int = Field(
        default_factory=lambda: int(os.getenv("AERO_CHUNK_TOKENS", "520")),
        ge=1,
        le=4096,
        validate_default=True,
    )
    overlap: int = Field(
        default_factory=lambda: int(os.getenv("AERO_OVERLAP_TOKENS", "72")),
        ge=0,
        validate_default=True,
    )

    @model_validator(mode="after")
    def check_overlap(self):
        if self.overlap >= self.chunk_tokens:
            raise ValueError("Overlap must be smaller than the chunk size")
        return self


class Transformation(BaseModel):
    version: int
    created_at: str
    parser_version: int
    chunking: Chunking | None
    ocr_language: str | None
    engine: str | None
    chunks: int
    assets: list[Annotated[str, Field(pattern=r"^[0-9a-f]{64}\.(png|json)$")]]


class Original(BaseModel):
    model_config = ConfigDict(frozen=True)
    id: str = Field(default_factory=lambda: uuid4().hex)
    document_id: str
    filename: str
    content_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    loaded_at: str
    source: str
    history: list[Transformation] = []

    def published(self, doc: Document, chunks: list[Chunk], chunking=None, engine=None):
        run = Transformation(
            version=doc.version,
            created_at=doc.created_at,
            parser_version=doc.parser_version,
            chunking=chunking,
            ocr_language=os.getenv("AERO_OCR_LANG", "eng") if chunking else None,
            engine=engine,
            chunks=doc.chunks,
            assets=sorted({name for c in chunks for name in c.asset_names()}),
        )
        return self.model_copy(update={"history": [*self.history, run]})
