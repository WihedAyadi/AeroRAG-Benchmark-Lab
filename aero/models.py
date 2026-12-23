"""Shared wire and storage contracts. Durations are milliseconds."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Provider = Literal["local", "llama_cpp", "ollama", "ollama_vision", "openai", "mistral"]
Mode = Literal["E0", "E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"]


class Document(BaseModel):
    id: str
    filename: str
    version: int
    content_hash: str
    mime: str
    source: str
    created_at: str
    pages: int
    chunks: int
    warnings: list[str] = []
    parser_version: int = 1
    modality_counts: dict[str, int] = {}
    original_id: str | None = None


class Origin(BaseModel):
    original_id: str | None = None
    source_sha256: str
    parser_version: int
    record: int
    method: Literal["native", "ocr", "caption", "filename"]


class Chunk(BaseModel):
    id: str
    document_id: str
    filename: str
    version: int
    page: int | None = None
    section: str = ""
    text: str
    modality: Literal["text", "table", "image", "scan"] = "text"
    bbox: list[float] | None = None
    asset_id: str | None = None
    metadata: dict = {}
    origin: Origin | None = None

    def asset_names(self):
        """All blobs pinned by this chunk, including optional visual geometry."""
        if not self.asset_id:
            return ()
        return tuple(
            name
            for name in (
                self.asset_id,
                self.metadata.get("detail_id"),
                self.metadata.get("geometry_id"),
            )
            if name
        )


class Evidence(BaseModel):
    chunk: Chunk
    subquestion: str = ""
    ranks: dict[str, int] = {}
    scores: dict[str, float] = {}
    fused: float = 0
    rerank: float | None = None
    paths: list[str] = []


class QueryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=1500)
    mode: Mode = "E7"
    provider: Provider = "local"
    top_k: int = Field(5, ge=1, le=12)
    candidate_k: int = Field(20, ge=1, le=100)
    retry_limit: int = Field(1, ge=0, le=2)
    context_chars: int = Field(8000, ge=512, le=24000)

    @property
    def uses_ollama(self):
        return self.provider in ("ollama", "ollama_vision")

    @property
    def uses_local_llm(self):
        return self.uses_ollama or self.provider == "llama_cpp"

    @property
    def vision_enabled(self):
        return self.mode == "E8" and self.provider in ("ollama_vision", "openai", "mistral")


class QueryResult(BaseModel):
    answer: str
    citations: list[str] = []
    evidence: list[Evidence] = []
    status: Literal["answered", "abstained", "unavailable", "invalid", "error"]
    reason: str = ""
    timings: dict[str, float] = {}
    tokens: dict[str, int] = {}
    estimated_usd: float | None = None
    actual_usd: float | None = None
    attempts: list[dict] = []
    index_version: int
    model: str
    images_sent: int = 0


class IngestionEvent(BaseModel):
    job_id: str
    original_id: str | None = None
    pipeline: Literal["etl", "elt"] = "etl"
    filename: str
    document_id: str
    stage: str
    progress: int
    timestamp: str
    error: str = ""
    timings: dict[str, float] = {}
    index_version: int | None = None
    phase: Literal["extract", "transform", "load"] | None = None
    outcome: Literal["indexed", "replaced", "unchanged", "failed", "rebuilt"] | None = None
    document_version: int | None = None
    modality_counts: dict[str, int] = {}


class BenchmarkCase(BaseModel):
    id: str
    question: str
    reference: str
    relevant: list[str]
    category: str
    answerable: bool = True
    modality: str = "text"
    provenance: str
    expected: str = "answered"
