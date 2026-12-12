"""Single writer, immutable generations. Readers pin a snapshot across retries."""

import hashlib
import logging
import mimetypes
import tempfile
from collections import Counter
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from time import perf_counter
from uuid import uuid4

from dotenv import load_dotenv
from filelock import FileLock
from pydantic import BaseModel

from .cancellation import QueryStop
from .etl import checksum, parser_version, transform
from .models import Chunk, Document, IngestionEvent, QueryConfig, QueryResult
from .parser import MAX_BYTES, SUPPORTED, extract
from .retrieval import Index
from .workflow import answer


def now():
    return datetime.now(UTC).isoformat()


def elapsed(start):
    return (perf_counter() - start) * 1000


def validate(name):
    if (
        not name
        or any(x in name for x in "/\\")
        or not name.isprintable()
        or name.startswith(".")
        or len(name.encode()) > 240
    ):
        raise ValueError("Invalid filename")
    if Path(name).suffix.lower() not in SUPPORTED:
        raise ValueError("Unsupported file type")
    return name


def identity(name):
    return hashlib.sha256(name.encode()).hexdigest()[:24]


def stage_source(path, copy):
    """Hash exactly the bytes staged for the parser, even if an inbox file grows."""
    validate(path.name)
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular file")
    digest = hashlib.sha256()
    with path.open("rb") as source, copy.open("xb") as staged:
        while data := source.read(1024**2):
            if staged.tell() + len(data) > MAX_BYTES:
                raise ValueError("Maximum size is 32 MiB")
            digest.update(data)
            staged.write(data)
        if not staged.tell():
            raise ValueError("Empty file")
    return digest.hexdigest()


class Catalog(BaseModel):
    version: int = 0
    docs: dict[str, Document] = {}
    chunks: list[Chunk] = []
    versions: dict[str, int] = {}


class Lab:
    def __init__(self, root: Path):
        load_dotenv()
        self.root = Path(root)
        self.assets = self.root / "assets"
        self.sources = self.root / "originals"
        for folder in (self.assets, self.sources):
            folder.mkdir(parents=True, exist_ok=True)
        self._owner = FileLock(self.root / "owner.lock", thread_local=False, timeout=0)
        self._owner.acquire()
        self._writer = Lock()
        self._lock = Lock()
        self._readers = {}
        self._file = self.root / "catalog.json"
        self.state = (
            Catalog.model_validate_json(self._file.read_bytes())
            if self._file.exists()
            else Catalog()
        )
        self.index = Index(self.state.chunks, self.root / "index")

    def documents(self):
        return list(self.state.docs.values())

    def chunks(self):
        return self.state.chunks.copy()

    @contextmanager
    def snapshot(self):
        with self._lock:
            index, version = self.index, self.state.version
            self._readers[index] = self._readers.get(index, 0) + 1
        try:
            yield index, version
        finally:
            with self._lock:
                self._readers[index] -= 1
                if not self._readers[index]:
                    del self._readers[index]
                    if index is not self.index:
                        index.close()

    def query(
        self,
        config: QueryConfig,
        emit=lambda _: None,
        *,
        accepted=None,
        stop: QueryStop | None = None,
    ) -> QueryResult:
        with self.snapshot() as (index, version):
            return answer(index, version, config, self.assets, emit, accepted, stop)

    def _install_files(self, path, blobs, rollback):
        for staged, target in blobs:
            if target.exists():
                if checksum(target) != target.stem:
                    raise ValueError("Stored source or image failed checksum verification")
                continue
            staged.replace(target)
            rollback.callback(target.unlink, missing_ok=True)
        for name in ("graph.json", "passages.bin"):
            target = self.root / "index" / name
            if target.exists():
                backup = path / ("old-" + name)
                target.replace(backup)
                rollback.callback(backup.replace, target)
            if (path / name).exists():
                (path / name).replace(target)
                rollback.callback(target.unlink, missing_ok=True)

    def _publish(self, doc_id, doc=None, chunks=(), *, blobs=()):
        docs = self.state.docs.copy()
        docs.pop(doc_id, None)
        if doc:
            docs[doc_id] = doc
        current = [c for c in self.state.chunks if c.document_id != doc_id]
        versions = self.state.versions.copy()
        if doc:
            versions[doc_id] = doc.version
        catalog = Catalog(
            version=self.state.version + 1,
            docs=docs,
            chunks=current + list(chunks),
            versions=versions,
        )
        with tempfile.TemporaryDirectory(dir=self.root) as stage:
            path = Path(stage)
            index = Index(catalog.chunks, path)
            try:
                temp = path / "catalog.json"
                temp.write_text(catalog.model_dump_json(), encoding="utf8")
                # Readers use in-memory indexes. Restore derived files on failure and
                # never remove a content-addressed blob shared with a prior snapshot.
                with ExitStack() as rollback:
                    self._install_files(path, blobs, rollback)
                    with self._lock:
                        # This single rename commits the catalog for restart recovery.
                        temp.replace(self._file)
                        rollback.pop_all()
                        old = self.index
                        self.index, self.state = index, catalog
                        unused = old not in self._readers
            except Exception:
                index.close()
                raise
            if unused:
                old.close()
        return index.timings

    def delete(self, doc_id):
        with self._writer:
            if doc_id not in self.state.docs:
                raise KeyError(doc_id)
            self._publish(doc_id)

    def ingest(
        self, path: Path, notify=lambda event: None, *, job_id=None, accepted=None, source="upload"
    ):
        start = accepted if accepted is not None else perf_counter()
        job_id = job_id or uuid4().hex
        doc_id = identity(path.name)
        times = {}
        phase = "extract"
        outcome = None

        def progress(stage, percent, error=""):
            current = self.state.docs.get(doc_id)
            event = IngestionEvent(
                phase=phase,
                outcome=outcome,
                document_version=current.version if current else None,
                modality_counts=current.modality_counts if current else {},
                job_id=job_id,
                filename=path.name,
                document_id=doc_id,
                stage=stage,
                progress=percent,
                timestamp=now(),
                timings=times.copy(),
                error=error,
                index_version=self.state.version,
            )
            notify(event)
            return event

        with self._writer:
            times["queue_ms"] = elapsed(start)
            phase_start = perf_counter()
            try:
                progress("hash", 5)
                with tempfile.TemporaryDirectory(dir=self.root) as staging:
                    copy = Path(staging) / path.name
                    assets = Path(staging) / "assets"
                    digest = stage_source(path, copy)
                    previous = self.state.docs.get(doc_id)
                    duplicate = next(
                        (doc for doc in self.documents() if doc.content_hash == digest), None
                    )
                    if duplicate and duplicate.id != doc_id:
                        raise ValueError("Content already indexed as " + duplicate.filename)
                    revision = parser_version(copy)
                    if duplicate and duplicate.parser_version >= revision:
                        times["extract_ms"] = elapsed(phase_start)
                        outcome = "unchanged"
                    else:
                        records, pages, warnings, metrics = extract(copy, assets, progress)
                        times.update(metrics)
                        times["extract_ms"] = elapsed(phase_start)

                        phase, phase_start = "transform", perf_counter()
                        progress("transform", 65)
                        version = (
                            self.state.versions.get(doc_id, previous.version if previous else 0) + 1
                        )
                        chunks = transform(records, pages, copy, doc_id, version, assets, digest)
                        doc = Document(
                            id=doc_id,
                            filename=path.name,
                            version=version,
                            content_hash=digest,
                            parser_version=revision,
                            mime=mimetypes.guess_type(path.name)[0] or "application/octet-stream",
                            source=f"{source}:{path.name}",
                            created_at=now(),
                            pages=pages,
                            chunks=len(chunks),
                            warnings=warnings,
                            modality_counts=Counter(c.modality for c in chunks),
                        )
                        times["transform_ms"] = elapsed(phase_start)

                        phase, phase_start = "load", perf_counter()
                        progress("index", 70)
                        blobs = [(copy, self.sources / digest)]
                        for name in {c.asset_id for c in chunks if c.asset_id}:
                            blobs.append((assets / name, self.assets / name))
                        times.update(self._publish(doc_id, doc, chunks, blobs=blobs))
                        times["load_ms"] = elapsed(phase_start)
                        outcome = "replaced" if previous else "indexed"
                times["processing_ms"] = elapsed(start)
                return progress("ready", 100)
            except Exception as exc:
                outcome = "failed"
                times[phase + "_ms"] = elapsed(phase_start)
                times["processing_ms"] = elapsed(start)
                logging.getLogger(__name__).exception("Ingestion failed for job %s", job_id)
                return progress(
                    "error",
                    100,
                    str(exc)
                    if isinstance(exc, ValueError)
                    else "Cannot read or index this file. Check format and server logs.",
                )

    def close(self):
        self.index.close()
        self._owner.release()
