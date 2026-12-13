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
from .elt import Chunking, Original
from .embedding import ENGINE
from .etl import checksum, parser_version, transform
from .figure_reviews import Review, ReviewEdit, retained_reviews
from .figure_types import describe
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
    validate(copy.name)
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular file")
    with path.open("rb") as source:
        return stage_stream(source, copy)


def stage_stream(source, copy):
    digest = hashlib.sha256()
    with copy.open("xb") as staged:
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
    originals: dict[str, Original] = {}
    reviews: dict[str, Review] = {}
    review_version: int = 0

    def find_original(self, doc_id, digest):
        for item in self.originals.values():
            if item.content_hash == digest:
                if item.document_id != doc_id:
                    current = self.docs.get(item.document_id)
                    if current and current.content_hash == digest:
                        raise ValueError("Content already indexed as " + item.filename)
                    raise ValueError("Content already stored as " + item.filename)
                return item
        return None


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
        self._pending_assets = set()
        self._file = self.root / "catalog.json"
        self.state = (
            Catalog.model_validate_json(self._file.read_bytes())
            if self._file.exists()
            else Catalog()
        )
        self.index = Index(self.state.chunks, self.root / "index")
        self._register_legacy_sources()

    def _register_legacy_sources(self):
        # Existing ETL catalogs already have the original bytes. Register their active
        # versions once, without guessing past chunking parameters or re-indexing.
        missing = [doc for doc in self.documents() if not doc.original_id]
        if missing:
            for doc in missing:
                raw = Original(
                    document_id=doc.id,
                    filename=doc.filename,
                    content_hash=doc.content_hash,
                    loaded_at=doc.created_at,
                    source=doc.source,
                )
                doc.original_id = raw.id
                chunks = [c for c in self.state.chunks if c.document_id == doc.id]
                for chunk in chunks:
                    if chunk.origin:
                        chunk.origin.original_id = raw.id
                self.state.originals[raw.id] = raw.published(doc, chunks)
            self._save_originals(self.state.originals)

    def documents(self):
        return list(self.state.docs.values())

    def chunks(self):
        return self.state.chunks.copy()

    @contextmanager
    def pinned_catalog(self):
        with self._lock:
            index, state = self.index, self.state
            self._readers[index] = self._readers.get(index, 0) + 1
        try:
            yield index, state
        finally:
            with self._lock:
                self._readers[index] -= 1
                if not self._readers[index]:
                    del self._readers[index]
                    if index is not self.index:
                        index.close()
            if self._pending_assets:
                with self._writer:
                    self._collect_assets()

    @contextmanager
    def snapshot(self):
        with self.pinned_catalog() as (index, state):
            yield index, state.version

    def query(
        self,
        config: QueryConfig,
        emit=lambda _: None,
        *,
        accepted=None,
        stop: QueryStop | None = None,
    ) -> QueryResult:
        with self.pinned_catalog() as (index, state):
            return answer(
                index,
                state.version,
                config,
                self.assets,
                emit,
                accepted,
                stop,
                reviews=state.reviews,
            )

    @staticmethod
    def _install_blobs(blobs, rollback):
        for staged, target in blobs:
            if target.exists():
                if checksum(target) != target.stem:
                    raise ValueError("Stored source or image failed checksum verification")
                continue
            staged.replace(target)
            rollback.callback(target.unlink, missing_ok=True)

    def _install_indexes(self, path, rollback):
        for name in ("graph.json", "passages.bin"):
            target = self.root / "index" / name
            if target.exists():
                backup = path / ("old-" + name)
                target.replace(backup)
                rollback.callback(backup.replace, target)
            if (path / name).exists():
                (path / name).replace(target)
                rollback.callback(target.unlink, missing_ok=True)

    def _save_originals(self, originals, blobs=()):
        """Commit source metadata without publishing or changing the searchable index."""
        catalog = self.state.model_copy(update={"originals": originals})
        self._save_metadata(catalog, blobs)

    def _save_metadata(self, catalog, blobs=()):
        with tempfile.TemporaryDirectory(dir=self.root) as directory, ExitStack() as rollback:
            temp = Path(directory) / "catalog.json"
            temp.write_text(catalog.model_dump_json(), encoding="utf8")
            self._install_blobs(blobs, rollback)
            with self._lock:
                temp.replace(self._file)
                rollback.pop_all()
                self.state = catalog

    def review_figure(self, chunk_id: str, edit: ReviewEdit):
        with self._writer:
            state = self.state
            chunk = next((c for c in state.chunks if c.id == chunk_id and c.asset_id), None)
            if chunk is None:
                raise KeyError(chunk_id)
            previous = state.reviews.get(chunk_id)
            if edit.expected_revision != (previous.revision if previous else 0):
                raise ValueError("Another review changed this figure. Check the latest label.")
            reviews = state.reviews.copy()
            revision = state.review_version + 1
            if edit.label is None:
                if previous is None:
                    raise ValueError("There is no review to clear.")
                del reviews[chunk_id]
            else:
                image = self.assets / chunk.asset_id
                if image.is_symlink() or not image.is_file() or checksum(image) != image.stem:
                    raise ValueError("The indexed image is unavailable. Rebuild the document.")
                reviews[chunk_id] = Review(
                    label=edit.label,
                    suggestion=describe(chunk, self.assets)["kind"],
                    reviewed_at=now(),
                    revision=revision,
                )
            self._save_metadata(
                state.model_copy(
                    update={
                        "reviews": reviews,
                        "review_version": revision,
                    }
                )
            )
            return {"review": reviews.get(chunk_id), "review_version": revision}

    def store(self, name, stream):
        """ELT load boundary. Persist an immutable revision before parsing."""
        validate(name)
        doc_id = identity(name)
        with tempfile.TemporaryDirectory(dir=self.root) as directory:
            copy = Path(directory) / name
            digest = stage_stream(stream, copy)
            with self._writer:
                existing = self.state.find_original(doc_id, digest)
                if existing:
                    if (
                        not (self.sources / digest).is_file()
                        or checksum(self.sources / digest) != digest
                    ):
                        raise ValueError("Stored original is missing or corrupted")
                    return existing
                raw = Original(
                    document_id=doc_id,
                    filename=name,
                    content_hash=digest,
                    loaded_at=now(),
                    source=f"elt:{name}",
                )
                self._save_originals(
                    {**self.state.originals, raw.id: raw}, [(copy, self.sources / digest)]
                )
                return raw

    def _publish(self, doc_id, doc=None, chunks=(), *, originals, blobs=()):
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
            originals=originals,
            reviews=retained_reviews(self.state, doc_id, doc, chunks),
            review_version=self.state.review_version,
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
                    self._install_blobs(blobs, rollback)
                    self._install_indexes(path, rollback)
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

    def _collect_assets(self):
        # Readers may still need a visual from the snapshot they pinned before deletion.
        referenced = {
            name
            for raw in self.state.originals.values()
            for run in raw.history
            for name in run.assets
        }
        self._pending_assets.difference_update(referenced)
        with self._lock:
            pinned = {
                name for index in self._readers for c in index.chunks for name in c.asset_names()
            }
        for name in self._pending_assets - pinned:
            (self.assets / name).unlink(missing_ok=True)
            self._pending_assets.remove(name)

    def _retire(self, removed):
        for raw in removed:
            (self.sources / raw.content_hash).unlink(missing_ok=True)
            for run in raw.history:
                self._pending_assets.update(run.assets)
        self._collect_assets()

    def discard(self, original_id):
        with self._writer:
            originals = self.state.originals.copy()
            raw = originals.pop(original_id)
            doc = self.state.docs.get(raw.document_id)
            if doc and doc.original_id == original_id:
                raise ValueError("Delete the indexed document to remove its active original")
            self._save_originals(originals)
            self._retire([raw])

    def delete(self, doc_id):
        with self._writer:
            if doc_id not in self.state.docs:
                raise KeyError(doc_id)
            originals = self.state.originals.copy()
            removed = [
                originals.pop(k) for k, v in self.state.originals.items() if v.document_id == doc_id
            ]
            self._publish(doc_id, originals=originals)
            self._retire(removed)

    def ingest(
        self, path: Path, notify=lambda event: None, *, job_id=None, accepted=None, source="upload"
    ):
        return self._process(path, notify, job_id, accepted, source=f"{source}:{path.name}")

    def replay(
        self,
        original: Original,
        chunking: Chunking,
        notify=lambda event: None,
        *,
        job_id=None,
        accepted=None,
    ):
        return self._process(
            Path(original.filename),
            notify,
            job_id,
            accepted,
            source=original.source,
            replay=original,
            chunking=chunking,
        )

    def _resolve_input(self, path, copy, doc_id, source, replay):
        if replay:
            # Recheck under the writer lock. A queued job cannot revive a discarded ID.
            raw = self.state.originals.get(replay.id)
            if not raw or raw.document_id != doc_id:
                raise ValueError("Original was removed before transformation")
            digest = stage_source(self.sources / raw.content_hash, copy)
            if digest != raw.content_hash:
                raise ValueError("Stored original failed checksum verification")
            return raw
        digest = stage_source(path, copy)
        return self.state.find_original(doc_id, digest) or Original(
            document_id=doc_id,
            filename=path.name,
            content_hash=digest,
            loaded_at=now(),
            source=source,
        )

    def _process(self, path, notify, job_id, accepted, *, source, replay=None, chunking=None):
        start = accepted if accepted is not None else perf_counter()
        job_id = job_id or uuid4().hex
        doc_id = identity(path.name)
        times = {}
        phase = "transform" if replay else "extract"
        raw = replay
        outcome = None

        def progress(stage, percent, error=""):
            current = self.state.docs.get(doc_id)
            event = IngestionEvent(
                phase=phase,
                pipeline="elt" if replay else "etl",
                original_id=raw.id if raw else None,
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
                progress("verify" if replay else "hash", 5)
                with tempfile.TemporaryDirectory(dir=self.root) as staging:
                    copy = Path(staging) / path.name
                    assets = Path(staging) / "assets"
                    previous = self.state.docs.get(doc_id)
                    revision = parser_version(copy)
                    raw = self._resolve_input(path, copy, doc_id, source, replay)
                    digest = raw.content_hash
                    if (
                        not replay
                        and previous
                        and previous.content_hash == digest
                        and previous.parser_version >= revision
                    ):
                        times["extract_ms"] = elapsed(phase_start)
                        outcome = "unchanged"
                    else:
                        chunking = chunking or Chunking()
                        records, pages, warnings, metrics = extract(
                            copy, assets, progress, chunking=chunking
                        )
                        times.update(metrics)
                        if not replay:
                            times["extract_ms"] = elapsed(phase_start)
                            phase, phase_start = "transform", perf_counter()
                        progress("transform", 65)
                        version = (
                            self.state.versions.get(doc_id, previous.version if previous else 0) + 1
                        )
                        chunks = transform(
                            records,
                            pages,
                            copy,
                            doc_id,
                            version,
                            assets,
                            digest,
                            original_id=raw.id,
                        )
                        doc = Document(
                            id=doc_id,
                            filename=path.name,
                            version=version,
                            content_hash=digest,
                            parser_version=revision,
                            mime=mimetypes.guess_type(path.name)[0] or "application/octet-stream",
                            source=source,
                            original_id=raw.id,
                            created_at=now(),
                            pages=pages,
                            chunks=len(chunks),
                            warnings=warnings,
                            modality_counts=Counter(c.modality for c in chunks),
                        )
                        if not replay:
                            times["transform_ms"] = elapsed(phase_start)
                            phase, phase_start = "load", perf_counter()
                        progress("index", 70)
                        updated = raw.published(doc, chunks, chunking, ENGINE)
                        originals = {**self.state.originals, raw.id: updated}
                        blobs = [] if replay else [(copy, self.sources / digest)]
                        for name in updated.history[-1].assets:
                            blobs.append((assets / name, self.assets / name))
                        times.update(
                            self._publish(doc_id, doc, chunks, originals=originals, blobs=blobs)
                        )
                        times[phase + "_ms"] = elapsed(phase_start)
                        outcome = "replaced" if previous else "indexed"
                        if replay and previous and previous.original_id == raw.id:
                            outcome = "rebuilt"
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
