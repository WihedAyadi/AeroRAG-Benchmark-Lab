"""Serialize parsing and publication while searches read the last complete snapshot."""

import shutil
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from .lab import Lab, identity, now, stage_stream, validate
from .models import IngestionEvent
from .parser import MAX_BYTES, SUPPORTED


class Jobs:
    def __init__(self, lab: Lab):
        self.lab = lab
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ingest")
        self._events = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.inbox = lab.root / "inbox"
        self.inbox.mkdir(exist_ok=True)
        self._seen = {}
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.thread.start()

    def close(self):
        self._stop.set()
        self.thread.join()
        self.pool.shutdown()

    def record(self, event):
        with self._lock:
            self._events[event.job_id] = event
            if len(self._events) > 200:
                finished = next((key for key, e in self._events.items() if e.progress == 100), None)
                if finished:
                    del self._events[finished]

    def recent(self):
        with self._lock:
            return list(reversed(self._events.values()))

    def _enqueue(self, name, run, original_id=None):
        event = IngestionEvent(
            job_id=uuid4().hex,
            document_id=identity(name),
            original_id=original_id,
            pipeline="elt" if original_id else "etl",
            filename=name,
            stage="queued",
            progress=0,
            timestamp=now(),
        )
        with self._lock:
            if sum(e.progress < 100 for e in self._events.values()) >= 32:
                raise ValueError("Ingestion queue full. Try later.")
            self._events[event.job_id] = event
            try:
                self.pool.submit(run, event.job_id)
            except Exception:
                del self._events[event.job_id]
                raise
        return event

    def submit(self, name, stream, source="upload", accepted=None):
        start = perf_counter() if accepted is None else accepted
        validate(name)
        stage = Path(tempfile.mkdtemp(dir=self.lab.root))
        path = stage / name
        try:
            stage_stream(stream, path)

            def worker(job_id):
                try:
                    self.lab.ingest(path, self.record, job_id=job_id, accepted=start, source=source)
                finally:
                    shutil.rmtree(stage)

            return self._enqueue(name, worker)
        except Exception:
            shutil.rmtree(stage)
            raise

    def replay(self, original_id, chunking):
        start = perf_counter()
        raw = self.lab.state.originals[original_id]

        def worker(job_id):
            self.lab.replay(raw, chunking, self.record, job_id=job_id, accepted=start)

        return self._enqueue(raw.filename, worker, raw.id)

    def poll(self):
        # Two identical observations a second apart. Deleting an inbox file isn't a delete command.
        observed = {}
        for path in self.inbox.iterdir():
            if (
                path.suffix.lower() not in SUPPORTED
                or path.name.startswith(".")
                or path.is_symlink()
                or not path.is_file()
            ):
                continue
            try:
                info = path.stat()
                signature = (info.st_size, info.st_mtime_ns)
                previous, submitted = self._seen.get(path, (None, False))
                if signature != previous:
                    submitted = False
                elif not submitted and 0 < info.st_size <= MAX_BYTES:
                    with path.open("rb") as stream:
                        self.submit(path.name, stream, "inbox")
                    submitted = True
                observed[path] = (signature, submitted)
            except (OSError, ValueError):
                continue
        self._seen = observed

    def watch(self):
        while not self._stop.wait(1):
            if self.inbox.is_dir():
                self.poll()
