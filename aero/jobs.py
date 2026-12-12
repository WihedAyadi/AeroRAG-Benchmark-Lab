"""Serialize parsing and publication while searches read the last complete snapshot."""

import shutil
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from .lab import Lab, identity, now, validate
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

    def submit(self, name, stream, source="upload", accepted=None):
        start = perf_counter() if accepted is None else accepted
        validate(name)
        if sum(e.progress < 100 for e in self.recent()) >= 32:
            raise ValueError("Ingestion queue full. Try later.")
        stage = Path(tempfile.mkdtemp(dir=self.lab.root))
        path = stage / name
        try:
            with path.open("wb") as target:
                while block := stream.read(1024 * 1024):
                    if target.tell() + len(block) > MAX_BYTES:
                        raise ValueError("Maximum size is 32 MiB")
                    target.write(block)
                if not target.tell():
                    raise ValueError("Empty file")
            event = IngestionEvent(
                job_id=uuid4().hex,
                document_id=identity(name),
                filename=name,
                stage="queued",
                progress=0,
                timestamp=now(),
            )
            self.record(event)

            def worker():
                try:
                    self.lab.ingest(
                        path, self.record, job_id=event.job_id, accepted=start, source=source
                    )
                finally:
                    shutil.rmtree(stage)

            self.pool.submit(worker)
            return event
        except Exception:
            shutil.rmtree(stage)
            raise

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
