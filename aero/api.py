"""One FastAPI process owns the library, workers and static browser application."""

import asyncio
import csv
import json
import logging
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import llama_cpp, ollama, visual_reading
from .cancellation import QueryStop, Stopped
from .elt import Chunking
from .figure_reviews import LABELS, ReviewEdit, feedback
from .figure_types import describe
from .jobs import Jobs
from .lab import Lab
from .models import QueryConfig
from .providers import available
from .retrieval import ENGINE

STATIC = Path(__file__).parent / "static"
RESULTS = STATIC.parents[1] / "results" / "latest"


@asynccontextmanager
async def lifespan(app):
    load_dotenv()
    app.state.lab = Lab(Path(os.getenv("AERO_ROOT", ".aero/demo")))
    app.state.jobs = Jobs(app.state.lab)
    app.state.streams = {}
    with ThreadPoolExecutor(max_workers=4, thread_name_prefix="answers") as workers:
        app.state.workers = workers
        try:
            yield
        finally:
            app.state.jobs.close()
    app.state.lab.close()


app = FastAPI(title="AeroRAG Benchmark Lab", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.middleware("http")
async def measure(request: Request, call_next):
    request.state.accepted = perf_counter()
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@app.get("/")
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    cpp_model = llama_cpp.available_model()
    model = ollama.model_name() if ollama.installed() else None
    vision = ollama.model_name(vision=True) if ollama.installed(vision=True) else None
    state = app.state.lab.state
    return {
        "version": state.version,
        "review_version": state.review_version,
        "ollama_model": model,
        "llama_cpp_model": cpp_model,
        "ollama_vision_model": vision,
        "providers": [
            "local",
            *(["llama_cpp"] if cpp_model else []),
            *(["ollama"] if model else []),
            *(["ollama_vision"] if vision else []),
            *available(),
        ],
        "ocr": bool(shutil.which("tesseract")),
        "engine": ENGINE,
        "retrieval_backend": app.state.lab.index.backend,
    }


@app.get("/originals")
def originals():
    """Only registered source revisions are eligible for replay."""
    state = app.state.lab.state
    active = {doc.original_id for doc in state.docs.values()}
    return [
        {**raw.model_dump(exclude={"history": {"__all__": {"assets"}}}), "active": raw.id in active}
        for raw in reversed(state.originals.values())
    ]


@app.post("/originals")
def store_original(file: UploadFile):
    try:
        return app.state.lab.store(file.filename, file.file)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/originals/{original_id}/transform", status_code=202)
def replay(original_id: str, chunking: Chunking | None = None):
    try:
        return app.state.jobs.replay(original_id, chunking or Chunking())
    except KeyError as exc:
        raise HTTPException(404, "Unknown or discarded original") from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.delete("/originals/{original_id}", status_code=204)
def discard_original(original_id: str):
    try:
        app.state.lab.discard(original_id)
    except KeyError as exc:
        raise HTTPException(404, "Unknown or discarded original") from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.get("/figures")
def figures():
    lab = app.state.lab
    with lab.pinned_catalog() as (index, state):
        rows = [
            {**describe(c, lab.assets), "review": state.reviews.get(c.id)}
            for c in index.chunks
            if c.asset_id
        ]
        return {
            "version": state.version,
            "review_version": state.review_version,
            "labels": LABELS,
            "figures": rows,
        }


@app.get("/feedback/figures")
def figure_feedback():
    with app.state.lab.pinned_catalog() as (_, state):
        return {
            "version": state.version,
            "review_version": state.review_version,
            "events": list(feedback(state)),
        }


@app.get("/figures/{chunk_id}/reading")
def figure_reading(chunk_id: str):
    lab = app.state.lab
    with lab.pinned_catalog() as (index, state):
        chunk = next((c for c in index.chunks if c.asset_id and c.id == chunk_id), None)
        if not chunk:
            raise HTTPException(404, "Figure removed or replaced.")
        return {"reading": visual_reading.read(chunk, lab.assets, state.reviews.get(chunk_id))}


@app.put("/figures/{chunk_id}/review")
def review_figure(chunk_id: str, edit: ReviewEdit):
    try:
        return app.state.lab.review_figure(chunk_id, edit)
    except KeyError as exc:
        raise HTTPException(404, "Figure removed or replaced. Check the current document.") from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.get("/documents")
def documents():
    return app.state.lab.documents()


@app.post("/documents", status_code=202)
def upload(request: Request, file: UploadFile):
    try:
        return app.state.jobs.submit(file.filename, file.file, accepted=request.state.accepted)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.delete("/documents/{doc_id}")
def delete(doc_id: str):
    try:
        app.state.lab.delete(doc_id)
        return {"version": app.state.lab.state.version}
    except KeyError as exc:
        raise HTTPException(404, "Unknown document") from exc


@app.get("/sources/{doc_id}")
def source(doc_id: str, version: int):
    lab = app.state.lab
    doc = lab.state.docs.get(doc_id)
    if doc is None or doc.version != version:
        raise HTTPException(404, "Source updated or removed")
    return FileResponse(
        lab.sources / doc.content_hash,
        media_type=doc.mime,
        filename=doc.filename,
        content_disposition_type="inline" if doc.mime == "application/pdf" else "attachment",
    )


@app.get("/assets/{asset_id}")
def asset(asset_id: str):
    lab = app.state.lab
    if not any(asset_id in c.asset_names() for c in lab.state.chunks):
        raise HTTPException(404, "Unknown or retired visual")
    path = lab.assets / asset_id
    if path.is_symlink() or not path.is_file():
        raise HTTPException(404, "Missing visual")
    return FileResponse(
        path, media_type="application/json" if path.suffix == ".json" else "image/png"
    )


@app.get("/ingestion")
def jobs():
    return app.state.jobs.recent()


@app.get("/ingestion/{job_id}")
def job(job_id: str):
    for event in jobs():
        if event.job_id == job_id:
            return event
    raise HTTPException(404, "Unknown or expired job")


@app.post("/query")
def query(config: QueryConfig, request: Request):
    return app.state.lab.query(config, accepted=request.state.accepted)


@app.delete("/query/stream/{stream_id}", status_code=204)
async def stop_stream(stream_id: str):
    # IDs are random per response. Stopping an already finished stream is harmless.
    stop = app.state.streams.get(stream_id)
    if stop:
        stop.cancel()


@app.post("/query/stream")
async def stream(config: QueryConfig, request: Request):
    loop = asyncio.get_running_loop()
    events = asyncio.Queue()
    stream_id = uuid4().hex
    stop = QueryStop()

    def publish(item):
        loop.call_soon_threadsafe(events.put_nowait, item)

    def emit(token):
        stop.check()
        publish({"type": "token", "text": token})

    def worker():
        try:
            stop.check()
            result = app.state.lab.query(config, emit, accepted=request.state.accepted, stop=stop)
            stop.check()
            publish({"type": "final", "result": result.model_dump()})
        except Stopped:
            publish({"type": "stopped"})
        except Exception:
            logging.getLogger(__name__).exception("Streaming query failed")
            publish({"type": "error", "error": "Query failed. Check server logs."})

    async def generate():
        app.state.streams[stream_id] = stop
        future = app.state.workers.submit(worker)
        try:
            # Flush response headers immediately, even while the model is loading.
            yield ": connected\n\n"
            while True:
                item = await events.get()
                yield "data: " + json.dumps(item, allow_nan=False) + "\n\n"
                if item["type"] != "token":
                    break
        finally:
            app.state.streams.pop(stream_id, None)
            stop.cancel()
            future.cancel()

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no", "X-Stream-Id": stream_id},
    )


@app.get("/benchmark")
def benchmark():
    try:
        with (RESULTS / "summary.csv").open(encoding="utf8") as f:
            summary = list(csv.DictReader(f))
        queries = [
            json.loads(line) for line in (RESULTS / "queries.jsonl").read_text().splitlines()
        ]
        return {
            "summary": summary,
            "queries": queries,
            "manifest": json.loads((RESULTS / "manifest.json").read_text()),
        }
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        raise HTTPException(404, "No completed benchmark. Run python -m evaluation.run") from exc


@app.get("/benchmark/summary.csv")
def download():
    path = RESULTS / "summary.csv"
    if not path.is_file():
        raise HTTPException(404, "No benchmark results")
    return FileResponse(path, filename="summary.csv")
