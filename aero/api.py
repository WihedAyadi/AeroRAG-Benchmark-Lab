"""One FastAPI process owns the library, workers and static browser application."""

import csv
import json
import logging
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from queue import Queue
from time import perf_counter

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import ollama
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
    model = ollama.model_name() if ollama.installed() else None
    return {
        "version": app.state.lab.state.version,
        "ollama_model": model,
        "providers": ["local", *(["ollama"] if model else []), *available()],
        "ocr": bool(shutil.which("tesseract")),
        "engine": ENGINE,
    }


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
    if not any(c.asset_id == asset_id for c in lab.state.chunks):
        raise HTTPException(404, "Unknown or retired visual")
    return FileResponse(lab.assets / asset_id, media_type="image/png")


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


@app.post("/query/stream")
def stream(config: QueryConfig, request: Request):
    events = Queue()

    def worker():
        try:

            def emit(token):
                events.put({"type": "token", "text": token})

            result = app.state.lab.query(config, emit, accepted=request.state.accepted)
            events.put({"type": "final", "result": result.model_dump()})
        except Exception:
            logging.getLogger(__name__).exception("Streaming query failed")
            events.put({"type": "error", "error": "Query failed. Check server logs."})

    app.state.workers.submit(worker)

    def generate():
        while True:
            item = events.get()
            yield "data: " + json.dumps(item, allow_nan=False) + "\n\n"
            if item["type"] != "token":
                break

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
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
