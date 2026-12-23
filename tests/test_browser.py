"""End-to-end local check using a disposable library and the installed Chromium."""

import hashlib
import shutil
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Thread
from time import monotonic, sleep

import pytest
import uvicorn
from playwright.sync_api import expect, sync_playwright

from aero import ollama
from aero.api import RESULTS, app
from evaluation.corpus import build

BROWSER = shutil.which("chromium") or shutil.which("google-chrome")
pytestmark = pytest.mark.skipif(not BROWSER, reason="Chromium or Chrome not installed")


@pytest.fixture
def live_app(tmp_path, monkeypatch):
    monkeypatch.setenv("AERO_ROOT", str(tmp_path / "library"))
    monkeypatch.setenv("AERO_ENABLE_PAID", "false")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        base = f"http://127.0.0.1:{sock.getsockname()[1]}/"
        server = uvicorn.Server(uvicorn.Config(app, log_level="error", ws="none"))
        thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = monotonic() + 15
            while not server.started and monotonic() < deadline:
                sleep(0.02)
            assert server.started
            yield base
        finally:
            server.should_exit = True
            thread.join(15)


def test_browser_walkthrough(tmp_path, live_app):
    base = live_app
    files = tmp_path / "docs"
    build(files)
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=BROWSER)
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.set_default_timeout(10000)
        page.goto(base)
        page.locator("#upload").set_input_files([files / "map.png", files / "fan.md"])
        expect(page.locator("#library .file")).to_have_count(2, timeout=15000)
        expect(page.locator("#jobs")).to_contain_text("Indexed · v1")
        page.locator("#new").click()
        page.get_by_text("Diagram search").click()
        expect(page.locator("#conversation article")).to_contain_text("Bay Delta")
        page.locator(".cite").first.click()
        expect(page.locator("#preview-body img")).to_be_visible()
        overlay = page.get_by_label("Figure overlay")
        overlay.select_option("0")
        expect(page.locator(".figure-view rect").first).to_be_visible()
        expect(page.get_by_text("Geometry JSON")).to_be_visible()
        overlay.select_option("")
        expect(page.locator(".figure-view rect")).to_have_count(0)
        page.locator("#preview-body .origin summary").click()
        expect(page.locator("#preview-body .origin")).to_contain_text("OCR")
        expect(page.locator("#preview-body .origin code")).to_have_text(
            hashlib.sha256((files / "map.png").read_bytes()).hexdigest()
        )
        page.keyboard.press("Escape")
        page.get_by_text("Inspect retrieval").click()
        expect(page.locator(".evidence table").first).to_be_visible()
        page.locator("#upload").set_input_files(files / "parts.csv")
        expect(page.locator("#library .file")).to_have_count(3, timeout=15000)
        page.locator("#new").click()
        page.get_by_text("Table search").click()
        page.locator(".cite").first.click()
        expect(page.locator("#preview-body tbody")).to_contain_text("62 g")
        expect(page.locator("#preview-body thead")).to_be_visible()
        page.keyboard.press("Escape")
        page.locator("#new").click()
        page.locator("#mode").select_option("E1")
        page.locator("#question").fill("What is the serial number of fan AX-410?")
        page.locator("#send").click()
        expect(page.locator("#conversation article")).to_contain_text("SN-731")
        page.locator("#question").fill("Where is object KL-000?")
        page.locator("#send").click()
        expect(page.locator("#conversation article")).to_contain_text("abstained")
        if (RESULTS / "summary.csv").exists():
            page.goto(base + "#benchmarks")
            expect(page.locator("#benchmarks tbody tr").first).to_be_visible()
            with page.expect_download() as download:
                page.get_by_role("link", name="Export CSV").click()
            assert download.value.path().read_bytes() == (RESULTS / "summary.csv").read_bytes()
        page.set_viewport_size({"width": 375, "height": 820})
        assert page.evaluate("document.body.scrollWidth") <= 375
        assert not errors
        browser.close()


def test_cancel_model_and_retry(live_app, monkeypatch):
    """Actual browser and HTTP sockets, with a deliberately stalled Ollama stand-in."""
    started, closed = Event(), Event()

    class Model(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"models":[{"name":"qwen3:4b","size":123}]}')

        def do_POST(self):
            data = self.rfile.read(int(self.headers["Content-Length"]))
            if b"streaming" in data:
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"message":{"content":"Partial text"},"done":false}\n')
                self.wfile.flush()
            started.set()
            self.connection.settimeout(8)
            if self.connection.recv(1) == b"":
                closed.set()

    with ThreadingHTTPServer(("127.0.0.1", 0), Model) as model:
        monkeypatch.setattr(ollama, "API", f"http://127.0.0.1:{model.server_port}/api")
        monkeypatch.setenv("AERO_OLLAMA_MODEL", "qwen3:4b")
        thread = Thread(target=model.serve_forever, daemon=True)
        thread.start()
        try:
            with sync_playwright() as driver:
                browser = driver.chromium.launch(executable_path=BROWSER)
                page = browser.new_page()
                page.goto(live_app)
                for question in ("streaming", "before headers", "disconnect"):
                    started.clear()
                    closed.clear()
                    page.select_option("#provider", "ollama", timeout=5000)
                    page.select_option("#mode", "E0")
                    page.fill("#question", question)
                    page.click("#send")
                    assert started.wait(5)
                    if question == "streaming":
                        expect(page.locator("#stream")).to_have_text("Partial text")
                        page.fill("#question", "Keep my draft")
                        page.get_by_role("button", name="Stop", exact=True).click()
                        expect(page.locator("#conversation")).to_contain_text("Partial text")
                        expect(page.locator("#question")).to_have_value("Keep my draft")
                    elif question == "before headers":
                        page.keyboard.press("Escape")
                        expect(page.locator("#question")).to_have_value(question)
                    else:
                        page.reload()
                    assert closed.wait(3), "Model request was left running"
                    if question != "disconnect":
                        expect(page.locator("#conversation")).to_contain_text("Generation stopped")
                        expect(page.locator("#stop")).to_be_hidden()
                        expect(page.locator("#send")).to_be_enabled()
                page.select_option("#provider", "local")
                page.select_option("#mode", "E7")
                page.fill("#question", "Where is object KL-000?")
                page.click("#send")
                expect(page.locator("#conversation article")).to_contain_text("abstained")
                browser.close()
        finally:
            model.shutdown()
            thread.join(3)


def test_vision_selection_and_inspector(live_app, monkeypatch, tmp_path):
    files = tmp_path / "docs"
    build(files)
    monkeypatch.setenv("AERO_OLLAMA_VISION_MODEL", "test-eye:1b")
    monkeypatch.setattr(ollama, "installed", lambda *, vision=False: vision)

    def generate(config, hits, emit, **kwargs):
        assert config.provider == "ollama_vision" and config.mode == "E8"
        image = next(h.chunk for h in hits if h.chunk.asset_id)
        return {"answer": f"Bay Delta [{image.id}]", "model": "test-eye:1b", "images_sent": 1}

    monkeypatch.setattr(ollama, "generate", generate)
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=BROWSER)
        page = browser.new_page()
        page.goto(live_app)
        page.locator("#upload").set_input_files(files / "map.png")
        expect(page.locator("#library .file")).to_have_count(1, timeout=15000)
        page.locator("#new").click()
        page.select_option("#provider", "ollama_vision", timeout=5000)
        page.select_option("#mode", "E7")
        expect(page.locator("#hint")).to_contain_text("text only")
        page.select_option("#mode", "E8")
        expect(page.locator("#hint")).to_contain_text("first retrieved image")
        page.get_by_text("Diagram search").click()
        expect(page.locator("#conversation article")).to_contain_text("1 image sent")
        page.get_by_text("Inspect retrieval").click()
        expect(page.locator(".evidence").first).to_contain_text("Image sent to local vision model")
        assert page.locator("#provider").input_value() == "ollama_vision"
        browser.close()


def test_save_then_transform_and_rebuild(live_app, tmp_path):
    doc = tmp_path / "gallery.txt"
    doc.write_text("Unit AX-321 is green. It travels in crate CX-715.")
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=BROWSER)
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.set_default_timeout(12000)
        page.goto(live_app + "#documents")
        page.locator("#pipeline").select_option("elt")
        page.locator("#upload").set_input_files(doc)
        expect(page.locator("#originals")).to_contain_text("Saved only")
        expect(page.locator("#library .file")).to_have_count(0)
        page.reload()
        page.get_by_role("button", name="Transform", exact=True).click()
        # A completed job and the library snapshot can land in different
        # five-second polls. Playwright assertions use their own timeout.
        expect(page.locator("#library")).to_contain_text("v1", timeout=12000)
        page.locator("#chunk-size").fill("4")
        page.locator("#overlap").fill("1")
        page.get_by_role("button", name="Rebuild").click()
        expect(page.locator("#library")).to_contain_text("v2", timeout=12000)
        page.locator("#originals summary").click()
        expect(page.locator("#originals")).to_contain_text("4 tokens · 1 overlap")
        page.set_viewport_size({"width": 375, "height": 820})
        assert page.evaluate("document.body.scrollWidth") <= 375
        assert not errors
        browser.close()


def test_figure_dashboard(live_app, tmp_path):
    from evaluation.visual_fixtures import build as visual_pdfs

    visual_pdfs(tmp_path, 0)
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=BROWSER)
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(live_app + "#figures")
        expect(page.locator("#fig-status")).to_contain_text("No indexed visuals")
        for name in ("harbor.pdf", "orchard.pdf"):
            app.state.lab.ingest(tmp_path / name)
        page.reload()
        expect(page.locator("#fig-gallery button")).to_have_count(4)
        page.locator("#fig-document").select_option(label="orchard.pdf")
        expect(page.locator("#fig-gallery button")).to_have_count(2)
        page.locator('[data-kind="Line chart"]').click()
        expect(page.locator("#fig-gallery button")).to_have_count(1)
        expect(page.locator("#fig-focus")).to_contain_text("printed grid")
        page.locator("#fig-open").click()
        page.get_by_label("Figure overlay").select_option("1")
        expect(page.locator(".figure-view rect").first).to_be_visible()
        page.keyboard.press("Escape")
        page.locator("#fig-search").fill("Harbor")
        expect(page.locator("#fig-export")).to_be_disabled()
        expect(page.locator("#fig-focus")).to_contain_text("No matching")
        page.locator("#fig-reset").click()
        page.locator("#fig-search").fill("traffic")
        with page.expect_download() as download:
            page.locator("#fig-export").click()
        csv = download.value.path().read_text(encoding="utf-8-sig")
        assert "harbor.pdf" in csv and "Bar chart" in csv and "orchard.pdf" not in csv
        page.set_viewport_size({"width": 375, "height": 820})
        page.locator("#fig-reset").click()
        page.locator("#fig-gallery button").last.click()
        expect(page.locator("#fig-focus")).to_contain_text("Venn diagram")
        assert page.evaluate("document.body.scrollWidth") <= 375
        assert not errors
        browser.close()


def test_figure_review_pagination_and_safe_export(live_app):
    rows = [
        {
            "id": str(i),
            "document_id": "a",
            "filename": "=1+2.pdf",
            "version": 1,
            "page": i + 1,
            "asset_id": "sample.png",
            "section": "",
            "metadata": {"caption": '<img src=x onerror="alert(1)">'},
            "kind": "Unclassified" if i < 13 else "Page scan",
            "reason": "Check manually",
            "size": None,
            "counts": {},
            "limited": [],
        }
        for i in range(14)
    ]
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=BROWSER)
        page = browser.new_page()
        page.route("**/figures", lambda route: route.fulfill(json={"version": 0, "figures": rows}))
        page.route(
            "**/assets/sample.png",
            lambda route: route.fulfill(
                content_type="image/svg+xml", body='<svg xmlns="http://www.w3.org/2000/svg"/>'
            ),
        )
        page.goto(live_app + "#figures")
        page.locator('[data-group="review"]').click()
        expect(page.locator("#fig-gallery button")).to_have_count(12)
        page.locator("#fig-next").click()
        expect(page.locator("#fig-range")).to_have_text("13–13 of 13")
        expect(page.locator("#fig-gallery button")).to_have_count(1)
        expect(page.locator("#fig-focus h3 img")).to_have_count(0)
        with page.expect_download() as download:
            page.locator("#fig-export").click()
        csv = download.value.path().read_text(encoding="utf-8-sig")
        assert csv.count("'=1+2.pdf") == 13 and "Page scan" not in csv
        page.locator('[data-group="scan"]').click()
        expect(page.locator("#fig-focus .fig-tag")).to_have_text("Page scan")
        expect(page.locator("#fig-pager")).to_be_hidden()
        browser.close()


def test_confirm_correct_export_and_clear(live_app, tmp_path):
    import csv

    from evaluation.visual_fixtures import build as visual_pdfs

    visual_pdfs(tmp_path, 0)
    app.state.lab.ingest(tmp_path / "orchard.pdf")
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=BROWSER)
        page = browser.new_page()
        page.set_default_timeout(7000)
        page.goto(live_app + "#figures")
        page.get_by_role("button", name="Confirm label").click()
        expect(page.locator("#fig-review strong")).to_contain_text("Confirmed")
        page.get_by_label("Human label").select_option("Scatter plot")
        page.get_by_role("button", name="Update label").click()
        expect(page.locator("#fig-review strong")).to_contain_text("Corrected")
        page.reload()
        page.locator('[data-group="reviewed"]').click()
        expect(page.locator("#fig-gallery button")).to_have_count(1)
        expect(page.locator("#fig-focus .fig-tag")).to_have_text("Scatter plot")
        expect(page.locator("#fig-focus p")).to_contain_text("Line chart")
        expect(page.locator("#fig-chart button")).to_have_count(1)
        expect(page.locator("#fig-progress strong")).to_have_text("1 / 2")
        with page.expect_download() as download:
            page.locator("#fig-export").click()
        with download.value.path().open(encoding="utf-8-sig") as f:
            (row,) = csv.DictReader(f)
        assert row["Decision"] == "Corrected" and row["Suggested type"] == "Line chart"
        assert row["Human label"] == row["Effective type"] == "Scatter plot"
        assert row["Reviewed at (UTC)"] and row["Asset ID"].endswith(".png")
        page.set_viewport_size({"width": 375, "height": 820})
        assert page.evaluate("document.body.scrollWidth") <= 375
        page.get_by_role("button", name="Clear review").click()
        expect(page.locator("#fig-gallery button")).to_have_count(0)
        page.locator("#fig-reset").click()
        expect(page.locator("#fig-focus .fig-tag")).to_have_text("Line chart")
        browser.close()
