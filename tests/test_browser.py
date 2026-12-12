"""End-to-end local check using a disposable library and the installed Chromium."""

import shutil
import socket
from threading import Thread
from time import monotonic, sleep

import pytest
import uvicorn
from playwright.sync_api import expect, sync_playwright

from aero.api import RESULTS, app
from evaluation.corpus import build


@pytest.mark.skipif(not shutil.which("chromium"), reason="system Chromium not installed")
def test_browser_walkthrough(tmp_path, monkeypatch):
    monkeypatch.setenv("AERO_ROOT", str(tmp_path / "library"))
    monkeypatch.setenv("AERO_ENABLE_PAID", "false")
    files = tmp_path / "docs"
    build(files)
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
            with sync_playwright() as driver:
                browser = driver.chromium.launch(executable_path=shutil.which("chromium"))
                page = browser.new_page()
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.set_default_timeout(10000)
                page.goto(base)
                page.locator("#upload").set_input_files([files / "map.png", files / "fan.md"])
                expect(page.locator("#library .file")).to_have_count(2, timeout=15000)
                page.locator("#new").click()
                page.get_by_text("Diagram search").click()
                expect(page.locator("#conversation article")).to_contain_text("Bay Delta")
                page.locator(".cite").first.click()
                expect(page.locator("#preview-body img")).to_be_visible()
                page.keyboard.press("Escape")
                page.get_by_text("Inspect retrieval").click()
                expect(page.locator(".evidence table").first).to_be_visible()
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
                        page.get_by_text("Export CSV", exact=False).click()
                    assert (
                        download.value.path().read_bytes() == (RESULTS / "summary.csv").read_bytes()
                    )
                page.set_viewport_size({"width": 375, "height": 820})
                assert page.evaluate("document.body.scrollWidth") <= 375
                assert not errors
                browser.close()
        finally:
            server.should_exit = True
            thread.join(15)
