"""Use real retrieval and a simulated local llama-server stream."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from aero import llama_cpp, ollama
from aero.api import app
from aero.cancellation import QueryStop, Stopped
from aero.models import QueryConfig


@pytest.fixture
def server(monkeypatch, tmp_path):
    monkeypatch.setenv("AERO_LLAMA_CPP_MODEL", "aerorag")
    monkeypatch.setenv("AERO_LLAMA_CPP_PORT", "18086")
    monkeypatch.setenv("AERO_LLAMA_CPP_API_KEY", "test-only")
    monkeypatch.setenv("AERO_ENABLE_PAID", "false")
    monkeypatch.setenv("AERO_ROOT", str(tmp_path / "library"))
    monkeypatch.setattr(ollama, "installed", lambda **kwargs: False)
    monkeypatch.setenv("OPENAI_API_KEY", "never-forward-this")
    calls = []
    ids = [{"id": "aerorag"}]
    events = [
        {"choices": [{"index": 0, "delta": {"role": "assistant"}}]},
        {"choices": [{"delta": {"content": "AX-392 "}}]},
        {"choices": [{"delta": {"content": "[1]"}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 131, "completion_tokens": 15}},
        "[DONE]",
    ]

    def respond(req):
        assert req.url.host == "127.0.0.1" and req.url.port == 18086
        assert req.headers["authorization"] == "Bearer test-only"
        if req.url.path == "/v1/models":
            return httpx.Response(200, json={"data": ids})
        assert req.url.path == "/v1/chat/completions"
        calls.append(json.loads(req.content))
        return httpx.Response(
            200,
            text="".join(
                "data: " + (v if isinstance(v, str) else json.dumps(v)) + "\n\n" for v in events
            ),
        )

    original = httpx.Client

    def connect(**kwargs):
        assert kwargs["trust_env"] is False and kwargs["follow_redirects"] is False
        return original(transport=httpx.MockTransport(respond), **kwargs)

    monkeypatch.setattr(httpx, "Client", connect)
    return calls, ids, events


def test_cited_local_answer_and_no_image_upload(server, tmp_path):
    calls, _, events = server
    path = tmp_path / "valve.txt"
    path.write_text("The amber valve code on the panel is AX-392.")
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["llama_cpp_model"] == "aerorag"
        assert health["providers"] == ["local", "llama_cpp"]
        assert app.state.lab.ingest(path).stage == "ready"
        request = {
            "provider": "llama_cpp",
            "mode": "E8",
            "question": "What is the amber valve code?",
        }
        response = client.post("/query/stream", json=request)
        rows = [json.loads(line[6:]) for line in response.iter_lines() if line.startswith("data: ")]
        result = rows[-1]["result"]
        assert rows[0]["text"] == "AX-392 "
        assert result["status"] == "answered" and result["model"] == "aerorag"
        assert result["estimated_usd"] == 0 and result["images_sent"] == 0
        assert result["tokens"] == {"input": 131, "output": 15}
        assert result["citations"] == [result["evidence"][0]["chunk"]["id"]]
        assert calls[0]["messages"][0]["content"] == ollama.SYSTEM
        assert "images" not in calls[0]["messages"][1]
        assert calls[0]["max_tokens"] == ollama.OUTPUT
        assert calls[0]["chat_template_kwargs"] == {"enable_thinking": False}
        events[2]["choices"][0]["delta"]["content"] = "[8]"
        assert client.post("/query", json=request).json()["status"] == "invalid"


def test_unconfigured_ports_and_missing_model_never_send_question(server, monkeypatch):
    calls, ids, _ = server
    cfg = QueryConfig(question="hello", provider="llama_cpp", mode="E0")
    for value in ("", "0", "-1", "8080/path", "other.host:999", "65536", "08:0", "12345678"):
        monkeypatch.setenv("AERO_LLAMA_CPP_PORT", value)
        assert llama_cpp.available_model() is None
        with pytest.raises(llama_cpp.LlamaCppError):
            llama_cpp.generate(cfg, [], print)
    monkeypatch.delenv("AERO_LLAMA_CPP_PORT")
    ids.clear()
    assert llama_cpp.available_model() is None
    with pytest.raises(llama_cpp.LlamaCppError, match="unavailable"):
        llama_cpp.generate(cfg, [], print)
    monkeypatch.delenv("AERO_LLAMA_CPP_MODEL")
    assert llama_cpp.available_model() is None and calls == []


@pytest.mark.parametrize(
    "fault", ["empty", "length", "no_stop", "no_done", "invalid", "server_error"]
)
def test_incomplete_streams_fail_closed(server, fault):
    _, _, events = server
    cfg = QueryConfig(question="hello", provider="llama_cpp", mode="E0")
    if fault == "empty":
        events[1]["choices"][0]["delta"]["content"] = ""
        events[2]["choices"][0]["delta"]["content"] = ""
    if fault == "length":
        events[2]["choices"][0]["finish_reason"] = "length"
    if fault == "no_stop":
        events[2]["choices"][0]["finish_reason"] = None
    if fault == "no_done":
        events.pop()
    if fault == "invalid":
        events[1] = "bad json"
    if fault == "server_error":
        events[1] = {"error": "private failure details"}
    with pytest.raises(llama_cpp.LlamaCppError) as failure:
        llama_cpp.generate(cfg, [], lambda text: None)
    assert "private" not in str(failure.value)


def test_cancellation_and_baseline(server):
    calls, _, _ = server
    stop = QueryStop()
    cfg = QueryConfig(question="hello", provider="llama_cpp", mode="E0")
    with pytest.raises(Stopped):
        llama_cpp.generate(cfg, [], lambda text: stop.cancel(), stop=stop)
    assert calls[0]["messages"] == [
        {"role": "system", "content": ollama.BASELINE},
        {"role": "user", "content": "hello"},
    ]
    with pytest.raises(Stopped):
        llama_cpp.generate(cfg, [], print, stop=stop)
    assert len(calls) == 1
