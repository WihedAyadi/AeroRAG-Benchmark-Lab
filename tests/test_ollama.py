"""Simulated Ollama HTTP with real AeroRAG retrieval, selection and validation."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from aero import ollama
from aero.api import app
from aero.models import Chunk, Evidence, QueryConfig


@pytest.fixture
def server(monkeypatch, tmp_path):
    monkeypatch.setenv("AERO_OLLAMA_MODEL", "qwen3:4b")
    monkeypatch.setenv("AERO_ENABLE_PAID", "false")
    monkeypatch.setenv("AERO_ROOT", str(tmp_path / "library"))
    requests = []
    events = [
        {"message": {"content": "Value 42 "}, "done": False},
        {"message": {"content": "[1]"}, "done": False},
        {
            "message": {"content": ""},
            "done": True,
            "done_reason": "stop",
            "eval_count": 6,
            "prompt_eval_count": 70,
        },
    ]
    inventory = [{"name": "qwen3:4b", "size": 2500000000}]

    def handle(request):
        assert request.url.host == "127.0.0.1" and request.url.port == 11434
        assert "Authorization" not in request.headers
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": inventory})
        assert request.url.path == "/api/chat"
        requests.append(json.loads(request.content))
        return httpx.Response(200, text="\n".join(json.dumps(row) for row in events))

    client = httpx.Client

    def connect(**kwargs):
        assert kwargs["trust_env"] is False
        return client(transport=httpx.MockTransport(handle), **kwargs)

    monkeypatch.setattr(httpx, "Client", connect)
    return requests, events, inventory


def test_stream_and_citation(server, tmp_path):
    requests, events, _ = server
    path = tmp_path / "exhibit.txt"
    path.write_text("The exhibit code value is 42.")
    with TestClient(app) as client:
        assert client.get("/health").json()["ollama_model"] == "qwen3:4b"
        assert app.state.lab.ingest(path).stage == "ready"
        query = {"provider": "ollama", "question": "What is the exhibit code value?", "mode": "E8"}
        stream = client.post("/query/stream", json=query)
        rows = [json.loads(line[6:]) for line in stream.iter_lines() if line.startswith("data: ")]
        result = rows[-1]["result"]
        assert rows[0]["text"] == "Value 42 "
        assert result["status"] == "answered"
        assert result["citations"] == [result["evidence"][0]["chunk"]["id"]]
        assert result["tokens"] == {"input": 70, "output": 6}
        assert result["estimated_usd"] == 0 and result["actual_usd"] is None
        request = requests[0]
        assert request["model"] == "qwen3:4b" and request["think"] is False
        assert request["options"]["num_ctx"] == 4096
        assert "exhibit code value is 42" in request["messages"][1]["content"]
        assert result["images_sent"] == 0
        events[1]["message"]["content"] = "[1] INSUFFICIENT_EVIDENCE"
        mixed = client.post("/query", json=query).json()
        assert mixed["status"] == "invalid" and "insufficient evidence" in mixed["reason"]
        events[1]["message"]["content"] = "[99]"
        assert client.post("/query", json=query).json()["status"] == "invalid"
        events.pop()
        assert client.post("/query", json=query).json()["status"] == "error"


def test_baseline_and_no_fallback(server):
    requests, _, inventory = server
    config = QueryConfig(provider="ollama", mode="E0", question="Compute seven times six")
    ollama.generate(config, [], lambda _: None)
    assert requests[0]["messages"][1]["content"] == config.question
    inventory.clear()
    with pytest.raises(ollama.OllamaError, match="unavailable"):
        ollama.generate(config, [], lambda _: None)
    assert len(requests) == 1


def test_byte_budget():
    chunk = Chunk(id="123", document_id="abc", version=1, filename="x.txt", text='文"\\' * 3000)
    selected = ollama.fit("question", [Evidence(chunk=chunk)])
    assert 0 < len(selected[0].chunk.text) < len(chunk.text)
    assert (
        len((ollama.SYSTEM + ollama.prompt("question", selected)).encode()) + ollama.OUTPUT + 128
        <= 4096
    )


def test_focus_preserves_complementary_passages_and_original_chunks():
    question = "Does the project duration in Table 8 agree with the project duration in the report?"
    texts = [
        "Project duration in Table 18 was incorrect. "
        + "Background. " * 210
        + "\nTable 8. Project duration was 19 months.",
        "Appendix. " * 200 + "The report gives a project duration of 25 months.",
    ]
    hits = [
        Evidence(
            chunk=Chunk(
                id=str(i), document_id="doc", filename="report.pdf", version=1, page=i, text=t
            )
        )
        for i, t in enumerate(texts, 1)
    ]
    chosen = ollama.fit(question, ollama.focus(question, hits, 800))
    assert [h.chunk.id for h in chosen] == ["1", "2"]
    assert [h.chunk.page for h in chosen] == [1, 2]
    assert "19 months" in chosen[0].chunk.text
    assert "25 months" in chosen[1].chunk.text
    assert sum(len(h.chunk.text) for h in chosen) <= 800
    assert [h.chunk.text for h in hits] == texts
    assert all(h.chunk.text in texts[i] for i, h in enumerate(chosen))


def test_short_evidence_unchanged_and_no_split_digits():
    chunk = Chunk(id="abc", document_id="doc", version=1, filename="lab", text="Reading 12345")
    hits = [Evidence(chunk=chunk)]
    assert ollama.focus("Reading", hits, 512) == hits
    assert ollama.focus("Reading", hits, 10)[0].chunk.text == "Reading"
