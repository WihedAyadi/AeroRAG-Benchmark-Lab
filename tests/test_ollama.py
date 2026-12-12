"""Simulated Ollama HTTP with real AeroRAG retrieval, selection and validation."""

import base64
import io
import json

import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from aero import ollama
from aero.api import app
from aero.models import Chunk, Evidence, QueryConfig


@pytest.fixture
def server(monkeypatch, tmp_path):
    monkeypatch.setenv("AERO_OLLAMA_MODEL", "qwen3:4b")
    monkeypatch.delenv("AERO_OLLAMA_VISION_MODEL", raising=False)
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
        if request.url.path == "/api/show":
            name = json.loads(request.content)["model"]
            info = next(item for item in inventory if item["name"] == name)
            return httpx.Response(200, json=info)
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


@pytest.fixture
def vision(server, monkeypatch):
    monkeypatch.setenv("AERO_OLLAMA_VISION_MODEL", "local-eye:1b")
    server[2].append(
        {"name": "local-eye:1b", "size": 98765, "capabilities": ["completion", "vision"]}
    )
    return server


def test_vision_requires_local_capability_and_never_falls_back(vision):
    requests, _, inventory = vision
    config = QueryConfig(provider="ollama_vision", mode="E8", question="Read Figure 4.")
    with TestClient(app) as client:
        info = client.get("/health").json()
        assert info["ollama_vision_model"] == "local-eye:1b"
        assert info["providers"] == ["local", "ollama", "ollama_vision"]
        for invalid in (
            {"remote_host": "example.test"},
            {"remote_model": "remote"},
            {"size": 0},
            {"capabilities": ["completion"]},
            {"capabilities": "vision"},
        ):
            original = inventory[-1]
            inventory[-1] = {**original, **invalid}
            assert "ollama_vision" not in client.get("/health").json()["providers"]
            with pytest.raises(ollama.OllamaError, match="vision model"):
                ollama.generate(config, [], lambda _: None)
            inventory[-1] = original
    assert not requests


def test_vision_only_sees_matching_figure_in_e8(vision, tmp_path, monkeypatch):
    requests, events, _ = vision
    events[0]["message"]["content"] = "Arrow points right "
    monkeypatch.setattr("aero.parser.shutil.which", lambda _: None)
    path = tmp_path / "flow.pdf"
    with pymupdf.open() as doc:
        for number, color in [(4, "blue"), (40, "red")]:
            image = Image.new("RGB", (1800, 900), "white")
            ImageDraw.Draw(image).polygon(
                [
                    (100, 350),
                    (950, 350),
                    (950, 100),
                    (1600, 450),
                    (950, 800),
                    (950, 550),
                    (100, 550),
                ],
                fill=color,
            )
            out = io.BytesIO()
            image.save(out, format="PNG")
            page = doc.new_page()
            page.insert_image(pymupdf.Rect(30, 60, 530, 310), stream=out.getvalue())
            page.insert_text((30, 330), f"Figure {number}. Process overview.")
        doc.save(path)

    with TestClient(app) as client:
        assert app.state.lab.ingest(path).stage == "ready"
        query = {
            "provider": "ollama_vision",
            "mode": "E8",
            "question": "Which direction does the arrow point in Figure 4?",
        }
        result = client.post("/query", json=query).json()
        assert result["status"] == "answered" and result["model"] == "local-eye:1b"
        assert result["images_sent"] == 1
        source = result["evidence"][0]["chunk"]
        assert source["page"] == 1 and result["citations"] == [source["id"]]
        assert "images" not in source["metadata"]
        system, user = requests[0]["messages"]
        assert "source [1]" in system["content"] and "Figure 40" not in user["content"]
        assert len(user["images"]) == 1
        with Image.open(io.BytesIO(base64.b64decode(user["images"][0], validate=True))) as sent:
            assert sent.size == (1024, 512) and sent.getpixel((500, 250)) == (0, 0, 255)
        assert requests[0]["options"]["num_ctx"] == 6144
        for change in [{"mode": "E7"}, {"provider": "ollama"}, {"question": "Explain Figure 41."}]:
            assert client.post("/query", json={**query, **change}).json()["status"] == "abstained"
        assert len(requests) == 1
        (app.state.lab.assets / source["asset_id"]).unlink()
        assert client.post("/query", json=query).json()["status"] == "error"
        assert len(requests) == 1


def test_vision_binds_first_image_to_correct_source_and_controls(vision, tmp_path):
    requests, events, _ = vision
    events[1]["message"]["content"] = "[2]"
    image_id = "a" * 64 + ".png"
    Image.new("RGB", (80, 80), "red").save(tmp_path / image_id)
    hits = [
        Evidence(
            chunk=Chunk(
                id=str(n) * 24,
                document_id="doc",
                version=1,
                filename="x.pdf",
                text="Value 42",
                asset_id=image_id if n > 1 else None,
            )
        )
        for n in (1, 2, 3)
    ]
    config = QueryConfig(question="What is the value?", mode="E8", provider="ollama_vision")
    for cfg, context in (
        (config.model_copy(update={"mode": "E7"}), hits),
        (config.model_copy(update={"provider": "ollama"}), hits),
        (config, hits[:1]),
    ):
        res = ollama.generate(cfg, context, lambda _: None, assets=tmp_path)
        assert res["images_sent"] == 0 and "images" not in requests[-1]["messages"][1]
    res = ollama.generate(config, hits, lambda _: None, assets=tmp_path)
    assert res["answer"] == "Value 42 [" + hits[1].chunk.id + "]"
    system, user = requests[-1]["messages"]
    assert "source [2]" in system["content"] and len(user["images"]) == 1


def test_local_image_guard_rejects_invalid_assets(tmp_path):
    target = tmp_path / ("b" * 64 + ".png")
    link = tmp_path / ("c" * 64 + ".png")
    target.write_bytes(b"bad PNG")
    link.symlink_to(target)
    for name in (target.name, link.name, "../" + target.name):
        with pytest.raises(ollama.OllamaError):
            ollama._image(tmp_path, name)
    with target.open("wb") as stream:
        stream.truncate(8_000_001)
    with pytest.raises(ollama.OllamaError, match="8 MB"):
        ollama._image(tmp_path, target.name)


def test_mirrored_control_needs_two_different_answers(vision, tmp_path, monkeypatch):
    from contextlib import closing

    from aero.lab import Lab
    from evaluation.vision import check

    requests, events, _ = vision
    # A model always answering "right" must fail the paired check.
    events[0]["message"]["content"] = "right "
    monkeypatch.setattr("aero.parser.shutil.which", lambda _: None)
    with closing(Lab(tmp_path / "index")) as lab:
        assert not check(lab, tmp_path / "diagram.pdf")
    first, second = [r["messages"][1] for r in requests]
    assert first["images"] != second["images"]
    assert first["content"] == second["content"]


def test_prompt_links_require_complementary_terms_and_a_shared_code(server):
    requests, events, _ = server
    config = QueryConfig(question="Which team stores the ceramic vase?", provider="ollama")

    def record(name, text):
        return Evidence(chunk=Chunk(id=name, document_id=name, filename=name, version=1, text=text))

    item = record("inventory", "Ceramic vase in locker LN-86.")
    owner = record("register", "Team Willow stores locker LN-86.")
    unrelated = record("different", "Team Willow stores locker LN-12.")
    events[0]["message"]["content"] = "Ceramic vase in LN-86 [1]. Team Willow "
    events[1]["message"]["content"] = "[2]"
    data = ollama.generate(config, [item, owner], lambda _: None)
    assert requests[-1]["messages"][0]["content"] == ollama.LINKED_SYSTEM
    assert requests[-1]["options"]["stop"][0] in ollama.LINKED_SYSTEM
    assert data["answer"] == "Ceramic vase in LN-86 [inventory]. Team Willow [register]"
    for hits in ([item, unrelated], [item, item]):
        ollama.generate(config, hits, lambda _: None)
        assert requests[-1]["messages"][0]["content"] == ollama.SYSTEM
        assert "stop" not in requests[-1]["options"]
    image = owner.chunk.model_copy(
        update={"asset_id": "card.png", "modality": "image", "metadata": {"text_source": "ocr"}}
    )
    ollama.generate(config, [Evidence(chunk=image)], lambda _: None)
    assert requests[-1]["messages"][0]["content"] == ollama.OCR_SYSTEM


def test_focus_removes_weak_distractors_only_with_a_confident_lead():
    def source(name, text, dense, paths=()):
        return Evidence(
            chunk=Chunk(id=name, document_id=name, filename=name, version=1, text=text),
            scores={"dense": dense},
            paths=list(paths),
        )

    q = "What material is the statue made of?"
    lead = source("lead", "The statue is bronze.", 0.72)
    other = source("unrelated", "The doors close at six.", 0.12)
    graph = source("linked", "Cast at Foundry Seven.", 0.2, ["Foundry"])
    semantic = source("semantic", "The sculpture uses metal.", 0.6)
    literal = source("literal", "Statue commissioned in July.", 0.22)
    hits = [lead, other, graph, semantic, literal]
    assert ollama.focus(q, hits, 8000) == [lead, graph, semantic, literal]
    assert ollama.focus(q, hits[1:], 8000) == hits[1:]
    assert ollama.focus(q + " See Figure 3.", hits, 8000) == hits


def test_unrelated_image_needs_a_visual_consumer():
    def item(name, text, score, asset_id=None):
        chunk = Chunk(
            id=name, document_id=name, version=1, filename=name, text=text, asset_id=asset_id
        )
        return Evidence(chunk=chunk, scores={"dense": score})

    lead = item("guide", "The oak frame supports the mirror.", 0.71)
    photo = item("directions", "Studio ground floor", 0.05, "card.png")
    related = item("label", "Mirror dimensions", 0.1, "label.png")
    hits = [lead, photo, related]
    question = "What supports the mirror?"
    assert ollama.focus(question, hits, 8000) == [lead, related]
    assert ollama.focus(question, hits, 8000, vision=True) == hits


def test_count_window_preserves_qualified_count_and_source():
    question = "Which archive was searched for the energy survey, and how many records survived the final review?"
    text = (
        "The energy survey searched the energy archive. " * 22
        + "The initial review found 815 records. "
        + "We used the Cedar archive. "
        + "After the final review, 219 records survived. "
        + "Further discussion. " * 40
    )
    passage = ollama._passage(question, text, 185)
    assert "Cedar archive" in passage and "219 records survived." in passage
    assert passage in text and len(passage) <= 185
    # The exact table reference keeps priority over an unrelated count in prose.
    passage = ollama._passage(
        "How many records survived the final review in Table 7?",
        "Table 7. Records: 81. " + text,
        185,
    )
    assert "Table 7." in passage


def test_paired_evidence_has_separate_numbered_answer_lines(server):
    requests, events, _ = server
    hits = [
        Evidence(
            subquestion=f"How many {label}?",
            chunk=Chunk(id=key * 24, document_id=key, filename=key, version=1, text=f"6 {label}"),
        )
        for key, label in (("a", "trees"), ("b", "birds"))
    ]
    events[0]["message"]["content"] = "[1] 6 trees.\n[2] 6 birds."
    events[1]["message"]["content"] = ""
    cfg = QueryConfig(question="How many trees and how many birds?", mode="E7", provider="ollama")
    response = ollama.generate(cfg, hits, lambda _: None)
    system, user = requests[-1]["messages"]
    assert system["content"] == ollama.PAIRED_SYSTEM
    for n, hit in enumerate(hits, 1):
        assert f"\n[{n}]" in system["content"]
        assert json.loads(user["content"])["evidence"][n - 1]["source"] == n
        assert f"[{hit.chunk.id}]" in response["answer"]


def test_ordered_cross_paper_table_lookup_requires_both_citations(server, tmp_path):
    from contextlib import closing

    from aero.retrieval import Index
    from aero.tables import paired_grids
    from aero.workflow import answer

    requests, events, _ = server
    chunks = [
        Chunk(
            id=key * 24,
            document_id=key,
            filename=key,
            version=1,
            modality="table",
            text=f"Table 7. Accuracy scores — Method | Accuracy\n{name} | {score}",
            metadata={"table_number": "7", "rows": [[name, score]]},
        )
        for key, name, score in [("a", "Lime", "42"), ("b", "Pear", "73")]
    ]
    question = "What accuracy scores does Table 7 report for Lime and Pear, respectively?"
    hits = [Evidence(chunk=c) for c in chunks]
    assert paired_grids(question, hits)
    assert not paired_grids(question, [hits[0], hits[0]])
    assert not paired_grids("What is the accuracy in Table 7?", hits)
    cfg = QueryConfig(question=question, mode="E7", provider="ollama")
    with closing(Index(chunks, tmp_path)) as idx:
        result = answer(idx, 1, cfg, None, lambda _: None)
        assert requests[-1]["messages"][0]["content"] == ollama.GRID_PAIR_SYSTEM
        assert result.status == "invalid" and "not cited" in result.reason
        events[1]["message"]["content"] = "[1]\nValue 73 [2]"
        result = answer(idx, 1, cfg, None, lambda _: None)
        assert result.status == "answered" and len(result.citations) == 2


def test_ordered_table_qualifier_only_reaches_its_named_source():
    from aero.tables import compact_grids

    hits = [
        Evidence(
            chunk=Chunk(
                id=key * 24,
                document_id=key,
                filename=key,
                version=1,
                modality="table",
                text=f"Table 5. Accuracy scores — Method | Accuracy\n{name} | {score}",
                metadata={"table_number": "5", "rows": [[name, score]]},
            )
        )
        for key, name, score in [("a", "Olive", "57"), ("b", "Cedar", "86")]
    ]
    q = "What accuracy scores does Table 5 report for Cedar and for Olive on winter data, respectively?"
    ordered = compact_grids(q, hits)
    assert [h.chunk.document_id for h in ordered] == ["b", "a"]
    data = json.loads(ollama.prompt(q, ordered))
    assert "winter" not in data["question"] and "winter" not in data["evidence"][0]["question"]
    assert data["evidence"][1]["question"].endswith("for Olive on winter data?")
    assert all(not h.subquestion for h in hits)
    ambiguous = q.replace("for Cedar", "for Cedar or Olive")
    assert compact_grids(ambiguous, hits) == hits
