"""All outbound requests here are intercepted at the transport boundary."""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal

import httpx
import pytest

from aero.budget import BudgetError, reserve
from aero.models import Chunk, Evidence, QueryConfig
from aero.providers import ProviderError, available, generate, judge


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    db = tmp_path / "spend.sqlite3"
    monkeypatch.setenv("AERO_LEDGER", str(db))
    monkeypatch.setenv("AERO_ENABLE_PAID", "true")
    monkeypatch.setenv("AERO_BUDGET_USD", "5")
    for prefix in ("OPENAI", "MISTRAL"):
        monkeypatch.setenv(prefix + "_API_KEY", "test-placeholder")
        monkeypatch.setenv(prefix + "_BASE_URL", "https://mock.invalid/v1")
        monkeypatch.delenv(prefix + "_JUDGE_MODEL", raising=False)
        for variant in ("", "_VISION"):
            monkeypatch.setenv(prefix + variant + "_MODEL", "test" + variant)
            monkeypatch.setenv(prefix + variant + "_INPUT_USD_PER_MILLION", "2")
            monkeypatch.setenv(prefix + variant + "_OUTPUT_USD_PER_MILLION", "5")
    return db


def transport(monkeypatch, handler):
    original = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kwargs: original(transport=httpx.MockTransport(handler), **kwargs)
    )


def response(text, usage):
    events = [{"choices": [{"delta": {"content": part}}]} for part in text]
    events.append({"usage": usage, "choices": []})
    return httpx.Response(
        200, text="".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
    )


def test_default_off_and_missing_price(ledger, monkeypatch):
    monkeypatch.setenv("AERO_ENABLE_PAID", "false")
    assert not available()
    with pytest.raises(ProviderError):
        judge("openai", "query")
    monkeypatch.setenv("AERO_ENABLE_PAID", "true")
    monkeypatch.delenv("OPENAI_INPUT_USD_PER_MILLION")
    assert available() == ["mistral"]
    with pytest.raises(BudgetError):
        judge("openai", "query")
    assert not ledger.exists()


def test_serialized_cap_across_clients(ledger, monkeypatch):
    monkeypatch.setenv("AERO_BUDGET_USD", "0.05")

    def attempt(_):
        try:
            reserve("mistral", "test", "chat", Decimal("0.01"))
        except BudgetError:
            return False
        return True

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(attempt, range(10))) == 5
    with pytest.raises(BudgetError):
        judge("openai", "query")


def test_repeated_rate_limits_stop_before_request(ledger, monkeypatch):
    requests = []

    def limited(request):
        requests.append(request.method)
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "test"}]})
        return httpx.Response(429, text="secret-error")

    transport(monkeypatch, limited)
    for _ in range(2):
        with pytest.raises(ProviderError, match="rate limited") as err:
            judge("mistral", "query")
        assert "secret-error" not in str(err.value)
    with pytest.raises(BudgetError, match="Repeated"):
        judge("mistral", "query")
    assert requests == ["GET", "POST"] * 2


def test_preflight_rejects_unknown_model(ledger, monkeypatch):
    requests = []

    def missing(request):
        requests.append(request.method)
        return httpx.Response(200, json={"data": []})

    transport(monkeypatch, missing)
    with pytest.raises(ProviderError, match="access"):
        judge("openai", "query")
    assert requests == ["GET"]


@pytest.mark.parametrize("provider", ["openai", "mistral"])
def test_vision_stream_and_separate_costs(ledger, monkeypatch, provider, tmp_path):
    def vision(request):
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "test_VISION"}]})
        body = json.loads(request.content)
        assert body["model"] == "test_VISION"
        parts = body["messages"][1]["content"]
        image = parts[-1]["image_url"]
        assert (image["url"] if provider == "openai" else image) == "data:image/png;base64,YWJj"
        assert "c1" in parts[-2]["text"]
        return response(
            ["A", " [c1]"], {"prompt_tokens": 100, "completion_tokens": 10, "cost_usd": 0.0002}
        )

    transport(monkeypatch, vision)
    asset_id = "a" * 64 + ".png"
    (tmp_path / asset_id).write_bytes(b"abc")
    hit = Evidence(
        chunk=Chunk(
            id="c1", document_id="d1", filename="demo.png", version=1, text="OCR", asset_id=asset_id
        )
    )
    output = []
    result = generate(
        QueryConfig(question="Describe image", mode="E8", provider=provider),
        [hit],
        tmp_path,
        output.append,
    )
    assert output == ["A", " [c1]"]
    assert result["estimated_usd"] == 0.00025
    assert result["actual_usd"] == 0.0002
    assert result["tokens"] == {"input": 100, "output": 10}
    assert result["images_sent"] == 1
    with sqlite3.connect(ledger) as db:
        assert db.execute("SELECT held FROM calls").fetchone() == ("0.0002",)


def test_no_usage_keeps_reservation_and_e0_has_no_evidence(ledger, monkeypatch, tmp_path):
    def baseline(request):
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "test"}]})
        assert json.loads(request.content)["messages"][1]["content"] == "question"
        return response(["answer"], {})

    transport(monkeypatch, baseline)
    hit = Evidence(
        chunk=Chunk(id="c1", document_id="d1", filename="demo", version=1, text="hidden")
    )
    result = generate(
        QueryConfig(question="question", provider="openai", mode="E0"),
        [hit],
        tmp_path,
        lambda _: None,
    )
    assert result["estimated_usd"] is result["actual_usd"] is None
    assert not result["tokens"]
    with sqlite3.connect(ledger) as db:
        assert Decimal(db.execute("SELECT held FROM calls").fetchone()[0]) > 0


def test_incomplete_stream_retains_reservation(ledger, monkeypatch):
    def interrupted(request):
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "test"}]})
        return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"partial"}}]}\n\n')

    transport(monkeypatch, interrupted)
    with pytest.raises(ProviderError, match="Incomplete"):
        judge("openai", "question")
    with sqlite3.connect(ledger) as db:
        status, held = db.execute("SELECT status,held FROM calls").fetchone()
    assert status == "unknown" and Decimal(held) > 0


def test_judge_override_uses_separate_model_and_rates(ledger, monkeypatch):
    monkeypatch.setenv("OPENAI_JUDGE_MODEL", "judge-test")
    monkeypatch.setenv("OPENAI_JUDGE_INPUT_USD_PER_MILLION", "10")
    monkeypatch.setenv("OPENAI_JUDGE_OUTPUT_USD_PER_MILLION", "20")

    def scoring(request):
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "judge-test"}]})
        body = json.loads(request.content)
        assert body["model"] == "judge-test" and body["max_tokens"] == 2048
        return response(['{"verdict":1}'], {"prompt_tokens": 100, "completion_tokens": 10})

    transport(monkeypatch, scoring)
    result = judge("openai", "question")
    assert result["model"] == "judge-test" and result["estimated_usd"] == 0.0012
    assert result["actual_usd"] is None
