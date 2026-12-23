"""Opt-in text generation through a loopback-only llama.cpp server."""

import json
import os

import httpx

from . import ollama
from .cancellation import extensions


class LlamaCppError(RuntimeError):
    """Safe to display. Never include server output, headers or evidence."""


def _settings():
    name = os.getenv("AERO_LLAMA_CPP_MODEL", "").strip()
    port = os.getenv("AERO_LLAMA_CPP_PORT", "18086")
    if (
        not name
        or not port.isascii()
        or not port.isdecimal()
        or len(port) > 5
        or not 1 <= int(port) <= 65535
    ):
        return None
    return name, f"http://127.0.0.1:{int(port)}/v1/"


def _client(url):
    key = os.getenv("AERO_LLAMA_CPP_API_KEY", "").strip()
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    return httpx.Client(
        base_url=url,
        headers=headers,
        timeout=httpx.Timeout(180, connect=2),
        trust_env=False,
        follow_redirects=False,
    )


def _listed(client, model, stop=None):
    response = client.get("models", timeout=1, extensions=extensions(stop))
    response.raise_for_status()
    return any(item.get("id") == model for item in response.json()["data"])


def available_model():
    settings = _settings()
    if settings:
        model, url = settings
        try:
            with _client(url) as client:
                if _listed(client, model):
                    return model
        except (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError):
            pass
    return None


def _stream(response, emit, stop):
    parts, usage = [], {}
    finished = False
    for line in response.iter_lines():
        if stop:
            stop.check()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            answer = "".join(parts)
            if finished and answer.strip():
                return answer, usage
            break
        event = json.loads(data)
        if event.get("error"):
            raise LlamaCppError("llama.cpp reported a generation error.")
        for choice in event.get("choices", []):
            if finished or choice.get("index", 0) != 0:
                raise LlamaCppError("Unexpected llama.cpp stream.")
            text = choice.get("delta", {}).get("content")
            if text is not None and not isinstance(text, str):
                raise LlamaCppError("Invalid llama.cpp text.")
            if text:
                parts.append(text)
                emit(text)
            reason = choice.get("finish_reason")
            if reason is not None:
                if reason != "stop":
                    raise LlamaCppError("llama.cpp stopped before completing the answer.")
                finished = True
        if event.get("usage"):
            for key, name in (("input", "prompt_tokens"), ("output", "completion_tokens")):
                n = event["usage"].get(name)
                if type(n) is int and n >= 0:
                    usage[key] = n
    raise LlamaCppError("Incomplete llama.cpp stream.")


def generate(config, hits, emit, *, stop=None):
    settings = _settings()
    if not settings or config.provider != "llama_cpp":
        raise LlamaCppError("Configure AERO_LLAMA_CPP_MODEL and a valid loopback port.")
    model, url = settings
    messages, stops = ollama.chat_messages(config, hits)
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": ollama.OUTPUT,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if stops:
        payload["stop"] = stops
    try:
        with _client(url) as client:
            if not _listed(client, model, stop):
                raise LlamaCppError("The configured model is unavailable on llama.cpp.")
            with client.stream(
                "POST", "chat/completions", json=payload, extensions=extensions(stop)
            ) as response:
                response.raise_for_status()
                answer, tokens = _stream(response, emit, stop)
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as exc:
        if stop:
            stop.check()
        raise LlamaCppError("llama.cpp chat failed. Check the local server and model.") from exc
    return ollama.completion(config, hits, model, answer, tokens)
