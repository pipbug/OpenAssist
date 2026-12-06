"""Chat model for fact extraction and dedup decisions: a local OpenAI-compatible server.

llama.cpp server, Ollama, vLLM and LM Studio all accept ``response_format`` with a JSON schema and
turn it into a grammar, so even small models return valid JSON. Nothing is sent anywhere else.
"""
from __future__ import annotations

import json
import re

import httpx

from .settings import settings

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


def _parse(content: str) -> dict:
    """The JSON object in a reply. Grammar-constrained output is already bare JSON; this also copes
    with a server that ignores the schema and wraps it in reasoning or a code fence."""
    text = _THINK.sub("", content or "").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise
        return json.loads(text[start : end + 1])


def chat_json(system: str, user: str, schema_name: str, schema: dict) -> dict:
    """One chat completion constrained to a strict JSON schema."""
    if not settings.llm_base_url:
        raise RuntimeError("LLM_BASE_URL is not set")
    body = {
        "model": settings.llm_model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": schema_name, "strict": True, "schema": schema},
        },
        "temperature": settings.llm_temperature,
    }
    if settings.llm_reasoning_effort:
        body["reasoning_effort"] = settings.llm_reasoning_effort
    headers = {"Authorization": f"Bearer {settings.llm_api_key}"} if settings.llm_api_key else {}
    resp = httpx.post(
        settings.llm_base_url.rstrip("/") + "/chat/completions",
        headers=headers,
        json=body,
        timeout=settings.llm_timeout_s,
    )
    resp.raise_for_status()
    return _parse(resp.json()["choices"][0]["message"]["content"])
