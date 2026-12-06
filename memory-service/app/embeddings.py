from __future__ import annotations

import hashlib
import logging

import httpx

from .settings import settings

log = logging.getLogger("memory.embeddings")


def content_hash(user_id: str, text: str) -> str:
    normalised = " ".join((text or "").split()).strip().lower().rstrip(".!")
    payload = f"{user_id}\n{normalised}".encode()
    return hashlib.sha256(payload).hexdigest()


def _prefix(kind: str) -> str:
    return settings.embed_query_prefix if kind == "query" else settings.embed_document_prefix


def embed_many(texts: list[str], kind: str = "document") -> list[list[float]]:
    """Embed with the local OpenAI-compatible endpoint.

    ``kind`` is "query" for search text and "document" for stored facts, so models trained with
    task prefixes get the right one. Fact-to-fact comparisons (dedup) use "document" on both sides.
    """
    if not texts:
        return []
    headers = {"Content-Type": "application/json"}
    if settings.embed_api_key:
        headers["Authorization"] = f"Bearer {settings.embed_api_key}"
    resp = httpx.post(
        settings.embed_base_url.rstrip("/") + "/embeddings",
        headers=headers,
        json={"model": settings.embed_model, "input": [_prefix(kind) + t for t in texts]},
        timeout=settings.embed_timeout_s,
    )
    resp.raise_for_status()
    data = sorted(resp.json()["data"], key=lambda d: d.get("index", 0))
    vectors = [d["embedding"] for d in data]
    if len(vectors) != len(texts):
        raise RuntimeError(f"embedding server returned {len(vectors)} vectors for {len(texts)} inputs")
    for v in vectors:
        if len(v) != settings.embed_dim:
            raise RuntimeError(
                f"{settings.embed_model} returned {len(v)} dimensions, EMBED_DIM is {settings.embed_dim}"
            )
    return vectors


def embed_text(text: str, kind: str = "document") -> list[float]:
    return embed_many([text], kind)[0]


def try_embed(text: str) -> list[float] | None:
    """Embed, but never block a write: on failure, store NULL and let it be backfilled later."""
    try:
        return embed_text(text)
    except Exception as exc:  # noqa: BLE001
        log.warning("embedding failed, saving without vector: %s", exc)
        return None


def clean_fact(text: str) -> str:
    """Collapse whitespace and drop a trailing full stop, so stored facts read consistently."""
    out = " ".join((text or "").split())
    return out[:-1] if out.endswith(".") and not out.endswith("..") else out
