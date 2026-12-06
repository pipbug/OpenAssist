"""Print similarity scores from the configured embedding model, to set the thresholds for it.

    docker compose exec memory-api python -m app.calibrate

Cosine scores are not comparable across models: a pair that scores 0.97 with one model can score
0.90 with another. The defaults for DEDUP_NOOP, DEDUP_CANDIDATE and GRAPH_MIN_SIM were tuned for
EmbeddingGemma (unsloth/embeddinggemma-300m), so check them after switching models.
"""
from __future__ import annotations

import random

import numpy as np
from sqlalchemy import select

from .db import Memory, SessionLocal
from .embeddings import embed_many
from .settings import settings

# (a, b): what dedup should do when b arrives and a is stored
PAIRS = {
    "same fact, reworded (should reach the LLM; NOOP there)": [
        ("{u} likes the living room lights at 40 %", "{u} prefers the living room lights at 40 %"),
        ("{u}'s sister is called Maya", "{u} has a sister named Maya"),
        ("{u} wakes up at 6:30 on weekdays", "On weekdays {u} gets up at 6:30"),
    ],
    "value changed (must stay below DEDUP_NOOP so the LLM sees the correction)": [
        ("{u} likes the living room lights at 40 %", "{u} likes the living room lights at 30 %"),
        ("{u} likes the living room lights at 40 %", "{u} likes the living room lights at 45 %"),
        ("{u} wakes up at 6:30 on weekdays", "{u} wakes up at 7:00 on weekdays"),
        ("{u}'s dentist appointment is on Tuesday", "{u}'s dentist appointment is on Thursday"),
        ("{u} takes vitamin D every morning", "{u} takes vitamin D every evening"),
        ("{u} likes coffee in the morning", "{u} doesn't like coffee in the morning"),
    ],
    "fact updated (must reach DEDUP_CANDIDATE so the LLM can replace the old one)": [
        ("{u} drives a blue Skoda", "{u} sold the Skoda and bought an electric Kia"),
        ("{u} goes running in the park on Saturday mornings", "{u} runs on Sunday mornings now"),
        ("{u} is learning Spanish", "{u} now speaks Spanish fluently"),
        ("{u} likes the bedroom at 19 degrees at night", "{u} wants the bedroom cooler at night"),
    ],
    "unrelated facts about the same person (should stay below DEDUP_CANDIDATE)": [
        ("{u} likes the living room lights at 40 %", "{u}'s sister is called Maya"),
        ("{u} wakes up at 6:30 on weekdays", "{u} is allergic to peanuts"),
        ("{u}'s dentist appointment is on Tuesday", "{u} prefers podcasts over music in the car"),
    ],
}


def _cos(a, b) -> float:
    a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9))


def _stored_pair_scores(sample: int = 120) -> list[float]:
    with SessionLocal() as db:
        vecs = [
            m.embedding
            for m in db.scalars(
                select(Memory).where(
                    Memory.user_id == settings.default_user_id, Memory.embedding.is_not(None)
                )
            ).all()
        ]
    if len(vecs) < 10:
        return []
    random.seed(0)
    vecs = random.sample(vecs, min(sample, len(vecs)))
    x = np.asarray(vecs, dtype=np.float32)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    sim = x @ x.T
    return sorted(float(s) for s in sim[np.triu_indices(len(x), k=1)])


def main() -> None:
    u = settings.default_user_id.capitalize()
    print(f"model {settings.embed_model} ({settings.embed_dim} dims) at {settings.embed_base_url}\n")
    groups: dict[str, list[float]] = {}
    for label, pairs in PAIRS.items():
        texts = [t.format(u=u) for pair in pairs for t in pair]
        vecs = embed_many(texts)
        scores = [_cos(vecs[i], vecs[i + 1]) for i in range(0, len(vecs), 2)]
        groups[label] = scores
        print(label)
        for (a, b), s in zip(pairs, scores):
            print(f"  {s:.3f}  {a.format(u=u)!r} / {b.format(u=u)!r}")
        print()

    stored = _stored_pair_scores()
    if stored:
        def pct(p: float) -> float:
            return stored[min(len(stored) - 1, int(p * len(stored)))]

        print(f"random pairs of your stored memories ({len(stored)} pairs, mostly unrelated):")
        print(f"  median {pct(0.5):.3f}   90th percentile {pct(0.9):.3f}   99th {pct(0.99):.3f}\n")

    reworded, changed, updated, unrelated = groups.values()
    # margins: scores move by a few hundredths with the name and wording, so a correction scored
    # a little higher than these must still reach the LLM, and an update a little lower likewise
    noop = round(min(0.995, max(changed) + 0.03), 2)
    candidate = round(min(updated) - 0.03, 2)
    graph = round(pct(0.5) + 0.05, 2) if stored else round(max(unrelated), 2)
    print("suggested (check against the pairs above; current values in brackets):")
    print(f"  DEDUP_NOOP={noop}  [{settings.dedup_noop}]")
    print(f"  DEDUP_CANDIDATE={candidate}  [{settings.dedup_candidate}]")
    print(f"  GRAPH_MIN_SIM={graph}  [{settings.graph_min_sim}]")
    if min(reworded) <= max(unrelated):
        print("\n  warning: some reworded pairs score below unrelated ones; this model separates facts poorly")
    if settings.dedup_candidate > min(updated):
        print("\n  warning: some updates score below DEDUP_CANDIDATE and will be added beside the old fact")
    if settings.dedup_noop <= max(changed):
        print("\n  warning: some corrections reach DEDUP_NOOP and will be dropped as duplicates")
    print("\n  scores shift with names and wording; when unsure, round DEDUP_NOOP up and DEDUP_CANDIDATE down")


if __name__ == "__main__":
    main()
