# Memory service

Self-hosted long-term memory behind OpenAssist's `memory` tool (`recall_memory`, `save_memory`, and the
background save of each finished turn). One small FastAPI app with Postgres + pgvector, local embeddings, fact
extraction by your local chat model, and a portrait-first web UI for reading and editing memories, categories and tags.

## Privacy

Memories are private, so everything runs on your own hardware and no cloud API is used or supported:

- The chat model for extraction and dedup is your own OpenAI-compatible server (`LLM_BASE_URL`: llama.cpp server,
  Ollama, vLLM, LM Studio). The embedding model runs in the `memory-embed` container.
- In `compose.example.yaml`, Postgres and the embedding server sit on an internal Docker network with no route to
  the internet. The API joins that network, `edge` (only to publish its port), and the network your chat model
  runs on. It makes no other outbound calls, and its start-up log shows the two endpoints it uses.
- The only internet access is `memory-embed-fetch` downloading the embedding model on the first start (and after
  a revision change). It sends no user data, and on later starts exits without touching the network.

- API and web UI are served together on one port (`127.0.0.1:8890` in the example compose file).
  Put the UI behind a reverse proxy; tailnet-only is recommended.
- All data lives in bind mounts in the compose project directory (no named volumes).
- Secrets go in `secrets/memory.env` there (see `memory.env.example`). The UI password is
  `MEMORY_UI_PASSWORD`; API clients send `X-API-Key: <MEMORY_API_KEY>`.

In Home Assistant, add the **Memory** tool on the OpenAssist system entry with this service's URL and API key.

## API

| Method | Path | Notes |
| --- | --- | --- |
| GET | `/memories` | `user_id`, `category`, `tag`, `q`, `limit`, `offset`; returns `results` and `total` |
| POST | `/memories` | verbatim `{text, category?, tags?, source?, agent_id?, metadata?, dedup?}` returns the memory plus `event`; or `{messages, user_id, metadata.source?, infer?}` extracts facts and returns `{results: [{id, memory, event, previous_memory?}]}` |
| GET, PUT, DELETE | `/memories/{id}` | |
| POST | `/search` | `{query, user_id?, top_k?, category?, tags?, threshold?}`, or Mem0-style `filters` and `limit`; cosine similarity in `score` |
| GET, POST | `/categories` | `{label, slug?, sort_order?}` |
| PUT, DELETE | `/categories/{slug}` | deleting a category leaves its memories uncategorised |

`source` is one of `voice`, `manual`, `winston`, `claude`, `import`.
For older Mem0-style clients the API also accepts `metadata.source`, `filters` and `limit`, and results carry
`memory` (same as `text`).

## Embeddings

Vectors come from [EmbeddingGemma](https://huggingface.co/unsloth/embeddinggemma-300m) (300M parameters,
768 dims, Gemma licence), served on CPU by Hugging Face text-embeddings-inference as the `memory-embed` service
in `compose.example.yaml`, from the copy `memory-embed-fetch` downloads at a pinned revision. Any other OpenAI-compatible `/v1/embeddings`
server works too (Ollama, llama.cpp `llama-server --embeddings`, LM Studio, vLLM): set `EMBED_BASE_URL`,
`EMBED_MODEL`, `EMBED_DIM` and the prefixes (see `memory.env.example`).

- Models trained with task prefixes need them: `EMBED_QUERY_PREFIX` is used for `/search` queries,
  `EMBED_DOCUMENT_PREFIX` for stored facts and for fact-to-fact dedup. EmbeddingGemma's are
  `task: search result | query: ` and `title: none | text: `.
- The service records which model, dimension and document prefix made the stored vectors. If any of them
  changes, start-up resizes the column, clears all vectors and the backfill re-embeds them in batches of 32.
  Until that finishes, affected memories are listed but not found by search or used for dedup.
- Similarity thresholds depend on the model. After switching, run
  `docker compose exec memory-api python -m app.calibrate`: it scores reworded, corrected, updated and unrelated
  fact pairs plus a sample of your stored memories, and suggests `DEDUP_NOOP`, `DEDUP_CANDIDATE` and `GRAPH_MIN_SIM`.
- HNSW indexing supports up to 2000 dimensions; larger models work but search scans every row.

## Extraction and dedup

- `{messages}` turns go to the local chat model (`LLM_BASE_URL`, `LLM_MODEL`) with the policy in `config/extraction_policy.txt` in the compose
  project directory (mounted read-only and re-read on every request, so edits apply without a rebuild; a short
  built-in policy is used if the file is missing). The model also picks a category from the current list.
  Output is constrained with `response_format` JSON schema, which the servers above turn into a grammar, so small
  models still return valid JSON. Tested with Gemma 4 12B on llama.cpp. Without `LLM_BASE_URL`, extraction
  returns 502 and dedup relies on the similarity thresholds alone.
- Every API write (extracted or verbatim) is checked against the user's existing memories: an exact duplicate
  (`content_hash`) or cosine similarity >= 0.98 is a NOOP. Neighbours >= 0.58 go to the LLM, which picks ADD,
  UPDATE (rewrite the existing row with merged or corrected text) or NOOP. The old wording is kept in
  `metadata.history` and shown in the UI under "Earlier wording".
- Don't lower `DEDUP_NOOP` much: "vitamin D every morning" vs "every evening" scores ~0.956 and reworded
  duplicates ~0.97-0.98, so only the LLM tells a correction from a repeat. Don't raise `DEDUP_CANDIDATE` much
  either: "drives a blue Skoda" vs "sold the Skoda and bought a Kia" scores 0.59-0.66 depending on the name.
- Writes are serialised per user with a Postgres advisory lock. UI adds skip near-duplicate merging.
- A background thread embeds any memory that was saved without a vector (every `BACKFILL_INTERVAL_S`, default 600).

Tunables (env): `LLM_TIMEOUT_S` (default 120), `LLM_TEMPERATURE` (0.2), `LLM_REASONING_EFFORT`, `DEDUP_NOOP`, `DEDUP_CANDIDATE`, `BACKFILL_INTERVAL_S`,
`GRAPH_MIN_SIM`. The scores here were measured with EmbeddingGemma; recalibrate if you change the model.

## UI

`/` lists memories (search, category chips, tag links), `/new` adds, `/m/{id}` edits or deletes, `/c` manages categories.

`/graph` draws memories as a network: solid lines join similar memories (embedding cosine, adjustable with a slider),
dashed lines lead to categories and tags. Tap a node for its details. It shows up to the 300 most recent memories and
needs no external scripts. Facts about one person all read alike, so links start a little above `GRAPH_MIN_SIM` (0.55 by default; unrelated
pairs have a median of ~0.50 with EmbeddingGemma).

## Deploy

Copy `compose.example.yaml` to a stack directory as `compose.yaml`, set `build:` to this folder and the `llm`
network's `name:` to the Docker network your chat model runs on (`docker network ls`). Create `secrets/memory.env`
from `memory.env.example` (mode 600; set `LLM_BASE_URL`) and, optionally, `config/extraction_policy.txt`. Then:

```sh
docker compose build memory-api && docker compose up -d
```

The first start downloads the embedding model (~1.2 GB) into `./embed-data` before `memory-embed` starts.
`LLM_BASE_URL` must name the chat model's container (e.g. `http://llama-server:8080/v1`): inside the API
container, `127.0.0.1` is the container itself.

Rebuild and recreate only the API after a code change:

```sh
docker compose build memory-api && docker compose up -d --no-build --no-deps memory-api
```

## Possible next step

Per-agent API keys (the `agent_id` column and the `winston`/`claude` sources are already there) and an
authenticated path for agents that can't reach the tailnet.
