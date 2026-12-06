from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=None, extra="ignore")

    postgres_host: str = "memory-postgres"
    postgres_port: int = 5432
    postgres_user: str = "memory"
    postgres_password: str = ""
    postgres_db: str = "memory"

    memory_api_key: str = ""
    memory_ui_password: str = ""
    session_secret: str = ""
    default_user_id: str = "user"

    # Everything runs locally: nothing about the user leaves the machine. Both endpoints below are
    # OpenAI-compatible APIs served on your own hardware.

    # Chat model for fact extraction and dedup decisions (llm.py): llama.cpp server, Ollama, vLLM
    # or LM Studio. It must support response_format json_schema (all of these do). Unset, turns
    # can't be extracted (POST /memories with messages returns 502) and dedup falls back to
    # the similarity thresholds alone.
    llm_base_url: str = ""
    llm_model: str = "local"
    llm_api_key: str = ""
    llm_temperature: float = 0.2
    # only for servers and models that take it
    llm_reasoning_effort: str = ""
    # local models on shared hardware can be slow, and this runs in the background after each turn
    llm_timeout_s: float = 120.0

    # Embeddings come from a local OpenAI-compatible /v1/embeddings endpoint. The default is
    # EmbeddingGemma (unsloth/embeddinggemma-300m) on text-embeddings-inference, the memory-embed
    # service in compose.example.yaml. Any other server works too (Ollama, llama.cpp server,
    # LM Studio, vLLM). Changing the model, dimension or document prefix re-embeds every memory
    # on the next start (see db.init_db).
    embed_base_url: str = "http://memory-embed:80/v1"
    # TEI ignores this name; the @revision is here so a revision bump in compose re-embeds
    embed_model: str = "unsloth/embeddinggemma-300m@bfa3c84"
    embed_dim: int = 768
    embed_api_key: str = ""
    # EmbeddingGemma's retrieval prompts. Other models: nomic-embed-text "search_query: " /
    # "search_document: ", e5 "query: " / "passage: ", most others none.
    embed_query_prefix: str = "task: search result | query: "
    embed_document_prefix: str = "title: none | text: "
    embed_timeout_s: float = 60.0

    # extraction and dedup
    extraction_policy_path: str = "/config/extraction_policy.txt"
    # cosine similarity: at or above dedup_noop a new fact is treated as already known; between
    # dedup_candidate and dedup_noop the LLM decides ADD / UPDATE / NOOP. Tuned for EmbeddingGemma
    # with `python -m app.calibrate`: corrections such as "vitamin D every morning" -> "evening"
    # score up to ~0.956, so dedup_noop stays well above that; updates such as "drives a blue Skoda"
    # -> "sold the Skoda and bought a Kia" score 0.59-0.66 depending on the name, so dedup_candidate
    # sits below. The cost is that the LLM reviews more unrelated neighbours (it then picks ADD).
    dedup_noop: float = 0.98
    dedup_candidate: float = 0.58
    backfill_interval_s: int = 600
    # weakest similarity drawn on the graph page; unrelated facts about one person score ~0.50
    # with EmbeddingGemma. Tune per embedding model.
    graph_min_sim: float = 0.55

    @property
    def database_url(self) -> str:
        return (
            f"postgresql+psycopg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


settings = Settings()
