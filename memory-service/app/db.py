from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone

from pgvector.sqlalchemy import Vector
from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, create_engine, text
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from .settings import settings

log = logging.getLogger("memory.db")

EMBED_DIM = settings.embed_dim
# pgvector's HNSW index takes at most 2000 dimensions for the plain vector type
HNSW_MAX_DIM = 2000

STARTER_CATEGORIES = [
    ("preferences", "Preferences", 10),
    ("people", "People", 20),
    ("home", "Home", 30),
    ("routines", "Routines", 40),
    ("health", "Health", 50),
    ("projects", "Projects", 60),
    ("other", "Other", 70),
]


class Base(DeclarativeBase):
    pass


class Category(Base):
    __tablename__ = "categories"

    slug: Mapped[str] = mapped_column(String(64), primary_key=True)
    label: Mapped[str] = mapped_column(String(128), nullable=False)
    sort_order: Mapped[int] = mapped_column(Integer, nullable=False, default=100)


class ServiceMeta(Base):
    __tablename__ = "service_meta"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[str] = mapped_column(Text, nullable=False)


class Memory(Base):
    __tablename__ = "memories"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    category: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("categories.slug"), nullable=True, index=True
    )
    tags: Mapped[list[str]] = mapped_column(ARRAY(String(64)), nullable=False, default=list)
    source: Mapped[str] = mapped_column(String(64), nullable=False, default="manual")
    agent_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    metadata_json: Mapped[dict] = mapped_column("metadata", JSONB, nullable=False, default=dict)
    embedding = mapped_column(Vector(EMBED_DIM), nullable=True)
    content_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc)
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc)
    )


engine = create_engine(settings.database_url, pool_pre_ping=True, future=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)


def _embedding_signature() -> str:
    """Everything that changes what a stored vector means. A change invalidates all vectors."""
    return f"{settings.embed_model}|{settings.embed_dim}|{settings.embed_document_prefix}"


def _sync_embedding_column(conn) -> None:
    """Make the embedding column match the configured model; clear vectors from any other model.

    Cleared rows get re-embedded by the backfill thread shortly after start-up. Until then they
    are still listed and editable, but not found by /search and not used for dedup.
    """
    current_dim = conn.execute(
        text(
            "SELECT atttypmod FROM pg_attribute "
            "WHERE attrelid = 'memories'::regclass AND attname = 'embedding'"
        )
    ).scalar()
    stored = conn.execute(text("SELECT value FROM service_meta WHERE key = 'embedding'")).scalar()
    wanted = _embedding_signature()
    if stored == wanted and current_dim == EMBED_DIM:
        return
    if stored is None and current_dim == EMBED_DIM and not conn.execute(
        text("SELECT 1 FROM memories WHERE embedding IS NOT NULL LIMIT 1")
    ).first():
        pass  # fresh install: nothing to throw away
    else:
        log.warning(
            "embedding model changed (%s, %s dims -> %s); clearing vectors for re-embedding",
            stored or "unrecorded", current_dim, wanted,
        )
        conn.execute(text("DROP INDEX IF EXISTS memories_embedding_hnsw"))
        conn.execute(text(f"ALTER TABLE memories ALTER COLUMN embedding TYPE vector({EMBED_DIM}) USING NULL"))
    conn.execute(
        text(
            "INSERT INTO service_meta (key, value) VALUES ('embedding', :v) "
            "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value"
        ),
        {"v": wanted},
    )


def init_db() -> None:
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(engine)
    with engine.begin() as conn:
        # one instance at a time, so two containers starting together can't both migrate
        conn.execute(text("SELECT pg_advisory_xact_lock(hashtext('memory-init-db'))"))
        _sync_embedding_column(conn)
        if EMBED_DIM <= HNSW_MAX_DIM:
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS memories_embedding_hnsw "
                    "ON memories USING hnsw (embedding vector_cosine_ops)"
                )
            )
        else:
            log.warning("EMBED_DIM %d > %d: no HNSW index, searches scan every row", EMBED_DIM, HNSW_MAX_DIM)
        conn.execute(text("CREATE INDEX IF NOT EXISTS memories_tags_gin ON memories USING gin (tags)"))
        conn.execute(
            text("CREATE INDEX IF NOT EXISTS memories_user_category ON memories (user_id, category)")
        )
    with SessionLocal() as session:
        existing = {c.slug for c in session.query(Category).all()}
        for slug, label, order in STARTER_CATEGORIES:
            if slug not in existing:
                session.add(Category(slug=slug, label=label, sort_order=order))
        session.commit()
