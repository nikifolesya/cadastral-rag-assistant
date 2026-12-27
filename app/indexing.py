from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from app.chunking import build_chunks, passage_text
from app.config import Settings
from app.embeddings import E5Embedder
from app.vector_store import QdrantVectorStore


def build_index(
    settings: Settings,
    embedder=None,
    store=None,
    force: bool = True,
) -> dict:
    """Строит индекс фрагментов в Qdrant и сохраняет метаданные в data/chunks.json."""
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    if embedder is None:
        embedder = E5Embedder(settings.embedding_model, device=settings.device)
    if store is None:
        store = QdrantVectorStore(
            settings.qdrant_path, collection=settings.qdrant_collection,
        )
    chunks = build_chunks(settings.corpus_dir, max_words=settings.chunk_max_words)
    if store.count() > 0 and not force:
        return {"chunks": store.count(), "rebuilt": False}
    if not chunks:
        raise ValueError(f"в корпусе {settings.corpus_dir} нет markdown-документов")
    vectors = embedder.encode(
        [passage_text(chunk) for chunk in chunks], prefix="passage: ",
    )
    store.recreate(vectors.shape[1])
    store.upsert_chunks(chunks, vectors)
    chunks_path = settings.data_dir / "chunks.json"
    chunks_path.write_text(
        json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8",
    )
    return {
        "chunks": len(chunks),
        "dimension": int(vectors.shape[1]),
        "rebuilt": True,
        "chunks_path": str(chunks_path),
    }


def ensure_index(settings: Settings, embedder, store) -> int:
    """Если коллекция пуста, автоматически строит индекс из corpus_dir."""
    if store.count() > 0:
        return store.count()
    chunks = build_chunks(settings.corpus_dir, max_words=settings.chunk_max_words)
    if not chunks:
        return 0
    vectors = embedder.encode(
        [passage_text(chunk) for chunk in chunks], prefix="passage: ",
    )
    store.recreate(vectors.shape[1])
    store.upsert_chunks(chunks, vectors)
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    chunks_path = settings.data_dir / "chunks.json"
    chunks_path.write_text(
        json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8",
    )
    return len(chunks)
