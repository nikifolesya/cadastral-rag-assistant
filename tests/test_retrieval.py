from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from app.chunking import build_chunks, passage_text
from app.config import Settings
from app.embeddings import HashingEmbedder
from app.indexing import build_index, ensure_index
from app.vector_store import InMemoryVectorStore, QdrantVectorStore


ROOT = Path(__file__).resolve().parents[1]


def _build_memory_index():
    embedder = HashingEmbedder(256)
    store = InMemoryVectorStore()
    chunks = build_chunks(ROOT / "corpus")
    vectors = embedder.encode([passage_text(c) for c in chunks], prefix="passage: ")
    store.recreate(vectors.shape[1])
    store.upsert_chunks(chunks, vectors)
    return embedder, store, chunks


def test_in_memory_search_finds_cadastral_number_chunk():
    embedder, store, chunks = _build_memory_index()
    query = embedder.encode(["формат кадастрового номера участка"], prefix="query: ")[0]
    results = store.search(query, k=5)
    assert len(results) == 5
    assert results[0]["score"] >= results[-1]["score"]
    assert any("кадастровый номер" in r["text"].lower() for r in results)


def test_ensure_index_autocreates_collection(tmp_path):
    settings = replace(
        Settings.from_env(),
        data_dir=tmp_path / "data",
        corpus_dir=ROOT / "corpus",
    )
    embedder = HashingEmbedder(128)
    store = InMemoryVectorStore()
    count = ensure_index(settings, embedder, store)
    assert count == len(build_chunks(ROOT / "corpus"))
    assert store.count() == count
    assert (settings.data_dir / "chunks.json").exists()


def test_build_index_with_qdrant_local(tmp_path):
    settings = replace(
        Settings.from_env(),
        data_dir=tmp_path / "data",
        qdrant_path=tmp_path / "data" / "qdrant",
        corpus_dir=ROOT / "corpus",
    )
    embedder = HashingEmbedder(128)
    store = QdrantVectorStore(settings.qdrant_path, collection="test_docs")
    result = build_index(settings, embedder=embedder, store=store, force=True)
    assert result["chunks"] == len(build_chunks(ROOT / "corpus"))
    assert store.count() == result["chunks"]
    query = embedder.encode(["IoU порог ручной проверки"], prefix="query: ")[0]
    results = store.search(query, k=3)
    assert len(results) == 3
    assert any("IoU" in r["text"] or "0.75" in r["text"] for r in results)
