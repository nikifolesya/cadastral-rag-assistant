from __future__ import annotations

from pathlib import Path

from app.chunking import build_chunks
from app.embeddings import HashingEmbedder
from app.vector_store import InMemoryVectorStore
from app.chunking import passage_text

ROOT = Path(__file__).resolve().parents[1]


def squeeze(text: str) -> str:
    return "".join(text.split())


def load_questions():
    import json
    return json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))


def test_eval_dataset_has_at_least_30_questions_and_unanswerable():
    questions = load_questions()
    assert len(questions) >= 30
    assert len({q["id"] for q in questions}) == len(questions)
    unanswerable = [q for q in questions if not q["answerable"]]
    assert len(unanswerable) >= 10
    for question in questions:
        assert question["question"].strip()
        if question["answerable"]:
            assert question["answers"]
            assert question["evidence"]
        else:
            assert question["answers"] == []
            assert question["evidence"] is None


def test_every_answerable_evidence_exists_in_corpus_chunks():
    questions = load_questions()
    chunks = build_chunks(ROOT / "corpus")
    for question in questions:
        if not question["answerable"]:
            continue
        evidence = squeeze(question["evidence"])
        assert any(evidence in squeeze(chunk["text"]) for chunk in chunks), (
            f"Нет evidence для вопроса {question['id']}: {question['evidence']!r}"
        )


def test_hashing_retrieval_baseline_finds_evidence():
    questions = load_questions()
    chunks = build_chunks(ROOT / "corpus")
    embedder = HashingEmbedder(256)
    store = InMemoryVectorStore()
    vectors = embedder.encode([passage_text(c) for c in chunks], prefix="passage: ")
    store.recreate(vectors.shape[1])
    store.upsert_chunks(chunks, vectors)
    hits = 0
    answerable = 0
    for question in questions:
        if not question["answerable"]:
            continue
        answerable += 1
        query = embedder.encode([question["question"]], prefix="query: ")[0]
        found = store.search(query, 5)
        evidence = squeeze(question["evidence"])
        if any(evidence in squeeze(item["text"]) for item in found):
            hits += 1
    assert answerable > 0
    assert hits / answerable >= 0.5
