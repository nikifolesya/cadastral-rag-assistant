from __future__ import annotations

from pathlib import Path

from app.chunking import build_chunks, chunk_document, load_documents


ROOT = Path(__file__).resolve().parents[1]


def test_load_documents_reads_markdown_corpus():
    documents = load_documents(ROOT / "corpus")
    assert len(documents) >= 5
    names = [doc["doc"] for doc in documents]
    assert names == sorted(names)
    assert "01_osnovy_kadastra.md" in names
    assert all(doc["text"].strip() for doc in documents)


def test_chunk_document_uses_heading_and_merges_blocks():
    text = "# Первый заголовок\n\nКороткий блок один.\n\nКороткий блок два.\n\n## Второй заголовок\n\nЕщё блок."
    chunks = chunk_document("doc.md", text, max_words=20)
    assert len(chunks) == 2
    assert chunks[0]["heading"] == "Первый заголовок"
    assert "Короткий блок один." in chunks[0]["text"]
    assert "Короткий блок два." in chunks[0]["text"]
    assert chunks[1]["heading"] == "Второй заголовок"
    assert chunks[1]["text"] == "Ещё блок."


def test_chunk_document_keeps_long_block_separate():
    long_block = " ".join(["слово"] * 15)
    text = f"# Заголовок\n\nДо длинного.\n\n{long_block}\n\nПосле длинного."
    chunks = chunk_document("doc.md", text, max_words=10)
    assert len(chunks) == 3
    assert chunks[1]["text"] == long_block
    assert len(chunks[1]["text"].split()) == 15
    assert chunks[2]["text"] == "После длинного."


def test_corpus_chunks_have_ids_and_sources():
    chunks = build_chunks(ROOT / "corpus")
    assert len(chunks) >= 20
    assert [chunk["id"] for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk["doc"].endswith(".md") for chunk in chunks)
    assert all(chunk["text"].strip() for chunk in chunks)
    assert any(chunk["heading"] == "Кадастровый номер участка" for chunk in chunks)
