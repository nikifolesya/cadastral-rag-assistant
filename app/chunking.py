from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, List


def load_documents(corpus_dir: Path) -> List[dict]:
    """Читает markdown-документы корпуса в детерминированном порядке."""
    documents = []
    for path in sorted(Path(corpus_dir).glob("*.md")):
        documents.append({
            "doc": path.name,
            "text": path.read_text(encoding="utf-8"),
        })
    return documents


def chunk_document(doc_name: str, text: str, max_words: int = 120) -> List[dict]:
    """Режет markdown на фрагменты по заголовкам и пустым строкам."""
    chunks: List[dict] = []
    blocks = re.split(r"\n\s*\n", text)
    heading = ""
    current: List[str] = []
    current_words = 0

    def flush() -> None:
        nonlocal current, current_words
        if current:
            chunks.append({
                "doc": doc_name,
                "heading": heading,
                "text": "\n\n".join(current),
            })
            current = []
            current_words = 0

    for raw_block in blocks:
        block = raw_block.strip()
        if not block:
            continue
        if block.startswith("#"):
            flush()
            heading = block.lstrip("#").strip()
            continue
        words = len(block.split())
        if words > max_words:
            flush()
            chunks.append({
                "doc": doc_name,
                "heading": heading,
                "text": block,
            })
            continue
        if current and current_words + words > max_words:
            flush()
        current.append(block)
        current_words += words
    flush()
    return chunks


def chunk_documents(documents: Iterable[dict], max_words: int = 120) -> List[dict]:
    """Возвращает фрагменты с последовательными id начиная с нуля."""
    chunks: List[dict] = []
    for document in documents:
        for chunk in chunk_document(document["doc"], document["text"], max_words):
            chunk["id"] = len(chunks)
            chunks.append(chunk)
    return chunks


def build_chunks(corpus_dir: Path, max_words: int = 120) -> List[dict]:
    return chunk_documents(load_documents(corpus_dir), max_words=max_words)


def passage_text(chunk: dict) -> str:
    if chunk.get("heading"):
        return f"{chunk['heading']}\n{chunk['text']}"
    return chunk["text"]
