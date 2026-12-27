from __future__ import annotations

from typing import List, Tuple

REFUSAL = "нет данных"

SYSTEM_RAG = (
    "Ты — ассистент по кадастровым документам. Отвечай коротко, одной строкой "
    "JSON вида {\"answer\": \"...\", \"source\": номер}. В source укажи номер "
    "фрагмента (от 1 до 5), из которого взят ответ. Если ответа во фрагментах "
    "нет, напиши в answer «нет данных», а source поставь null. Не добавляй "
    "пояснений и другого текста."
)


def format_chunk(chunk: dict) -> str:
    """Добавляет заголовок фрагмента в начало текста для промпта."""
    if chunk.get("heading"):
        return f"[{chunk['heading']}]\n{chunk['text']}"
    return chunk["text"]


def build_rag_user(question: str, chunks: List[dict]) -> str:
    """Собирает пользовательское сообщение с нумерованными фрагментами и вопросом."""
    parts = [
        f"Фрагмент {index}. {format_chunk(chunk)}"
        for index, chunk in enumerate(chunks, 1)
    ]
    return "\n\n".join(parts) + f"\n\nВопрос: {question}"


def build_rag_messages(question: str, chunks: List[dict]) -> List[dict]:
    """Возвращает системное и пользовательское сообщения для первого прохода RAG."""
    return [
        {"role": "system", "content": SYSTEM_RAG},
        {"role": "user", "content": build_rag_user(question, chunks)},
    ]


def build_verifier_messages(question: str, chunk: dict) -> List[dict]:
    """Сообщения второго прохода проверки с одним процитированным фрагментом."""
    user = f"Фрагмент 1. {format_chunk(chunk)}\n\nВопрос: {question}"
    return [
        {"role": "system", "content": SYSTEM_RAG},
        {"role": "user", "content": user},
    ]
