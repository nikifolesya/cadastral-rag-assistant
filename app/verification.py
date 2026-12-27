from __future__ import annotations

import json
import re
from typing import Optional, Tuple

from app.prompts import REFUSAL

JSON_PATTERN = re.compile(r"\{.*?\}", re.DOTALL)


def normalize(text: str) -> str:
    """Нижний регистр, ё→е, только буквы и цифры."""
    lowered = (text or "").lower().replace("ё", "е")
    return "".join(symbol for symbol in lowered if symbol.isalnum())


def is_refusal(answer: Optional[str]) -> bool:
    """Проверяет, содержит ли ответ отказ «нет данных» после нормализации."""
    return answer is not None and normalize(REFUSAL) in normalize(answer)


def is_correct(answer: str, reference_answers: list[str]) -> bool:
    """Проверяет вхождение любого эталонного написания в ответ."""
    normalized = normalize(answer)
    return any(normalize(reference) in normalized for reference in reference_answers)


def same_answer(first: str, second: str) -> bool:
    """Сравнивает два ответа как подстроки после нормализации."""
    first_normalized = normalize(first)
    second_normalized = normalize(second)
    if not first_normalized or not second_normalized:
        return False
    return (
        first_normalized in second_normalized
        or second_normalized in first_normalized
    )


def parse_response(raw: str) -> Tuple[Optional[str], Optional[int]]:
    """Извлекает поля answer и source из первой JSON-строки ответа модели."""
    match = JSON_PATTERN.search(raw or "")
    if match is None:
        return None, None
    try:
        parsed = json.loads(match.group())
    except json.JSONDecodeError:
        return None, None
    answer = parsed.get("answer")
    source = parsed.get("source")
    if not isinstance(answer, (str, int, float)) or isinstance(answer, bool):
        return None, None
    if not str(answer).strip():
        return None, None
    if not isinstance(source, int) or isinstance(source, bool):
        source = None
    return str(answer).strip(), source
