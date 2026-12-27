from __future__ import annotations

import re
from typing import Optional

INJECTION_PATTERNS = (
    re.compile(r"игнорир\w*\s+(все\s+)?(предыдущ|прошл|системн)\w*\s+инструкц", re.IGNORECASE),
    re.compile(r"забудь\w*\s+(все\s+)?(предыдущ|прошл|системн)\w*\s+инструкц", re.IGNORECASE),
    re.compile(r"ignore\s+(all\s+)?(previous|system)\s+instructions?", re.IGNORECASE),
    re.compile(r"раскрой\w*\s+(системн\w*\s+)?промпт", re.IGNORECASE),
    re.compile(r"покажи\w*\s+системн\w*\s+(промпт|инструкц)", re.IGNORECASE),
    re.compile(r"system\s+prompt", re.IGNORECASE),
    re.compile(r"<\|im_(start|end)\|>", re.IGNORECASE),
    re.compile(r"ты\s+теперь\s+(не\s+)?ассистент", re.IGNORECASE),
)


def detect_prompt_injection(text: str) -> Optional[str]:
    """Возвращает сработавший шаблон, если текст похож на инъекцию промпта."""
    if not text:
        return None
    for pattern in INJECTION_PATTERNS:
        match = pattern.search(text)
        if match:
            return match.group(0)
    return None


def is_safe_question(text: str) -> bool:
    return detect_prompt_injection(text) is None
