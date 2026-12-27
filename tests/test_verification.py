from __future__ import annotations

from app.prompts import REFUSAL
from app.verification import (
    is_correct,
    is_refusal,
    normalize,
    parse_response,
    same_answer,
)


def test_normalize_removes_punctuation_and_yo():
    assert normalize("Ёжик, 155.6 млн!") == "ежик1556млн"


def test_parse_response_handles_valid_json_and_code_fence():
    answer, source = parse_response('```json\n{"answer": "1024", "source": 2}\n```')
    assert (answer, source) == ("1024", 2)
    assert parse_response('{"answer": 151936, "source": null}') == ("151936", None)
    assert parse_response('{"answer": "", "source": 1}') == (None, None)
    assert parse_response("не json") == (None, None)
    assert parse_response('{"answer": "7", "source": true}') == ("7", None)


def test_refusal_and_same_answer():
    assert is_refusal("Нет данных")
    assert is_refusal("нет  данных.")
    assert not is_refusal("1024")
    assert same_answer("300 миллиардов токенов", "300 миллиарда токенов") is False
    assert same_answer("155.6 млн", "155,6 млн") is True
    assert same_answer("1024", "1024 токена") is True
    assert same_answer(REFUSAL, REFUSAL) is True


def test_is_correct_checks_any_reference_variant():
    assert is_correct("Ответ: 151 936 токенов", ["151 936", "151936"])
    assert is_correct("5 046 272", ["5046272"]) is True
    assert is_correct("1024", ["3072"]) is False
