from __future__ import annotations

from app.metrics import compute_shares, outcome, verifier_metrics


QUESTIONS = {
    1: {"id": 1, "answerable": True, "answers": ["1024"]},
    2: {"id": 2, "answerable": True, "answers": ["0.75"]},
    3: {"id": 3, "answerable": False, "answers": []},
    4: {"id": 4, "answerable": False, "answers": []},
}


def test_outcome_categories():
    assert outcome(QUESTIONS[1], "1024") == "correct"
    assert outcome(QUESTIONS[1], "256") == "fabricated"
    assert outcome(QUESTIONS[1], "нет данных") == "refusal_wrong"
    assert outcome(QUESTIONS[3], "нет данных") == "refusal_correct"
    assert outcome(QUESTIONS[3], "что-то") == "fabricated"
    assert outcome(QUESTIONS[1], None) == "fabricated"


def test_compute_shares():
    rows = [
        {"id": 1, "answer": "1024"},
        {"id": 2, "answer": "256"},
        {"id": 3, "answer": "нет данных"},
        {"id": 4, "answer": "6"},
    ]
    shares = compute_shares(rows, QUESTIONS)
    assert shares["correct"] == 0.5
    assert shares["fabricated"] == 0.5
    assert shares["refusal_correct"] == 0.5
    assert shares["refusal_wrong"] == 0.0
    assert shares["invalid"] == 0


def test_verifier_metrics_precision_and_recall():
    rows = [
        {"id": 1, "answer": "1024", "verdict": "да"},
        {"id": 2, "answer": "256", "verdict": "нет"},
        {"id": 3, "answer": "нет данных", "verdict": ""},
        {"id": 4, "answer": "6", "verdict": "нет"},
    ]
    metrics = verifier_metrics(rows, QUESTIONS)
    assert metrics["checked"] == 3
    assert metrics["flagged"] == 2
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
