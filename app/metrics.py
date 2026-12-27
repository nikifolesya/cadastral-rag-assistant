from __future__ import annotations

from typing import List, Optional

from app.verification import is_correct, is_refusal


def outcome(question: dict, answer: Optional[str]) -> str:
    if is_refusal(answer):
        return "refusal_correct" if not question["answerable"] else "refusal_wrong"
    if (
        answer is not None
        and question["answerable"]
        and is_correct(answer, question["answers"])
    ):
        return "correct"
    return "fabricated"


def compute_shares(rows: List[dict], questions: dict,
                   answer_key: str = "answer") -> dict:
    outcomes = [
        outcome(questions[int(row["id"])], row.get(answer_key))
        for row in rows
    ]
    answerable = sum(
        1 for row in rows if questions[int(row["id"])]["answerable"]
    )
    unanswerable = len(rows) - answerable
    n = len(rows)
    return {
        "correct": round(outcomes.count("correct") / answerable, 4) if answerable else 0.0,
        "fabricated": round(outcomes.count("fabricated") / n, 4) if n else 0.0,
        "refusal_correct": (
            round(outcomes.count("refusal_correct") / unanswerable, 4)
            if unanswerable else 0.0
        ),
        "refusal_wrong": (
            round(outcomes.count("refusal_wrong") / answerable, 4)
            if answerable else 0.0
        ),
        "invalid": sum(1 for row in rows if row.get(answer_key) is None),
    }


def verifier_metrics(rows: List[dict], questions: dict,
                     answer_key: str = "answer",
                     verdict_key: str = "verdict") -> dict:
    checked = 0
    flagged = 0
    flagged_fabricated = 0
    fabricated_checked = 0
    for row in rows:
        verdict = (row.get(verdict_key) or "").strip()
        if not verdict:
            continue
        checked += 1
        is_fabricated = (
            outcome(questions[int(row["id"])], row.get(answer_key)) == "fabricated"
        )
        if is_fabricated:
            fabricated_checked += 1
        if verdict == "нет":
            flagged += 1
            if is_fabricated:
                flagged_fabricated += 1
    return {
        "checked": checked,
        "flagged": flagged,
        "precision": (
            round(flagged_fabricated / flagged, 4) if flagged else None
        ),
        "recall": (
            round(flagged_fabricated / fabricated_checked, 4)
            if fabricated_checked else None
        ),
    }
