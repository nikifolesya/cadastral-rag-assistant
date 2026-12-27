from __future__ import annotations

from app.storage import SQLiteStorage


def test_storage_logs_requests_feedback_and_metrics(tmp_path):
    storage = SQLiteStorage(tmp_path / "service.db")
    first = storage.save_request(
        question="что такое IoU",
        raw_first='{"answer":"0.75","source":1}',
        answer="0.75",
        source=1,
        verdict="да",
        verified_answer="0.75",
        prompt_tokens=100,
        output_tokens=10,
        latency_ms=200.0,
        llm_model="fake",
        sources=[{"id": 0, "doc": "test.md", "heading": "IoU", "text": "x", "score": 0.9}],
    )
    storage.save_request(
        question="вопрос без ответа",
        raw_first='{"answer":"нет данных","source":null}',
        answer="нет данных",
        verdict="",
        verified_answer="нет данных",
        refusal=True,
        prompt_tokens=50,
        output_tokens=5,
        latency_ms=400.0,
        llm_model="fake",
    )
    storage.save_request(
        question="ещё вопрос",
        raw_first='{"answer":"x","source":1}',
        answer="x",
        source=1,
        verdict="нет",
        verified_answer="нет данных",
        prompt_tokens=150,
        output_tokens=20,
        latency_ms=600.0,
        llm_model="fake",
    )

    request = storage.get_request(first)
    assert request["question"] == "что такое IoU"
    assert request["source"] == 1
    assert request["sources_json"].startswith("[{")

    feedback_id = storage.add_feedback(first, rating=1, comment="ok")
    assert feedback_id >= 1

    metrics = storage.service_metrics()
    assert metrics["total_requests"] == 3
    assert metrics["avg_latency_ms"] == 400.0
    assert metrics["p95_latency_ms"] == 600.0
    assert metrics["refusal_rate"] == round(1 / 3, 4)
    assert metrics["total_prompt_tokens"] == 300
    assert metrics["total_output_tokens"] == 35
    assert metrics["verified_share"] == round(2 / 3, 4)

    recent = storage.list_requests(limit=2)
    assert len(recent) == 2
    assert recent[0]["question"] == "ещё вопрос"

    storage.close()


def test_empty_storage_metrics(tmp_path):
    storage = SQLiteStorage(tmp_path / "empty.db")
    metrics = storage.service_metrics()
    assert metrics["total_requests"] == 0
    assert metrics["p95_latency_ms"] == 0.0
    storage.close()
