#!/usr/bin/env python3
"""Прогон тестового набора через HTTP API и расчёт метрик качества."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.metrics import compute_shares, verifier_metrics  # noqa: E402


def squeeze(text: str) -> str:
    return "".join((text or "").split())


def percentile(values: list[float], share: float = 0.95) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[math.ceil(share * len(ordered)) - 1]


def evaluate_questions(
    api_url: str,
    questions: list[dict],
    timeout: float = 180.0,
) -> tuple[dict, list[dict]]:
    questions_by_id = {int(q["id"]): q for q in questions}
    rows = []
    latencies = []
    for question in questions:
        started = time.perf_counter()
        response = requests.post(
            f"{api_url.rstrip('/')}/ask",
            json={"question": question["question"]},
            timeout=timeout,
        )
        response.raise_for_status()
        data = response.json()
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        raw_answer = data.get("answer")
        final_answer = (
            data.get("verified_answer")
            if data.get("verified_answer") is not None
            else raw_answer
        )
        sources = data.get("sources", [])
        hit = None
        if question["answerable"]:
            evidence = squeeze(question["evidence"])
            hit = any(
                evidence in squeeze(source.get("text", "")) for source in sources
            )
        rows.append({
            "id": int(question["id"]),
            "question": question["question"],
            "answerable": bool(question["answerable"]),
            "raw_answer": raw_answer,
            "final_answer": final_answer,
            "verdict": data.get("verdict", ""),
            "source": data.get("source"),
            "hit": hit,
            "latency_ms": round(float(data.get("latency_ms", elapsed_ms)), 2),
            "prompt_tokens": int(data.get("prompt_tokens", 0)),
            "output_tokens": int(data.get("output_tokens", 0)),
            "guard_triggered": bool(data.get("guard_triggered", False)),
            "sources": [
                {
                    "id": source.get("id"),
                    "doc": source.get("doc"),
                    "heading": source.get("heading"),
                    "score": source.get("score"),
                    "text": source.get("text"),
                }
                for source in sources
            ],
        })
        latencies.append(rows[-1]["latency_ms"])
        print(
            f"[{question['id']:2d}] answer={final_answer!r} "
            f"verdict={data.get('verdict', '')!r} hit={hit}",
            flush=True,
        )

    raw_rows = [{"id": r["id"], "answer": r["raw_answer"]} for r in rows]
    final_rows = [{"id": r["id"], "answer": r["final_answer"]} for r in rows]
    verdict_rows = [
        {"id": r["id"], "answer": r["raw_answer"], "verdict": r["verdict"]}
        for r in rows
    ]
    answerable = [r for r in rows if r["answerable"]]
    hits = [r["hit"] for r in answerable if r["hit"] is not None]
    metrics = {
        "n_questions": len(rows),
        "n_unanswerable": len(rows) - len(answerable),
        "final": compute_shares(final_rows, questions_by_id),
        "raw": compute_shares(raw_rows, questions_by_id),
        "verifier": verifier_metrics(verdict_rows, questions_by_id),
        "retrieval_hit_rate": round(sum(hits) / len(hits), 4) if hits else 0.0,
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        "p95_latency_ms": round(percentile(latencies), 2),
        "total_prompt_tokens": sum(r["prompt_tokens"] for r in rows),
        "total_output_tokens": sum(r["output_tokens"] for r in rows),
    }
    return metrics, rows


def log_to_mlflow(args, metrics: dict, health: dict, output_path: Path) -> str | None:
    try:
        import mlflow
    except Exception as error:  # pragma: no cover - зависит от окружения
        print(f"MLflow недоступен, пропускаю логирование: {error}")
        return None
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "file:./mlruns")
    if tracking_uri.startswith("file:./"):
        tracking_uri = f"file:{ROOT / tracking_uri[len('file:./'):]}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(args.experiment)
    with mlflow.start_run(run_name=args.run_name) as run:
        mlflow.log_params({
            "llm_backend": health.get("llm_backend", ""),
            "llm_model": health.get("llm_model", ""),
            "embedding_model": health.get("embedding_model", ""),
            "top_k": health.get("top_k"),
            "max_new_tokens": health.get("max_new_tokens"),
            "guard_enabled": health.get("guard_enabled"),
            "verifier_enabled": health.get("verifier_enabled"),
            "chunks": health.get("chunks"),
            "questions": metrics["n_questions"],
        })
        flat = {}
        for prefix in ("final", "raw"):
            for key, value in metrics[prefix].items():
                flat[f"{prefix}_{key}"] = value
        for key, value in metrics["verifier"].items():
            if value is not None:
                flat[f"verifier_{key}"] = value
        flat["retrieval_hit_rate"] = metrics["retrieval_hit_rate"]
        flat["avg_latency_ms"] = metrics["avg_latency_ms"]
        flat["p95_latency_ms"] = metrics["p95_latency_ms"]
        flat["total_prompt_tokens"] = metrics["total_prompt_tokens"]
        flat["total_output_tokens"] = metrics["total_output_tokens"]
        mlflow.log_metrics({k: float(v) for k, v in flat.items()})
        mlflow.log_artifact(str(output_path))
        return run.info.run_id


def main() -> None:
    parser = argparse.ArgumentParser(description="Оценка RAG-ассистента")
    parser.add_argument("--api-url", default=os.environ.get("API_URL", "http://localhost:8000"))
    parser.add_argument("--questions", type=Path, default=ROOT / "eval" / "questions.json")
    parser.add_argument("--run-name", default=f"baseline-{datetime.now():%Y%m%d-%H%M%S}")
    parser.add_argument("--experiment", default=os.environ.get("MLFLOW_EXPERIMENT", "cadastral-rag"))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    try:
        health = requests.get(f"{args.api_url}/health", timeout=10).json()
    except requests.RequestException:
        health = {}
    metrics, rows = evaluate_questions(args.api_url, questions, timeout=args.timeout)
    output_path = args.output or (
        ROOT / "eval" / "results" / f"{args.run_name}.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "run_name": args.run_name,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "api_url": args.api_url,
        "health": health,
        "metrics": metrics,
        "questions": rows,
    }
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8",
    )
    print("\nМетрики:")
    print(json.dumps(metrics, ensure_ascii=False, indent=1))
    print(f"результат сохранён: {output_path}")
    if not args.no_mlflow:
        run_id = log_to_mlflow(args, metrics, health, output_path)
        if run_id:
            print(f"MLflow run: {run_id}")


if __name__ == "__main__":
    main()
