#!/usr/bin/env python3
"""Экспорт экспериментов MLflow в JSON и markdown для репозитория."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Экспорт MLflow-экспериментов")
    parser.add_argument("--experiment", default="cadastral-rag")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "mlflow")
    args = parser.parse_args()
    import mlflow
    from mlflow.tracking import MlflowClient

    tracking_uri = f"file:{ROOT / 'mlruns'}"
    client = MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name(args.experiment)
    if experiment is None:
        raise SystemExit(f"Эксперимент {args.experiment!r} не найден в {tracking_uri}")
    runs = client.search_runs([experiment.experiment_id], order_by=["start_time ASC"])
    exported = []
    for run in runs:
        exported.append({
            "run_id": run.info.run_id,
            "run_name": run.data.tags.get("mlflow.runName", ""),
            "status": run.info.status,
            "params": run.data.params,
            "metrics": run.data.metrics,
        })
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "experiments.json").write_text(
        json.dumps(exported, ensure_ascii=False, indent=3), encoding="utf-8",
    )
    lines = [
        "# Экспорт экспериментов MLflow",
        "",
        "Tracking URI: `file:./mlruns` (локальный запуск: `mlflow ui --backend-store-uri file:./mlruns`)",
        "",
        "| Run | final_correct | raw_correct | final_fabricated | "
        "raw_fabricated | refusal_correct | refusal_wrong | verifier_precision | "
        "verifier_recall | retrieval_hit_rate | avg_latency_ms | p95_latency_ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for run in exported:
        m = run["metrics"]
        lines.append(
            "| {name} | {fc:.4f} | {rc:.4f} | {ff:.4f} | {rf:.4f} | "
            "{rcor:.4f} | {rwrong:.4f} | {vp} | {vr} | {hit:.4f} | {lat:.2f} | {p95:.2f} |".format(
                name=run["run_name"],
                fc=m.get("final_correct", 0.0),
                rc=m.get("raw_correct", 0.0),
                ff=m.get("final_fabricated", 0.0),
                rf=m.get("raw_fabricated", 0.0),
                rcor=m.get("final_refusal_correct", 0.0),
                rwrong=m.get("final_refusal_wrong", 0.0),
                vp=f"{m['verifier_precision']:.4f}" if "verifier_precision" in m else "—",
                vr=f"{m['verifier_recall']:.4f}" if "verifier_recall" in m else "—",
                hit=m.get("retrieval_hit_rate", 0.0),
                lat=m.get("avg_latency_ms", 0.0),
                p95=m.get("p95_latency_ms", 0.0),
            )
        )
    lines.extend([
        "",
        "Запуск MLflow UI: `mlflow ui --backend-store-uri file:./mlruns`.",
        "",
        "Полные ответы и метрики по каждому вопросу лежат в `eval/results/`.",
    ])
    (args.output_dir / "README.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8",
    )
    print(f"экспортировано запусков: {len(exported)}")
    print("записан", args.output_dir / "experiments.json")


if __name__ == "__main__":
    main()
