# Экспорт экспериментов MLflow

Tracking URI: `file:./mlruns` (локальный запуск: `mlflow ui --backend-store-uri file:./mlruns`)

| Run | final_correct | raw_correct | final_fabricated | raw_fabricated | refusal_correct | refusal_wrong | verifier_precision | verifier_recall | retrieval_hit_rate | avg_latency_ms | p95_latency_ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen3-4b-verifier-on | 0.7917 | 0.8333 | 0.0588 | 0.0882 | 1.0000 | 0.1250 | 0.5000 | 0.5000 | 1.0000 | 2121.96 | 3160.06 |
| qwen3-4b-verifier-off | 0.8333 | 0.8333 | 0.0882 | 0.0882 | 1.0000 | 0.0417 | — | — | 1.0000 | 1609.35 | 2066.37 |

Запуск MLflow UI: `mlflow ui --backend-store-uri file:./mlruns`.

Полные ответы и метрики по каждому вопросу лежат в `eval/results/`.
