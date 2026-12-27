# Экспорт экспериментов MLflow

Tracking URI: `file:./mlruns` (локальный запуск: `mlflow ui --backend-store-uri file:./mlruns`)

| Run | final_correct | raw_correct | final_fabricated | raw_fabricated | refusal_correct | refusal_wrong | verifier_precision | verifier_recall | retrieval_hit_rate | avg_latency_ms | p95_latency_ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline-verifier-on | 0.3333 | 0.5000 | 0.1176 | 0.3824 | 0.8000 | 0.5833 | 0.6923 | 0.6923 | 1.0000 | 1852.59 | 3525.95 |
| baseline-verifier-off | 0.5000 | 0.5000 | 0.3824 | 0.3824 | 0.7000 | 0.0833 | — | — | 1.0000 | 1247.15 | 2251.78 |

Запуск MLflow UI: `mlflow ui --backend-store-uri file:./mlruns`.

Полные ответы и метрики по каждому вопросу лежат в `eval/results/`.
