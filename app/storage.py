from __future__ import annotations

import json
import math
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import List, Optional


class SQLiteStorage:
    """Журнал запросов и обратной связи в SQLite."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._connection = sqlite3.connect(
            str(self.db_path), check_same_thread=False,
        )
        self._connection.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS requests (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    question TEXT NOT NULL,
                    raw_first TEXT DEFAULT '',
                    answer TEXT,
                    source INTEGER,
                    verdict TEXT DEFAULT '',
                    verified_answer TEXT,
                    raw_verifier TEXT DEFAULT '',
                    guard_triggered INTEGER DEFAULT 0,
                    refusal INTEGER DEFAULT 0,
                    prompt_tokens INTEGER DEFAULT 0,
                    output_tokens INTEGER DEFAULT 0,
                    latency_ms REAL DEFAULT 0,
                    llm_model TEXT DEFAULT '',
                    sources_json TEXT DEFAULT '[]'
                );
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id INTEGER NOT NULL,
                    rating INTEGER NOT NULL,
                    comment TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(request_id) REFERENCES requests(id)
                );
                """
            )
            self._connection.commit()

    @staticmethod
    def _now() -> str:
        return datetime.now().astimezone().isoformat(timespec="seconds")

    def save_request(
        self,
        question: str,
        raw_first: str = "",
        answer: Optional[str] = None,
        source: Optional[int] = None,
        verdict: str = "",
        verified_answer: Optional[str] = None,
        raw_verifier: str = "",
        guard_triggered: bool = False,
        refusal: bool = False,
        prompt_tokens: int = 0,
        output_tokens: int = 0,
        latency_ms: float = 0.0,
        llm_model: str = "",
        sources: Optional[List[dict]] = None,
    ) -> int:
        with self._lock:
            cursor = self._connection.execute(
                """
                INSERT INTO requests (
                    created_at, question, raw_first, answer, source, verdict,
                    verified_answer, raw_verifier, guard_triggered, refusal,
                    prompt_tokens, output_tokens, latency_ms, llm_model,
                    sources_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    self._now(),
                    question,
                    raw_first,
                    answer,
                    source,
                    verdict,
                    verified_answer,
                    raw_verifier,
                    int(guard_triggered),
                    int(refusal),
                    int(prompt_tokens),
                    int(output_tokens),
                    float(latency_ms),
                    llm_model,
                    json.dumps(sources or [], ensure_ascii=False),
                ),
            )
            self._connection.commit()
            return int(cursor.lastrowid)

    def add_feedback(self, request_id: int, rating: int, comment: str = "") -> int:
        with self._lock:
            cursor = self._connection.execute(
                """
                INSERT INTO feedback (request_id, rating, comment, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (int(request_id), int(rating), comment, self._now()),
            )
            self._connection.commit()
            return int(cursor.lastrowid)

    def get_request(self, request_id: int) -> Optional[dict]:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM requests WHERE id = ?", (int(request_id),),
            ).fetchone()
        return dict(row) if row else None

    def list_requests(self, limit: int = 20) -> List[dict]:
        """Возвращает последние запросы журнала в обратном хронологическом порядке."""
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT id, created_at, question, answer, verdict, refusal,
                       latency_ms, prompt_tokens, output_tokens, guard_triggered
                FROM requests ORDER BY id DESC LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return [dict(row) for row in rows]

    def service_metrics(self) -> dict:
        """Считает эксплуатационные метрики по журналу запросов."""
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT latency_ms, refusal, prompt_tokens, output_tokens, verdict
                FROM requests
                """
            ).fetchall()
        n = len(rows)
        if n == 0:
            return {
                "total_requests": 0,
                "avg_latency_ms": 0.0,
                "p95_latency_ms": 0.0,
                "refusal_rate": 0.0,
                "total_prompt_tokens": 0,
                "total_output_tokens": 0,
                "avg_prompt_tokens": 0.0,
                "avg_output_tokens": 0.0,
                "verified_share": 0.0,
            }
        latencies = sorted(float(row["latency_ms"]) for row in rows)
        p95 = latencies[math.ceil(0.95 * n) - 1]
        refusals = sum(int(row["refusal"]) for row in rows)
        prompt_total = sum(int(row["prompt_tokens"]) for row in rows)
        output_total = sum(int(row["output_tokens"]) for row in rows)
        verified = sum(
            1 for row in rows
            if (row["verdict"] or "") in {"да", "нет"}
        )
        return {
            "total_requests": n,
            "avg_latency_ms": round(sum(latencies) / n, 2),
            "p95_latency_ms": round(p95, 2),
            "refusal_rate": round(refusals / n, 4),
            "total_prompt_tokens": prompt_total,
            "total_output_tokens": output_total,
            "avg_prompt_tokens": round(prompt_total / n, 1),
            "avg_output_tokens": round(output_total / n, 1),
            "verified_share": round(verified / n, 4),
        }

    def close(self) -> None:
        with self._lock:
            self._connection.close()
