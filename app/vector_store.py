from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np


class InMemoryVectorStore:
    """Простое векторное хранилище для тестов и небольших проверок."""

    def __init__(self):
        self._items: dict[int, dict] = {}
        self._vectors: dict[int, np.ndarray] = {}
        self.dimension: Optional[int] = None

    def recreate(self, dimension: int) -> None:
        self._items.clear()
        self._vectors.clear()
        self.dimension = dimension

    def upsert_chunks(self, chunks: List[dict], vectors: np.ndarray) -> None:
        for chunk, vector in zip(chunks, vectors):
            chunk_id = int(chunk["id"])
            self._items[chunk_id] = {
                "id": chunk_id,
                "doc": chunk["doc"],
                "heading": chunk.get("heading", ""),
                "text": chunk["text"],
            }
            self._vectors[chunk_id] = np.asarray(vector, dtype=np.float32)

    def count(self) -> int:
        return len(self._items)

    def search(self, query_vector: np.ndarray, k: int) -> List[dict]:
        if not self._items:
            return []
        ids = sorted(self._items)
        matrix = np.vstack([self._vectors[i] for i in ids])
        scores = np.dot(matrix, np.asarray(query_vector, dtype=np.float32))
        order = np.argsort(-scores, kind="stable")[:k]
        results = []
        for index in order:
            item = dict(self._items[ids[int(index)]])
            item["score"] = round(float(scores[index]), 4)
            results.append(item)
        return results


class QdrantVectorStore:
    """Локальное персистентное хранилище Qdrant (embedded mode)."""

    def __init__(
        self,
        path: Optional[Path] = None,
        collection: str = "cadastral_docs",
    ):
        from qdrant_client import QdrantClient

        self.collection = collection
        if path is None:
            self.client = QdrantClient(":memory:")
        else:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(path))

    def recreate(self, dimension: int) -> None:
        from qdrant_client.models import Distance, VectorParams

        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=VectorParams(
                size=int(dimension), distance=Distance.COSINE,
            ),
        )

    def upsert_chunks(self, chunks: List[dict], vectors: np.ndarray) -> None:
        from qdrant_client.models import PointStruct

        points = []
        for chunk, vector in zip(chunks, vectors):
            points.append(PointStruct(
                id=int(chunk["id"]) + 1,
                vector=[float(x) for x in vector],
                payload={
                    "chunk_id": int(chunk["id"]),
                    "doc": chunk["doc"],
                    "heading": chunk.get("heading", ""),
                    "text": chunk["text"],
                },
            ))
        if points:
            self.client.upsert(
                collection_name=self.collection, points=points, wait=True,
            )

    def count(self) -> int:
        try:
            if not self.client.collection_exists(self.collection):
                return 0
            return int(self.client.count(self.collection).count)
        except Exception:
            return 0

    def search(self, query_vector: np.ndarray, k: int) -> List[dict]:
        query = [float(x) for x in query_vector]
        if hasattr(self.client, "query_points"):
            response = self.client.query_points(
                collection_name=self.collection,
                query=query,
                limit=k,
                with_payload=True,
            )
            points = response.points
        else:
            points = self.client.search(
                collection_name=self.collection,
                query_vector=query,
                limit=k,
                with_payload=True,
            )
        results = []
        for point in points:
            payload = point.payload or {}
            results.append({
                "id": int(payload.get("chunk_id", point.id - 1)),
                "doc": payload.get("doc", ""),
                "heading": payload.get("heading", ""),
                "text": payload.get("text", ""),
                "score": round(float(point.score), 4),
            })
        return results
