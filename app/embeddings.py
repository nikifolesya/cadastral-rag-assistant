from __future__ import annotations

import hashlib
import re
from typing import List, Protocol

import numpy as np


class Embedder(Protocol):
    def encode(self, texts: List[str], prefix: str = "") -> np.ndarray:
        ...


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.clip(norms, 1e-12, None)


class E5Embedder:
    """Энкодер intfloat/multilingual-e5-small через transformers."""

    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-small",
        device: str = "cpu",
        batch_size: int = 32,
        max_length: int = 512,
    ):
        from transformers import AutoModel, AutoTokenizer

        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device).eval()

    def encode(self, texts: List[str], prefix: str = "") -> np.ndarray:
        import torch

        parts = []
        for start in range(0, len(texts), self.batch_size):
            batch_texts = [
                prefix + text for text in texts[start:start + self.batch_size]
            ]
            batch = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            input_ids = batch["input_ids"].to(self.device)
            mask = batch["attention_mask"].to(self.device)
            with torch.no_grad():
                hidden = self.model(
                    input_ids=input_ids, attention_mask=mask,
                ).last_hidden_state.to(torch.float32)
                weights = mask.unsqueeze(-1).to(torch.float32)
                pooled = (
                    (hidden * weights).sum(dim=1)
                    / weights.sum(dim=1).clamp(min=1)
                )
            parts.append(pooled.cpu().numpy())
        if not parts:
            return np.zeros((0, 0), dtype=np.float32)
        return _normalize(np.vstack(parts).astype(np.float32))


class HashingEmbedder:
    """Детерминированный лёгкий энкодер для тестов и офлайн-режима."""

    def __init__(self, dimension: int = 128):
        self.dimension = dimension

    def _embed_one(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dimension, dtype=np.float32)
        tokens = re.findall(r"[а-яa-z0-9]+", (text or "").lower().replace("ё", "е"))
        features = list(tokens)
        for token in tokens:
            if len(token) > 2:
                features.extend(
                    token[i:i + 3] for i in range(len(token) - 2)
                )
        for feature in features:
            digest = hashlib.md5(feature.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "little") % self.dimension
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        return vector

    def encode(self, texts: List[str], prefix: str = "") -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        matrix = np.vstack([
            self._embed_one(prefix + text) for text in texts
        ]).astype(np.float32)
        return _normalize(matrix)
