from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off", ""}


def _resolve(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return ROOT_DIR / path


@dataclass(frozen=True)
class Settings:
    """Настройки сервиса, читаемые из переменных окружения."""

    root_dir: Path = ROOT_DIR
    corpus_dir: Path = ROOT_DIR / "corpus"
    data_dir: Path = ROOT_DIR / "data"
    db_path: Path = ROOT_DIR / "data" / "service.db"
    qdrant_path: Path = ROOT_DIR / "data" / "qdrant"
    qdrant_collection: str = "cadastral_docs"
    llm_backend: str = "llama_server"
    llm_model: str = "Qwen/Qwen3-4B-GGUF:Q4_K_M"
    llm_tokenizer_model: str = "Qwen/Qwen3-4B"
    llm_server_url: str = "http://127.0.0.1:8080"
    embedding_model: str = "intfloat/multilingual-e5-small"
    device: str = "cpu"
    top_k: int = 5
    max_new_tokens: int = 64
    chunk_max_words: int = 120
    verifier_enabled: bool = True
    guard_enabled: bool = True
    eval_dir: Path = ROOT_DIR / "eval"
    mlflow_tracking_uri: str = "file:./mlruns"
    mlflow_experiment: str = "cadastral-rag"

    @property
    def llm_repo(self) -> str:
        return self.llm_model.split(":", 1)[0]

    @property
    def llm_quant(self) -> str:
        parts = self.llm_model.split(":", 1)
        return parts[1] if len(parts) > 1 else "Q4_K_M"

    @classmethod
    def from_env(cls) -> "Settings":
        data_dir = _resolve(os.environ.get("DATA_DIR", "data"))
        return cls(
            root_dir=ROOT_DIR,
            corpus_dir=_resolve(os.environ.get("CORPUS_DIR", "corpus")),
            data_dir=data_dir,
            db_path=_resolve(os.environ.get("DB_PATH", str(data_dir / "service.db"))),
            qdrant_path=_resolve(os.environ.get("QDRANT_PATH", str(data_dir / "qdrant"))),
            qdrant_collection=os.environ.get("QDRANT_COLLECTION", "cadastral_docs"),
            llm_backend=os.environ.get("LLM_BACKEND", "llama_server"),
            llm_model=os.environ.get(
                "LLM_MODEL", "Qwen/Qwen3-4B-GGUF:Q4_K_M",
            ),
            llm_tokenizer_model=os.environ.get(
                "LLM_TOKENIZER_MODEL", "Qwen/Qwen3-4B",
            ),
            llm_server_url=os.environ.get(
                "LLM_SERVER_URL", "http://127.0.0.1:8080",
            ),
            embedding_model=os.environ.get(
                "EMBEDDING_MODEL", "intfloat/multilingual-e5-small",
            ),
            device=os.environ.get("DEVICE", "cpu"),
            top_k=int(os.environ.get("TOP_K", "5")),
            max_new_tokens=int(os.environ.get("MAX_NEW_TOKENS", "64")),
            chunk_max_words=int(os.environ.get("CHUNK_MAX_WORDS", "120")),
            verifier_enabled=_env_bool("VERIFIER_ENABLED", True),
            guard_enabled=_env_bool("GUARD_ENABLED", True),
            eval_dir=_resolve(os.environ.get("EVAL_DIR", "eval")),
            mlflow_tracking_uri=os.environ.get("MLFLOW_TRACKING_URI", "file:./mlruns"),
            mlflow_experiment=os.environ.get("MLFLOW_EXPERIMENT", "cadastral-rag"),
        )
