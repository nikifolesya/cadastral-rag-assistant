"""Предзагрузка моделей из Hugging Face в локальный кэш."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from huggingface_hub import hf_hub_download, snapshot_download

from app.config import Settings


def gguf_filename(settings: Settings) -> str:
    base = settings.llm_repo.split("/")[-1]
    if base.endswith("-GGUF"):
        base = base[: -len("-GGUF")]
    return f"{base}-{settings.llm_quant}.gguf"


def main() -> None:
    parser = argparse.ArgumentParser(description="Скачать модели заранее")
    parser.parse_args()
    settings = Settings.from_env()
    print(f"Скачиваю эмбеддинги {settings.embedding_model}...")
    print("  готово:", snapshot_download(settings.embedding_model))
    from transformers import AutoTokenizer

    print(f"Скачиваю токенизатор {settings.llm_tokenizer_model}...")
    AutoTokenizer.from_pretrained(settings.llm_tokenizer_model)
    print("  готово")
    if settings.llm_backend == "llama_server":
        filename = gguf_filename(settings)
        print(f"Скачиваю GGUF {settings.llm_repo}/{filename}...")
        print("  готово:", hf_hub_download(settings.llm_repo, filename=filename))
    else:
        print(f"Скачиваю transformers-модель {settings.llm_tokenizer_model}...")
        print("  готово:", snapshot_download(settings.llm_tokenizer_model))
    print("Модели в кэше Hugging Face готовы.")


if __name__ == "__main__":
    main()
