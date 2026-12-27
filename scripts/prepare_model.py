"""Предзагрузка моделей из Hugging Face в локальный кэш."""
from __future__ import annotations

import argparse
import os

from app.config import Settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Скачать модели заранее")
    parser.parse_args()
    settings = Settings.from_env()
    from huggingface_hub import snapshot_download

    for model_name in (settings.embedding_model, settings.llm_model):
        print(f"Скачиваю {model_name}...")
        path = snapshot_download(model_name)
        print(f"  готово: {path}")
    print("Модели в кэше:", os.environ.get("HF_HOME", "~/.cache/huggingface"))


if __name__ == "__main__":
    main()
