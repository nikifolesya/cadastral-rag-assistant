"""Пересборка векторного индекса корпуса в Qdrant."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings
from app.indexing import build_index


def main() -> None:
    parser = argparse.ArgumentParser(description="Построить индекс корпуса")
    parser.add_argument("--force", action="store_true", help="пересобрать даже если индекс не пуст")
    args = parser.parse_args()
    settings = Settings.from_env()
    result = build_index(settings, force=args.force)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
