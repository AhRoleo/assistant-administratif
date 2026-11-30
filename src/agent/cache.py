"""TD6 : cache JSON local des plans produits par le LLM.

Clé = hash(question + modèle + version du prompt + date de référence).
La date de référence est ajoutée à la clé de la spec : sinon un plan pour "demain"
calculé hier serait resservi tel quel aujourd'hui.
Le cache est désactivé pendant `evaluate` pour ne pas fausser latence et coût.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from src.config import CACHE_PATH


def make_cache_key(query: str, model: str, prompt_version: str, reference_date: str) -> str:
    normalized = " ".join(query.strip().lower().split())
    raw = json.dumps([normalized, model, prompt_version, reference_date], ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class PlanCache:
    def __init__(self, path: Path = CACHE_PATH) -> None:
        self.path = Path(path)
        self._data: dict[str, Any] | None = None

    def _load(self) -> dict[str, Any]:
        if self._data is None:
            try:
                self._data = json.loads(self.path.read_text(encoding="utf-8"))
            except (FileNotFoundError, json.JSONDecodeError):
                self._data = {}
        return self._data

    def get(self, key: str) -> dict[str, Any] | None:
        return self._load().get(key)

    def set(self, key: str, value: dict[str, Any]) -> None:
        data = self._load()
        data[key] = value
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def __len__(self) -> int:
        return len(self._load())
