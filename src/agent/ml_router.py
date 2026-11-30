"""TD1 : router ML `workspace` vs `out_of_scope` (CountVectorizer + LogisticRegression).

Les requêtes jugées hors-sujet reçoivent une réponse immédiate, sans appel LLM (0 token).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src.config import ROUTER_MODEL_PATH, ROUTER_OUT_OF_SCOPE_THRESHOLD, ROUTER_TRAIN_PATH

LABELS = ("workspace", "out_of_scope")


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("vectorizer", CountVectorizer(lowercase=True, strip_accents="unicode", ngram_range=(1, 2), min_df=1)),
        ("classifier", LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")),
    ])


def train_router(
    train_path: Path = ROUTER_TRAIN_PATH, model_path: Path = ROUTER_MODEL_PATH, n_splits: int = 5
) -> dict[str, Any]:
    df = pd.read_csv(train_path)
    df = df.dropna(subset=["query", "label"])
    unknown = set(df["label"]) - set(LABELS)
    if unknown:
        raise ValueError(f"labels inconnus dans {train_path.name} : {unknown}")

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    scores = cross_validate(
        build_pipeline(), df["query"], df["label"], cv=cv,
        scoring=["accuracy", "f1_macro", "precision_macro", "recall_macro"],
    )
    metrics = {
        "n_samples": int(len(df)),
        "label_counts": df["label"].value_counts().to_dict(),
        **{f"cv_{name}_mean": float(np.mean(scores[f"test_{name}"]))
           for name in ("accuracy", "f1_macro", "precision_macro", "recall_macro")},
        "cv_accuracy_std": float(np.std(scores["test_accuracy"])),
    }

    pipeline = build_pipeline().fit(df["query"], df["label"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "metrics": metrics}, model_path)
    return metrics


@dataclass
class RouterDecision:
    label: str
    proba_out_of_scope: float


class IntentRouter:
    def __init__(self, pipeline: Pipeline, threshold: float = ROUTER_OUT_OF_SCOPE_THRESHOLD) -> None:
        self.pipeline = pipeline
        self.threshold = threshold
        self._oos_index = list(pipeline.classes_).index("out_of_scope")

    @classmethod
    def load(cls, model_path: Path = ROUTER_MODEL_PATH, **kwargs: Any) -> "IntentRouter":
        if not model_path.exists():
            raise FileNotFoundError(
                f"{model_path} introuvable : lance d'abord `uv run python -m src.main train-router`."
            )
        return cls(joblib.load(model_path)["pipeline"], **kwargs)

    def predict(self, query: str) -> RouterDecision:
        proba = float(self.pipeline.predict_proba([query])[0][self._oos_index])
        label = "out_of_scope" if proba >= self.threshold else "workspace"
        return RouterDecision(label=label, proba_out_of_scope=proba)
