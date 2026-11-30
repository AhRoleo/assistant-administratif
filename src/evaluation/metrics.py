"""Métriques d'évaluation : plan, arguments, exécution, similarité des mails (TD4), regex vs LLM (TD2)."""

from __future__ import annotations

import statistics
import warnings
from collections import defaultdict
from typing import Any

from src.agent.entities import extract_entities, regex_vs_llm
from src.schemas.models import ActionPlan, ExecutionReport

EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
ENTITY_FIELDS = ("start_time", "duration_minutes", "to")


# ---------------------------------------------------------------------------
# Comparaisons unitaires
# ---------------------------------------------------------------------------
def _norm(field: str, value: Any) -> Any:
    if value is None:
        return None
    if field in {"to", "attendees"}:
        items = value if isinstance(value, list) else str(value).split(",")
        return frozenset(v.strip().lower() for v in items if str(v).strip())
    if field == "duration_minutes":
        try:
            return int(value)
        except (TypeError, ValueError):
            return value
    return str(value).strip()


def _first_action_args(plan: ActionPlan | None, tool: str) -> dict[str, Any] | None:
    if plan is None:
        return None
    return next((a.arguments for a in plan.actions if a.tool_name == tool), None)


def expected_execution(case: dict[str, Any]) -> dict[str, Any]:
    """Résultat d'exécution attendu, déduit de expected_tools + expected_status."""
    tools, status = case["expected_tools"], case["expected_status"]
    is_available = None
    if "check_availability" in tools:
        is_available = {"success": True, "conflict": False}.get(status)
    return {
        "overall_status": status,
        "is_available": case.get("expected_is_available", is_available),
        "meet_link": case.get("expected_meet_link", "create_meeting" in tools and status == "success"),
        "email_sent": case.get("expected_email_sent", "send_email" in tools and status == "success"),
    }


def check_intent(case: dict[str, Any], plan: ActionPlan | None) -> bool:
    return plan is not None and plan.intent == case["expected_intent"]


def check_tools(case: dict[str, Any], plan: ActionPlan | None) -> bool:
    predicted = plan.tool_sequence() if plan is not None else []
    return plan is not None and predicted == case["expected_tools"]


def check_args(case: dict[str, Any], plan: ActionPlan | None) -> tuple[bool | None, int, int]:
    """(tous les champs critiques corrects ?, nb champs corrects, nb champs attendus). None si rien à vérifier."""
    expected = case.get("expected_args") or {}
    total = sum(len(fields) for fields in expected.values())
    if total == 0:
        return None, 0, 0
    correct = 0
    for tool, fields in expected.items():
        predicted = _first_action_args(plan, tool) or {}
        correct += sum(_norm(f, predicted.get(f)) == _norm(f, v) for f, v in fields.items())
    return correct == total, correct, total


def check_execution(case: dict[str, Any], report: ExecutionReport) -> tuple[bool, bool]:
    """(exécution entièrement conforme, statut global conforme)."""
    exp = expected_execution(case)
    status_ok = report.overall_status == exp["overall_status"]
    ok = (
        status_ok
        and report.is_available == exp["is_available"]
        and bool(report.meet_link) == exp["meet_link"]
        and report.email_sent == exp["email_sent"]
    )
    return ok, status_ok


def _expected_entity_fields(case: dict[str, Any]) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    for tool_fields in (case.get("expected_args") or {}).values():
        for name in ENTITY_FIELDS:
            if name in tool_fields and name not in fields:
                fields[name] = tool_fields[name]
    return fields


def regex_entity_scores(case: dict[str, Any], plan: ActionPlan | None) -> dict[str, Any]:
    """TD2 : extraction regex vs LLM, et chacun vs la vérité terrain (heure, durée, destinataire)."""
    ents = extract_entities(case["query"])
    agreed, total = regex_vs_llm(ents, plan)  # plan None -> 0 accord
    expected = _expected_entity_fields(case)
    regex_pred = {
        "start_time": ents.times[0] if ents.times else None,
        "duration_minutes": ents.durations[0] if ents.durations else 30,  # même défaut que le LLM
        "to": ents.emails[0] if ents.emails else None,
    }
    llm_pred: dict[str, Any] = {}
    for action in (plan.actions if plan else []):
        for name in ENTITY_FIELDS:
            if name in action.arguments and name not in llm_pred:
                llm_pred[name] = action.arguments[name]
    regex_ok = sum(_norm(f, regex_pred.get(f)) == _norm(f, v) for f, v in expected.items())
    llm_ok = sum(_norm(f, llm_pred.get(f)) == _norm(f, v) for f, v in expected.items())
    return {
        "entities": ents.to_dict(),
        "agreement": (agreed, total),
        "regex_correct": regex_ok,
        "llm_correct": llm_ok,
        "n_fields": len(expected),
    }


def predicted_email_body(plan: ActionPlan | None) -> str | None:
    args = _first_action_args(plan, "send_email")
    return args.get("body") if args else None


# ---------------------------------------------------------------------------
# TD4 : similarité cosinus des corps de mail
# ---------------------------------------------------------------------------
class EmailSimilarity:
    """Cosinus entre embeddings sentence-transformers (local) ; repli TF-IDF si le modèle est indisponible."""

    def __init__(self, model_name: str = EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        self.backend: str | None = None
        self._model: Any = None

    def _load(self) -> None:
        if self.backend is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
            self.backend = "sentence-transformers"
        except Exception as exc:  # pas de réseau au 1er téléchargement, etc.
            warnings.warn(f"sentence-transformers indisponible ({exc}) : repli sur TF-IDF")
            self.backend = "tfidf"

    def scores(self, pairs: list[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        self._load()
        left, right = [p[0] for p in pairs], [p[1] for p in pairs]
        if self.backend == "sentence-transformers":
            emb_l = self._model.encode(left, normalize_embeddings=True)
            emb_r = self._model.encode(right, normalize_embeddings=True)
            return [float((a * b).sum()) for a, b in zip(emb_l, emb_r)]
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        vec = TfidfVectorizer().fit(left + right)
        return [float(cosine_similarity(vec.transform([a]), vec.transform([b]))[0, 0]) for a, b in pairs]


# ---------------------------------------------------------------------------
# Agrégation
# ---------------------------------------------------------------------------
def _mean(values: list[float]) -> float:
    return float(statistics.fmean(values)) if values else 0.0


def aggregate(records: list[dict[str, Any]]) -> dict[str, float]:
    n = len(records)
    llm = [r for r in records if r["llm_calls"] > 0]
    args = [r for r in records if r["checks"]["args_exact"] is not None]
    corrections = [r for r in llm if r["self_correction_attempted"]]
    cosines = [r["email_cosine"] for r in records if r.get("email_cosine") is not None]
    agreement = [r["regex"]["agreement"] for r in records if r["regex"]["agreement"][1] > 0]
    entity_fields = sum(r["regex"]["n_fields"] for r in records)
    latencies = [r["latency_ms"] for r in records]

    metrics = {
        "n_cases": float(n),
        "plan_tool_accuracy": _mean([r["checks"]["tools_ok"] for r in records]),
        "args_exact_match": _mean([r["checks"]["args_exact"] for r in args]),
        "args_field_accuracy": (
            sum(r["checks"]["args_correct"] for r in args) / max(1, sum(r["checks"]["args_total"] for r in args))
        ),
        "execution_accuracy": _mean([r["checks"]["exec_ok"] for r in records]),
        "status_accuracy": _mean([r["checks"]["status_ok"] for r in records]),
        "intent_accuracy": _mean([r["checks"]["intent_ok"] for r in records]),
        "email_cosine_mean": _mean(cosines),
        "latency_ms_mean": _mean(latencies),
        "latency_ms_p95": float(sorted(latencies)[int(0.95 * (n - 1))]) if latencies else 0.0,
        "tokens_in": float(sum(r["tokens_in"] for r in records)),
        "tokens_out": float(sum(r["tokens_out"] for r in records)),
        "tokens_total": float(sum(r["tokens_in"] + r["tokens_out"] for r in records)),
        "cost_usd": float(sum(r["cost_usd"] for r in records)),
        "json_valid_rate": _mean([r["plan"] is not None for r in llm]) if llm else 1.0,
        "json_valid_first_try_rate": _mean([bool(r["json_valid_first_try"]) for r in llm]) if llm else 1.0,
        "self_correction_rate": len(corrections) / len(llm) if llm else 0.0,
        "self_correction_success_rate": _mean([r["self_corrected"] for r in corrections]),
        "router_bypass_rate": _mean([r["plan_source"] == "router" for r in records]),
        "regex_vs_llm_agreement": sum(a for a, _ in agreement) / max(1, sum(t for _, t in agreement)),
        "regex_entity_accuracy": sum(r["regex"]["regex_correct"] for r in records) / max(1, entity_fields),
        "llm_entity_accuracy": sum(r["regex"]["llm_correct"] for r in records) / max(1, entity_fields),
    }

    by_category: dict[str, list[bool]] = defaultdict(list)
    for r in records:
        by_category[r["category"]].append(r["checks"]["exec_ok"])
    for category, values in sorted(by_category.items()):
        metrics[f"exec_acc_{category}"] = _mean(values)
    return {k: round(v, 6) for k, v in metrics.items()}
