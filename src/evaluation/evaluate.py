"""Évaluation de bout en bout sur data/eval_dataset.json + tracking MLflow (TD6).

Toujours en mode mock (déterministe) et cache désactivé (latence/coût non faussés).
L'agenda mock est réinitialisé avant chaque cas.
"""

from __future__ import annotations

import asyncio
import json
import time
from datetime import date
from pathlib import Path
from typing import Any

from src.agent.executor import execute_plan
from src.agent.mcp_client import MCPClient
from src.agent.orchestrator import Orchestrator
from src.agent.prompts import prompt_fingerprint
from src.config import EVAL_DATASET_PATH, EVAL_RESULTS_DIR, get_mlflow_artifact_root, get_mlflow_tracking_uri
from src.evaluation.metrics import (
    EMBEDDING_MODEL,
    EmailSimilarity,
    aggregate,
    check_args,
    check_execution,
    check_intent,
    check_tools,
    predicted_email_body,
    regex_entity_scores,
)
from src.schemas.models import ExecutionReport

MLFLOW_EXPERIMENT = "assistant-mcp-nlp"


def load_dataset(path: Path = EVAL_DATASET_PATH) -> tuple[date, list[dict[str, Any]]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return date.fromisoformat(data["reference_date"]), data["cases"]


def default_run_name(model: str, prompt_version: str, use_router: bool, self_correct: bool) -> str:
    size = model.rsplit("-", 1)[-1]
    parts = [prompt_version, size] + (["router"] if use_router else []) + (["selfcorr"] if self_correct else [])
    return "_".join(parts)


async def _run_cases(
    orchestrator: Orchestrator, cases: list[dict[str, Any]], outbox: Path, sleep_s: float
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    async with MCPClient(mode="mock", extra_env={"OUTBOX_PATH": str(outbox)}) as client:
        for i, case in enumerate(cases, 1):
            await client.reset_mock()
            result = await asyncio.to_thread(orchestrator.plan, case["query"])
            if result.plan is not None:
                report = await execute_plan(result.plan, client)
            else:
                report = ExecutionReport(overall_status="error", message=f"pas de plan valide : {result.error}")

            args_exact, args_correct, args_total = check_args(case, result.plan)
            exec_ok, status_ok = check_execution(case, report)
            record = {
                "id": case["id"],
                "category": case["category"],
                "query": case["query"],
                "expected_intent": case["expected_intent"],
                "expected_tools": case["expected_tools"],
                "expected_args": case.get("expected_args", {}),
                "expected_status": case["expected_status"],
                "reference_email_body": case.get("reference_email_body"),
                "plan": result.plan.model_dump() if result.plan else None,
                "plan_source": result.source,
                "report": report.model_dump(),
                "tokens_in": result.tokens_in,
                "tokens_out": result.tokens_out,
                "latency_ms": round(result.latency_ms, 1),
                "cost_usd": result.cost_usd,
                "llm_calls": result.llm_calls,
                "json_valid_first_try": result.json_valid_first_try,
                "self_correction_attempted": result.self_correction_attempted,
                "self_corrected": result.self_corrected,
                "router_proba_out_of_scope": result.router_proba_out_of_scope,
                "raw_outputs": result.raw_outputs,
                "error": result.error,
                "checks": {
                    "intent_ok": check_intent(case, result.plan),
                    "tools_ok": check_tools(case, result.plan),
                    "args_exact": args_exact,
                    "args_correct": args_correct,
                    "args_total": args_total,
                    "exec_ok": exec_ok,
                    "status_ok": status_ok,
                },
                "regex": regex_entity_scores(case, result.plan),
                "predicted_email_body": predicted_email_body(result.plan),
                "email_cosine": None,
            }
            records.append(record)

            mark = "OK " if exec_ok else "KO "
            print(
                f"[{i:02d}/{len(cases)}] {mark}{case['id']:<14} attendu={case['expected_status']:<19} "
                f"obtenu={report.overall_status:<19} src={result.source:<6} "
                f"tok={result.tokens_in + result.tokens_out:<5} {result.latency_ms:7.0f} ms"
                + (f"  ! {result.error[:80]}" if result.error else "")
            )
            if sleep_s and result.llm_calls and i < len(cases):
                await asyncio.sleep(sleep_s)
    return records


def _add_email_cosine(records: list[dict[str, Any]]) -> str | None:
    todo = [r for r in records if r["reference_email_body"] and r["predicted_email_body"]]
    if not todo:
        return None
    sim = EmailSimilarity()
    scores = sim.scores([(r["predicted_email_body"], r["reference_email_body"]) for r in todo])
    for record, score in zip(todo, scores):
        record["email_cosine"] = round(score, 4)
    return sim.backend


def _log_mlflow(
    run_name: str, params: dict[str, Any], metrics: dict[str, float], results_path: Path, system_prompt: str
) -> str:
    import mlflow

    mlflow.set_tracking_uri(get_mlflow_tracking_uri())
    if mlflow.get_experiment_by_name(MLFLOW_EXPERIMENT) is None:
        # Artefacts dans ./mlartifacts : un dossier ./mlruns ferait basculer `mlflow ui` sur l'ancien file store.
        mlflow.create_experiment(MLFLOW_EXPERIMENT, artifact_location=get_mlflow_artifact_root().as_uri())
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(results_path), artifact_path="results")
        mlflow.log_text(system_prompt, "prompt/system_prompt.txt")
        results = json.loads(results_path.read_text(encoding="utf-8"))
        mlflow.log_dict({r["id"]: r["plan"] for r in results["records"]}, "plans/plans.json")
        mlflow.log_dict({r["id"]: r["report"] for r in results["records"]}, "reports/reports.json")
        return run.info.run_id


def run_evaluation(
    model: str,
    prompt_version: str,
    *,
    use_router: bool = False,
    self_correct: bool = False,
    run_name: str | None = None,
    dataset_path: Path = EVAL_DATASET_PATH,
    limit: int | None = None,
    ids: list[str] | None = None,
    sleep_s: float = 0.0,
    reasoning_effort: str | None = None,
    log_to_mlflow: bool = True,
) -> dict[str, Any]:
    reference_date, cases = load_dataset(dataset_path)
    if ids:
        cases = [c for c in cases if c["id"] in set(ids)]
    if limit:
        cases = cases[:limit]
    run_name = run_name or default_run_name(model, prompt_version, use_router, self_correct)

    orchestrator = Orchestrator(
        model, prompt_version, use_router=use_router, self_correct=self_correct,
        use_cache=False, reference_date=reference_date, reasoning_effort=reasoning_effort, verbose=True,
    )
    EVAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    outbox = EVAL_RESULTS_DIR / f"{run_name}_outbox.json"
    outbox.unlink(missing_ok=True)

    print(f"=== Évaluation {run_name} : {len(cases)} cas | modèle={model} | prompt={prompt_version} "
          f"| router={use_router} | auto-correction={self_correct} ===")
    started = time.perf_counter()
    records = asyncio.run(_run_cases(orchestrator, cases, outbox, sleep_s))
    embedding_backend = _add_email_cosine(records)
    metrics = aggregate(records)
    duration_s = time.perf_counter() - started

    params = {
        "model": model,
        "prompt_version": prompt_version,
        "prompt_fingerprint": prompt_fingerprint(prompt_version),
        "router": use_router,
        "self_correction": self_correct,
        "reasoning_effort": orchestrator.reasoning_effort,
        "temperature": 0.0,
        "cache": False,
        "mode": "mock",
        "reference_date": reference_date.isoformat(),
        "n_cases": len(cases),
        "dataset": Path(dataset_path).name,
        "embedding_model": EMBEDDING_MODEL if embedding_backend != "tfidf" else "tfidf-fallback",
    }
    results = {"run_name": run_name, "params": params, "metrics": metrics,
               "duration_s": round(duration_s, 1), "records": records}
    results_path = EVAL_RESULTS_DIR / f"{run_name}.json"
    results_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    if log_to_mlflow:
        results["mlflow_run_id"] = _log_mlflow(run_name, params, metrics, results_path, orchestrator.system_prompt)

    print(f"\n=== Résultats {run_name} ({duration_s:.0f} s) ===")
    for key in ("plan_tool_accuracy", "args_exact_match", "execution_accuracy", "intent_accuracy",
                "email_cosine_mean", "json_valid_rate", "self_correction_rate", "router_bypass_rate",
                "regex_vs_llm_agreement", "regex_entity_accuracy", "llm_entity_accuracy",
                "latency_ms_mean", "tokens_total", "cost_usd"):
        print(f"  {key:<26} {metrics[key]}")
    print(f"  -> {results_path}")
    return results
