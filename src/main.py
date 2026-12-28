"""CLI : train-router | run | react | evaluate | auth-google.

Exemples :
  uv run python -m src.main train-router
  uv run python -m src.main run --query "Suis-je libre demain à 10h ?" --mode mock --model openai/gpt-oss-20b --prompt v2
  uv run python -m src.main run --json-file examples/demo_plan.json --mode mock
  uv run python -m src.main react --query "Meet 'Point stage' vendredi 13h30 avec lina@esgi.fr, sinon le premier créneau libre après" --mode mock
  uv run python -m src.main evaluate --model openai/gpt-oss-120b --prompt v2 --router --self-correct --run-name r5_v2_router_selfcorr
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from src.config import AVAILABLE_MODELS, get_default_model, get_default_prompt_version, get_mode, get_reference_date


def _print_json(title: str, data: Any) -> None:
    print(f"\n--- {title} ---")
    print(json.dumps(data, ensure_ascii=False, indent=2))


class _NoToolCaller:
    """Utilisé quand le plan ne contient aucune action : évite de lancer les serveurs MCP pour rien."""

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("aucun outil ne devrait être appelé pour ce plan")


def _summary(report: Any) -> str:
    status = report.overall_status
    if status == "success":
        parts = ["Terminé."]
        if report.is_available:
            parts.append("Créneau libre.")
        if report.meet_link:
            parts.append(f"Meet : {report.meet_link}.")
        if report.email_sent:
            parts.append("E-mail envoyé.")
        return " ".join(parts)
    labels = {
        "conflict": "Créneau occupé : les actions conditionnelles ont été annulées.",
        "needs_clarification": "Il me manque une information",
        "out_of_scope": "Je ne gère que Google Agenda et Gmail.",
        "error": "Erreur",
    }
    return f"{labels[status]} {('— ' + report.message) if report.message else ''}".strip()


# ---------------------------------------------------------------------------
async def _execute(plan: Any, mode: str) -> Any:
    from src.agent.executor import execute_plan
    from src.agent.mcp_client import MCPClient
    from src.schemas.models import ActionPlan

    try:
        parsed = ActionPlan.model_validate(plan) if not isinstance(plan, ActionPlan) else plan
        needs_tools = parsed.intent != "out_of_scope" and not parsed.clarification_question and parsed.actions
    except Exception:
        needs_tools = False  # plan invalide : l'executor renverra un rapport d'erreur
    if not needs_tools:
        return await execute_plan(plan, _NoToolCaller())
    async with MCPClient(mode=mode) as client:
        return await execute_plan(plan, client)


def cmd_run(args: argparse.Namespace) -> int:
    from src.schemas.models import ExecutionReport

    mode = args.mode or get_mode()
    if args.json_file:
        plan: Any = json.loads(Path(args.json_file).read_text(encoding="utf-8"))
        print(f"Plan chargé depuis {args.json_file} (aucun appel LLM) | mode={mode}")
    else:
        from src.agent.entities import extract_entities
        from src.agent.orchestrator import Orchestrator

        model = args.model or get_default_model()
        prompt = args.prompt or get_default_prompt_version()
        today = get_reference_date(args.today)
        print(f"Requête : {args.query}")
        print(f"mode={mode} | modèle={model} | prompt={prompt} | router={args.router} | "
              f"auto-correction={args.self_correct} | cache={not args.no_cache} | aujourd'hui={today}")
        _print_json("Entités regex (TD2)", extract_entities(args.query).to_dict())

        orchestrator = Orchestrator(
            model, prompt, use_router=args.router, self_correct=args.self_correct,
            use_cache=not args.no_cache, reference_date=today, verbose=True,
        )
        result = orchestrator.plan(args.query)
        print(f"\nsource={result.source} | tokens in/out={result.tokens_in}/{result.tokens_out} | "
              f"latence={result.latency_ms:.0f} ms | coût={result.cost_usd:.6f} $ | appels LLM={result.llm_calls}"
              + (" | auto-corrigé" if result.self_corrected else ""))
        if result.plan is None:
            report = ExecutionReport(overall_status="error", message=f"pas de plan valide : {result.error}")
            if result.raw_outputs:
                print("\nSortie brute du LLM :\n" + result.raw_outputs[-1])
            _print_json("ExecutionReport", report.model_dump())
            print(f"\n=> {_summary(report)}")
            return 1
        plan = result.plan
        _print_json("ActionPlan", plan.model_dump())

    report = asyncio.run(_execute(plan, mode))
    _print_json("ExecutionReport", report.model_dump())
    print(f"\n=> {_summary(report)}")
    return 0 if report.overall_status != "error" else 1


def _print_journal(journal: list[Any]) -> None:
    print("\n--- Journal des appels ---")
    if not journal:
        print("(aucun appel d'outil)")
    for e in journal:
        outcome = f"ERREUR : {e.erreur}" if e.erreur else json.dumps(e.resultat, ensure_ascii=False)
        print(f"[tour {e.tour}] {e.pensee}")
        print(f"   {e.outil}({json.dumps(e.arguments, ensure_ascii=False)})")
        print(f"   -> {outcome}  ({e.duree_ms} ms, {e.tokens} tokens)")


def cmd_react(args: argparse.Namespace) -> int:
    from src.agent.mcp_client import MCPClient
    from src.agent.react_agent import ReactAgent

    mode = args.mode or get_mode()
    model = args.model or get_default_model()
    today = get_reference_date(args.today)
    print(f"Requête : {args.query}")
    print(f"agent=ReAct | mode={mode} | modèle={model} | router={args.router} | "
          f"max_tours={args.max_tours} | aujourd'hui={today}\n")

    agent = ReactAgent(model, use_router=args.router, max_tours=args.max_tours,
                       reference_date=today, verbose=True)

    async def _run() -> Any:
        async with MCPClient(mode=mode) as client:
            return await agent.run(args.query, client)

    result = asyncio.run(_run())
    report = result.report
    _print_journal(report.journal)
    print(f"\nsource={result.source} | tours={report.nb_tours} | appels LLM={result.llm_calls} | "
          f"réponses invalides={result.invalid_answers} | tokens in/out={result.tokens_in}/{result.tokens_out} | "
          f"latence LLM={result.latency_ms:.0f} ms | coût={result.cost_usd:.6f} $")
    _print_json("ReactReport (sans journal)", report.model_dump(exclude={"journal"}))
    if args.save:
        from datetime import datetime

        from src.config import REACT_RUNS_DIR

        if args.save == "auto":
            REACT_RUNS_DIR.mkdir(parents=True, exist_ok=True)
            args.save = str(REACT_RUNS_DIR / f"react_{datetime.now():%Y%m%d_%H%M%S}.json")
        Path(args.save).write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nRésultat complet (rapport + journal + sorties brutes) : {args.save}")
    print(f"\n=> [{report.statut}] {report.message or ''}")
    return 0 if report.statut not in ("error", "max_tours") else 1


def cmd_train_router(args: argparse.Namespace) -> int:
    from src.agent.ml_router import train_router
    from src.config import ROUTER_MODEL_PATH

    metrics = train_router()
    print("Router TD1 (CountVectorizer + LogisticRegression) — validation croisée 5 folds :")
    for key, value in metrics.items():
        print(f"  {key:<24} {value if not isinstance(value, float) else round(value, 4)}")
    print(f"Modèle sauvegardé : {ROUTER_MODEL_PATH}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    from src.config import EVAL_DATASET_PATH
    from src.evaluation.evaluate import run_evaluation

    run_evaluation(
        args.model or get_default_model(),
        args.prompt or get_default_prompt_version(),
        use_router=args.router,
        self_correct=args.self_correct,
        run_name=args.run_name,
        dataset_path=Path(args.dataset) if args.dataset else EVAL_DATASET_PATH,
        limit=args.limit,
        ids=args.ids.split(",") if args.ids else None,
        sleep_s=args.sleep,
        reasoning_effort=args.reasoning_effort,
        log_to_mlflow=not args.no_mlflow,
    )
    return 0


def cmd_auth_google(args: argparse.Namespace) -> int:
    from src.mcp_servers.google_auth import get_credentials
    from src.config import TOKEN_PATH

    get_credentials(interactive=True)
    print(f"Authentification OK : {TOKEN_PATH}")
    return 0


# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="src.main", description="Agent NLP Plan-and-Execute (Calendar + Gmail via MCP)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("train-router", help="Entraîne le router TD1 (workspace vs out_of_scope)")

    def add_llm_options(p: argparse.ArgumentParser) -> None:
        p.add_argument("--model", choices=AVAILABLE_MODELS, help="modèle Groq (défaut : MODEL du .env)")
        p.add_argument("--prompt", choices=["v1", "v2"], help="version du prompt (défaut : PROMPT_VERSION du .env)")
        p.add_argument("--router", action="store_true", help="active le router TD1 avant le LLM")
        p.add_argument("--self-correct", action="store_true", help="1 retry d'auto-correction si le JSON est invalide")

    run = sub.add_parser("run", help="Planifie et exécute une requête (ou un plan JSON)")
    source = run.add_mutually_exclusive_group(required=True)
    source.add_argument("--query", help="requête en langage naturel")
    source.add_argument("--json-file", help="ActionPlan JSON à exécuter directement (sans LLM)")
    run.add_argument("--mode", choices=["mock", "live"], help="défaut : MODE du .env")
    add_llm_options(run)
    run.add_argument("--no-cache", action="store_true", help="désactive le cache des plans")
    run.add_argument("--today", help="date de référence YYYY-MM-DD (défaut : REFERENCE_DATE du .env)")

    react = sub.add_parser("react", help="Agent ReAct : pensée -> outil -> observation, avec journal des appels")
    react.add_argument("--query", required=True, help="requête en langage naturel")
    react.add_argument("--mode", choices=["mock", "live"], help="défaut : MODE du .env")
    react.add_argument("--model", choices=AVAILABLE_MODELS, help="modèle Groq (défaut : MODEL du .env)")
    react.add_argument("--router", action="store_true", help="active le router TD1 avant le LLM")
    react.add_argument("--max-tours", type=int, default=8, help="nombre maximum de tours (défaut : 8)")
    react.add_argument("--today", help="date de référence YYYY-MM-DD (défaut : REFERENCE_DATE du .env)")
    react.add_argument("--save", nargs="?", const="auto",
                       help="enregistre le résultat complet (rapport + journal) en JSON ; "
                            "sans chemin : data/react_runs/react_<date-heure>.json")

    ev = sub.add_parser("evaluate", help="Évalue le pipeline sur data/eval_dataset.json et logge dans MLflow")
    add_llm_options(ev)
    ev.add_argument("--run-name", help="nom du run MLflow (ex. r1_v1_zeroshot_20b)")
    ev.add_argument("--dataset", help="chemin du jeu d'évaluation")
    ev.add_argument("--limit", type=int, help="n'évalue que les N premiers cas")
    ev.add_argument("--ids", help="liste d'identifiants de cas séparés par des virgules")
    ev.add_argument("--sleep", type=float, default=0.0, help="pause (s) entre deux appels LLM (quotas Groq)")
    ev.add_argument("--reasoning-effort", choices=["low", "medium", "high"], help="effort de raisonnement gpt-oss")
    ev.add_argument("--no-mlflow", action="store_true", help="n'enregistre pas le run dans MLflow")

    sub.add_parser("auth-google", help="Lance l'authentification OAuth Google (mode live) et crée token.json")
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    handlers = {
        "train-router": cmd_train_router,
        "run": cmd_run,
        "react": cmd_react,
        "evaluate": cmd_evaluate,
        "auth-google": cmd_auth_google,
    }
    try:
        return handlers[args.command](args)
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
