"""Agent ReAct : pensée -> action (outil MCP) -> observation, jusqu'à "fin" ou la limite de tours."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from pydantic import ValidationError

from src.agent.executor import build_react_report, execute_step
from src.agent.mcp_client import ToolCaller
from src.agent.orchestrator import (
    Orchestrator,
    PlanParseError,
    _format_validation_error,
    compute_cost,
    extract_json,
)
from src.schemas.models import LogEntry, ReactReport, ReactStep

MAX_TOURS = 8
INVALID_ANSWER = "reponse_invalide"


@dataclass
class ReactResult:
    query: str
    model: str
    report: ReactReport
    source: str = "llm"
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    llm_calls: int = 0
    invalid_answers: int = 0
    router_proba_out_of_scope: float | None = None
    raw_outputs: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query, "model": self.model, "report": self.report.model_dump(),
            "source": self.source, "tokens_in": self.tokens_in, "tokens_out": self.tokens_out,
            "latency_ms": self.latency_ms, "cost_usd": self.cost_usd, "llm_calls": self.llm_calls,
            "invalid_answers": self.invalid_answers,
            "router_proba_out_of_scope": self.router_proba_out_of_scope, "raw_outputs": self.raw_outputs,
        }


def parse_step(text: str) -> ReactStep:
    data = extract_json(text)
    if not isinstance(data, dict):
        raise PlanParseError("la réponse doit être un objet JSON")
    try:
        return ReactStep.model_validate(data)
    except ValidationError as exc:
        raise PlanParseError(_format_validation_error(exc)) from exc


def format_observation(entry: LogEntry) -> str:
    if entry.erreur:
        return f"Observation : ERREUR de l'outil {entry.outil} : {entry.erreur}"
    return f"Observation : {json.dumps(entry.resultat, ensure_ascii=False)}"


class ReactAgent:
    def __init__(
        self,
        model: str,
        *,
        use_router: bool = False,
        max_tours: int = MAX_TOURS,
        reference_date: date | None = None,
        reasoning_effort: str | None = None,
        client: Any = None,
        router: Any = None,
        verbose: bool = False,
    ) -> None:
        self.model = model
        self.use_router = use_router
        self.max_tours = max_tours
        self.verbose = verbose
        # Réutilise l'Orchestrator pour l'appel Groq et le router.
        self._llm = Orchestrator(
            model, "react", use_cache=False, reference_date=reference_date,
            reasoning_effort=reasoning_effort, client=client, router=router, verbose=verbose,
        )
        self.reference_date = self._llm.reference_date
        self.system_prompt = self._llm.system_prompt

    async def run(self, query: str, caller: ToolCaller) -> ReactResult:
        if self.use_router:
            decision = self._llm.router.predict(query)
            proba = round(decision.proba_out_of_scope, 4)
            if decision.label == "out_of_scope":
                report = ReactReport(
                    statut="out_of_scope",
                    message="Demande hors du périmètre de l'assistant (Google Agenda / Gmail).",
                )
                return ReactResult(query=query, model=self.model, report=report, source="router",
                                   router_proba_out_of_scope=proba)
        else:
            proba = None

        result = ReactResult(query=query, model=self.model, report=ReactReport(statut="error"),
                             router_proba_out_of_scope=proba)
        messages = [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": query}]
        journal: list[LogEntry] = []
        fin = None
        tour = 0

        while tour < self.max_tours:
            tour += 1
            try:
                text, tok_in, tok_out, latency = self._llm._chat(messages)
            except Exception as exc:
                result.report = build_react_report(journal, None, tour)
                result.report.statut = "error"
                result.report.message = f"appel LLM échoué : {exc}"
                return self._finish(result)
            result.raw_outputs.append(text)
            result.tokens_in += tok_in
            result.tokens_out += tok_out
            result.latency_ms += latency
            result.llm_calls += 1
            messages.append({"role": "assistant", "content": text or "(réponse vide)"})

            # Réponse invalide : l'erreur est renvoyée au LLM
            try:
                step = parse_step(text)
            except PlanParseError as exc:
                result.invalid_answers += 1
                journal.append(LogEntry(tour=tour, outil=INVALID_ANSWER, erreur=str(exc),
                                        tokens=tok_in + tok_out))
                messages.append({"role": "user", "content": (
                    f"Observation : ta réponse est invalide ({exc}). Renvoie un seul objet JSON "
                    'avec "pensee" et soit "action", soit "fin".'
                )})
                self._log(tour, "réponse invalide", str(exc))
                continue

            if step.fin is not None:
                fin = step.fin
                self._log(tour, step.pensee, f"FIN {fin.statut} : {fin.message}")
                break

            entry = await execute_step(tour, step.pensee, step.action, caller, journal, tokens=tok_in + tok_out)
            journal.append(entry)
            observation = format_observation(entry)
            messages.append({"role": "user", "content": observation})
            self._log(tour, step.pensee, f"{entry.outil}({entry.arguments}) -> {observation}")

        result.report = build_react_report(journal, fin, tour)
        return self._finish(result)

    def _finish(self, result: ReactResult) -> ReactResult:
        result.cost_usd = compute_cost(self.model, result.tokens_in, result.tokens_out)
        return result

    def _log(self, tour: int, pensee: str, detail: str) -> None:
        if self.verbose:
            print(f"  [tour {tour}] {pensee}\n           {detail}")
