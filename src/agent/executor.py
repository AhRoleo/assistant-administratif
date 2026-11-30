"""Executor déterministe : exécute un ActionPlan étape par étape via les outils MCP.

Aucun appel LLM ici : tout est testable avec des plans JSON fixes (`--json-file`).
"""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from src.agent.mcp_client import ToolCaller
from src.schemas.models import MEET_LINK_PLACEHOLDER, ActionPlan, ExecutionReport, StepResult


class MissingMeetLinkError(ValueError):
    pass


def contains_meet_link(value: Any) -> bool:
    if isinstance(value, str):
        return MEET_LINK_PLACEHOLDER in value
    if isinstance(value, list):
        return any(contains_meet_link(v) for v in value)
    if isinstance(value, dict):
        return any(contains_meet_link(v) for v in value.values())
    return False


def substitute_meet_link(value: Any, meet_link: str | None) -> Any:
    """Remplace {{meet_link}} partout dans les arguments (récursif)."""
    if isinstance(value, str):
        if MEET_LINK_PLACEHOLDER not in value:
            return value
        if not meet_link:
            raise MissingMeetLinkError(
                "{{meet_link}} utilisé alors qu'aucune étape create_meeting n'a réussi auparavant"
            )
        return value.replace(MEET_LINK_PLACEHOLDER, meet_link)
    if isinstance(value, list):
        return [substitute_meet_link(v, meet_link) for v in value]
    if isinstance(value, dict):
        return {k: substitute_meet_link(v, meet_link) for k, v in value.items()}
    return value


async def execute_plan(plan: ActionPlan | dict[str, Any], caller: ToolCaller) -> ExecutionReport:
    # 1. Validation Pydantic (un plan venant d'un fichier n'est pas forcément valide)
    if not isinstance(plan, ActionPlan):
        try:
            plan = ActionPlan.model_validate(plan)
        except ValidationError as exc:
            return ExecutionReport(overall_status="error", message=f"ActionPlan invalide : {exc}")

    if plan.intent == "out_of_scope":
        return ExecutionReport(
            overall_status="out_of_scope",
            message="Demande hors du périmètre de l'assistant (Google Agenda / Gmail).",
        )

    # 2. Clarification demandée -> on s'arrête sans rien exécuter
    if plan.clarification_question:
        return ExecutionReport(overall_status="needs_clarification", message=plan.clarification_question)

    if not plan.actions:
        return ExecutionReport(overall_status="error", message="Plan vide sans question de clarification.")

    steps: list[StepResult] = []
    is_available: bool | None = None
    meet_link: str | None = None
    email_sent = False
    failed = False

    # 3. Exécution séquentielle
    for action in plan.actions:
        if failed:
            steps.append(StepResult(
                step=action.step, tool_name=action.tool_name, status="error",
                error="non exécutée : une étape précédente a échoué",
            ))
            continue

        if action.condition == "if_available":
            if is_available is None:
                failed = True
                steps.append(StepResult(
                    step=action.step, tool_name=action.tool_name, status="error",
                    error="condition if_available sans check_availability préalable",
                ))
                continue
            if not is_available:
                steps.append(StepResult(step=action.step, tool_name=action.tool_name, status="skipped_conflict"))
                continue

        # 4. Substitution de {{meet_link}}
        try:
            arguments = substitute_meet_link(action.arguments, meet_link)
        except MissingMeetLinkError as exc:
            failed = True
            steps.append(StepResult(step=action.step, tool_name=action.tool_name, status="error", error=str(exc)))
            continue

        # 5. Appel de l'outil via MCP
        try:
            output = await caller.call_tool(action.tool_name, arguments)
        except Exception as exc:
            failed = True
            steps.append(StepResult(step=action.step, tool_name=action.tool_name, status="error", error=str(exc)))
            continue

        if action.tool_name == "check_availability":
            is_available = bool(output.get("is_available"))
        elif action.tool_name == "create_meeting":
            meet_link = output.get("meet_link") or meet_link
        elif action.tool_name == "send_email":
            email_sent = email_sent or bool(output.get("sent"))

        steps.append(StepResult(step=action.step, tool_name=action.tool_name, status="success", output=output))

    # Statut global : une erreur l'emporte ; sinon un créneau occupé donne "conflict".
    if any(s.status == "error" for s in steps):
        overall, message = "error", next(s.error for s in steps if s.status == "error")
    elif is_available is False:
        conflict = next(
            (s.output.get("conflict_title") for s in steps
             if s.tool_name == "check_availability" and s.output and s.output.get("is_available") is False),
            None,
        )
        overall, message = "conflict", f"Créneau occupé ({conflict})." if conflict else "Créneau occupé."
    else:
        overall, message = "success", None

    return ExecutionReport(
        overall_status=overall, is_available=is_available, meet_link=meet_link,
        email_sent=email_sent, steps=steps, message=message,
    )
