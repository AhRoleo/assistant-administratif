"""Schémas Pydantic : ActionPlan (sortie du LLM, TD5) et ExecutionReport (sortie de l'executor)."""

from __future__ import annotations

import re
from datetime import date as date_cls
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator, model_validator

Intent = Literal["check_availability", "create_meeting", "send_email", "meeting_and_email", "out_of_scope"]
ToolName = Literal["check_availability", "create_meeting", "send_email"]
Condition = Literal["always", "if_available"]

MEET_LINK_PLACEHOLDER = "{{meet_link}}"

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}$")
_TIME_RE = re.compile(r"^(\d{1,2}):(\d{2})$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


# ---------------------------------------------------------------------------
# Validateurs réutilisables
# ---------------------------------------------------------------------------
def validate_iso_date(value: str) -> str:
    value = str(value).strip()
    if not _DATE_RE.match(value):
        raise ValueError(f"date {value!r} invalide : format attendu YYYY-MM-DD")
    date_cls.fromisoformat(value)  # lève si la date n'existe pas (ex. 2026-02-30)
    return value


def validate_hhmm(value: str) -> str:
    value = str(value).strip()
    match = _TIME_RE.match(value)
    if not match:
        raise ValueError(f"heure {value!r} invalide : format attendu HH:MM")
    hours, minutes = int(match.group(1)), int(match.group(2))
    if hours > 23 or minutes > 59:
        raise ValueError(f"heure {value!r} hors limites")
    return f"{hours:02d}:{minutes:02d}"  # normalise "9:00" -> "09:00"


def validate_email(value: str) -> str:
    value = str(value).strip()
    if not _EMAIL_RE.match(value):
        raise ValueError(f"adresse e-mail invalide : {value!r}")
    return value.lower()


# ---------------------------------------------------------------------------
# Arguments des outils MCP (validation des `arguments` de chaque Action)
# ---------------------------------------------------------------------------
IsoDate = Annotated[str, AfterValidator(validate_iso_date)]
HHMM = Annotated[str, AfterValidator(validate_hhmm)]
Duration = Annotated[int, Field(gt=0, le=24 * 60)]


class _ToolArgs(BaseModel):
    # On ignore les champs en trop plutôt que d'échouer : le LLM ajoute parfois des clés inutiles.
    model_config = ConfigDict(extra="ignore")


class CheckAvailabilityArgs(_ToolArgs):
    date: IsoDate
    start_time: HHMM
    duration_minutes: Duration = 30


class CreateMeetingArgs(_ToolArgs):
    title: str = Field(default="Réunion", min_length=1)
    date: IsoDate
    start_time: HHMM
    duration_minutes: Duration = 30
    attendees: list[str] = Field(default_factory=list)
    description: str = ""
    send_updates: Literal["all", "none"] = "all"

    @field_validator("attendees", mode="before")
    @classmethod
    def _attendees_to_list(cls, value: Any) -> Any:
        if value is None:
            return []
        if isinstance(value, str):
            return [v for v in re.split(r"[,;]\s*", value) if v.strip()]
        return value

    @field_validator("attendees")
    @classmethod
    def _check_attendees(cls, value: list[str]) -> list[str]:
        return [validate_email(v) for v in value]

    @field_validator("description", mode="before")
    @classmethod
    def _none_description(cls, value: Any) -> Any:
        return "" if value is None else value


class SendEmailArgs(_ToolArgs):
    to: str
    subject: str = Field(min_length=1)
    body: str = Field(min_length=1)

    @field_validator("to", mode="before")
    @classmethod
    def _to_string(cls, value: Any) -> Any:
        if isinstance(value, list):
            return ", ".join(str(v) for v in value)
        return value

    @field_validator("to")
    @classmethod
    def _check_to(cls, value: str) -> str:
        addresses = [v for v in re.split(r"[,;]\s*", value) if v.strip()]
        if not addresses:
            raise ValueError("destinataire manquant")
        return ", ".join(validate_email(v) for v in addresses)


TOOL_ARGS_MODELS: dict[str, type[_ToolArgs]] = {
    "check_availability": CheckAvailabilityArgs,
    "create_meeting": CreateMeetingArgs,
    "send_email": SendEmailArgs,
}


# ---------------------------------------------------------------------------
# Plan produit par le LLM
# ---------------------------------------------------------------------------
class Action(BaseModel):
    step: int
    tool_name: ToolName
    condition: Condition = "always"
    arguments: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_arguments(self) -> "Action":
        args_model = TOOL_ARGS_MODELS[self.tool_name]
        self.arguments = args_model.model_validate(self.arguments).model_dump()
        return self


class ActionPlan(BaseModel):
    reasoning: str = ""
    intent: Intent
    actions: list[Action] = Field(default_factory=list)
    clarification_question: str | None = None

    @field_validator("clarification_question", mode="before")
    @classmethod
    def _empty_question_is_none(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @model_validator(mode="after")
    def _check_steps(self) -> "ActionPlan":
        steps = [a.step for a in self.actions]
        if steps != list(range(1, len(steps) + 1)):
            raise ValueError(f"les steps doivent être consécutifs à partir de 1, reçu {steps}")
        return self

    def tool_sequence(self) -> list[str]:
        return [a.tool_name for a in self.actions]


# ---------------------------------------------------------------------------
# Rapport d'exécution
# ---------------------------------------------------------------------------
class StepResult(BaseModel):
    step: int
    tool_name: str
    status: Literal["success", "skipped_conflict", "error"]
    output: dict[str, Any] | None = None
    error: str | None = None


class ExecutionReport(BaseModel):
    overall_status: Literal["success", "conflict", "needs_clarification", "out_of_scope", "error"]
    is_available: bool | None = None
    meet_link: str | None = None
    email_sent: bool = False
    steps: list[StepResult] = Field(default_factory=list)
    # Ajout par rapport à la spec : question de clarification / message d'erreur lisible.
    message: str | None = None


# ---------------------------------------------------------------------------
# Agent ReAct
# ---------------------------------------------------------------------------
FinalStatus = Literal["success", "conflict", "needs_clarification", "out_of_scope", "error"]


class ReactAction(BaseModel):
    outil: ToolName
    arguments: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_arguments(self) -> "ReactAction":
        args_model = TOOL_ARGS_MODELS[self.outil]
        self.arguments = args_model.model_validate(self.arguments).model_dump()
        return self


class ReactFin(BaseModel):
    statut: FinalStatus
    message: str = Field(min_length=1)


class ReactStep(BaseModel):
    pensee: str = ""
    action: ReactAction | None = None
    fin: ReactFin | None = None

    @model_validator(mode="after")
    def _action_xor_fin(self) -> "ReactStep":
        if (self.action is None) == (self.fin is None):
            raise ValueError("la réponse doit contenir soit 'action', soit 'fin' (exactement un des deux)")
        return self


class LogEntry(BaseModel):
    tour: int
    pensee: str = ""
    outil: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    resultat: dict[str, Any] | None = None
    erreur: str | None = None
    duree_ms: int = 0
    tokens: int = 0


class ReactReport(BaseModel):
    statut: Literal["success", "conflict", "needs_clarification", "out_of_scope", "error", "max_tours"]
    message: str | None = None
    nb_tours: int = 0
    journal: list[LogEntry] = Field(default_factory=list)
    is_available: bool | None = None
    meet_link: str | None = None
    email_sent: bool = False
    emails_envoyes: int = 0
