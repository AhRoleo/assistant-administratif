"""TD2 : extraction d'entités par regex (e-mails, heures, durées).

Sert de baseline explicite, comparée aux arguments produits par le LLM
(métrique `regex_vs_llm_agreement` dans l'évaluation).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}")

_H = r"(\d{1,2})\s*(?:h|:)\s*(\d{2})?"  # 15h, 15h30, 15:30, 9 h 15
# "de 14h à 15h30" / "entre 14h et 15h" -> heure de début + durée
RANGE_RE = re.compile(rf"\b(?:de|entre)\s+{_H}\s*(?:à|a|et|-)\s*{_H}")
# Durées
MINUTES_RE = re.compile(r"\b(\d{1,3})\s*(?:minutes?|mins?|mn)\b")
HOURS_DURATION_RE = re.compile(
    r"(?:\bde|\bd'|\bpendant|\bdurée(?:\s+de)?|\bpour)\s*(\d{1,2})\s*(?:h|heures?)\s*(\d{2})?(?!\d)"
)
WORD_DURATIONS = [
    (re.compile(r"\bune\s+heure\s+et\s+demie\b"), 90),
    (re.compile(r"\b(?:une\s+)?demi-?\s?heure\b"), 30),
    (re.compile(r"\bun\s+quart\s+d'heure\b"), 15),
    (re.compile(r"\b(?:une|1)\s+heure\b"), 60),
    (re.compile(r"\bdeux\s+heures\b"), 120),
]
# Heures (après masquage des durées)
TIME_RE = re.compile(rf"(?<![\d:]){_H}(?![\d])")
WORD_TIMES = [(re.compile(r"\bmidi\b"), "12:00"), (re.compile(r"\bminuit\b"), "00:00")]


@dataclass
class Entities:
    emails: list[str] = field(default_factory=list)
    times: list[str] = field(default_factory=list)
    durations: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def is_empty(self) -> bool:
        return not (self.emails or self.times or self.durations)


def _fmt(hours: str, minutes: str | None) -> str | None:
    h, m = int(hours), int(minutes or 0)
    if h > 23 or m > 59:
        return None
    return f"{h:02d}:{m:02d}"


def _mask(text: str, start: int, end: int) -> str:
    return text[:start] + " " * (end - start) + text[end:]


def extract_entities(query: str) -> Entities:
    text = query.lower().replace("’", "'")
    ents = Entities()

    # 1. E-mails (puis masqués pour ne pas confondre des chiffres d'adresse avec des heures)
    for m in EMAIL_RE.finditer(text):
        ents.emails.append(m.group(0))
        text = _mask(text, m.start(), m.end())

    found_times: list[tuple[int, str]] = []
    found_durations: list[tuple[int, int]] = []

    # 2. Plages horaires "de 14h à 15h"
    for m in list(RANGE_RE.finditer(text)):
        start, end = _fmt(m.group(1), m.group(2)), _fmt(m.group(3), m.group(4))
        if start and end:
            minutes = (int(end[:2]) * 60 + int(end[3:])) - (int(start[:2]) * 60 + int(start[3:]))
            found_times.append((m.start(), start))
            if minutes > 0:
                found_durations.append((m.start(), minutes))
            text = _mask(text, m.start(), m.end())

    # 3. Durées
    for m in list(MINUTES_RE.finditer(text)):
        found_durations.append((m.start(), int(m.group(1))))
        text = _mask(text, m.start(), m.end())
    for m in list(HOURS_DURATION_RE.finditer(text)):
        hours, minutes = int(m.group(1)), int(m.group(2) or 0)
        # "pour 15h" est plutôt une heure de rendez-vous : on ne garde "pour" que pour les petites valeurs.
        if m.group(0).startswith("pour") and hours > 4:
            continue
        found_durations.append((m.start(), hours * 60 + minutes))
        text = _mask(text, m.start(), m.end())
    for pattern, minutes in WORD_DURATIONS:
        for m in list(pattern.finditer(text)):
            found_durations.append((m.start(), minutes))
            text = _mask(text, m.start(), m.end())

    # 4. Heures restantes
    for m in TIME_RE.finditer(text):
        value = _fmt(m.group(1), m.group(2))
        if value:
            found_times.append((m.start(), value))
    for pattern, value in WORD_TIMES:
        for m in pattern.finditer(text):
            found_times.append((m.start(), value))

    ents.times = [t for _, t in sorted(found_times)]
    ents.durations = [d for _, d in sorted(found_durations)]
    return ents


def plan_entities(plan: Any) -> dict[str, set]:
    """Valeurs présentes dans les arguments d'un ActionPlan (pour la comparaison regex vs LLM)."""
    emails: set[str] = set()
    times: set[str] = set()
    durations: set[int] = set()
    for action in getattr(plan, "actions", []) or []:
        args = action.arguments
        if args.get("to"):
            emails.update(e.strip().lower() for e in str(args["to"]).split(","))
        emails.update(a.lower() for a in args.get("attendees", []) or [])
        if args.get("start_time"):
            times.add(args["start_time"])
        if args.get("duration_minutes"):
            durations.add(int(args["duration_minutes"]))
    return {"emails": emails, "times": times, "durations": durations}


def regex_vs_llm(entities: Entities, plan: Any) -> tuple[int, int]:
    """Retourne (nb d'entités regex retrouvées dans le plan LLM, nb total d'entités regex)."""
    llm = plan_entities(plan)
    checks = (
        [e.lower() in llm["emails"] for e in entities.emails]
        + [t in llm["times"] for t in entities.times[:1]]  # heure de début seulement
        + [d in llm["durations"] for d in entities.durations[:1]]
    )
    return sum(checks), len(checks)
