"""Serveur MCP Google Calendar (Option 1) : check_availability, create_meeting.

Lancement (normalement fait par mcp_client) : `python -m src.mcp_servers.mcp_calendar_server`
Mode choisi par la variable d'environnement MODE (mock | live).
"""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from src.config import MOCK_CALENDAR_PATH, TIMEZONE, TZ, get_mode
from src.schemas.models import CheckAvailabilityArgs, CreateMeetingArgs


def _interval(date: str, start_time: str, duration_minutes: int) -> tuple[datetime, datetime]:
    start = datetime.fromisoformat(f"{date}T{start_time}").replace(tzinfo=TZ)
    return start, start + timedelta(minutes=duration_minutes)


# ---------------------------------------------------------------------------
# Backend mock : agenda en mémoire chargé depuis data/mock_calendar.json
# ---------------------------------------------------------------------------
class MockCalendarBackend:
    def __init__(self, path: Path = MOCK_CALENDAR_PATH) -> None:
        self.path = Path(path)
        self.reset()

    def reset(self) -> dict[str, Any]:
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.events: list[dict[str, Any]] = list(data["events"])
        self._created = 0
        return {"reset": True, "events": len(self.events)}

    def check_availability(self, date: str, start_time: str, duration_minutes: int = 30) -> dict[str, Any]:
        args = CheckAvailabilityArgs(date=date, start_time=start_time, duration_minutes=duration_minutes)
        start, end = _interval(args.date, args.start_time, args.duration_minutes)
        for event in sorted(self.events, key=lambda e: (e["date"], e["start_time"])):
            ev_start = datetime.fromisoformat(f"{event['date']}T{event['start_time']}").replace(tzinfo=TZ)
            ev_end = datetime.fromisoformat(f"{event['date']}T{event['end_time']}").replace(tzinfo=TZ)
            if start < ev_end and end > ev_start:
                return {"is_available": False, "conflict_title": event["title"]}
        return {"is_available": True, "conflict_title": None}

    def create_meeting(
        self,
        title: str,
        date: str,
        start_time: str,
        duration_minutes: int = 30,
        attendees: list[str] | None = None,
        description: str = "",
        send_updates: str = "all",
    ) -> dict[str, Any]:
        args = CreateMeetingArgs(
            title=title, date=date, start_time=start_time, duration_minutes=duration_minutes,
            attendees=attendees or [], description=description, send_updates=send_updates,
        )
        _, end = _interval(args.date, args.start_time, args.duration_minutes)
        self._created += 1
        event_id = f"mock-evt-{self._created:03d}"
        # Lien déterministe (même entrée -> même lien) pour garder le mock reproductible.
        digest = hashlib.sha1(f"{args.title}|{args.date}|{args.start_time}".encode()).hexdigest()
        meet_link = f"https://meet.google.com/mock-{digest[:3]}-{digest[3:7]}-{digest[7:10]}"
        self.events.append({
            "id": event_id, "title": args.title, "date": args.date,
            "start_time": args.start_time, "end_time": end.strftime("%H:%M"),
            "attendees": args.attendees, "description": args.description, "meet_link": meet_link,
        })
        return {"event_id": event_id, "meet_link": meet_link}


# ---------------------------------------------------------------------------
# Backend live : Google Calendar API
# ---------------------------------------------------------------------------
class LiveCalendarBackend:
    def __init__(self) -> None:
        from src.mcp_servers.google_auth import build_service

        self.service = build_service("calendar", "v3")

    def reset(self) -> dict[str, Any]:
        return {"reset": False, "reason": "mode live : rien à réinitialiser"}

    def check_availability(self, date: str, start_time: str, duration_minutes: int = 30) -> dict[str, Any]:
        args = CheckAvailabilityArgs(date=date, start_time=start_time, duration_minutes=duration_minutes)
        start, end = _interval(args.date, args.start_time, args.duration_minutes)
        response = self.service.events().list(
            calendarId="primary", timeMin=start.isoformat(), timeMax=end.isoformat(),
            singleEvents=True, orderBy="startTime", timeZone=TIMEZONE,
        ).execute()
        for event in response.get("items", []):
            if event.get("transparency") == "transparent" or "dateTime" not in event.get("start", {}):
                continue  # événements "disponible" ou journée entière : ne bloquent pas le créneau
            return {"is_available": False, "conflict_title": event.get("summary", "(sans titre)")}
        return {"is_available": True, "conflict_title": None}

    def create_meeting(
        self,
        title: str,
        date: str,
        start_time: str,
        duration_minutes: int = 30,
        attendees: list[str] | None = None,
        description: str = "",
        send_updates: str = "all",
    ) -> dict[str, Any]:
        args = CreateMeetingArgs(
            title=title, date=date, start_time=start_time, duration_minutes=duration_minutes,
            attendees=attendees or [], description=description, send_updates=send_updates,
        )
        start, end = _interval(args.date, args.start_time, args.duration_minutes)
        body = {
            "summary": args.title,
            "description": args.description,
            "start": {"dateTime": start.isoformat(), "timeZone": TIMEZONE},
            "end": {"dateTime": end.isoformat(), "timeZone": TIMEZONE},
            "attendees": [{"email": a} for a in args.attendees],
            "conferenceData": {
                "createRequest": {
                    "requestId": uuid.uuid4().hex,
                    "conferenceSolutionKey": {"type": "hangoutsMeet"},
                }
            },
        }
        event = self.service.events().insert(
            calendarId="primary", body=body, conferenceDataVersion=1, sendUpdates=args.send_updates,
        ).execute()
        meet_link = event.get("hangoutLink")
        if not meet_link:
            for entry in event.get("conferenceData", {}).get("entryPoints", []):
                if entry.get("entryPointType") == "video":
                    meet_link = entry.get("uri")
                    break
        return {"event_id": event["id"], "meet_link": meet_link}


def make_backend(mode: str | None = None) -> MockCalendarBackend | LiveCalendarBackend:
    return LiveCalendarBackend() if (mode or get_mode()) == "live" else MockCalendarBackend()


# ---------------------------------------------------------------------------
# Serveur MCP
# ---------------------------------------------------------------------------
mcp = MCPServer("google-calendar", log_level="WARNING")
_backend: MockCalendarBackend | LiveCalendarBackend | None = None


def _get_backend() -> MockCalendarBackend | LiveCalendarBackend:
    global _backend
    if _backend is None:
        _backend = make_backend()
    return _backend


@mcp.tool()
def check_availability(date: str, start_time: str, duration_minutes: int = 30) -> dict[str, Any]:
    """Vérifie si le créneau [date start_time, +duration_minutes] est libre (Europe/Paris).

    date: YYYY-MM-DD ; start_time: HH:MM. Retourne {is_available, conflict_title}.
    """
    return _get_backend().check_availability(date, start_time, duration_minutes)


@mcp.tool()
def create_meeting(
    title: str,
    date: str,
    start_time: str,
    duration_minutes: int = 30,
    attendees: list[str] | None = None,
    description: str = "",
    send_updates: str = "all",
) -> dict[str, Any]:
    """Crée un événement avec un lien Google Meet. send_updates: "all" (invitations) ou "none".

    Retourne {event_id, meet_link}.
    """
    return _get_backend().create_meeting(
        title, date, start_time, duration_minutes, attendees, description, send_updates
    )


@mcp.tool()
def reset_calendar_mock() -> dict[str, Any]:
    """Outil interne (évaluation) : recharge l'agenda mock depuis le fichier JSON."""
    return _get_backend().reset()


if __name__ == "__main__":
    mcp.run(transport="stdio")
