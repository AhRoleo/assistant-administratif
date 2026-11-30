"""Serveur MCP Gmail (Option 2) : send_email.

En mock, les mails sont écrits dans data/outbox.json (rien n'est envoyé).
"""

from __future__ import annotations

import base64
import hashlib
import json
from email.mime.text import MIMEText
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from src.config import OUTBOX_PATH, get_mode
from src.schemas.models import SendEmailArgs


class MockGmailBackend:
    def __init__(self, outbox_path: Path = OUTBOX_PATH) -> None:
        self.outbox_path = Path(outbox_path)

    def _read_outbox(self) -> list[dict[str, Any]]:
        if not self.outbox_path.exists():
            return []
        try:
            return json.loads(self.outbox_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return []

    def send_email(self, to: str, subject: str, body: str) -> dict[str, Any]:
        args = SendEmailArgs(to=to, subject=subject, body=body)
        digest = hashlib.sha1(f"{args.to}|{args.subject}|{args.body}".encode()).hexdigest()
        message_id = f"mock-msg-{digest[:12]}"
        outbox = self._read_outbox()
        outbox.append({"message_id": message_id, **args.model_dump()})
        self.outbox_path.parent.mkdir(parents=True, exist_ok=True)
        self.outbox_path.write_text(json.dumps(outbox, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"message_id": message_id, "sent": True}


class LiveGmailBackend:
    def __init__(self) -> None:
        from src.mcp_servers.google_auth import build_service

        self.service = build_service("gmail", "v1")

    def send_email(self, to: str, subject: str, body: str) -> dict[str, Any]:
        args = SendEmailArgs(to=to, subject=subject, body=body)
        message = MIMEText(args.body, "plain", "utf-8")
        message["to"] = args.to
        message["subject"] = args.subject
        raw = base64.urlsafe_b64encode(message.as_bytes()).decode()
        sent = self.service.users().messages().send(userId="me", body={"raw": raw}).execute()
        return {"message_id": sent["id"], "sent": True}


def make_backend(mode: str | None = None) -> MockGmailBackend | LiveGmailBackend:
    return LiveGmailBackend() if (mode or get_mode()) == "live" else MockGmailBackend()


mcp = MCPServer("gmail", log_level="WARNING")
_backend: MockGmailBackend | LiveGmailBackend | None = None


def _get_backend() -> MockGmailBackend | LiveGmailBackend:
    global _backend
    if _backend is None:
        _backend = make_backend()
    return _backend


@mcp.tool()
def send_email(to: str, subject: str, body: str) -> dict[str, Any]:
    """Envoie un e-mail texte. `to` : une adresse (ou plusieurs séparées par des virgules).

    Retourne {message_id, sent}.
    """
    return _get_backend().send_email(to, subject, body)


if __name__ == "__main__":
    mcp.run(transport="stdio")
