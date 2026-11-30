"""Authentification OAuth Google (mode live uniquement).

Premier lancement : `uv run python -m src.main auth-google` ouvre le navigateur et crée token.json.
Supprimer token.json si les scopes changent.
"""

from __future__ import annotations

import sys
from contextlib import redirect_stdout
from typing import Any

from src.config import CREDENTIALS_PATH, TOKEN_PATH

SCOPES = [
    "https://www.googleapis.com/auth/calendar.events",
    "https://www.googleapis.com/auth/gmail.send",
]


def get_credentials(interactive: bool = True) -> Any:
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow

    creds = None
    if TOKEN_PATH.exists():
        creds = Credentials.from_authorized_user_file(str(TOKEN_PATH), SCOPES)

    if creds and creds.valid:
        return creds

    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())
    else:
        if not interactive:
            raise RuntimeError(
                "token.json absent ou invalide : lance `uv run python -m src.main auth-google`."
            )
        if not CREDENTIALS_PATH.exists():
            raise RuntimeError(
                f"{CREDENTIALS_PATH.name} introuvable : crée un ID client OAuth « Application de bureau » "
                "dans Google Cloud et place le fichier à la racine du projet."
            )
        flow = InstalledAppFlow.from_client_secrets_file(str(CREDENTIALS_PATH), SCOPES)
        # Dans un serveur MCP stdio, stdout porte le protocole : on redirige les print() d'OAuth vers stderr.
        with redirect_stdout(sys.stderr):
            creds = flow.run_local_server(port=0)

    TOKEN_PATH.write_text(creds.to_json(), encoding="utf-8")
    return creds


def build_service(api: str, version: str) -> Any:
    from googleapiclient.discovery import build

    return build(api, version, credentials=get_credentials(), cache_discovery=False)
