import json
from pathlib import Path

import pytest

from src.agent.mcp_client import LocalToolCaller
from src.mcp_servers.mcp_calendar_server import MockCalendarBackend
from src.mcp_servers.mcp_gmail_server import MockGmailBackend

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"


@pytest.fixture
def outbox(tmp_path: Path) -> Path:
    return tmp_path / "outbox.json"


@pytest.fixture
def caller(outbox: Path) -> LocalToolCaller:
    return LocalToolCaller(calendar=MockCalendarBackend(), gmail=MockGmailBackend(outbox))


def load_example(name: str) -> dict:
    return json.loads((EXAMPLES / name).read_text(encoding="utf-8"))
