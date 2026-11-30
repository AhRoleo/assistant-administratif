"""Client MCP : lance les 2 serveurs (Calendar + Gmail) en stdio et route chaque appel par nom d'outil."""

from __future__ import annotations

import json
import os
import sys
from contextlib import AsyncExitStack
from typing import Any, Protocol

from src.config import ROOT_DIR, get_mode

SERVER_MODULES = {
    "calendar": "src.mcp_servers.mcp_calendar_server",
    "gmail": "src.mcp_servers.mcp_gmail_server",
}
RESET_TOOL = "reset_calendar_mock"


class ToolCallError(RuntimeError):
    """Erreur renvoyée par un outil MCP (ou outil inconnu)."""


class ToolCaller(Protocol):
    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]: ...


def _parse_tool_result(result: Any) -> dict[str, Any]:
    texts = [c.text for c in result.content if getattr(c, "type", None) == "text"]
    # SDK mcp 2.x : champs snake_case (is_error, structured_content) ; 1.x : camelCase.
    is_error = getattr(result, "is_error", None)
    if is_error is None:
        is_error = getattr(result, "isError", False)
    if is_error:
        raise ToolCallError(" ".join(texts) or "erreur inconnue de l'outil")
    structured = getattr(result, "structured_content", None)
    if structured is None:
        structured = getattr(result, "structuredContent", None)
    if isinstance(structured, dict):
        if set(structured) == {"result"} and isinstance(structured["result"], dict):
            return structured["result"]
        return structured
    for text in texts:
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return payload
    raise ToolCallError(f"réponse d'outil non JSON : {texts!r}")


class MCPClient:
    """Usage : `async with MCPClient(mode="mock") as client: await client.call_tool(...)`."""

    def __init__(self, mode: str | None = None, extra_env: dict[str, str] | None = None) -> None:
        self.mode = mode or get_mode()
        self.extra_env = extra_env or {}
        self._stack: AsyncExitStack | None = None
        self._routes: dict[str, Any] = {}

    async def __aenter__(self) -> "MCPClient":
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        env = {
            **os.environ,
            "MODE": self.mode,
            "PYTHONIOENCODING": "utf-8",
            **self.extra_env,
        }
        self._stack = AsyncExitStack()
        try:
            for module in SERVER_MODULES.values():
                params = StdioServerParameters(
                    command=sys.executable, args=["-m", module], env=env, cwd=str(ROOT_DIR)
                )
                read, write = await self._stack.enter_async_context(stdio_client(params))
                session = await self._stack.enter_async_context(ClientSession(read, write))
                await session.initialize()
                for tool in (await session.list_tools()).tools:
                    self._routes[tool.name] = session
        except BaseException:
            await self._stack.aclose()
            raise
        return self

    async def __aexit__(self, *exc: Any) -> None:
        if self._stack is not None:
            await self._stack.aclose()
        self._routes.clear()

    @property
    def tool_names(self) -> list[str]:
        return sorted(self._routes)

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        session = self._routes.get(name)
        if session is None:
            raise ToolCallError(f"outil inconnu : {name!r} (disponibles : {self.tool_names})")
        result = await session.call_tool(name, arguments)
        return _parse_tool_result(result)

    async def reset_mock(self) -> None:
        """Remet l'agenda mock dans son état initial (utilisé entre deux cas d'évaluation)."""
        if self.mode == "mock" and RESET_TOOL in self._routes:
            await self.call_tool(RESET_TOOL, {})


class LocalToolCaller:
    """Appelle directement les backends mock, sans sous-processus MCP (tests unitaires rapides)."""

    def __init__(self, calendar: Any = None, gmail: Any = None) -> None:
        from src.mcp_servers.mcp_calendar_server import MockCalendarBackend
        from src.mcp_servers.mcp_gmail_server import MockGmailBackend

        self.calendar = calendar or MockCalendarBackend()
        self.gmail = gmail or MockGmailBackend()
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((name, arguments))
        try:
            if name == "check_availability":
                return self.calendar.check_availability(**arguments)
            if name == "create_meeting":
                return self.calendar.create_meeting(**arguments)
            if name == "send_email":
                return self.gmail.send_email(**arguments)
        except Exception as exc:  # même comportement qu'une erreur MCP
            raise ToolCallError(str(exc)) from exc
        raise ToolCallError(f"outil inconnu : {name!r}")
