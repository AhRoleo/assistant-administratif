"""Test d'intégration : vrais serveurs MCP lancés en stdio (mode mock, sans réseau)."""

import asyncio
import json

from src.agent.executor import execute_plan
from src.agent.mcp_client import MCPClient
from tests.conftest import load_example


def test_stdio_servers_route_tools_and_execute_plan(tmp_path):
    outbox = tmp_path / "outbox.json"

    async def scenario():
        async with MCPClient(mode="mock", extra_env={"OUTBOX_PATH": str(outbox)}) as client:
            assert {"check_availability", "create_meeting", "send_email"} <= set(client.tool_names)

            busy = await client.call_tool(
                "check_availability", {"date": "2026-12-01", "start_time": "10:00", "duration_minutes": 30}
            )
            assert busy == {"is_available": False, "conflict_title": "Cours NLP"}

            report = await execute_plan(load_example("demo_plan.json"), client)
            # Le Meet créé occupe désormais le créneau ; reset_mock le libère.
            again = await client.call_tool(
                "check_availability", {"date": "2026-12-02", "start_time": "15:00", "duration_minutes": 45}
            )
            await client.reset_mock()
            after_reset = await client.call_tool(
                "check_availability", {"date": "2026-12-02", "start_time": "15:00", "duration_minutes": 45}
            )
            return report, again, after_reset

    report, again, after_reset = asyncio.run(scenario())
    assert report.overall_status == "success"
    assert report.email_sent and report.meet_link.startswith("https://meet.google.com/mock-")
    assert again["is_available"] is False and again["conflict_title"] == "Démo NLP"
    assert after_reset["is_available"] is True
    sent = json.loads(outbox.read_text(encoding="utf-8"))
    assert sent[0]["to"] == "sarah@esgi.fr" and report.meet_link in sent[0]["body"]


def test_stdio_tool_error_is_reported(tmp_path):
    async def scenario():
        async with MCPClient(mode="mock", extra_env={"OUTBOX_PATH": str(tmp_path / "o.json")}) as client:
            plan = {"intent": "check_availability", "actions": [
                {"step": 1, "tool_name": "check_availability",
                 "arguments": {"date": "2026-12-01", "start_time": "10:00"}},
            ]}
            ok = await execute_plan(plan, client)
            try:
                await client.call_tool("check_availability", {"date": "pas-une-date", "start_time": "10:00"})
            except Exception as exc:  # erreur de validation côté serveur -> ToolCallError
                return ok, type(exc).__name__
            return ok, None

    ok, error_type = asyncio.run(scenario())
    assert ok.overall_status == "conflict"
    assert error_type == "ToolCallError"
