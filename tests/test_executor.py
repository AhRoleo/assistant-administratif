"""Tests de l'executor sur des plans JSON fixes : aucun LLM, aucun réseau."""

import asyncio
import json

from src.agent.executor import execute_plan
from src.agent.mcp_client import ToolCallError
from tests.conftest import load_example


def run(plan, caller):
    return asyncio.run(execute_plan(plan, caller))


def _check(date, time, duration=30, step=1):
    return {"step": step, "tool_name": "check_availability", "condition": "always",
            "arguments": {"date": date, "start_time": time, "duration_minutes": duration}}


def test_demo_plan_success(caller, outbox):
    report = run(load_example("demo_plan.json"), caller)
    assert report.overall_status == "success"
    assert report.is_available is True
    assert report.meet_link.startswith("https://meet.google.com/mock-")
    assert report.email_sent is True
    assert [s.status for s in report.steps] == ["success"] * 3

    sent = json.loads(outbox.read_text(encoding="utf-8"))
    assert len(sent) == 1
    assert sent[0]["to"] == "sarah@esgi.fr"
    assert report.meet_link in sent[0]["body"]
    assert "{{meet_link}}" not in sent[0]["body"]


def test_demo_plan_is_deterministic(caller, outbox):
    first = run(load_example("demo_plan.json"), caller)
    caller.calendar.reset()
    second = run(load_example("demo_plan.json"), caller)
    assert first.meet_link == second.meet_link


def test_conflict_skips_conditional_steps(caller, outbox):
    report = run(load_example("conflict_plan.json"), caller)
    assert report.overall_status == "conflict"
    assert report.is_available is False
    assert report.meet_link is None
    assert report.email_sent is False
    assert [s.status for s in report.steps] == ["success", "skipped_conflict", "skipped_conflict"]
    assert "Réunion projet annuel" in report.message
    assert not outbox.exists()
    assert [name for name, _ in caller.calls] == ["check_availability"]


def test_check_only_free_and_busy(caller):
    free = run({"intent": "check_availability", "actions": [_check("2026-12-01", "16:00")]}, caller)
    assert free.overall_status == "success" and free.is_available is True

    busy = run({"intent": "check_availability", "actions": [_check("2026-12-01", "10:00")]}, caller)
    assert busy.overall_status == "conflict" and busy.is_available is False
    assert busy.steps[0].output["conflict_title"] == "Cours NLP"


def test_adjacent_slot_is_free(caller):
    # Point alternance 14:00-15:00 : un créneau qui commence à 15:00 ne chevauche pas.
    report = run({"intent": "check_availability", "actions": [_check("2026-12-01", "15:00", 60)]}, caller)
    assert report.is_available is True
    # ... mais un créneau 13:30-14:30 chevauche.
    report = run({"intent": "check_availability", "actions": [_check("2026-12-01", "13:30", 60)]}, caller)
    assert report.is_available is False


def test_created_meeting_blocks_the_slot(caller):
    plan = {"intent": "create_meeting", "actions": [
        {"step": 1, "tool_name": "create_meeting",
         "arguments": {"title": "Test", "date": "2026-12-03", "start_time": "14:00", "duration_minutes": 60}},
        _check("2026-12-03", "14:30", step=2),
    ]}
    report = run(plan, caller)
    assert report.overall_status == "conflict"
    assert report.steps[1].output["conflict_title"] == "Test"


def test_needs_clarification_stops_execution(caller):
    report = run(load_example("clarification_plan.json"), caller)
    assert report.overall_status == "needs_clarification"
    assert report.message == "Quelle est l'adresse e-mail de Marie ?"
    assert report.steps == []
    assert caller.calls == []


def test_out_of_scope(caller):
    report = run({"reasoning": "météo", "intent": "out_of_scope", "actions": []}, caller)
    assert report.overall_status == "out_of_scope"
    assert caller.calls == []


def test_invalid_plan_gives_error_report(caller):
    report = run(load_example("invalid_plan.json"), caller)
    assert report.overall_status == "error"
    assert "ActionPlan invalide" in report.message
    assert caller.calls == []


def test_meet_link_without_meeting_is_an_error(caller, outbox):
    plan = {"intent": "send_email", "actions": [
        {"step": 1, "tool_name": "send_email",
         "arguments": {"to": "a@esgi.fr", "subject": "Lien", "body": "Voici : {{meet_link}}"}},
    ]}
    report = run(plan, caller)
    assert report.overall_status == "error"
    assert "meet_link" in report.steps[0].error
    assert not outbox.exists()


def test_meet_link_after_skipped_meeting_is_an_error(caller):
    # Mail en "always" alors que la création a été sautée (conflit) -> erreur explicite.
    plan = load_example("conflict_plan.json")
    plan["actions"][2]["condition"] = "always"
    report = run(plan, caller)
    assert report.overall_status == "error"
    assert [s.status for s in report.steps] == ["success", "skipped_conflict", "error"]


def test_if_available_without_check_is_an_error(caller):
    plan = {"intent": "create_meeting", "actions": [
        {"step": 1, "tool_name": "create_meeting", "condition": "if_available",
         "arguments": {"title": "X", "date": "2026-12-03", "start_time": "14:00"}},
    ]}
    report = run(plan, caller)
    assert report.overall_status == "error"
    assert "if_available" in report.steps[0].error


def test_tool_error_marks_following_steps(caller):
    class FailingCaller:
        async def call_tool(self, name, arguments):
            raise ToolCallError("API indisponible")

    plan = load_example("demo_plan.json")
    report = run(plan, FailingCaller())
    assert report.overall_status == "error"
    assert [s.status for s in report.steps] == ["error", "error", "error"]
    assert report.steps[0].error == "API indisponible"


def test_empty_plan_without_question_is_an_error(caller):
    report = run({"intent": "create_meeting", "actions": []}, caller)
    assert report.overall_status == "error"
