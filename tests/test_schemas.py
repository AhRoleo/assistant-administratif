import pytest
from pydantic import ValidationError

from src.schemas.models import ActionPlan
from tests.conftest import load_example


def _plan(actions, intent="create_meeting", **kw):
    return {"reasoning": "", "intent": intent, "actions": actions, **kw}


def test_demo_plan_is_valid():
    plan = ActionPlan.model_validate(load_example("demo_plan.json"))
    assert plan.tool_sequence() == ["check_availability", "create_meeting", "send_email"]
    assert plan.actions[1].arguments["send_updates"] == "none"


def test_invalid_plan_is_rejected():
    with pytest.raises(ValidationError):
        ActionPlan.model_validate(load_example("invalid_plan.json"))


def test_time_is_normalized_and_defaults_applied():
    plan = ActionPlan.model_validate(_plan([
        {"step": 1, "tool_name": "check_availability", "arguments": {"date": "2026-12-01", "start_time": "9:05"}},
    ], intent="check_availability"))
    args = plan.actions[0].arguments
    assert args["start_time"] == "09:05"
    assert args["duration_minutes"] == 30
    assert plan.actions[0].condition == "always"


@pytest.mark.parametrize("args", [
    {"date": "2026-13-01", "start_time": "10:00"},     # mois inexistant
    {"date": "01/12/2026", "start_time": "10:00"},     # pas ISO
    {"date": "2026-12-01", "start_time": "10h"},       # pas HH:MM
    {"date": "2026-12-01", "start_time": "25:00"},     # hors limites
    {"date": "2026-12-01", "start_time": "10:00", "duration_minutes": 0},
])
def test_bad_check_arguments(args):
    with pytest.raises(ValidationError):
        ActionPlan.model_validate(_plan([{"step": 1, "tool_name": "check_availability", "arguments": args}]))


def test_bad_email_rejected():
    with pytest.raises(ValidationError):
        ActionPlan.model_validate(_plan([
            {"step": 1, "tool_name": "send_email", "arguments": {"to": "paul", "subject": "x", "body": "y"}},
        ], intent="send_email"))


def test_email_list_is_joined_and_lowercased():
    plan = ActionPlan.model_validate(_plan([
        {"step": 1, "tool_name": "send_email",
         "arguments": {"to": ["A@esgi.fr", "b@esgi.fr"], "subject": "x", "body": "y"}},
    ], intent="send_email"))
    assert plan.actions[0].arguments["to"] == "a@esgi.fr, b@esgi.fr"


def test_steps_must_be_consecutive():
    action = {"tool_name": "check_availability", "arguments": {"date": "2026-12-01", "start_time": "10:00"}}
    with pytest.raises(ValidationError):
        ActionPlan.model_validate(_plan([{"step": 1, **action}, {"step": 3, **action}]))
    with pytest.raises(ValidationError):
        ActionPlan.model_validate(_plan([{"step": 0, **action}]))


def test_unknown_tool_and_intent_rejected():
    with pytest.raises(ValidationError):
        ActionPlan.model_validate(_plan([{"step": 1, "tool_name": "delete_event", "arguments": {}}]))
    with pytest.raises(ValidationError):
        ActionPlan.model_validate(_plan([], intent="book_flight"))


def test_empty_clarification_becomes_none():
    plan = ActionPlan.model_validate(_plan([], intent="out_of_scope", clarification_question=""))
    assert plan.clarification_question is None
