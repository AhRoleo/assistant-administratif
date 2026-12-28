"""Agent ReAct testé avec un faux LLM scripté et l'agenda mock (aucun appel réseau)."""

import asyncio
import json
from datetime import date

import openai
import pytest

from src.agent.executor import build_react_report, execute_step
from src.agent.mcp_client import LocalToolCaller
from src.agent.orchestrator import unwrap_tool_call
from src.agent.react_agent import INVALID_ANSWER, ReactAgent
from src.schemas.models import ReactAction, ReactFin, ReactStep
from tests.test_orchestrator import FakeLLM, FakeRouter

TODAY = date(2026, 11, 30)
FRIDAY = "2026-12-04"  # mock : occupé de 12:30 à 14:00


def J(data: dict) -> str:
    return json.dumps(data, ensure_ascii=False)


def act(pensee: str, outil: str, **arguments) -> str:
    return J({"pensee": pensee, "action": {"outil": outil, "arguments": arguments}})


def fin(statut: str, message: str = "ok") -> str:
    return J({"pensee": "fin", "fin": {"statut": statut, "message": message}})


def run_agent(llm, caller=None, **kw):
    agent = ReactAgent("openai/gpt-oss-20b", reference_date=TODAY, client=llm, **kw)
    caller = caller or LocalToolCaller()
    return asyncio.run(agent.run("demande de test", caller)), caller


LINA_SCRIPT = [
    act("Je vérifie 13h30.", "check_availability", date=FRIDAY, start_time="13:30"),
    act("Occupé, j'essaie 14h.", "check_availability", date=FRIDAY, start_time="14:00"),
    act("Libre, je crée le Meet.", "create_meeting", title="Point stage", date=FRIDAY, start_time="14:00",
        attendees=["lina@esgi.fr"], send_updates="none"),
    act("J'envoie le lien.", "send_email", to="lina@esgi.fr", subject="Lien", body="Lien : {{meet_link}}"),
    fin("success", "Meet créé à 14h, lien envoyé."),
]


def test_step_requires_exactly_one_of_action_or_fin():
    ReactStep.model_validate(json.loads(LINA_SCRIPT[0]))
    ReactStep.model_validate(json.loads(fin("success")))
    with pytest.raises(ValueError):
        ReactStep.model_validate({"pensee": "rien"})
    with pytest.raises(ValueError):
        ReactStep.model_validate({**json.loads(LINA_SCRIPT[0]), "fin": {"statut": "success", "message": "m"}})


def test_action_arguments_are_validated_and_normalised():
    action = ReactAction.model_validate({"outil": "check_availability",
                                         "arguments": {"date": FRIDAY, "start_time": "9:30"}})
    assert action.arguments == {"date": FRIDAY, "start_time": "09:30", "duration_minutes": 30}
    with pytest.raises(ValueError):
        ReactAction.model_validate({"outil": "check_availability", "arguments": {"date": "04/12", "start_time": "10:00"}})


def test_busy_slot_then_next_free_slot_success():
    result, caller = run_agent(FakeLLM(*LINA_SCRIPT))
    report = result.report
    assert report.statut == "success" and report.nb_tours == 5
    assert [e.outil for e in report.journal] == [
        "check_availability", "check_availability", "create_meeting", "send_email"]
    assert report.journal[0].resultat["is_available"] is False
    assert report.is_available is True and report.meet_link and report.emails_envoyes == 1
    assert caller.calls[-1][1]["body"] == f"Lien : {report.meet_link}"
    assert result.llm_calls == 5 and result.invalid_answers == 0
    assert (result.tokens_in, result.tokens_out) == (5000, 1000)


def test_observation_is_sent_back_to_llm():
    llm = FakeLLM(*LINA_SCRIPT)
    run_agent(llm)
    messages = llm.requests[-1]["messages"]
    observations = [m["content"] for m in messages if m["role"] == "user"][1:]
    assert observations[0].startswith("Observation : ") and "Déjeuner équipe" in observations[0]
    assert len(observations) == 4


def test_invalid_answer_is_logged_and_corrected():
    llm = FakeLLM("pas du JSON", fin("out_of_scope", "hors sujet"))
    result, _ = run_agent(llm)
    assert result.report.statut == "out_of_scope" and result.invalid_answers == 1
    assert result.report.journal[0].outil == INVALID_ANSWER
    assert "ta réponse est invalide" in llm.requests[-1]["messages"][-2]["content"]


def test_max_tours_when_llm_never_finishes():
    loop = [act("encore", "check_availability", date=FRIDAY, start_time="10:00")] * 3
    result, _ = run_agent(FakeLLM(*loop), max_tours=3)
    assert result.report.statut == "max_tours" and result.report.nb_tours == 3
    assert len(result.report.journal) == 3


def test_router_out_of_scope_skips_llm():
    llm = FakeLLM()
    result, _ = run_agent(llm, use_router=True, router=FakeRouter("out_of_scope"))
    assert result.report.statut == "out_of_scope" and result.source == "router"
    assert result.llm_calls == 0 and llm.requests == []


def test_tool_error_becomes_observation_not_crash():
    script = [act("J'envoie.", "send_email", to="lina@esgi.fr", subject="Lien", body="{{meet_link}}"),
              fin("error", "pas de lien")]
    llm = FakeLLM(*script)
    result, caller = run_agent(llm)
    entry = result.report.journal[0]
    assert entry.erreur and "meet_link" in entry.erreur and entry.resultat is None
    assert caller.calls == []
    assert result.report.emails_envoyes == 0 and result.report.statut == "error"
    assert "ERREUR" in llm.requests[-1]["messages"][-2]["content"]


def test_report_counts_duplicate_emails_from_journal():
    # Scénario à risque du README : 2 mails, le LLM annonce "success"
    script = [act("Je préviens Lina.", "send_email", to="lina@esgi.fr", subject="Décalé", body="Plus tard"),
              act("J'envoie encore.", "send_email", to="lina@esgi.fr", subject="Lien", body="Voici"),
              fin("success")]
    result, _ = run_agent(FakeLLM(*script))
    assert result.report.statut == "success"
    assert result.report.emails_envoyes == 2


def test_execute_step_and_report_without_fin():
    caller = LocalToolCaller()
    action = ReactAction.model_validate({"outil": "check_availability",
                                         "arguments": {"date": FRIDAY, "start_time": "14:00"}})
    entry = asyncio.run(execute_step(1, "test", action, caller, []))
    assert entry.resultat == {"is_available": True, "conflict_title": None} and entry.duree_ms >= 0
    assert build_react_report([entry], None, 8).statut == "max_tours"
    assert build_react_report([entry], ReactFin(statut="success", message="ok"), 2).is_available is True


def test_unwrap_tool_call():
    inner = {"pensee": "p", "fin": {"statut": "success", "message": "m"}}
    assert json.loads(unwrap_tool_call(J({"name": "commentary", "arguments": inner}))) == inner
    rebuilt = json.loads(unwrap_tool_call(J({"name": "check_availability",
                                             "arguments": {"date": FRIDAY, "start_time": "14:00"}})))
    assert rebuilt["action"]["outil"] == "check_availability"
    ReactStep.model_validate(rebuilt)
    assert unwrap_tool_call("pas du json") == "pas du json"


def test_chat_recovers_from_tool_use_failed():
    failed = J({"name": "check_availability", "arguments": {"date": FRIDAY, "start_time": "13:30"}})

    class ToolUseFailingLLM(FakeLLM):
        def _create(self, **kwargs):
            if not self.requests:
                self.requests.append(kwargs)
                exc = openai.BadRequestError.__new__(openai.BadRequestError)
                Exception.__init__(exc, "Error code: 400 - Tool choice is none, but model called a tool")
                exc.code = "tool_use_failed"
                exc.body = {"message": "Tool choice is none, but model called a tool",
                            "code": "tool_use_failed", "failed_generation": failed}
                raise exc
            return super()._create(**kwargs)

    result, _ = run_agent(ToolUseFailingLLM(fin("conflict", "occupé")))
    assert result.invalid_answers == 0
    assert result.report.journal[0].outil == "check_availability"
    assert result.report.statut == "conflict" and result.report.is_available is False
