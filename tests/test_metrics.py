import json
from pathlib import Path

from src.evaluation.metrics import (
    EmailSimilarity,
    check_args,
    check_execution,
    check_tools,
    expected_execution,
    regex_entity_scores,
)
from src.schemas.models import ActionPlan, ExecutionReport
from tests.conftest import load_example

DATASET = json.loads((Path(__file__).resolve().parent.parent / "data" / "eval_dataset.json").read_text(encoding="utf-8"))
CASES = {c["id"]: c for c in DATASET["cases"]}


def test_dataset_is_consistent():
    assert 30 <= len(CASES) <= 40
    for case in CASES.values():
        assert set(case["expected_args"]) <= set(case["expected_tools"]), case["id"]
        if case["expected_status"] in {"needs_clarification", "out_of_scope"}:
            assert case["expected_tools"] == [], case["id"]
    categories = {c["category"] for c in CASES.values()}
    assert {"creneau_libre", "creneau_occupe", "creation_directe", "chainage_bloque", "chainage_reussi",
            "requete_incomplete", "hors_sujet", "mail_seul", "meet_et_mail"} <= categories


def test_expected_statuses_match_mock_calendar(caller):
    """Le plan "parfait" de chaque cas, exécuté sur l'agenda mock, doit donner le statut annoté."""
    import asyncio

    from src.agent.executor import execute_plan

    for case in CASES.values():
        if not case["expected_tools"]:
            continue
        caller.calendar.reset()
        actions, conditional = [], False
        for step, tool in enumerate(case["expected_tools"], 1):
            args = dict(case["expected_args"].get(tool, {}))
            if tool == "create_meeting":
                args.setdefault("title", "Test")
                args.setdefault("date", case["expected_args"].get("check_availability", {}).get("date"))
                args.setdefault("start_time", case["expected_args"].get("check_availability", {}).get("start_time"))
            if tool == "send_email":
                args.update(subject="Test", body="Lien : {{meet_link}}" if "create_meeting" in case["expected_tools"] else "Bonjour")
            actions.append({"step": step, "tool_name": tool,
                            "condition": "if_available" if conditional else "always", "arguments": args})
            conditional = conditional or tool == "check_availability"
        report = asyncio.run(execute_plan({"intent": case["expected_intent"], "actions": actions}, caller))
        assert check_execution(case, report) == (True, True), (case["id"], report.overall_status)


def test_demo_plan_scores_perfectly():
    case = CASES["chain_01"]
    plan = ActionPlan.model_validate(load_example("demo_plan.json"))
    assert check_tools(case, plan)
    assert check_args(case, plan) == (True, 8, 8)
    scores = regex_entity_scores(case, plan)
    assert scores["agreement"] == (3, 3)
    assert scores["llm_correct"] == scores["n_fields"] == 3


def test_args_partial_match():
    case = CASES["chain_01"]
    data = load_example("demo_plan.json")
    data["actions"][0]["arguments"]["start_time"] = "16:00"
    assert check_args(case, ActionPlan.model_validate(data)) == (False, 7, 8)


def test_expected_execution_derivation():
    assert expected_execution(CASES["blocked_03"]) == {
        "overall_status": "conflict", "is_available": False, "meet_link": False, "email_sent": False}
    assert expected_execution(CASES["mail_01"])["email_sent"] is True
    assert expected_execution(CASES["oos_01"])["is_available"] is None


def test_check_execution_detects_wrong_status():
    report = ExecutionReport(overall_status="success", is_available=True)
    assert check_execution(CASES["busy_01"], report) == (False, False)


def test_tfidf_fallback_similarity():
    sim = EmailSimilarity()
    sim.backend = "tfidf"  # force le repli : pas de téléchargement de modèle dans les tests
    same, different = sim.scores([("bonjour voici le lien", "bonjour voici le lien"),
                                  ("bonjour voici le lien", "recette de crêpes")])
    assert same > 0.99 and different < 0.2
