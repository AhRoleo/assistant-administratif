"""Orchestrator testé avec un faux client LLM (aucun appel réseau)."""

import json
from datetime import date
from types import SimpleNamespace

from src.agent.cache import PlanCache
from src.agent.orchestrator import Orchestrator, compute_cost, extract_json
from src.agent.prompts import build_system_prompt, prompt_fingerprint
from tests.conftest import load_example

TODAY = date(2026, 11, 30)


class FakeLLM:
    """Imite client.chat.completions.create et renvoie des réponses prédéfinies."""

    def __init__(self, *responses: str) -> None:
        self.responses = list(responses)
        self.requests: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        content = self.responses.pop(0)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=200),
        )


class FakeRouter:
    def __init__(self, label: str) -> None:
        self.label = label

    def predict(self, query):
        return SimpleNamespace(label=self.label, proba_out_of_scope=0.9 if self.label == "out_of_scope" else 0.1)


DEMO = json.dumps(load_example("demo_plan.json"), ensure_ascii=False)


def _orch(llm, **kw):
    kw.setdefault("use_cache", False)
    return Orchestrator("openai/gpt-oss-20b", "v2", reference_date=TODAY, client=llm, **kw)


def test_valid_plan_first_try():
    llm = FakeLLM(DEMO)
    result = _orch(llm).plan("demo")
    assert result.plan is not None and result.plan.intent == "meeting_and_email"
    assert result.json_valid_first_try is True and result.llm_calls == 1
    assert (result.tokens_in, result.tokens_out) == (1000, 200)
    assert result.cost_usd == compute_cost("openai/gpt-oss-20b", 1000, 200) > 0
    request = llm.requests[0]
    assert request["temperature"] == 0
    assert request["response_format"] == {"type": "json_object"}
    assert request["reasoning_effort"] in {"low", "medium", "high"}
    assert "2026-12-01" in request["messages"][0]["content"]  # demain injecté dans le prompt


def test_invalid_json_without_self_correction():
    result = _orch(FakeLLM('{"intent": "create_meeting", "actions": [{"step": 1}]}')).plan("x")
    assert result.plan is None and result.json_valid_first_try is False
    assert not result.self_correction_attempted and result.error


def test_self_correction_fixes_plan():
    llm = FakeLLM("pas du json du tout", "```json\n" + DEMO + "\n```")
    result = _orch(llm, self_correct=True).plan("demo")
    assert result.plan is not None
    assert result.self_correction_attempted and result.self_corrected
    assert result.llm_calls == 2 and result.tokens_in == 2000
    retry_messages = llm.requests[1]["messages"]
    assert retry_messages[-1]["role"] == "user" and "invalide" in retry_messages[-1]["content"]


def test_self_correction_can_fail():
    result = _orch(FakeLLM("{}", "{}"), self_correct=True).plan("x")
    assert result.plan is None and result.self_correction_attempted and not result.self_corrected


def test_router_short_circuits_llm():
    llm = FakeLLM()
    result = _orch(llm, use_router=True, router=FakeRouter("out_of_scope")).plan("recette de crêpes")
    assert result.source == "router" and result.plan.intent == "out_of_scope"
    assert result.tokens_in == 0 and llm.requests == []


def test_cache_hit_skips_llm(tmp_path):
    cache = PlanCache(tmp_path / "cache.json")
    first = _orch(FakeLLM(DEMO), use_cache=True, cache=cache).plan("Démo  NLP")
    second_llm = FakeLLM()
    second = _orch(second_llm, use_cache=True, cache=cache).plan("démo nlp")  # normalisation casse/espaces
    assert first.source == "llm" and second.source == "cache"
    assert second.plan == first.plan and second_llm.requests == [] and second.tokens_in == 0
    # Autre date de référence -> autre clé -> pas de hit
    other_day = Orchestrator("openai/gpt-oss-20b", "v2", reference_date=date(2026, 12, 1),
                             client=FakeLLM(DEMO), use_cache=True, cache=cache).plan("démo nlp")
    assert other_day.source == "llm"


def test_extract_json_variants():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Voici le plan : {"a": {"b": 2}} fin') == {"a": {"b": 2}}


def test_prompts_keep_meet_link_placeholder():
    v2 = build_system_prompt("v2", TODAY)
    assert "{{meet_link}}" in v2
    assert "{today}" not in v2 and "{tomorrow}" not in v2 and "{friday}" not in v2
    assert "- vendredi 2026-12-04" in v2 and "lundi 2026-11-30" in v2
    assert "2026-11-30" in build_system_prompt("v1", TODAY)
    assert prompt_fingerprint("v1") != prompt_fingerprint("v2")
