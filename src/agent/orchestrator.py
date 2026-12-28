"""TD3 : orchestrator. Transforme une question en ActionPlan via Groq (gpt-oss).

Chaîne : router TD1 (optionnel) -> cache -> LLM -> Pydantic -> 1 retry d'auto-correction (optionnel).
Le LLM ne fait que planifier ; l'exécution est faite par executor.py.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any, Literal

from pydantic import ValidationError

from src.agent.cache import PlanCache, make_cache_key
from src.agent.prompts import build_system_prompt, prompt_fingerprint
from src.config import (
    GROQ_BASE_URL,
    MAX_RATE_LIMIT_RETRIES,
    PRICING_USD_PER_MTOK,
    TEMPERATURE,
    get_groq_api_key,
    get_reasoning_effort,
    get_reference_date,
)
from src.schemas.models import TOOL_ARGS_MODELS, ActionPlan


class PlanParseError(ValueError):
    pass


@dataclass
class PlanResult:
    query: str
    model: str
    prompt_version: str
    plan: ActionPlan | None = None
    source: Literal["llm", "cache", "router", "none"] = "none"
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    llm_calls: int = 0
    json_valid_first_try: bool | None = None  # None si aucun appel LLM (router / cache)
    self_correction_attempted: bool = False
    self_corrected: bool = False
    router_proba_out_of_scope: float | None = None
    raw_outputs: list[str] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["plan"] = self.plan.model_dump() if self.plan else None
        return data


def compute_cost(model: str, tokens_in: int, tokens_out: int) -> float:
    price = PRICING_USD_PER_MTOK.get(model, {"input": 0.0, "output": 0.0})
    return tokens_in / 1e6 * price["input"] + tokens_out / 1e6 * price["output"]


def extract_json(text: str) -> Any:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip(), flags=re.IGNORECASE)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise PlanParseError("aucun objet JSON trouvé dans la réponse")
        try:
            return json.loads(cleaned[start:end + 1])
        except json.JSONDecodeError as exc:
            raise PlanParseError(f"JSON mal formé : {exc}") from exc


def _format_validation_error(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors()[:8]:
        loc = ".".join(str(p) for p in err["loc"])
        parts.append(f"{loc or 'plan'} : {err['msg']}")
    return " ; ".join(parts)


def parse_plan(text: str) -> ActionPlan:
    data = extract_json(text)
    if not isinstance(data, dict):
        raise PlanParseError("la réponse doit être un objet JSON")
    try:
        return ActionPlan.model_validate(data)
    except ValidationError as exc:
        raise PlanParseError(_format_validation_error(exc)) from exc


def unwrap_tool_call(failed_generation: str) -> str:
    """Récupère la réponse de gpt-oss emballée dans un faux appel d'outil (Groq "tool_use_failed")."""
    try:
        wrapped = json.loads(failed_generation)
    except (json.JSONDecodeError, TypeError):
        return failed_generation or ""
    if not isinstance(wrapped, dict) or "arguments" not in wrapped:
        return failed_generation
    inner = wrapped["arguments"]
    if isinstance(inner, str):
        try:
            inner = json.loads(inner)
        except json.JSONDecodeError:
            return inner
    name = wrapped.get("name")
    if isinstance(inner, dict) and name in TOOL_ARGS_MODELS and not {"pensee", "action", "fin"} & set(inner):
        inner = {"pensee": "", "action": {"outil": name, "arguments": inner}}
    return json.dumps(inner, ensure_ascii=False)


def _retry_after_seconds(exc: Exception, attempt: int) -> float:
    response = getattr(exc, "response", None)
    if response is not None:
        header = response.headers.get("retry-after")
        if header:
            try:
                return float(header) + 0.5
            except ValueError:
                pass
    match = re.search(r"try again in (?:(\d+)m)?([\d.]+)(ms|s)", str(exc))
    if match:
        minutes = int(match.group(1) or 0)
        value = float(match.group(2)) / (1000 if match.group(3) == "ms" else 1)
        return minutes * 60 + value + 0.5
    return min(60.0, 2.0 * 2**attempt)


class Orchestrator:
    def __init__(
        self,
        model: str,
        prompt_version: str = "v2",
        *,
        use_router: bool = False,
        self_correct: bool = False,
        use_cache: bool = True,
        reference_date: date | None = None,
        reasoning_effort: str | None = None,
        client: Any = None,
        router: Any = None,
        cache: PlanCache | None = None,
        verbose: bool = False,
    ) -> None:
        self.model = model
        self.prompt_version = prompt_version
        self.use_router = use_router
        self.self_correct = self_correct
        self.use_cache = use_cache
        self.reference_date = reference_date or get_reference_date()
        self.reasoning_effort = reasoning_effort or get_reasoning_effort()
        self.verbose = verbose
        self.system_prompt = build_system_prompt(prompt_version, self.reference_date)
        self._client = client
        self._router = router
        self.cache = cache if cache is not None else (PlanCache() if use_cache else None)
        self._extra_params: dict[str, Any] = {"response_format": {"type": "json_object"}}
        if model.startswith("openai/gpt-oss"):
            self._extra_params["reasoning_effort"] = self.reasoning_effort

    # --- dépendances paresseuses ------------------------------------------
    @property
    def client(self) -> Any:
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(base_url=GROQ_BASE_URL, api_key=get_groq_api_key(), max_retries=0, timeout=90)
        return self._client

    @property
    def router(self) -> Any:
        if self._router is None:
            from src.agent.ml_router import IntentRouter

            self._router = IntentRouter.load()
        return self._router

    # --- appel LLM ---------------------------------------------------------
    def _chat(self, messages: list[dict[str, str]]) -> tuple[str, int, int, float]:
        """Un appel au LLM, avec attente/retry sur HTTP 429. Retourne (texte, tok_in, tok_out, latence_ms)."""
        import openai

        attempt = 0
        while True:
            start = time.perf_counter()
            try:
                response = self.client.chat.completions.create(
                    model=self.model, messages=messages, temperature=TEMPERATURE, **self._extra_params
                )
            except openai.RateLimitError as exc:
                if attempt >= MAX_RATE_LIMIT_RETRIES:
                    raise
                wait = _retry_after_seconds(exc, attempt)
                if self.verbose:
                    print(f"  [429] limite Groq atteinte, nouvelle tentative dans {wait:.1f}s")
                time.sleep(wait)
                attempt += 1
                continue
            except openai.BadRequestError as exc:
                latency = (time.perf_counter() - start) * 1000
                message = str(exc)
                # Mode JSON de Groq : génération invalide -> 400 "json_validate_failed" (+ failed_generation)
                if "json_validate_failed" in message:
                    body = getattr(exc, "body", None) or {}
                    error = body.get("error", body) if isinstance(body, dict) else {}
                    failed = error.get("failed_generation", "") if isinstance(error, dict) else ""
                    return failed or "", 0, 0, latency
                # gpt-oss répond via un faux appel d'outil (usage non renvoyé : 0 token compté)
                if getattr(exc, "code", None) == "tool_use_failed" or "tool_use_failed" in message:
                    body = getattr(exc, "body", None) or {}
                    error = body.get("error", body) if isinstance(body, dict) else {}
                    failed = error.get("failed_generation", "") if isinstance(error, dict) else ""
                    return unwrap_tool_call(failed), 0, 0, latency
                # Paramètre non supporté par le modèle -> on le retire et on recommence
                for param in ("reasoning_effort", "response_format"):
                    if param in message and param in self._extra_params:
                        self._extra_params.pop(param)
                        break
                else:
                    raise
                continue
            latency = (time.perf_counter() - start) * 1000
            usage = getattr(response, "usage", None)
            tokens_in = getattr(usage, "prompt_tokens", 0) or 0
            tokens_out = getattr(usage, "completion_tokens", 0) or 0
            return response.choices[0].message.content or "", tokens_in, tokens_out, latency

    # --- planification -----------------------------------------------------
    def plan(self, query: str) -> PlanResult:
        result = PlanResult(query=query, model=self.model, prompt_version=self.prompt_version)

        # 1. Router TD1 : hors-sujet -> réponse immédiate, 0 token
        if self.use_router:
            decision = self.router.predict(query)
            result.router_proba_out_of_scope = round(decision.proba_out_of_scope, 4)
            if decision.label == "out_of_scope":
                result.plan = ActionPlan(
                    reasoning=f"Router TD1 : hors-sujet (p={decision.proba_out_of_scope:.2f}), pas d'appel LLM.",
                    intent="out_of_scope",
                )
                result.source = "router"
                return result

        # 2. Cache
        key = make_cache_key(query, self.model, prompt_fingerprint(self.prompt_version),
                             self.reference_date.isoformat())
        if self.use_cache and self.cache is not None:
            start = time.perf_counter()
            hit = self.cache.get(key)
            if hit is not None:
                try:
                    result.plan = ActionPlan.model_validate(hit["plan"])
                    result.source = "cache"
                    result.latency_ms = (time.perf_counter() - start) * 1000
                    return result
                except ValidationError:
                    pass  # entrée obsolète (schéma modifié) : on rappelle le LLM

        # 3. LLM + validation Pydantic
        messages = [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": query}]
        result.source = "llm"
        try:
            text, tok_in, tok_out, latency = self._chat(messages)
        except Exception as exc:
            result.error = f"appel LLM échoué : {exc}"
            return result
        self._account(result, text, tok_in, tok_out, latency)

        try:
            result.plan = parse_plan(text)
            result.json_valid_first_try = True
        except PlanParseError as exc:
            result.json_valid_first_try = False
            result.error = str(exc)

            # 4. Auto-correction : on renvoie l'erreur au modèle, une seule fois
            if self.self_correct:
                result.self_correction_attempted = True
                messages += [
                    {"role": "assistant", "content": text or "(réponse vide)"},
                    {"role": "user", "content": (
                        f"Ta réponse est invalide : {exc}. Corrige-la et renvoie uniquement "
                        "l'objet JSON complet, conforme au format demandé."
                    )},
                ]
                try:
                    text, tok_in, tok_out, latency = self._chat(messages)
                    self._account(result, text, tok_in, tok_out, latency)
                    result.plan = parse_plan(text)
                    result.self_corrected = True
                    result.error = None
                except Exception as retry_exc:
                    result.error = f"après auto-correction : {retry_exc}"

        result.cost_usd = compute_cost(self.model, result.tokens_in, result.tokens_out)
        if result.plan is not None and self.use_cache and self.cache is not None:
            self.cache.set(key, {
                "query": query, "model": self.model, "prompt": prompt_fingerprint(self.prompt_version),
                "reference_date": self.reference_date.isoformat(), "plan": result.plan.model_dump(),
                "tokens_in": result.tokens_in, "tokens_out": result.tokens_out,
            })
        return result

    @staticmethod
    def _account(result: PlanResult, text: str, tok_in: int, tok_out: int, latency: float) -> None:
        result.raw_outputs.append(text)
        result.tokens_in += tok_in
        result.tokens_out += tok_out
        result.latency_ms += latency
        result.llm_calls += 1
