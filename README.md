# assistant-mcp-nlp — Agent NLP Plan-and-Execute sur Google Workspace

Assistant qui comprend une demande en français (« Vérifie si je suis libre mercredi à 15h ; si oui crée un Meet
et envoie le lien à sarah@esgi.fr ») et l'exécute sur **Google Agenda** et **Gmail** via deux serveurs **MCP**.

Principe clé : **le LLM ne fait que planifier**. Il produit un `ActionPlan` JSON validé par Pydantic,
puis un executor **déterministe** l'exécute. L'exécution est donc testable sans LLM (`--json-file`).

```
question ──► router ML (TD1) ── hors-sujet ──► réponse immédiate (0 token)
                │ workspace
                ▼
             cache (TD6) ── hit ──┐
                │ miss            │
                ▼                 │
   Groq gpt-oss + prompt V1/V2 ──► Pydantic ── erreur ──► 1 retry d'auto-correction
                                  ▼
                          ActionPlan (JSON) ◄── ou fichier --json-file
                                  ▼
   executor : conditions always / if_available, substitution {{meet_link}}, appels MCP
                                  ▼
          Calendar MCP (check_availability, create_meeting)   Gmail MCP (send_email)
                                  ▼
                 ExecutionReport (JSON) + métriques MLflow
```

## Installation

```bash
uv sync                       # Python 3.11+ ; installe aussi pytest / matplotlib (groupe dev)
cp .env.example .env          # puis renseigner GROQ_API_KEY
uv run python -m src.main train-router
```

Variables du `.env` : `GROQ_API_KEY`, `MODE` (`mock` | `live`), `MODEL`, `PROMPT_VERSION`, `REASONING_EFFORT`,
`REFERENCE_DATE` (date « aujourd'hui » ; `2026-11-30` en mock, vide = date réelle), `MLFLOW_TRACKING_URI`.

## Utilisation

```bash
# Requête en langage naturel (mode mock : aucun appel Google, mails écrits dans data/outbox.json)
uv run python -m src.main run --query "Suis-je libre demain à 10h ?" --mode mock --model openai/gpt-oss-20b --prompt v2

# Avec router TD1 + auto-correction, sans cache
uv run python -m src.main run --query "Crée un Meet 'Point projet' demain à 17h avec alice@esgi.fr" --router --self-correct --no-cache

# Exécuter un plan JSON directement (aucun LLM)
uv run python -m src.main run --json-file examples/demo_plan.json --mode mock
uv run python -m src.main run --json-file examples/conflict_plan.json      # créneau occupé -> conflict
uv run python -m src.main run --json-file examples/clarification_plan.json # needs_clarification
uv run python -m src.main run --json-file examples/invalid_plan.json       # rejeté par Pydantic

# Évaluation + MLflow
uv run python -m src.main evaluate --model openai/gpt-oss-120b --prompt v2 --router --self-correct --run-name r5_v2_router_selfcorr
uv run mlflow ui        # http://127.0.0.1:5000 (lit sqlite:///mlflow.db)
```

La commande `run` affiche aussi les entités extraites par regex (TD2), le plan, le rapport d'exécution,
les tokens, la latence et le coût.

## Intégration des TD

| TD | Fichier | Contenu |
|---|---|---|
| TD1 | `src/agent/ml_router.py` | CountVectorizer (1-2 grammes) + LogisticRegression, validation croisée 5 folds, `models/intent_router.joblib`. Coupe vers `out_of_scope` si p ≥ 0.6. |
| TD2 | `src/agent/entities.py` | Regex : e-mails, heures (`15h`, `15h30`, `15:00`, `midi`), durées (`45 min`, `1h30`, `une demi-heure`, `de 14h à 15h`). Comparée au LLM (`regex_vs_llm_agreement`, `regex_entity_accuracy` vs `llm_entity_accuracy`). |
| TD3 | `src/agent/prompts.py`, `orchestrator.py` | V1 zero-shot ; V2 = règles + table des 14 prochains jours + 4 exemples few-shot + champ `reasoning`. `temperature=0`, tokens, latence, coût. |
| TD4 | `src/evaluation/metrics.py` | Cosinus entre le corps de mail prédit et la référence (`paraphrase-multilingual-MiniLM-L12-v2`, local). |
| TD5 | `src/schemas/models.py` | `ActionPlan` / `Action` / `ExecutionReport` / `StepResult` + validation des arguments de chaque outil. |
| TD6 | `src/agent/cache.py`, `src/evaluation/evaluate.py` | Cache JSON local ; tracking MLflow de tous les runs (paramètres, métriques, prompt, plans, rapports). |

## Évaluation

`data/eval_dataset.json` contient 37 cas annotés, cohérents avec l'agenda mock (référence : lundi 30/11/2026). Ils
couvrent : créneau libre, créneau occupé, création directe, chaînage bloqué, chaînage réussi, requête incomplète,
hors-sujet, mail seul, Meet + mail. Un test (`tests/test_metrics.py`) vérifie que le plan « parfait » de chaque cas
donne bien le statut annoté sur l'agenda mock.

Pendant `evaluate` : mode mock forcé, **cache désactivé**, agenda remis à zéro avant chaque cas.

Métriques : `plan_tool_accuracy`, `args_exact_match` (date, start_time, duration_minutes, to, send_updates),
`execution_accuracy` (overall_status, is_available, meet_link présent, e-mail envoyé), `intent_accuracy`,
`email_cosine_mean`, `latency_ms_mean`, `tokens_total`, `cost_usd`, `json_valid_rate`, `self_correction_rate`,
`router_bypass_rate`, `regex_vs_llm_agreement`, et l'exécution par catégorie (`exec_acc_<catégorie>`).

Runs prévus (une seule variable change à chaque fois) :

```bash
uv run python -m src.main evaluate --model openai/gpt-oss-20b  --prompt v1 --run-name r1_v1_zeroshot_20b
uv run python -m src.main evaluate --model openai/gpt-oss-20b  --prompt v2 --run-name r2_v2_fewshot_20b
uv run python -m src.main evaluate --model openai/gpt-oss-120b --prompt v2 --run-name r3_v2_fewshot_120b
# MODELE = le meilleur de r2 / r3
uv run python -m src.main evaluate --model MODELE --prompt v2 --router --run-name r4_v2_router
uv run python -m src.main evaluate --model MODELE --prompt v2 --router --self-correct --run-name r5_v2_router_selfcorr
```

**Quotas Groq (free tier)** : environ 8K tokens/min et 200K tokens/jour par modèle. Un run V2 consomme environ
2K tokens par cas. Les HTTP 429 sont gérés automatiquement (attente du `retry-after`, puis nouvelle tentative). Il
vaut mieux éviter d'enchaîner plus de deux runs V2 sur le même modèle dans la journée. Options utiles : `--limit N`,
`--ids free_01,busy_01`, `--sleep 5`. En free tier, le coût réel est de 0 $ ; `cost_usd` est calculé avec les tarifs
publics (constantes dans `src/config.py`).

Analyse d'erreurs : `notebooks/error_analysis.ipynb` lit `data/eval_results/*.json`. On y trouve la comparaison des
runs, les erreurs par type et par catégorie, la matrice de confusion des intentions, la comparaison regex vs LLM et
les mails mal notés.

## Mode live (Google)

1. Projet Google Cloud ; activer **Calendar API** et **Gmail API**.
2. Écran de consentement OAuth « External », mode *Testing*, ajouter son Gmail dans les *Test users*.
3. Scopes : `calendar.events`, `gmail.send`.
4. ID client OAuth « Application de bureau » ; télécharger le fichier dans `credentials.json` à la racine.
5. `uv run python -m src.main auth-google` ouvre le navigateur et crée `token.json` (le supprimer si les scopes changent).
6. `uv run python -m src.main run --query "..." --mode live`. Utiliser un compte Gmail de test.

En live, `create_meeting` utilise `conferenceDataVersion=1` et un `requestId` unique (uuid) pour générer le lien
Meet, avec `sendUpdates` à `all` ou `none`. Fuseau : Europe/Paris partout.

## Tests

```bash
uv run pytest            # environ 60 tests, sans LLM ni réseau
```

- `test_schemas.py` : validation Pydantic (dates ISO, HH:MM, e-mails, steps consécutifs).
- `test_executor.py` : executor sur plans JSON fixes (succès, conflit, clarification, hors-sujet, `{{meet_link}}` manquant, erreurs d'outil).
- `test_mcp_stdio.py` : vrais serveurs MCP lancés en stdio (routage par nom d'outil, reset du mock).
- `test_orchestrator.py` : faux client LLM (auto-correction, router, cache).
- `test_entities.py`, `test_router.py`, `test_metrics.py`.

## Choix et écarts par rapport à la spec

- **SDK MCP 2.x** : `FastMCP` s'appelle désormais `MCPServer` (`mcp.server.mcpserver`).
- **Clé de cache** : hash(question + modèle + version **et empreinte** du prompt + **date de référence**). Sans la
  date, un plan contenant « demain » serait resservi faux le lendemain.
- **`ExecutionReport.message`** (champ ajouté) : il contient la question de clarification, la cause d'une erreur ou
  le titre de l'événement en conflit.
- **Vérification seule sur un créneau occupé** : statut `conflict`, avec `is_available=false`.
- **`if_available` sans `check_availability` préalable** : erreur explicite, plutôt que de supposer le créneau libre.
- **Outil interne `reset_calendar_mock`** : il remet l'agenda mock à zéro entre deux cas d'évaluation.
- **`reasoning`** vaut `""` par défaut, car le prompt V1 (zero-shot) ne le demande pas.
- **Groq** est appelé via le SDK `openai` (endpoint compatible), comme au TD3. Le mode JSON est
  `response_format={"type": "json_object"}`, et Pydantic valide toujours la sortie.

## Structure

```
src/main.py                    CLI : train-router | run | evaluate | auth-google
src/config.py                  .env, modèles, tarifs, fuseau, dates
src/schemas/models.py          ActionPlan, Action, ExecutionReport, StepResult
src/mcp_servers/               google_auth.py, mcp_calendar_server.py, mcp_gmail_server.py
src/agent/                     ml_router, entities, prompts, cache, orchestrator, mcp_client, executor
src/evaluation/                metrics.py, evaluate.py
data/                          mock_calendar.json, router_train.csv, eval_dataset.json
examples/                      plans JSON pour --json-file
tests/                         pytest
notebooks/error_analysis.ipynb
```
