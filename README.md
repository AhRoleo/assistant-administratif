# assistant-mcp-nlp - Agent NLP Plan-and-Execute sur Google Workspace

Assistant qui comprend une demande en français (« Vérifie si je suis libre mercredi à 15h ; si oui crée un Meet
et envoie le lien à lina@esgi.fr ») et l'exécute sur **Google Agenda** et **Gmail** via deux serveurs **MCP**.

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

## Évolution en cours : agent ReAct + journal des appels

> **Statut : prévu, pas encore implémenté.** Le reste de ce README décrit la version actuelle (plan-and-execute).

**Limite de la version actuelle :** le LLM écrit tout le plan d'un coup, sans voir aucun résultat. Si le créneau
demandé est occupé, l'exécution s'arrête sur `conflict`, même quand l'utilisateur a dit « sinon le premier créneau
libre ».

**Nouvelle version :** une boucle **ReAct** (*Reason + Act*). À chaque tour, le LLM reçoit tout l'historique et
répond en JSON avec une **pensée** et **une action** (un outil + ses arguments). Le code exécute l'outil via MCP,
ajoute le résultat (l'**observation**) à l'historique, puis rappelle le LLM. La boucle s'arrête quand le LLM répond
`fin`, ou quand la limite de tours est atteinte.

```
question ──► router ML ── hors-sujet ──► réponse immédiate (0 token)
                │ workspace
                ▼
   ┌──── boucle ReAct (nombre de tours limité) ─────────────────────┐
   │  LLM ──► {"pensee": "...", "action": {"outil", "arguments"}}   │
   │   ▲                     │                                      │
   │   │                     ▼                                      │
   │   │      outil MCP : check_availability / create_meeting /     │
   │   │                  send_email                                │
   │   └── observation ◄─────┘          + 1 ligne dans le journal   │
   │  ... jusqu'à {"pensee": "...", "fin": "message"}               │
   └────────────────────────────────────────────────────────────────┘
                ▼
   rapport final + journal des appels
```

Exemple : « Meet 'Point stage' vendredi 13h30 avec lina@esgi.fr, sinon le premier créneau libre après, et envoie-lui
le lien. »

| Tour | Pensée | Action | Observation |
|---|---|---|---|
| 1 | Je vérifie 13h30. | `check_availability(2026-12-04, 13:30)` | occupé (Déjeuner équipe) |
| 2 | Pris jusqu'à 14h, j'essaie 14h. | `check_availability(2026-12-04, 14:00)` | libre |
| 3 | Libre, je crée le Meet. | `create_meeting("Point stage", 2026-12-04, 14:00)` | lien Meet |
| 4 | J'ai le lien, j'envoie le mail. | `send_email(lina@esgi.fr, ...)` | envoyé |
| fin | Tout est fait. | message pour l'utilisateur | – |

**Journal des appels :** le rapport final contient, pour chaque tour, la pensée, l'outil, les arguments, le résultat
(ou l'erreur), la durée et les tokens. Il sert à montrer à l'utilisateur ce qui a été fait en son nom, à déboguer, et
à évaluer (nombre de tours, appels inutiles, ordre des outils).

```json
{"statut": "success", "message": "Meet créé vendredi à 14h00 (13h30 était pris), lien envoyé à Lina.",
 "nb_tours": 4,
 "journal": [
   {"tour": 1, "pensee": "Je vérifie 13h30.", "outil": "check_availability",
    "arguments": {"date": "2026-12-04", "start_time": "13:30", "duration_minutes": 30},
    "resultat": {"is_available": false, "conflict_title": "Déjeuner équipe"}, "duree_ms": 12}
 ]}
```

**Changements prévus dans le code :**

| Fichier | Changement |
|---|---|
| `src/agent/prompts.py` | Prompt ReAct : réponse `{"pensee", "action"}` ou `{"pensee", "fin"}`, avec des exemples de boucles |
| `src/agent/orchestrator.py` | La boucle remplace le plan unique (LLM → outil → observation → historique) |
| `src/schemas/models.py` | Modèles d'une étape, d'une ligne de journal et du rapport avec journal ; les modèles d'arguments des outils sont réutilisés |
| `src/agent/executor.py` | Exécute une action à la fois et écrit la ligne de journal |
| `src/agent/cache.py` | Retiré pour l'instant : il stockait un plan complet, qui n'existe plus en ReAct |
| `src/evaluation/` | Mêmes 37 cas, plus de nouveaux cas (« premier créneau libre »...) et de nouvelles mesures (nombre de tours, ordre des appels) |
| `src/mcp_servers/`, `src/agent/ml_router.py` | Inchangés |

**Scénario à risque : le LLM envoie le mail trop tôt.** Sans garde-fous, rien n'oblige le LLM à respecter l'ordre
« chercher, créer, puis envoyer ». Sur la même demande, il peut faire ceci (exemple illustratif) :

| Tour | Pensée | Action | Observation |
|---|---|---|---|
| 1 | Je vérifie 13h30. | `check_availability(2026-12-04, 13:30)` | occupé (Déjeuner équipe) |
| 2 | Je préviens Lina tout de suite que ce sera plus tard. | `send_email(lina@esgi.fr, "Point stage décalé", ...)` | envoyé : **parti, impossible à annuler** |
| 3 | Je cherche le créneau. | `check_availability(2026-12-04, 14:00)` | libre |
| 4 | Libre, je crée le Meet. | `create_meeting("Point stage", 2026-12-04, 14:00)` | lien Meet |
| 5 | J'envoie le lien. | `send_email(lina@esgi.fr, "Point stage - lien Meet", ...)` | envoyé : **2e mail** |
| fin | Tout est fait. | « Meet créé à 14h, lien envoyé à Lina. » | – |

Le rapport affiche `success`, mais Lina a reçu **2 mails**, dont le premier avant que la réunion existe. Le message
final ne le dit pas. Seul le **journal** le révèle (`"emails_envoyes": 2`, deux appels à `send_email`, le premier au
tour 2). Le même risque existe si `send_email` renvoie une erreur de délai alors que le mail est parti : le LLM
réessaie, et le mail part en double.

**Étape suivante (pas dans cette version) :** des **garde-fous** dans le code, appliqués avant chaque appel. Pas de
`create_meeting` sans `check_availability` libre sur le même créneau, `send_email` en dernier et une seule fois, pas
de nouvel essai automatique sur `send_email`. Sans eux, le LLM peut par exemple envoyer un mail avant d'avoir créé la
réunion. Le journal permet de repérer ces cas, ce qui justifiera ces garde-fous.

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
