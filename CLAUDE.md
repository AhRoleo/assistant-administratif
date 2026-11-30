# assistant-mcp-nlp — Agent NLP Plan-and-Execute sur Google Workspace

> Ce fichier sert de spécification ET de contexte pour Claude Code dans VS Code.
> Place-le à la racine du projet : Claude Code le lit automatiquement.

## 0. Faisabilité (verdict)

Projet **faisable** avec des outils gratuits (Groq free tier, Google Cloud gratuit, MLflow local).
Points de vigilance déjà intégrés dans cette spec :
- Modèles Groq : `llama-3.1-8b-instant` / `llama-3.3-70b-versatile` ne sont plus listés → on utilise **2 modèles gpt-oss**.
- Le mode `json_schema` strict n'est pas garanti : on demande du JSON, et **Pydantic valide toujours** (+ auto-correction).
- Dates relatives : la date de référence et le fuseau **Europe/Paris** sont injectés dans le prompt.
- Cache : clé = hash(question + modèle + version du prompt) ; **désactivé pendant `evaluate`** pour ne pas fausser latence/coût.
- Une seule variable change entre deux runs MLflow (comparaison propre).
- TD2 rendu explicite par un extracteur regex comparé au LLM.

## 1. Modèles (Groq, gratuits)

| Rôle | Modèle | Limites indicatives (Developer/free) |
|---|---|---|
| Petit / rapide | `openai/gpt-oss-20b` | 30 req/min, 1K req/jour, 8K tok/min, 200K tok/jour |
| Grand / précis | `openai/gpt-oss-120b` | idem |

Vérifier ses quotas réels : console.groq.com → Settings → Limits.
Un benchmark de 40 cas ≈ 40 appels → largement dans les limites. Ajouter un `sleep` / retry sur HTTP 429.
Coût en $ : calculé à partir des tokens × tarif public Groq (coût réel = 0 en free tier, on le mentionne à l'oral).

## 2. Architecture

```
Entrée A : question texte
   │
   ▼
[ml_router (TD1)] ── out_of_scope ──► réponse immédiate (0 token)
   │ workspace
   ▼
[cache (TD6)] ── hit ──┐
   │ miss              │
   ▼                   │
[orchestrator : Groq + prompt V1/V2] ──► Pydantic ── erreur ──► 1 retry auto-correction
   │                   │
   ▼                   ▼
          ActionPlan (JSON)  ◄──────── Entrée B : fichier .json (--json-file)
                 │
                 ▼
[executor.py]
  1. valide ActionPlan (Pydantic)
  2. si clarification_question → stop, statut "needs_clarification"
  3. pour chaque step : condition "always" / "if_available"
  4. remplace {{meet_link}} par le lien de l'étape create_meeting
  5. appelle l'outil via mcp_client
                 │
     ┌───────────┴───────────┐
     ▼                       ▼
Calendar MCP (Option 1)   Gmail MCP (Option 2)
check_availability        send_email
create_meeting
     │                       │
     └───────────┬───────────┘
                 ▼
ExecutionReport (JSON) + métriques MLflow
```

Principe clé : **le LLM ne fait que planifier** ; l'exécution est déterministe et testable sans LLM (`--json-file`).

## 3. Intégration des TD

- **TD1** `ml_router.py` : CountVectorizer + LogisticRegression, `workspace` vs `out_of_scope`, validation croisée, sauvegarde joblib.
- **TD2** `entities.py` : extraction regex (e-mails, heures `15h`/`15:00`, durées `45 min`/`1h`). Comparée aux arguments du LLM dans l'évaluation (métrique `regex_vs_llm_agreement`).
- **TD3** `prompts.py` + `orchestrator.py` : V1 zero-shot, V2 few-shot + champ `reasoning` (CoT). Log tokens in/out, latence, coût.
- **TD4** `metrics.py` : similarité cosinus des corps d'e-mail avec `sentence-transformers` (`paraphrase-multilingual-MiniLM-L12-v2`, local, gratuit).
- **TD5** schéma `ActionPlan` : intent + actions ordonnées + arguments.
- **TD6** `cache.py` + MLflow : cache JSON local, tracking de tous les runs.

## 4. Outils MCP (mode `mock` et `live`)

Mode choisi par `.env` (`MODE=mock|live`) ou `--mode`.

**Calendar (`mcp_calendar_server.py`)**
- `check_availability(date, start_time, duration_minutes)` → `{is_available: bool, conflict_title: str|null}`
- `create_meeting(title, date, start_time, duration_minutes, attendees, description, send_updates)` → `{event_id, meet_link}`
  - live : `conferenceDataVersion=1` + `conferenceData.createRequest` avec un `requestId` unique (uuid), `sendUpdates="all"|"none"`.
  - mock : ajoute l'événement en mémoire, retourne `https://meet.google.com/mock-xxx`.

**Gmail (`mcp_gmail_server.py`)**
- `send_email(to, subject, body)` → `{message_id, sent: true}`
  - mock : écrit dans `data/outbox.json`, n'envoie rien.

Fuseau horaire : Europe/Paris partout.

## 5. Structure du projet

```
assistant-mcp-nlp/
├── CLAUDE.md                 # ce fichier
├── .env / .env.example       # GROQ_API_KEY, MODE, MODEL
├── .gitignore                # .env, credentials.json, token.json, mlruns/, data/cache/
├── pyproject.toml            # uv
├── credentials.json          # OAuth Google (live, jamais commité)
├── token.json                # généré au 1er login (jamais commité)
├── data/
│   ├── mock_calendar.json    # référence = lundi 30/11/2026
│   ├── router_train.csv
│   ├── eval_dataset.json
│   ├── outbox.json           # mails simulés (mock)
│   └── cache/llm_cache.json
├── models/intent_router.joblib
├── src/
│   ├── main.py               # CLI : train-router | run | evaluate
│   ├── config.py             # lecture .env, constantes (modèles, fuseau)
│   ├── schemas/models.py     # ActionPlan, Action, ExecutionReport, StepResult
│   ├── mcp_servers/
│   │   ├── google_auth.py
│   │   ├── mcp_calendar_server.py
│   │   └── mcp_gmail_server.py
│   ├── agent/
│   │   ├── ml_router.py
│   │   ├── entities.py       # TD2 regex
│   │   ├── prompts.py
│   │   ├── cache.py
│   │   ├── orchestrator.py
│   │   ├── mcp_client.py     # stdio, 2 serveurs, routage par nom d'outil
│   │   └── executor.py
│   └── evaluation/
│       ├── metrics.py
│       └── evaluate.py
├── tests/                    # pytest : executor sur plans JSON fixes (sans LLM)
└── notebooks/error_analysis.ipynb
```

## 6. Schémas (Pydantic)

```python
Intent = Literal["check_availability","create_meeting","send_email","meeting_and_email","out_of_scope"]

class Action(BaseModel):
    step: int
    tool_name: Literal["check_availability","create_meeting","send_email"]
    condition: Literal["always","if_available"] = "always"
    arguments: dict

class ActionPlan(BaseModel):
    reasoning: str
    intent: Intent
    actions: list[Action]
    clarification_question: str | None = None

class StepResult(BaseModel):
    step: int
    tool_name: str
    status: Literal["success","skipped_conflict","error"]
    output: dict | None = None
    error: str | None = None

class ExecutionReport(BaseModel):
    overall_status: Literal["success","conflict","needs_clarification","out_of_scope","error"]
    is_available: bool | None = None
    meet_link: str | None = None
    email_sent: bool = False
    steps: list[StepResult]
```

Validation supplémentaire : dates ISO `YYYY-MM-DD`, heures `HH:MM`, e-mails valides, steps consécutifs.

## 7. Exemple d'ActionPlan

Requête : « Vérifie si je suis libre mercredi 2 décembre à 15h. Si oui, crée un Meet de 45 min 'Démo NLP' sans invitation auto, puis envoie un mail à sarah@esgi.fr avec le lien et demande-lui de préparer les slides MLflow. »

```json
{
  "reasoning": "1) Vérifier 2026-12-02 15:00 pendant 45 min. 2) Si libre, créer 'Démo NLP' avec send_updates='none'. 3) Si libre, mail à sarah@esgi.fr avec {{meet_link}}.",
  "intent": "meeting_and_email",
  "actions": [
    {"step": 1, "tool_name": "check_availability", "condition": "always",
     "arguments": {"date": "2026-12-02", "start_time": "15:00", "duration_minutes": 45}},
    {"step": 2, "tool_name": "create_meeting", "condition": "if_available",
     "arguments": {"title": "Démo NLP", "date": "2026-12-02", "start_time": "15:00", "duration_minutes": 45,
                   "attendees": ["sarah@esgi.fr"], "description": "Démo pipeline et MLflow", "send_updates": "none"}},
    {"step": 3, "tool_name": "send_email", "condition": "if_available",
     "arguments": {"to": "sarah@esgi.fr", "subject": "Démo NLP - lien Meet et slides MLflow",
                   "body": "Salut Sarah, voici le lien Meet pour notre démo mercredi à 15h : {{meet_link}}. Peux-tu préparer les slides MLflow ?"}}
  ],
  "clarification_question": null
}
```

Règles executor : si step 1 renvoie `is_available=false` → steps `if_available` = `skipped_conflict`, statut `conflict`.
Si `{{meet_link}}` est présent sans `create_meeting` réussi avant → erreur explicite.

## 8. Prompts

`prompts.py` contient `PROMPT_V1` (zero-shot) et `PROMPT_V2` (règles + 4 exemples few-shot + reasoning).
Variables remplies en Python : `{today}`, `{weekday}`, `{tomorrow}`, `{friday}`… Utiliser `.replace()` plutôt que `.format()` pour ne pas casser `{{meet_link}}`.
Règles V2 : dates relatives → ISO ; durée par défaut 30 min ; "si libre" → check puis `if_available` ; mail perso après Meet → `send_updates="none"` + `{{meet_link}}` ; info manquante → `actions=[]` + question ; hors-sujet → `out_of_scope` ; ne jamais inventer d'e-mail.
`temperature=0` pour la reproductibilité.

## 9. Données

- `mock_calendar.json` : référence lundi 30/11/2026 ; ex. mardi 01/12 Cours NLP 09:00–12:30, Point alternance 14:00–15:00 ; quelques événements mer–ven.
- `router_train.csv` : ~150–200 lignes équilibrées `query,label`.
- `eval_dataset.json` : 30–40 cas, chacun avec `query`, `expected_intent`, `expected_tools` (liste ordonnée), `expected_args` (champs critiques), `expected_status`, `reference_email_body` (si mail). Couvre : créneau libre, créneau occupé, création directe, chaînage bloqué, chaînage réussi, requête incomplète, hors-sujet, mail seul, Meet + mail.

## 10. Évaluation MLflow

Métriques :
1. `plan_tool_accuracy` — bonne séquence d'outils.
2. `args_exact_match` — date, start_time, duration_minutes, to, send_updates.
3. `execution_accuracy` — overall_status, is_available, meet_link présent, email envoyé.
4. `intent_accuracy`, `email_cosine_mean`, `latency_ms_mean`, `tokens_total`, `cost_usd`, `json_valid_rate`, `self_correction_rate`.

Runs (une seule variable change à chaque fois) :

| Run | Modèle | Prompt | Router TD1 | Auto-correction |
|---|---|---|---|---|
| `r1_v1_zeroshot_20b` | gpt-oss-20b | V1 | non | non |
| `r2_v2_fewshot_20b` | gpt-oss-20b | V2 | non | non |
| `r3_v2_fewshot_120b` | gpt-oss-120b | V2 | non | non |
| `r4_v2_router` | meilleur de r2/r3 | V2 | oui | non |
| `r5_v2_router_selfcorr` | idem | V2 | oui | oui |

Cache désactivé pendant `evaluate`. Artefacts loggés : plans JSON, rapports, prompt utilisé.

## 11. CLI

```bash
uv run python -m src.main train-router
uv run python -m src.main run --query "Suis-je libre demain à 10h ?" --mode mock --model openai/gpt-oss-20b --prompt v2
uv run python -m src.main run --json-file examples/demo_plan.json --mode mock
uv run python -m src.main evaluate --model openai/gpt-oss-120b --prompt v2 --router --self-correct --run-name r5_v2_router_selfcorr
uv run mlflow ui
```

## 12. Mode live : prérequis Google

1. Projet Google Cloud ; activer Calendar API + Gmail API.
2. Écran de consentement OAuth « External », mode Testing, ajouter son Gmail en *Test users*.
3. Scopes : `calendar.events`, `gmail.send`.
4. ID client OAuth « Application de bureau » → `credentials.json`.
5. Premier lancement → navigateur → `token.json` (supprimer si les scopes changent).
6. Utiliser un compte Gmail de test pour la démo.

## 13. Planning

- **Jalon 01/12/2026** : schémas, Calendar MCP mock, executor + `--json-file`, orchestrator V1 (20b), ~15 cas annotés, run `r1` dans MLflow.
- **Rendu 07/01/2027** : Gmail MCP, prompt V2, runs r2–r5, router TD1, regex TD2, cosinus TD4, mode live, notebook d'analyse d'erreurs.

## 14. Consignes pour Claude Code

- Python 3.11+, `uv`, type hints, code en anglais, commentaires/README en français.
- Ne jamais commiter `.env`, `credentials.json`, `token.json`.
- Écrire d'abord `schemas` + `executor` + tests pytest sur des plans JSON fixes, avant tout appel LLM.
- Garder le mode mock 100 % déterministe (aucun appel réseau).
