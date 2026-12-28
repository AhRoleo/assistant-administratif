"""Configuration centrale : lecture du .env et constantes du projet."""

from __future__ import annotations

import os
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

# --- Chemins ---------------------------------------------------------------
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
CACHE_PATH = DATA_DIR / "cache" / "llm_cache.json"
MOCK_CALENDAR_PATH = Path(os.getenv("MOCK_CALENDAR_PATH", DATA_DIR / "mock_calendar.json"))
OUTBOX_PATH = Path(os.getenv("OUTBOX_PATH", DATA_DIR / "outbox.json"))
ROUTER_TRAIN_PATH = DATA_DIR / "router_train.csv"
ROUTER_MODEL_PATH = MODELS_DIR / "intent_router.joblib"
EVAL_DATASET_PATH = DATA_DIR / "eval_dataset.json"
EVAL_RESULTS_DIR = DATA_DIR / "eval_results"
REACT_RUNS_DIR = DATA_DIR / "react_runs"
CREDENTIALS_PATH = ROOT_DIR / "credentials.json"
TOKEN_PATH = ROOT_DIR / "token.json"

# --- Fuseau / dates --------------------------------------------------------
TIMEZONE = "Europe/Paris"
TZ = ZoneInfo(TIMEZONE)
MOCK_REFERENCE_DATE = date(2026, 11, 30)  # lundi, référence de data/mock_calendar.json

# --- LLM (Groq, endpoint compatible OpenAI) --------------------------------
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
SMALL_MODEL = "openai/gpt-oss-20b"
LARGE_MODEL = "openai/gpt-oss-120b"
AVAILABLE_MODELS = (SMALL_MODEL, LARGE_MODEL)

# Tarifs publics Groq en $ / million de tokens (indicatifs, à vérifier sur groq.com/pricing).
# En free tier le coût réel est 0 : on calcule le coût "théorique" pour comparer les runs.
PRICING_USD_PER_MTOK: dict[str, dict[str, float]] = {
    SMALL_MODEL: {"input": 0.075, "output": 0.30},
    LARGE_MODEL: {"input": 0.15, "output": 0.60},
}

TEMPERATURE = 0.0
MAX_RATE_LIMIT_RETRIES = 6

# --- Router TD1 ------------------------------------------------------------
# On ne coupe vers out_of_scope que si le router est assez sûr de lui :
# un faux "hors-sujet" fait perdre une vraie demande, c'est plus grave que l'inverse.
ROUTER_OUT_OF_SCOPE_THRESHOLD = 0.6


def get_mode() -> str:
    mode = os.getenv("MODE", "mock").strip().lower()
    if mode not in {"mock", "live"}:
        raise ValueError(f"MODE invalide : {mode!r} (attendu : mock ou live)")
    return mode


def get_default_model() -> str:
    return os.getenv("MODEL", SMALL_MODEL).strip()


def get_default_prompt_version() -> str:
    return os.getenv("PROMPT_VERSION", "v2").strip().lower()


def get_reasoning_effort() -> str:
    return os.getenv("REASONING_EFFORT", "low").strip().lower()


def get_groq_api_key() -> str:
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key or key == "gsk_xxx":
        raise RuntimeError(
            "GROQ_API_KEY manquante : renseigne-la dans le fichier .env (voir .env.example)."
        )
    return key


def get_mlflow_tracking_uri() -> str:
    return os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db").strip()


def get_mlflow_artifact_root() -> Path:
    return Path(os.getenv("MLFLOW_ARTIFACT_ROOT", ROOT_DIR / "mlartifacts")).resolve()


def get_reference_date(override: str | None = None) -> date:
    """Date "aujourd'hui" utilisée pour résoudre les dates relatives.

    Priorité : argument CLI > REFERENCE_DATE du .env > date réelle (Europe/Paris).
    """
    raw = override if override is not None else os.getenv("REFERENCE_DATE", "")
    raw = (raw or "").strip()
    if raw:
        return date.fromisoformat(raw)
    return datetime.now(TZ).date()


FRENCH_WEEKDAYS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]


def french_weekday(d: date) -> str:
    return FRENCH_WEEKDAYS[d.weekday()]


def next_weekday(d: date, weekday: int) -> date:
    """Prochain jour `weekday` (0 = lundi) strictement après `d`."""
    delta = (weekday - d.weekday()) % 7 or 7
    return d + timedelta(days=delta)
