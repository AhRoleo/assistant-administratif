import pytest

from src.agent.entities import extract_entities, regex_vs_llm
from src.schemas.models import ActionPlan
from tests.conftest import load_example


@pytest.mark.parametrize("query, times, durations", [
    ("Suis-je libre demain à 15h ?", ["15:00"], []),
    ("Vérifie ma dispo vendredi à 15h30 pour 45 minutes.", ["15:30"], [45]),
    ("Réunion à 15:00 pendant 1h", ["15:00"], [60]),
    ("Crée un Meet de 1h30 jeudi à 9h", ["09:00"], [90]),
    ("Un Meet 'Daily' lundi à 9h15 de 15 minutes", ["09:15"], [15]),
    ("Si je suis libre demain à 9h30, crée un Meet d'une demi-heure", ["09:30"], [30]),
    ("Programme un point d'une heure à midi", ["12:00"], [60]),
    ("Bloque de 14h à 15h30 jeudi", ["14:00"], [90]),
    ("Organise une réunion 'Sprint review' d'1h à 10h", ["10:00"], [60]),
    ("Rendez-vous pour 15h demain", ["15:00"], []),
])
def test_times_and_durations(query, times, durations):
    ents = extract_entities(query)
    assert ents.times == times
    assert ents.durations == durations


def test_emails_are_extracted_and_not_confused_with_times():
    ents = extract_entities("Envoie à paul.martin2@esgi.fr et LEA@esgi.fr à 10h")
    assert ents.emails == ["paul.martin2@esgi.fr", "lea@esgi.fr"]
    assert ents.times == ["10:00"]


def test_no_entities():
    assert extract_entities("Donne-moi une recette de crêpes").is_empty()


def test_regex_vs_llm_agreement_on_demo():
    query = ("Vérifie si je suis libre mercredi 2 décembre à 15h. Si oui, crée un Meet de 45 min "
             "'Démo NLP', puis envoie un mail à sarah@esgi.fr avec le lien.")
    plan = ActionPlan.model_validate(load_example("demo_plan.json"))
    assert regex_vs_llm(extract_entities(query), plan) == (3, 3)
    assert regex_vs_llm(extract_entities(query), None) == (0, 3)
