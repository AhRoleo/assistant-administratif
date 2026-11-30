from src.agent.ml_router import IntentRouter, train_router


def test_router_trains_and_routes(tmp_path):
    model_path = tmp_path / "router.joblib"
    metrics = train_router(model_path=model_path)
    assert metrics["cv_accuracy_mean"] > 0.85
    assert metrics["label_counts"]["workspace"] == metrics["label_counts"]["out_of_scope"]

    router = IntentRouter.load(model_path)
    assert router.predict("Donne-moi une recette de crêpes").label == "out_of_scope"
    assert router.predict("Quelle est la météo à Paris demain ?").label == "out_of_scope"
    assert router.predict("Crée un Meet demain à 10h avec alice@esgi.fr").label == "workspace"
    assert router.predict("Envoie un mail à prof@esgi.fr pour l'examen").label == "workspace"
