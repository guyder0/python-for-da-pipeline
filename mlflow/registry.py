import mlflow


def _get_model(client, name, version):
    model = client.get_model_version(name, version)
    return {
        "model_name": name, "model_version": model.version,
        "run_id": model.run_id,
        "test_f1": client.get_run(model.run_id).data.metrics["test_f1"],
    }


def replace_best():
    client = mlflow.MlflowClient()
    best = None
    lasts = []
    for model in client.search_registered_models():
        aliases = client.get_registered_model(model.name).aliases
        if "best" in aliases:
            best = _get_model(client, model.name, aliases["best"])
        if "last" in aliases:
            lasts.append(_get_model(client, model.name, aliases["last"]))

    winner = best
    for model in lasts:
        if winner is None or model["test_f1"] > winner["test_f1"]:
            winner = model

    replaced = winner != best
    if replaced:
        client.set_registered_model_alias(winner["model_name"], "best", winner["model_version"])
        if best and best["model_name"] != winner["model_name"]:
            client.delete_registered_model_alias(best["model_name"], "best")
    return {"best": winner, "replaced": replaced}
