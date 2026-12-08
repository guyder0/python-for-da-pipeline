import mlflow


def set_experiment(name):
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=f"file:///mlflow/artifacts/{name}")
    return mlflow.set_experiment(name)
