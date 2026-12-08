import mlflow
import mlflow.sklearn
import numpy as np
import optuna
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from database import load_reviews

from . import set_experiment


SEED = 42


def run_experiment(
    experiment_name, model_name, tags, n_trials, build_model, suggest_params,
    extra_params=None, n_startup_trials=10,
):
    texts, labels = load_reviews()
    x_dev, x_test, y_dev, y_test = train_test_split(
        texts, labels, test_size=0.2, stratify=labels, random_state=SEED,
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=SEED,
    )
    experiment_id = set_experiment(experiment_name).experiment_id
    with mlflow.start_run(experiment_id=experiment_id, run_name="optuna", tags=tags) as run:
        mlflow.log_params({
            "n_trials": n_trials, "seed": SEED, "objective": "f1_macro",
            "train_rows": len(x_train), "validation_rows": len(x_val),
            "test_rows": len(x_test), **(extra_params or {}),
        })

        def objective(trial):
            params = suggest_params(trial)
            with mlflow.start_run(
                experiment_id=experiment_id, run_name=f"trial_{trial.number}", nested=True, tags=tags,
            ):
                mlflow.log_params(params)
                model = build_model(params).fit(x_train, y_train)
                predictions = model.predict(x_val)
                score = f1_score(y_val, predictions, average="macro")
                mlflow.log_metrics({
                    "validation_f1": score,
                    "validation_accuracy": accuracy_score(y_val, predictions),
                })
                return score

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=n_startup_trials),
        )
        study.optimize(objective, n_trials=n_trials)

        model = build_model(study.best_params).fit(x_dev, y_dev)
        predictions = model.predict(x_test)
        metrics = {
            "validation_f1": study.best_value,
            "test_f1": f1_score(y_test, predictions, average="macro"),
            "test_accuracy": accuracy_score(y_test, predictions),
        }
        mlflow.log_params(study.best_params)
        mlflow.log_metrics(metrics)
        mlflow.set_tag("best_trial", study.best_trial.number)
        saved = mlflow.sklearn.log_model(
            model, name="pipeline", input_example=np.array(x_dev[:2]),
            serialization_format="cloudpickle", pip_requirements=[],
        )
        version = mlflow.register_model(saved.model_uri, model_name, tags=tags)
        client = mlflow.MlflowClient()
        client.set_registered_model_tag(model_name, "experiment_type", tags["experiment_type"])
        client.set_registered_model_alias(model_name, "last", version.version)
        return {
            "run_id": run.info.run_id, "model_name": model_name,
            "model_version": version.version, **metrics,
        }
