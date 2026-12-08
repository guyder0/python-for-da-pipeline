from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import mlflow.transformers
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import Pipeline
from transformers import (
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    pipeline,
    set_seed,
)

from . import set_experiment
from .common import SEED, run_experiment


HF_MODEL = "cointegrated/rubert-tiny"
BASE_NAME = "rubert-tiny"
MODEL_NAME = "reviews_rubert"
TAGS = {"experiment_type": "rubert", "base_model": HF_MODEL}


def _load_base_model(experiment_id):
    client = mlflow.MlflowClient()
    versions = client.search_model_versions(f"name = '{BASE_NAME}'")
    if versions:
        version = min(versions, key=lambda version: int(version.version))
    else:
        with mlflow.start_run(
            experiment_id=experiment_id, run_name="download_base", nested=True, tags=TAGS,
        ):
            saved = mlflow.transformers.log_model(
                transformers_model=pipeline("fill-mask", model=HF_MODEL, device=-1),
                name="base", task="fill-mask", save_pretrained=True,
                metadata={"huggingface_id": HF_MODEL},
                pip_requirements=[],
            )
            version = mlflow.register_model(
                saved.model_uri, BASE_NAME, tags={"model_role": "pretrained"},
            )
    return mlflow.transformers.load_model(
        f"models:/{BASE_NAME}/{version.version}", return_type="components",
    )


def _pipeline(params, tokenizer, root, max_length):
    class RuBertClassifier(ClassifierMixin, BaseEstimator):
        def fit(self, texts, labels):
            set_seed(SEED)
            tokens = tokenizer(texts, truncation=True, max_length=max_length)
            data = [
                {**{name: values[i] for name, values in tokens.items()}, "labels": int(label)}
                for i, label in enumerate(labels)
            ]
            model = AutoModelForSequenceClassification.from_pretrained(
                root / "base", num_labels=2, local_files_only=True,
                id2label={0: "negative", 1: "positive"},
                label2id={"negative": 0, "positive": 1},
            )
            trainer = Trainer(
                model=model,
                args=TrainingArguments(
                    output_dir=str(root / "training"), **params,
                    seed=SEED, data_seed=SEED,
                    save_strategy="no", logging_strategy="no", report_to=[],
                ),
                train_dataset=data, processing_class=tokenizer,
                data_collator=DataCollatorWithPadding(tokenizer),
            )
            trainer.train()
            self.pipeline_ = pipeline(
                "text-classification", model=trainer.model.cpu().eval(),
                tokenizer=tokenizer, device=-1,
            )
            self.classes_ = np.array([False, True])
            return self

        def predict(self, texts):
            results = self.pipeline_(
                list(texts), batch_size=32, truncation=True, max_length=max_length,
            )
            return np.array([row["label"] == "positive" for row in results])

    return Pipeline([("rubert", RuBertClassifier())])


def _parameters(trial):
    return {
        "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True),
        "num_train_epochs": trial.suggest_int("num_train_epochs", 1, 3),
        "per_device_train_batch_size": trial.suggest_categorical("per_device_train_batch_size", [8, 16]),
        "weight_decay": trial.suggest_float("weight_decay", 0.0, 0.1),
    }


def start_experiment(n_trials=5, max_length=128):
    with TemporaryDirectory() as directory:
        root = Path(directory)

        experiment_id = set_experiment("rubert_reviews").experiment_id
        base = _load_base_model(experiment_id)
        base["model"].save_pretrained(root / "base")
        tokenizer = base["tokenizer"]
        del base

        return run_experiment(
            "rubert_reviews", MODEL_NAME, TAGS, n_trials,
            build_model=lambda params: _pipeline(params, tokenizer, root, max_length),
            suggest_params=_parameters,
            extra_params={"max_length": max_length}, n_startup_trials=2,
        )
