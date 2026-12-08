from catboost import CatBoostClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

from .common import SEED, run_experiment


MODEL_NAME = "reviews_tfidf_catboost"
TAGS = {"experiment_type": "catboost", "features": "tfidf"}


def _pipeline(params):
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=params["max_features"],
            ngram_range=(1, params["ngram_max"]),
            sublinear_tf=True,
        )),
        ("catboost", CatBoostClassifier(
            iterations=params["iterations"],
            depth=params["depth"],
            learning_rate=params["learning_rate"],
            l2_leaf_reg=params["l2_leaf_reg"],
            loss_function="Logloss",
            random_seed=SEED,
            verbose=False,
            allow_writing_files=False,
        )),
    ])


def _parameters(trial):
    return {
        "max_features": trial.suggest_int("max_features", 5000, 20000, step=5000),
        "ngram_max": trial.suggest_int("ngram_max", 1, 2),
        "iterations": trial.suggest_int("iterations", 100, 400, step=100),
        "depth": trial.suggest_int("depth", 4, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 0.1, 10.0, log=True),
    }


def start_experiment(n_trials=10):
    return run_experiment(
        "tfidf_catboost", MODEL_NAME, TAGS, n_trials,
        build_model=_pipeline, suggest_params=_parameters,
    )
