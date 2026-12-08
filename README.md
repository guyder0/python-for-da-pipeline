wip

# table of contents

- [overview](#overview)
- 

## overview

```
docker compose up
```

create containers:

- postres: database for data warehouse, mlflow and airflow logs
- mlflow: experiment HTTP API, MLflow Tracking UI, PostgreSQL metadata, persistent model artifacts
- airflow: planned
- collector: FastAPI server collecting Russian Steam reviews through `/collect/` and `/collect_json/`

## architecture

Host ports are configured in `.env`:

| Service | Host variable | Default | Container address |
| --- | --- | --- | --- |
| collector | `COLLECTOR_HTTP_PORT` | 8000 | `http://collector:8000` |
| mlflow Tracking/UI | `MLFLOW_HTTP_PORT` | 8001 | `http://mlflow:5000` |
| mlflow experiments and predictions | `MLFLOW_API_HTTP_PORT` | 8002 | `http://mlflow:8000` |
| postgres | `POSTGRES_HOST_PORT` | 5432 | `postgres:5432` |

Changing a host port does not change the address used between containers.

MLflow stores experiment metadata in the `mlflow` PostgreSQL database and model
files in the persistent `./mlflow_artifacts` directory mounted into Docker.
The built-in UI is at http://localhost:8001.

Experiment code inside this service uses the Python SDK directly: metadata goes
to PostgreSQL and artifacts to the local mounted directory, without HTTP tracking.
Select an experiment with `from experiments import set_experiment` and
`set_experiment("experiment_name")` before starting runs; this creates new
experiments with local artifact paths. Existing experiments retain their original
artifact paths. Log complete sklearn pipelines
with `mlflow.sklearn.log_model`, Hugging Face model/tokenizer pipelines with
`mlflow.transformers.log_model`, and custom inference code with `mlflow.pyfunc`.
Include custom code and dependencies when logging a model.

External clients can still use `MLFLOW_TRACKING_URI=http://mlflow:5000` inside
Docker or `http://localhost:8001` on the host. Experiments created through that
server use HTTP artifact storage; local experiment paths require access to the
same mounted directory when loading models from external Python code.

The same container runs a FastAPI application on port 8000. `GET /health` checks
the local Tracking Server. `POST /experiment/catboost?n_trials=20` and
`POST /experiment/rubert?n_trials=5&max_length=128` run experiments and wait for
completion before returning the run ID, model name/version and metrics. Query
parameters are optional; the examples show their defaults. Training runs in
worker threads so the health endpoint remains responsive. Experiment
implementations live under `mlflow/experiments/`. FastAPI starts and stops
Tracking Server through its application lifespan.

`POST /replace_best` compares all `last` versions with the single current global
`best` by logged `test_f1`. When a candidate wins, it moves the `best` alias from
the previous model name to the winning model name.
Ties preserve the current `best`, including when newer `last` versions score
lower. The response contains the winning model name/version, run ID, test F1 and
`replaced`; when no candidates exist it returns `{"best": null, "replaced": false}`.

`POST /replace_best` also starts the winning model with `mlflow models serve`
on localhost port 9000 in the same container and waits until it is ready. Changing the winner
restarts this server; an unchanged, running model is left in place. If no model
exists, the model server is not started. After a container restart, call
`/replace_best` again to start serving the saved best model.

Send predictions to `POST http://localhost:8002/invocations` on the host
or `POST http://mlflow:8000/invocations` inside Docker, with JSON
`{"inputs": ["отличная игра"]}`. This uses MLflow's native response format:
`predictions` contains booleans for both CatBoost and RuBERT, for example
`{"predictions": [true]}`. Both experiments save complete sklearn pipelines with
`mlflow.sklearn.log_model`. RuBERT's `_pipeline()` in `experiments/rubert.py`
contains its classifier, which returns boolean predictions. Its code, trained
weights and tokenizer are serialized inside the saved pipeline.
Dependencies are installed by the Docker image; model logging uses
`pip_requirements=[]` to skip automatic dependency collection. Serving uses
the container environment through `--env-manager local`.
Previously registered RuBERT versions keep
their original response format; run the experiment again to register the new pipeline.
FastAPI forwards the request to the running model on localhost:9000 and preserves
its response body, status and content type. If the model is not running or its
server is unreachable, the API returns HTTP 503. During model switches it also
returns 503 until the new server is ready. Port 9000 is not published by Docker;
predictions use the same public API port as experiments.

Both experiments use `mlflow/experiments/common.py` for data splits, Optuna,
validation/test metrics, final retraining, and registration with the `last` alias.
Their model builders expose the same `fit(texts, labels)` and `predict(texts)`
interface; each experiment defines its own pipeline and hyperparameters.

`mlflow/experiments/catboost.py` exposes `start_experiment(n_trials=20)` for use
inside the initialized service. It reads distinct reviews from `datawarehouse`,
splits them into stratified train/validation/test sets (60/20/20), and tunes TF-IDF
and CatBoost parameters with Optuna using validation macro F1. Trials are nested
MLflow runs. The winning configuration is retrained on train + validation and
evaluated on the held-out test set. The complete pipeline is registered as a new
version of `reviews_tfidf_catboost` with `experiment_type=catboost`. The
`last` alias points to the winning pipeline from the latest completed
experiment invocation.

`mlflow/experiments/rubert.py` exposes `start_experiment(n_trials=5, max_length=128)`.
It uses [cointegrated/rubert-tiny](https://huggingface.co/cointegrated/rubert-tiny)
(11.9M parameters). On the first invocation it downloads and registers the
original masked-language model and tokenizer as `rubert-tiny`; subsequent
invocations load that version from MLflow. The author namespace stays in metadata
because registry model names cannot contain `/`. Each trial starts from the same
pretrained weights with a fresh classification head. Optuna selects learning
rate, epochs, batch size and weight decay using validation macro F1. As with
CatBoost, the winner is retrained on train + validation and evaluated on test.
The model and tokenizer are registered as `reviews_rubert`, tagged
`experiment_type=rubert`, and assigned the `last` alias. Texts are truncated to
`max_length` tokens during training and pyfunc inference. The Docker image uses
CPU-only PyTorch.

MLflow [backend store documentation](https://mlflow.org/docs/latest/self-hosting/architecture/backend-store/)
and [artifact storage documentation](https://mlflow.org/docs/latest/self-hosting/architecture/artifact-store/).
