from datetime import datetime, timezone

import httpx
from airflow.sdk import dag, task


@task
def post(url):
    response = httpx.post(url, timeout=httpx.Timeout(None, connect=30))
    response.raise_for_status()
    result = response.json()
    errors = [game for game in result.get("games", []) if "error" in game]
    if errors:
        raise RuntimeError(f"Collection failed: {errors}")
    return result


@dag(
    schedule="*/5 * * * *",
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    catchup=False,
    max_active_runs=1,
    max_active_tasks=1,
)
def reviews():
    collect = post.override(task_id="collect")("http://collector:8000/collect")
    catboost = post.override(task_id="catboost")("http://mlflow:8000/experiment/catboost")
    replace_best = post.override(task_id="replace_best")("http://mlflow:8000/replace_best")
    collect >> catboost >> replace_best


reviews()
