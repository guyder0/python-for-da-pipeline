from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool

from experiments.catboost import start_experiment as start_catboost
from experiments.rubert import start_experiment as start_rubert
from registry import replace_best as update_best_models
from serving import ModelServer
from tracking import start_tracking, stop_tracking


@asynccontextmanager
async def lifespan(app):
    tracking = await start_tracking()
    app.state.model_server = ModelServer()
    try:
        async with (
            httpx.AsyncClient(base_url="http://127.0.0.1:5000", timeout=3) as tracking_client,
            httpx.AsyncClient(base_url="http://127.0.0.1:9000", timeout=60) as model_client,
        ):
            app.state.tracking_client = tracking_client
            app.state.model_client = model_client
            yield
    finally:
        await app.state.model_server.stop()
        await stop_tracking(tracking)


app = FastAPI(lifespan=lifespan)


@app.post("/experiment/catboost")
def experiment_catboost(n_trials: int = 20):
    return start_catboost(n_trials=n_trials)


@app.post("/experiment/rubert")
def experiment_rubert(n_trials: int = 5, max_length: int = 128):
    return start_rubert(n_trials=n_trials, max_length=max_length)


@app.post("/replace_best")
async def replace_best():
    server = app.state.model_server
    async with server.lock:
        result = await run_in_threadpool(update_best_models)
        await server.serve(result["best"])
        return result


@app.get("/health")
async def health():
    try:
        response = await app.state.tracking_client.get("/health")
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=503, detail="MLflow Tracking is unavailable") from exc
    return {"status": "ok"}


@app.post("/invocations")
async def invocations(request: Request):
    server = app.state.model_server
    if server.uri is None or server.process.returncode is not None:
        raise HTTPException(status_code=503, detail="Best model is not running")
    try:
        response = await app.state.model_client.post(
            "/invocations", content=await request.body(),
            headers={"content-type": request.headers.get("content-type", "application/json")},
        )
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=503, detail="Best model server is unavailable") from exc
    return Response(
        content=response.content, status_code=response.status_code,
        media_type=response.headers.get("content-type"),
    )
