import asyncio
import os

import mlflow
from sqlalchemy import URL


async def start_tracking():
    backend = URL.create(
        "postgresql+psycopg",
        username=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
        host=os.getenv("POSTGRES_HOST", "postgres"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        database="mlflow",
    )
    backend_uri = backend.render_as_string(hide_password=False)
    os.environ["MLFLOW_BACKEND_STORE_URI"] = backend_uri
    mlflow.set_tracking_uri(backend_uri)
    #mlflow.set_registry_uri(backend_uri)
    return await asyncio.create_subprocess_exec(
        "mlflow", "server",
        "--host", "0.0.0.0",
        "--port", "5000",
        "--backend-store-uri", backend_uri,
        "--serve-artifacts",
        "--artifacts-destination", "/mlflow/artifacts",
    )


async def stop_tracking(process):
    if process.returncode is None:
        process.terminate()
        try:
            await asyncio.wait_for(process.wait(), timeout=10)
        except TimeoutError:
            process.kill()
            await process.wait()
