import asyncio
import os
import signal

import httpx


class ModelServer:
    def __init__(self):
        self.lock = asyncio.Lock()
        self.process = None
        self.uri = None

    async def stop(self):
        if self.process is None:
            return
        self.uri = None
        try:
            os.killpg(self.process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            await asyncio.wait_for(self._wait_stopped(), timeout=10)
        except TimeoutError:
            os.killpg(self.process.pid, signal.SIGKILL)
            await self._wait_stopped()
        self.process = None

    async def _wait_stopped(self):
        await self.process.wait()
        while True:
            try:
                _, writer = await asyncio.open_connection("127.0.0.1", 9000)
            except OSError:
                return
            writer.close()
            await writer.wait_closed()
            await asyncio.sleep(0.1)

    async def serve(self, model):
        if model is None:
            return
        uri = f"models:/{model['model_name']}/{model['model_version']}"
        if uri == self.uri and self.process.returncode is None:
            return
        await self.stop()
        self.process = await asyncio.create_subprocess_exec(
            "mlflow", "models", "serve", "-m", uri,
            "--host", "127.0.0.1", "--port", "9000", "--env-manager", "local",
            start_new_session=True,
        )
        try:
            async with asyncio.timeout(120):
                async with httpx.AsyncClient() as client:
                    while self.process.returncode is None:
                        try:
                            response = await client.get("http://127.0.0.1:9000/ping", timeout=2)
                            response.raise_for_status()
                            self.uri = uri
                            return
                        except httpx.HTTPError:
                            await asyncio.sleep(0.25)
                    raise RuntimeError("MLflow model server failed to start; see container logs")
        except (TimeoutError, RuntimeError):
            await self.stop()
            raise
