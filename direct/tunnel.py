"""One temporary ngrok HTTPS endpoint. Keep agent logs and credentials off-device."""

import asyncio
from contextlib import asynccontextmanager
import json
import re


async def _origin(stream):
    async for line in stream:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("msg") == "started tunnel":
            origin = row.get("url", "")
            if not re.fullmatch(r"https://[a-z0-9-]{1,63}\.ngrok\.app", origin):
                raise ValueError("Expected an ngrok.app HTTPS endpoint")
            return origin
    raise RuntimeError("ngrok stopped before opening the tunnel")


@asynccontextmanager
async def tunnel(port):
    agent = await asyncio.create_subprocess_exec(
        "ngrok",
        "http",
        f"http://127.0.0.1:{port}",
        "--inspect=false",
        "--log=stdout",
        "--log-format=json",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        origin = await asyncio.wait_for(_origin(agent.stdout), 15)

        # Drain logs without recording the endpoint or request metadata.
        async def drain():
            while await agent.stdout.read(8192):
                pass

        reader = asyncio.create_task(drain())
        try:
            yield origin
        finally:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
    finally:
        if agent.returncode is None:
            try:
                agent.terminate()
            except ProcessLookupError:
                pass
        try:
            await asyncio.wait_for(agent.wait(), 5)
        except TimeoutError:
            agent.kill()
            await agent.wait()
