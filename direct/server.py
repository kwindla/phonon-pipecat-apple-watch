"""One short-lived, authenticated HTTPS session owned by the pipeline process."""

import asyncio
import base64
from contextlib import asynccontextmanager
import secrets
import uuid

from aiohttp import web

from .tls import identity

MAX_BODY = 131072


async def read_request(request, limit=MAX_BODY):
    if (
        request.content_type != "application/octet-stream"
        or "Content-Encoding" in request.headers
        or request.query_string
        or not 28 <= (request.content_length or 0) <= limit
    ):
        raise web.HTTPBadRequest()
    try:
        async with asyncio.timeout(5):
            return await request.read()
    except TimeoutError:
        raise web.HTTPRequestTimeout()


class Endpoint:
    def __init__(self):
        self.run = str(uuid.uuid4()).upper()
        self._key = secrets.token_bytes(32)

    @asynccontextmanager
    async def serve(
        self,
        host,
        *,
        ngrok=False,
        cancel_disconnected=False,
        start_handler=None,
    ):
        from contextlib import nullcontext

        if ngrok:
            if host != "127.0.0.1":
                raise ValueError("ngrok requires loopback")
            from .tunnel import tunnel

            # The TLS terminator forwards only authenticated ciphertext to loopback.
            context, pin = None, None
            prefix = "/" + secrets.token_hex(16)
        else:
            context, pin = identity(host)
            prefix = ""
        app = web.Application(client_max_size=MAX_BODY + 1)
        app.router.add_post(prefix + "/turn", self._poll)
        if start_handler is not None:
            app.router.add_post(prefix + "/start", start_handler)
        runner = web.AppRunner(
            app,
            access_log=None,
            auto_decompress=False,
            shutdown_timeout=2,
            handler_cancellation=cancel_disconnected,
            keepalive_timeout=30,
        )
        await runner.setup()
        try:
            site = web.TCPSite(runner, host, 0, ssl_context=context)
            await site.start()
            port = runner.addresses[0][1]
            origin = tunnel(port) if ngrok else nullcontext(f"https://{host}:{port}")
            async with origin as base:
                yield dict(
                    url=f"{base}{prefix}/turn",
                    pin=pin,
                    ngrok=ngrok,
                    run=self.run,
                    key=base64.b64encode(self._key).decode(),
                )
        finally:
            await runner.cleanup()
