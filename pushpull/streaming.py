"""Bounded encrypted upload. The audio key is released only on local acceptance."""

import asyncio
import base64
import binascii
import json
import time

from aiohttp import web
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .agent import ms

MEDIA = "application/vnd.phonon.stream"


def opened(session, body, suffix):
    nonce = body[:12]
    try:
        raw = session.cipher.decrypt(nonce, body[12:], session.context + suffix)
        msg = json.loads(raw)
        now = time.time()
        if (
            not isinstance(msg, dict)
            or type(msg.get("turn")) is not int
            or type(msg.get("sent")) not in (int, float)
            or not abs(now - msg["sent"]) < 60
        ):
            raise ValueError()
    except (InvalidTag, ValueError, OverflowError, RecursionError):
        raise web.HTTPForbidden() from None
    session.seen = {n: t for n, t in session.seen.items() if t > now - 121}
    if nonce in session.seen or len(session.seen) >= 2048:
        raise web.HTTPConflict()
    session.seen[nonce] = now
    return nonce, msg


async def read_stream(session, request, start, timings):
    if "Content-Encoding" in request.headers or request.query_string:
        raise web.HTTPBadRequest()
    reader = request.content
    total = 0

    async def record():
        nonlocal total
        header = int.from_bytes(await reader.readexactly(2), "big")
        size = header & 0x7FFF
        total += size + 2
        if not 28 <= size <= 4096 or total > 90000:
            raise web.HTTPBadRequest()
        return bool(header & 0x8000), await reader.readexactly(size)

    try:
        async with asyncio.timeout(38):
            async with asyncio.timeout(6):
                final, block = await record()
                token, initial = opened(session, block, b"/open")
                if final or initial.get("op") != "open":
                    raise web.HTTPBadRequest()
                if (
                    session.done.is_set()
                    or initial["turn"] != session.turn
                    or session.reply
                ):
                    raise web.HTTPConflict()
            session.stream_opened(initial["turn"])
            timings["macOpenMS"] = ms(start)
            frames = []
            while True:
                final, block = await record()
                if final:
                    break
                if len(frames) >= 400 or len(block) <= 28 or (len(block) - 28) % 40:
                    raise web.HTTPBadRequest()
                if not frames:
                    timings["macFirstChunkMS"] = ms(start)
                timings["macLastChunkMS"] = ms(start)
                frames.append(block)
            if await reader.read(1) or not frames:
                raise web.HTTPBadRequest()
            timings["macBodyMS"] = ms(start)
            timings["macChunks"] = len(frames)
            nonce, msg = opened(session, block, b"/commit/" + token)
            if (
                msg.get("op") != "push"
                or msg["turn"] != initial["turn"]
                or type(msg.get("chunks")) is not int
                or msg["chunks"] != len(frames)
                or not isinstance(msg.get("unlock"), str)
            ):
                raise web.HTTPBadRequest()
            key = base64.b64decode(msg.pop("unlock"), validate=True)
            if len(key) != 32:
                raise web.HTTPBadRequest()
            cipher = AESGCM(key)
            prefix = session.context + b"/frame/" + token
            payload = b"".join(
                cipher.decrypt(frame[:12], frame[12:], prefix + str(i).encode())
                for i, frame in enumerate(frames)
            )
            return nonce, msg, payload
    except TimeoutError:
        raise web.HTTPRequestTimeout() from None
    except (asyncio.IncompleteReadError, ValueError, binascii.Error, InvalidTag):
        raise web.HTTPBadRequest() from None
