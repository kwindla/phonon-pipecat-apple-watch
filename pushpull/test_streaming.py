"""Exercise actual TLS, framing, cancellation, and session authentication."""

import asyncio
import base64
import json
import secrets
import time
import unittest

import aiohttp
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .session import Conversation
from .streaming import MEDIA
from .test_session import audio, decode


def seal(cipher, data, aad):
    iv = secrets.token_bytes(12)
    return iv + cipher.encrypt(iv, data, aad)


def record(data, final=False):
    return (len(data) + (32768 if final else 0)).to_bytes(2, "big") + data


class StreamTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls = []

        async def agent(pcm, history, push, stats):
            self.calls.append(pcm)
            push("Test.", final=False)
            return "test"

        self.session = Conversation(agent, lambda **row: None)
        self.client = aiohttp.ClientSession()
        self.server = self.session.serve("127.0.0.1", cancel_disconnected=True)
        config = await self.server.__aenter__()
        self.url = config["url"]
        self.pin = aiohttp.Fingerprint(base64.b64decode(config["pin"]))

    async def asyncTearDown(self):
        self.session.close()
        await self.session.wait()
        await self.client.close()
        await self.server.__aexit__(None, None, None)

    def make(self, samples=40576, **changes):
        s = self.session
        key = secrets.token_bytes(32)
        aes = AESGCM(key)
        payload = base64.b64decode(audio(samples)["audio"])
        self.pcm = decode(payload, samples)
        opening = json.dumps(dict(op="open", sent=time.time(), turn=1)).encode()
        header = seal(s.cipher, opening, s.context + b"/open")
        token = header[:12]
        blocks = []
        for i, offset in enumerate(range(0, len(payload), 160)):
            aad = s.context + b"/frame/" + token + str(i).encode()
            blocks.append(record(seal(aes, payload[offset : offset + 160], aad)))
        commit = dict(
            op="push",
            sent=time.time(),
            samples=samples,
            turn=1,
            chunks=len(blocks),
            unlock=base64.b64encode(key).decode(),
        )
        commit.update(changes)
        tail = seal(
            s.cipher, json.dumps(commit).encode(), s.context + b"/commit/" + token
        )
        return [record(header), *blocks, record(tail, True)]

    async def post(self, data, status):
        async with self.client.post(
            self.url, ssl=self.pin, data=data, headers={"Content-Type": MEDIA}
        ) as r:
            self.assertEqual(r.status, status)
            return await r.read()

    async def test_ordered_and_bound_to_commit(self):
        receipts = []
        self.session.on_open = receipts.append
        blocks = self.make()
        ready = asyncio.Event()
        release = asyncio.Event()

        async def partial():
            yield b"".join(blocks[:-1])
            ready.set()
            await release.wait()
            yield blocks[-1]

        task = asyncio.create_task(self.post(partial(), 200))
        await asyncio.wait_for(ready.wait(), 3)
        async with asyncio.timeout(3):
            while not self.session.seen:
                await asyncio.sleep(0.01)
        self.assertEqual(self.calls, [])
        self.assertEqual(self.session.accepted, 0)
        self.assertEqual(receipts, [1])
        self.assertTrue(self.session.first_request)
        release.set()
        answer = await task
        nonce = blocks[-1][2:14]
        msg = self.session.outbound.decrypt(
            answer[:12], answer[12:], self.session.context + b"/reply/" + nonce
        )
        self.assertEqual(json.loads(msg)["text"], "Test.")
        self.assertEqual(self.calls, [self.pcm])
        await self.post(b"".join(blocks), 409)
        self.assertEqual(self.session.accepted, 1)

    async def test_fail_closed(self):
        for case, status in (
            ("truncate", 400),
            ("reorder", 400),
            ("duplicate", 400),
            ("tag", 400),
            ("splice", 403),
            ("opening", 403),
            ("trailing", 400),
            ("noaudio", 400),
            ("badsize", 400),
        ):
            with self.subTest(case=case):
                parts = self.make()
                if case == "truncate":
                    parts.pop()
                if case == "reorder":
                    parts[1], parts[2] = parts[2], parts[1]
                if case == "duplicate":
                    parts[2] = parts[1]
                if case == "tag":
                    parts[1] = parts[1][:-1] + bytes([parts[1][-1] ^ 1])
                if case == "splice":
                    parts[-1] = self.make()[-1]
                if case == "opening":
                    parts[0] = parts[0][:-1] + bytes([parts[0][-1] ^ 1])
                if case == "trailing":
                    parts.append(b"x")
                if case == "noaudio":
                    parts = [parts[0], parts[-1]]
                if case == "badsize":
                    parts[1] = b"\x11\x00"
                await self.post(b"".join(parts), status)
        for fields in (dict(turn=2), dict(chunks=0), dict(unlock="%%%"), dict(sent=0)):
            await self.post(
                b"".join(self.make(**fields)), 403 if "sent" in fields else 400
            )
        self.assertFalse(self.calls)
        self.assertEqual(self.session.accepted, 0)
        self.assertEqual(self.session.history, [])

    async def test_maximum_recording(self):
        await self.post(b"".join(self.make(samples=480000)), 200)
        self.assertEqual(self.calls, [self.pcm])
