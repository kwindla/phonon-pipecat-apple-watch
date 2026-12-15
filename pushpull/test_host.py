"""Exercise the reusable pairing via actual pinned HTTPS and ephemeral keys."""

import asyncio
import base64
import json
import secrets
import time
import unittest

import aiohttp
from aiohttp import web

from .agent import voice_prompt
from .host import Host
from .test_session import audio, confirm


class Repeated(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.events = []
        self.histories = []
        self.hold = asyncio.Event()
        self.hold.set()

        async def agent(pcm, history, push, stats):
            self.histories.append(history)
            push("First. Second. Third. Fourth. Fifth. Sixth. ")
            await self.hold.wait()
            return "Private question"

        self.host = Host(agent, lambda **row: self.events.append(row), duplex=True)
        self.service = self.host.serve("127.0.0.1", start_handler=self.host.start)
        config = await self.service.__aenter__()
        self.pin = aiohttp.Fingerprint(base64.b64decode(config["pin"]))
        self.url = config["url"].rsplit("/", 1)[0]
        self.http = aiohttp.ClientSession()

    async def asyncTearDown(self):
        await self.host.shutdown()
        await self.http.close()
        await self.service.__aexit__(None, None, None)

    def seal(self, session, **fields):
        nonce = secrets.token_bytes(12)
        raw = json.dumps(dict(sent=time.time(), **fields)).encode()
        return nonce + session.cipher.encrypt(nonce, raw, session.context + b"/request")

    async def post(self, path, session, data, status=200):
        async with self.http.post(self.url + path, ssl=self.pin, data=data) as response:
            self.assertEqual(response.status, status)
            if status == 200:
                packet = await response.read()
                return json.loads(
                    session.outbound.decrypt(
                        packet[:12],
                        packet[12:],
                        session.context + b"/reply/" + data[:12],
                    )
                )

    async def start(self, serial):
        data = self.seal(self.host, op="start", turn=serial)
        reply = await self.post("/start", self.host, data)
        self.assertEqual(reply["run"], self.host.child.run)
        self.assertEqual(base64.b64decode(reply["key"]), self.host.child._key)
        self.assertNotEqual(self.host.child._key, self.host._key)
        return self.host.child, data

    async def test_cancel_during_retire_does_not_consume_serial(self):
        from unittest.mock import patch

        with patch.object(self.host, "retire", side_effect=asyncio.CancelledError):
            with self.assertRaises(asyncio.CancelledError):
                await self.host.exchange({"op": "start", "turn": 1})
        self.assertEqual(self.host.serial, 0)
        await self.host.exchange({"op": "start", "turn": 1})
        self.assertEqual(self.host.serial, 1)

    async def test_repeat_after_end_with_long_reply_and_old_traffic(self):
        first, req = await self.start(1)
        await self.post("/start", self.host, req, 409)
        await self.post(
            "/start", self.host, self.seal(self.host, op="start", turn=1), 409
        )
        await self.post(
            "/start", self.host, self.seal(self.host, op="end", turn=2), 400
        )
        await self.post("/turn", self.host, self.seal(self.host, **audio()), 403)
        reply = await self.post("/turn", first, self.seal(first, **audio()))
        parts = [reply["text"]]
        while not reply["last"]:
            reply = await self.post(
                "/turn", first, self.seal(first, op="pull", turn=1, index=len(parts))
            )
            if reply.get("text"):
                parts.append(reply["text"])
        self.assertEqual(len(parts), 6)
        await self.post("/turn", first, self.seal(first, **confirm(*parts)))
        self.assertEqual(len(first.history), 2)
        await self.post(
            "/turn", first, self.seal(first, op="end", turn=2, result=1, stopCause=1)
        )
        second, _ = await self.start(2)
        self.assertFalse(first.history)
        self.assertNotEqual(first._key, second._key)
        await self.post("/turn", first, self.seal(first, op="end", turn=1), 403)
        await self.post("/turn", second, self.seal(second, **audio()))
        self.assertEqual(self.histories, [(), ()])
        self.assertNotIn("Private question", str(self.events))
        self.assertNotIn("Sixth", str(self.events))

    async def test_replace_abandoned_then_expired_session(self):
        self.hold.clear()
        child, _ = await self.start(1)
        await child.exchange(audio())
        old = child.reply
        self.host.idle = 0.025
        second, _ = await self.start(3)
        self.assertTrue(old.task.done())
        self.assertTrue(child.done.is_set())
        await asyncio.wait_for(self.host.monitor, 1)
        self.assertTrue(second.done.is_set())
        self.assertEqual(self.events[-1]["case"], "expired")
        third, _ = await self.start(4)
        self.assertFalse(third.done.is_set())
        self.assertEqual(third.turn, 1)
        with self.assertRaises(web.HTTPConflict):
            await self.host.exchange(dict(op="start", turn=2))


class Instructions(unittest.TestCase):
    def test_speech_and_actual_models(self):
        prompt = voice_prompt("en-cuda", duplex=True)
        for part in (
            "automatic transcripts",
            "Silently",
            "clarifying",
            "Pipecat",
            "Apple Watch",
            "Smart Turn",
            "Silero",
            "Mac",
            "Linux",
            "Nemotron",
            "PhoneLLM",
            "Phonon 4.5M",
            "Reuben",
        ):
            self.assertIn(part, prompt)
        self.assertNotIn("16 words", prompt)
        self.assertNotIn("two short", prompt)
        self.assertNotIn("Nemotron", voice_prompt("gradium"))
        self.assertNotIn("stays on", voice_prompt("en"))
        self.assertIn("3.5 ASR", voice_prompt("3.5"))
