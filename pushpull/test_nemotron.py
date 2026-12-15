"""Real Pipecat turn and private local fixture. No credentials or microphones."""

import asyncio
import io
import tempfile
import unittest
import wave
from pathlib import Path

import aiohttp
from aiohttp import web

from .agent import recognition, transcribe
from .nemotron import MODELS, OneTurnNemotron


class Batch(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.expected = MODELS["en"][1]
        self.model = ".nemotron-speech-streaming-en-0.6b.q8_0.gguf"
        self.posts = []
        self.reply = lambda: web.json_response({"text": " All done. "})
        self.started = asyncio.Event()
        self.resume = asyncio.Event()
        self.resume.set()

        async def models(request):
            return web.json_response(
                {
                    "data": [
                        {
                            "id": self.model,
                            "capability": "transcription",
                            "device": "cpu",
                        }
                    ]
                }
            )

        async def receive(request):
            fields = await request.post()
            with wave.open(io.BytesIO(fields["file"].file.read()), "rb") as wav:
                self.posts.append(
                    (
                        fields["model"],
                        fields["language"],
                        wav.getparams()[:3],
                        wav.readframes(wav.getnframes()),
                    )
                )
            self.started.set()
            await self.resume.wait()
            return self.reply()

        app = web.Application()
        app.router.add_get("/v1/models", models)
        app.router.add_post("/v1/audio/transcriptions", receive)
        root = tempfile.TemporaryDirectory(dir="/private/tmp")
        self.addCleanup(root.cleanup)
        path = str(Path(root.name) / "stt")
        runner = web.AppRunner(app, shutdown_timeout=1)
        await runner.setup()
        self.addAsyncCleanup(runner.cleanup)
        await web.UnixSite(runner, path).start()
        self.client = aiohttp.ClientSession(connector=aiohttp.UnixConnector(path=path))
        self.addAsyncCleanup(self.client.close)
        self.pcm = b"\xfa\x01" * 35456

    async def request(self):
        self.stats = {}
        self.service = OneTurnNemotron(self.client, self.expected)
        return await transcribe(self.pcm, self.service, self.stats)

    async def test_one_complete_wave(self):
        self.assertEqual(await self.request(), "All done.")
        self.assertEqual(self.posts, [(self.expected, "en", (1, 2, 16000), self.pcm)])
        self.assertEqual((self.stats["blocks"], self.stats["sttTailMS"]), (1, 0))

    async def test_wrong_model_and_mixed_providers(self):
        self.model = "air-traffic-control"
        with self.assertRaises(ConnectionError):
            await self.request()
        self.assertFalse(self.posts)
        with self.assertRaises(ValueError):
            async with recognition("unused", nemotron="en"):
                self.fail()

    async def test_gpu_request_cannot_fall_back_to_cpu(self):
        service = OneTurnNemotron(self.client, self.expected, "cuda")
        with self.assertRaises(ConnectionError):
            await transcribe(self.pcm, service, {})
        self.assertFalse(self.posts)

    async def test_no_redirect(self):
        self.reply = lambda: web.Response(
            status=307, headers={"Location": "/v1/audio/transcriptions"}
        )
        with self.assertRaises(ConnectionError):
            await self.request()
        self.assertEqual(len(self.posts), 1)
        self.assertEqual(self.stats["asrFailure"], "transport")

    async def test_bad_results(self):
        for text in ["", None, 42, "a" * 8001]:
            self.reply = lambda: web.json_response({"text": text})
            with self.assertRaises(ValueError):
                await self.request()
            self.assertEqual(self.stats["asrFailure"], "invalid")
        self.reply = lambda: web.Response(
            body=b"x" * 32769, content_type="application/json"
        )
        with self.assertRaises(ValueError):
            await self.request()

    async def test_cancel_in_flight(self):
        self.resume.clear()
        task = asyncio.create_task(self.request())
        try:
            await asyncio.wait_for(self.started.wait(), 3)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(task, 3)
            self.assertTrue(self.service.result.done())
        finally:
            self.resume.set()
        self.assertEqual(len(self.posts), 1)


class Deadline(unittest.IsolatedAsyncioTestCase):
    async def test_timeout_cancels_pending_request(self):
        from unittest.mock import patch

        service = OneTurnNemotron(None, "fixture")
        cancelled = asyncio.Event()

        async def blocked(audio):
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        service._request = blocked
        short = asyncio.timeout(0.025)
        with patch("asyncio.timeout", return_value=short):
            self.assertEqual([f async for f in service.run_stt(b"ab")], [])
        self.assertTrue(cancelled.is_set())
        self.assertEqual(service.failure, "timeout")
        self.assertIsNone(await service.finish())
