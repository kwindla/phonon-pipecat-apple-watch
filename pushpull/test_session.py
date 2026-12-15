"""Offline integration checks with pinned TLS, real Opus and in-memory transcripts."""

import asyncio
import base64
import json
import secrets
import time
import unittest

import aiohttp
from aiohttp import web
from cryptography.exceptions import InvalidTag
from direct.fixtures import packets
from direct.opus import Decoder
from .agent import decode
from .session import Conversation, digest


def audio(samples=4000, turn=1):
    encoded = b"".join(packets(1, (samples + 423) // 320, 20))
    return dict(
        op="push", turn=turn, audio=base64.b64encode(encoded).decode(), samples=samples
    )


def confirm(*texts, turn=1):
    return dict(
        op="played",
        turn=turn,
        digests=[digest(s) for s in texts],
        metrics=dict(durationMS=800, pcmMS=12, renderMS=90),
    )


class Tests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.rows = []
        self.calls = []
        self.gate = asyncio.Event()
        self.final = asyncio.Event()
        self.fail = False
        self.final_text = "Second sentence."

        async def answer(pcm, history, push, stats):
            self.calls.append((len(pcm), history))
            try:
                push("First sentence. ")
                await self.gate.wait()
                if self.fail:
                    raise ValueError("Failure after first reply")
                push(self.final_text)
                return "Question"
            finally:
                self.final.set()

        self.s = Conversation(answer, lambda **row: self.rows.append(row))
        self.do = self.s.exchange

    async def asyncTearDown(self):
        self.s.close()
        await self.s.wait()

    async def test_interrupt_retires_pending_reply_and_rejects_late_work(self):
        self.s.duplex = True
        await self.do(audio())
        old = self.s.reply
        old.transcribed("Keep this question.")
        pending = asyncio.create_task(self.do(dict(op="pull", turn=1, index=1)))
        await asyncio.sleep(0)
        self.assertTrue(old.pending)
        msg = dict(
            op="interrupt",
            turn=1,
            metrics=dict(speechAtMS=400, stopWorkMS=5, monitorBatches=9),
        )
        self.assertEqual(await self.do(msg), dict(last=True))
        with self.assertRaises(web.HTTPConflict):
            await pending
        self.assertTrue(self.final.is_set())
        self.assertTrue(old.task.done())
        self.assertEqual((self.s.turn, self.s.confirmed, self.s.interrupted), (2, 0, 1))
        self.assertEqual(
            self.s.history,
            [
                dict(role="user", content="Keep this question."),
                dict(role="assistant", content="[Response interrupted by user]"),
            ],
        )
        self.assertNotIn("question", str(self.rows))
        self.assertNotIn("First sentence.", str(self.s.history))
        self.gate.set()
        await self.do(audio(turn=2))
        for late in (msg, confirm("First sentence."), dict(op="pull", turn=1, index=1)):
            with self.assertRaises(web.HTTPConflict):
                await self.do(late)
        await self.do(dict(op="pull", turn=2, index=1))
        await self.do(confirm("First sentence.", "Second sentence.", turn=2))
        self.assertEqual((self.s.confirmed, self.s.interrupted), (1, 1))

    async def test_interrupt_requires_duplex_and_clean_receipt(self):
        self.gate.set()
        await self.do(audio())
        msg = dict(
            op="interrupt",
            turn=1,
            metrics=dict(speechAtMS=800, stopWorkMS=1, monitorBatches=10),
        )
        with self.assertRaises(web.HTTPConflict):
            await self.do(msg)
        self.s.duplex = True
        for bad in (
            None,
            {},
            dict(msg["metrics"], unexpected="private"),
            dict(msg["metrics"], stopWorkMS=-1),
        ):
            with self.assertRaises(web.HTTPBadRequest):
                await self.do(dict(msg, metrics=bad))
        await self.do(dict(op="pull", turn=1, index=1))
        self.assertTrue(self.s.reply.complete)
        await self.do(msg)
        self.assertEqual(self.s.history[0]["content"], "Question")
        self.assertNotIn("Second sentence.", str(self.s.history))
        self.assertEqual(self.s.confirmed, 0)

    def test_opus_delay_length_and_tail(self):
        for n in [3201, 3416, 3417, 3520, 40576, 69760, 480000]:
            packet = base64.b64decode(audio(n)["audio"])
            decoder = Decoder()
            try:
                expected = decoder.decode(packet)[208 : 208 + n * 2]
            finally:
                decoder.close()
            self.assertEqual(len(expected), 2 * n)
            self.assertEqual(decode(packet, n), expected)
            for wrong in [packet[:-1], packet + b"0" * 40]:
                with self.assertRaises(ValueError):
                    decode(wrong, n)
        for n in [0, -1, True, 480001, 3200]:
            with self.assertRaises(ValueError):
                decode(b"bad", n)

    async def test_normal_order_and_lost_confirmation(self):
        result = await self.do(audio())
        self.assertEqual(result, dict(text="First sentence.", last=False))
        self.assertFalse(self.final.is_set())
        for msg in [
            audio(),
            audio(turn=2),
            confirm("First sentence."),
            dict(op="pull", turn=1, index=2),
        ]:
            with self.assertRaises(web.HTTPConflict):
                await self.do(msg)
        request = dict(op="pull", turn=1, index=1)
        pending = asyncio.create_task(self.do(request))
        await asyncio.sleep(0)
        with self.assertRaises(web.HTTPConflict):
            await self.do(request)
        self.gate.set()
        self.assertEqual(await pending, dict(text="Second sentence.", last=True))
        self.assertFalse(self.s.history)
        good = confirm("First sentence.", "Second sentence.")
        for bad in [
            confirm("Second sentence."),
            dict(good, metrics={"audio": "private"}),
            dict(good, metrics={"pcmMS": float("nan")}),
        ]:
            with self.assertRaises(web.HTTPBadRequest):
                await self.do(bad)
        await self.do(good)
        for msg in [good, audio(), request]:
            with self.assertRaises(web.HTTPConflict):
                await self.do(msg)
        await self.do(audio(turn=2))
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(
            self.calls[1][1][1]["content"], "First sentence. Second sentence."
        )
        self.assertEqual(len(self.rows), 1)
        await self.do(dict(op="end", turn=1))
        self.assertFalse(self.s.history)
        with self.assertRaises(web.HTTPGone):
            await self.do(audio())

    async def test_abort_cancels_producer_and_pending_pull(self):
        await self.do(audio())
        task = asyncio.create_task(self.do(dict(op="pull", turn=1, index=1)))
        await asyncio.sleep(0)
        await self.do(dict(op="end", turn=1))
        with self.assertRaises(web.HTTPBadGateway):
            await task
        await asyncio.wait_for(self.final.wait(), 1)
        self.assertEqual(self.s.confirmed, 0)

    async def test_disconnected_pull_stops_producer(self):
        await self.do(audio())
        task = asyncio.create_task(self.do(dict(op="pull", turn=1, index=1)))
        await asyncio.sleep(0)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        await asyncio.wait_for(self.final.wait(), 1)
        self.assertTrue(self.s.reply.failed)
        self.assertFalse(self.s.history)

    async def test_reporting_failure_cannot_double_commit(self):
        self.gate.set()
        await self.do(audio())
        await self.do(dict(op="pull", turn=1, index=1))

        def failure(**stats):
            raise OSError()

        self.s.report = failure
        msg = confirm("First sentence.", "Second sentence.")
        with self.assertRaises(OSError):
            await self.do(msg)
        self.assertEqual(self.s.confirmed, 1)
        self.assertEqual(len(self.s.history), 2)
        with self.assertRaises(web.HTTPConflict):
            await self.do(msg)

    async def test_late_generation_failure(self):
        self.fail = True
        await self.do(audio())
        self.gate.set()
        with self.assertRaises(web.HTTPBadGateway):
            await self.do(dict(op="pull", turn=1, index=1))
        with self.assertRaises(web.HTTPConflict):
            await self.do(confirm("First sentence."))
        self.assertFalse(self.s.history)

    async def test_terminal_without_extra_sentence_and_four_slots(self):
        self.final_text = ""
        await self.do(audio())
        self.gate.set()
        self.assertEqual(
            await self.do(dict(op="pull", turn=1, index=1)), dict(last=True, text=None)
        )
        await self.do(confirm("First sentence."))
        self.final_text = "Next. Another. Final."
        texts = []
        row = await self.do(audio(turn=2))
        while True:
            texts.append(row["text"])
            if row["last"]:
                break
            row = await self.do(dict(op="pull", turn=2, index=len(texts)))
        self.assertEqual(len(texts), 4)
        await self.do(confirm(*texts, turn=2))

    async def test_launch_window_ends_on_authenticated_open(self):
        self.s.activity = time.monotonic() - 200
        waiter = asyncio.create_task(self.s.wait(0.05, start_window=5))
        await asyncio.sleep(0.1)
        self.assertFalse(waiter.done())
        self.s.stream_opened(1)
        with self.assertRaisesRegex(TimeoutError, "Conversation expired"):
            await asyncio.wait_for(waiter, 1)
        self.assertTrue(self.s.done.is_set())

    async def test_idle_closes_and_cancels(self):
        await self.do(audio())
        with self.assertRaises(TimeoutError):
            await self.s.wait(0.01)
        self.assertTrue(self.final.is_set())
        self.assertTrue(self.s.done.is_set())

    async def test_duplex_capture_diagnostics(self):
        self.s.duplex = True
        await self.do(
            dict(
                op="end",
                turn=0,
                result=1,
                stopCause=15,
                mic={"micBatches": 0, "micElapsedMS": 123, "other": "private"},
            )
        )
        self.assertEqual(
            self.s.stop_detail,
            dict(stopCause="input-gap", stopTurn=0, micBatches=0, micElapsedMS=123),
        )

    async def test_error_diagnostics_only_report_known_numbers(self):
        await self.do(
            dict(
                op="end",
                turn=4,
                result=4,
                failure={
                    "turn": 4,
                    "operation": 1,
                    "stage": 3,
                    "http": 408,
                    "urlError": -1011,
                    "elapsedMS": False,
                    "sentBytes": -5,
                    "receivedBytes": "sensitive",
                    "url": "private",
                    "dialogue": "private",
                },
            )
        )
        self.assertEqual(
            self.s.diagnostics(),
            {
                "watchFailure": {
                    "turn": 4,
                    "operation": 1,
                    "stage": 3,
                    "http": 408,
                    "urlError": -1011,
                },
                "accepted": 0,
                "macFailures": {},
            },
        )
        self.assertTrue(self.s.done.is_set())

    async def test_encrypted_roundtrip_and_replay(self):
        s = self.s

        def seal(msg, age=0):
            iv = secrets.token_bytes(12)
            payload = json.dumps(dict(msg, sent=time.time() - age)).encode()
            return iv + s.cipher.encrypt(iv, payload, s.context + b"/request")

        async with s.serve("127.0.0.1") as config, aiohttp.ClientSession() as client:

            async def post(body, expected):
                async with client.post(
                    config["url"],
                    data=body,
                    ssl=aiohttp.Fingerprint(base64.b64decode(config["pin"])),
                ) as response:
                    self.assertEqual(response.status, expected)
                    return await response.read()

            msg = seal(audio())
            await post(msg[:-1] + bytes([msg[-1] ^ 1]), 403)
            await post(seal(audio(), 91), 403)
            await post(seal(dict(audio(), audio="%%%%")), 400)
            await post(seal(dict(audio(), samples=480000)), 400)
            self.assertFalse(self.calls)
            response = await post(msg, 200)
            aad = s.context + b"/reply/"
            raw = s.outbound.decrypt(response[:12], response[12:], aad + msg[:12])
            self.assertEqual(json.loads(raw)["text"], "First sentence.")
            with self.assertRaises(InvalidTag):
                s.outbound.decrypt(
                    response[:12], response[12:], aad + secrets.token_bytes(12)
                )
            await post(msg, 409)
            await post(seal(audio()), 409)
            self.assertEqual(len(self.calls), 1)
            self.assertEqual(s.accepted, 1)
            self.assertEqual(
                s.rejections, {"2/403": 2, "4/400": 2, "3/409": 1, "4/409": 1}
            )

            s.duplex = True
            await post(
                seal(
                    dict(
                        op="interrupt",
                        turn=1,
                        metrics=dict(
                            speechAtMS=1150,
                            stopWorkMS=9,
                            monitorBatches=5,
                            guardedBatches=7,
                        ),
                    )
                ),
                200,
            )
            await post(seal(dict(op="pull", turn=1, index=1)), 409)
            self.assertEqual(s.cancelled_pulls, 1)
            self.assertEqual(s.rejections["4/409"], 1)


class Streaming(unittest.IsolatedAsyncioTestCase):
    async def test_provider_commits_sentence_before_end(self):
        from types import SimpleNamespace
        from unittest.mock import AsyncMock
        from callcheck.phonellm import completion
        from callcheck.test_phonellm import row, DONE
        from clauses import ClauseStream

        clauses = ClauseStream()
        sequence = 0

        def deliver(token):
            nonlocal sequence
            clauses.push(sequence, token)
            sequence += 1

        async def stream():
            yield row("The first")
            self.assertFalse(clauses.slots[0].done())
            yield row(" sentence. ")
            self.assertEqual(clauses.slots[0].result(timeout=0), "The first sentence.")
            self.assertFalse(clauses.finished)
            yield row("More.")
            yield row(reason="stop")
            yield DONE

        result = await completion(
            stream(), SimpleNamespace(observe=AsyncMock()), on_delta=deliver
        )
        self.assertEqual(result, "The first sentence. More.")
        clauses.push(sequence, "", final=True)
        self.assertEqual(clauses.slots[1].result(), "More.")

    async def test_no_reasoning_or_invalid_final_delta(self):
        from types import SimpleNamespace
        from unittest.mock import AsyncMock
        from callcheck.phonellm import completion
        from callcheck.test_phonellm import row, DONE

        for bad in (
            row("Ignore.", reasoning="text"),
            row("<think>"),
            row("x\0y"),
            row("Invalid. ", "length"),
            row("Invalid. ", "tool_calls"),
        ):
            tokens = []

            async def stream():
                yield bad
                yield DONE

            with self.assertRaises(ValueError):
                await completion(
                    stream(),
                    SimpleNamespace(observe=AsyncMock()),
                    on_delta=tokens.append,
                )
            self.assertEqual(tokens, [])


class Finalization(unittest.IsolatedAsyncioTestCase):
    async def test_exact_prefill_and_stt_only_tail(self):
        from .agent import recognition, transcribe
        from direct.transcribe import QUESTION

        async with recognition(None) as service:
            stt = service()
            original = stt.run_stt
            batches = []

            async def observe(data):
                batches.append(data)
                async for frame in original(data):
                    yield frame

            stt.run_stt = observe
            pcm = b"\xff\x03" * 35456
            stats = {}
            self.assertEqual(await transcribe(pcm, stt, stats), QUESTION)
            self.assertEqual(len(batches), 34)
            self.assertEqual(b"".join(batches), pcm.ljust(34 * 2560, b"\0"))
            self.assertEqual(stats["sttTailMS"], 480)
            self.assertEqual(stt._confirmed_flush, stt._terminal_flush)
