"""One encrypted, single-use conversation. All state belongs to the event loop."""

import asyncio
import base64
import hashlib
import hmac
import json
import math
import secrets
import time

from aiohttp import web
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from clauses import ClauseStream
from direct.server import Endpoint, read_request
from .agent import decode, ms
from .streaming import MEDIA, opened, read_stream

STOP_CAUSES = {
    1: "button",
    2: "inactive",
    3: "background",
    4: "audio-interruption",
    5: "media-reset",
    6: "route-lost",
    7: "task-cancelled",
    8: "capture-lost",
    9: "engine-stopped",
    10: "no-input",
    11: "tap-stalled",
    12: "processing-off",
    13: "processing-bypassed",
    14: "input-muted",
    15: "input-gap",
    16: "input-overflow",
    17: "conversion-failed",
}

FAILURE_RANGES = {
    "turn": (1, 1000000),
    "operation": (1, 4),
    "stage": (1, 5),
    "http": (0, 599),
    "urlError": (-99999, 99999),
    "elapsedMS": (0, 3600000),
    "sentBytes": (0, 90000),
    "receivedBytes": (0, 10000000),
}


def numeric_failure(value):
    if not isinstance(value, dict):
        return {}
    return {
        k: value[k]
        for k, (low, high) in FAILURE_RANGES.items()
        if type(value.get(k)) is int and low <= value[k] <= high
    }


FIELDS = {
    "duplex",
    "speechToListenMS",
    "voiceProcessing",
    "monitorBatches",
    "guardedBatches",
    "inputHandoffMS",
    "offlineRenderMS",
    "offlineFromDecisionMS",
    "boundaryMS",
    "outputLatencyMS",
    "outputVolume",
    "endVolume",
    "boosted",
    "endpointMS",
    "encodeMS",
    "firstReplyMS",
    "pcmMS",
    "firstSegmentChunks",
    "firstSegmentEndPCMFromDecisionMS",
    "activationFromDecisionMS",
    "renderMS",
    "firstPCMFromDecisionMS",
    "renderFromDecisionMS",
    "gapsMS",
    "peakMiB",
    "durationMS",
    "pullMS",
    "held",
    "resumed",
    "fallback",
    "modelMS",
    "replyCompleteMS",
    "firstPCMNoticeMS",
    "displayedResponseMS",
    "warmFailed",
    "warmComplete",
    "warmBeforePush",
    "transport",
    "micCloseMS",
    "encodeDuringMS",
    "preparedBytes",
    "warmMS",
    "requestBytes",
    "netMetrics",
    "netProtocol",
    "netReused",
    "netProxy",
    "netCellular",
    "netDNSMS",
    "netConnectMS",
    "netTLSMS",
    "netRequestMS",
    "netWaitMS",
    "netReceiveMS",
    "netTransactions",
    "netStartMS",
    "netDurationMS",
    "engineStartMS",
    "detectorDeliveryMS",
}


def digest(value):
    return base64.b64encode(hashlib.sha256(value.encode()).digest()).decode()


class Reply:
    def __init__(self, turn, agent, pcm, history, stats, slots=4):
        self.turn = turn
        self.stats = stats
        self.start = time.monotonic()
        self.stream = ClauseStream(slots=slots)
        self.next_index = 0
        self.sequence = 0
        self.complete = False
        self.pending = False
        self.failed = False
        self.retiring = False
        self.question = None
        self.changed = asyncio.Event()
        self.task = asyncio.create_task(self.produce(agent, pcm, history))

    def push(self, token, final=False):
        self.stream.push(self.sequence, token, final=final)
        self.sequence += 1
        if self.stream.committed_at:
            self.stats.setdefault("firstSentenceMS", ms(self.start))
        self.changed.set()

    __call__ = push

    def transcribed(self, question):
        # Private conversational state. Never include text in numeric receipts.
        self.question = question

    async def produce(self, agent, pcm, history):
        try:
            async with asyncio.timeout(38):
                self.question = await agent(pcm, history, self, self.stats)
                self.push("", final=True)
                self.stats["generationDoneMS"] = ms(self.start)
        except Exception as exc:
            self.stats["error"] = 1 if isinstance(exc, TimeoutError) else 2
            self.cancel()
        finally:
            self.changed.set()

    def cancel(self):
        self.failed = True
        self.stream.cancel()
        self.changed.set()
        if asyncio.current_task() is not self.task and not self.task.done():
            self.task.cancel()

    async def read(self, index):
        if (
            self.pending
            or self.complete
            or self.next_index != index
            or not 0 <= index < len(self.stream.slots)
        ):
            raise web.HTTPConflict()
        self.pending = True
        try:
            while (
                not self.failed
                and len(self.stream.committed_at) <= index
                and not self.stream.finished
            ):
                self.changed.clear()
                await self.changed.wait()
            if self.retiring:
                raise web.HTTPConflict()
            if self.failed:
                raise web.HTTPBadGateway()
            text = (
                self.stream.slots[index].result()
                if index < len(self.stream.committed_at)
                else None
            )
            self.next_index += 1
            self.complete = self.stream.finished and self.next_index >= len(
                self.stream.committed_at
            )
            return dict(text=text, last=self.complete)
        except asyncio.CancelledError:
            self.cancel()
            raise
        finally:
            self.pending = False

    def confirm(self, msg):
        if self.failed or not self.complete or not self.task.done():
            raise web.HTTPConflict()
        parts = [
            self.stream.slots[i].result() for i in range(len(self.stream.committed_at))
        ]
        metrics = msg.get("metrics")
        if (
            msg.get("digests") != [digest(p) for p in parts]
            or not isinstance(metrics, dict)
            or not {"pcmMS", "durationMS"} <= metrics.keys()
            or not metrics.keys() <= FIELDS
            or any(
                type(v) not in (float, int) or not 0 <= v < 1e7 or not math.isfinite(v)
                for v in metrics.values()
            )
        ):
            raise web.HTTPBadRequest()
        if metrics["durationMS"] <= 0 or not (
            {"renderMS", "offlineRenderMS"} & metrics.keys()
        ):
            raise web.HTTPBadRequest()
        self.stats.update(metrics, sentences=len(parts))
        return [
            dict(role="user", content=self.question),
            dict(role="assistant", content=" ".join(parts)),
        ]


class Conversation(Endpoint):
    def __init__(self, agent, report, *, limit=0, duplex=False, slots=4):
        super().__init__()
        self.agent = agent
        self.report = report
        self.limit = limit
        self.duplex = duplex
        self.slots = slots
        self.interrupted = 0
        self.cancelled_pulls = 0
        self.last_interrupted = None
        self.history = []
        self.turn = 1
        self.reply = None
        self.done = asyncio.Event()
        self.first_request = False
        self.on_open = None
        self.activity = time.monotonic()
        self.confirmed = 0
        self.readers = 0
        self.context = ("phonon-push-1/" + self.run).encode()
        self.cipher = AESGCM(hmac.digest(self._key, self.context + b"/push", "sha256"))
        self.outbound = AESGCM(
            hmac.digest(self._key, self.context + b"/pull", "sha256")
        )
        self.seen = {}
        self.reason = None
        self.closing = None
        self.stop_detail = {}
        self.watch_failure = {}
        self.rejections = {}
        self.accepted = 0

    def stream_opened(self, turn):
        # Called only after validation of the current authenticated header.
        self.first_request = True
        self.activity = time.monotonic()
        if self.on_open:
            self.on_open(turn)

    def diagnostics(self):
        return dict(
            watchFailure=self.watch_failure,
            macFailures=dict(self.rejections),
            accepted=self.accepted,
            **self.stop_detail,
            **(
                dict(interrupted=self.interrupted, cancelledPulls=self.cancelled_pulls)
                if self.duplex
                else {}
            ),
        )

    async def _poll(self, request):
        # Numeric counts only, including when the Watch cannot send its final receipt.
        stage, code = 1, None
        is_pull = False
        pull_reply = None
        if self.readers >= 8:
            self.rejections["1/503"] = self.rejections.get("1/503", 0) + 1
            raise web.HTTPServiceUnavailable()
        self.readers += 1
        try:
            start = time.monotonic()
            timings = {}
            payload = None
            if request.content_type == MEDIA:
                nonce, msg, payload = await read_stream(self, request, start, timings)
            else:
                body = await read_request(request, 90000)
                timings["macBodyMS"] = ms(start)
                stage = 2
                try:
                    nonce, msg = opened(self, body, b"/request")
                except web.HTTPConflict:
                    stage = 3
                    raise
            stage = 3
            if msg.get("op") == "push":
                # Internal fields are always overwritten, never trusted from JSON.
                msg["_payload"] = payload
                msg["_timings"] = timings
                msg["_start"] = start
                timings["macUnsealMS"] = round(
                    max(0, ms(start) - timings["macBodyMS"]), 2
                )
            stage = 4
            is_pull = self.duplex and msg.get("op") == "pull"
            if is_pull and msg["turn"] == self.turn:
                pull_reply = self.reply
            result = await self.exchange(msg)
            data = json.dumps(dict(turn=msg["turn"], op=msg["op"], **result)).encode()
            iv = secrets.token_bytes(12)
            reply = iv + self.outbound.encrypt(
                iv, data, self.context + b"/reply/" + nonce
            )
            return web.Response(body=reply, headers={"Cache-Control": "no-store"})
        except web.HTTPException as exc:
            code = exc.status
            raise
        except (ConnectionError, asyncio.CancelledError):
            code = 0
            raise
        except Exception:
            code = 500
            raise
        finally:
            if is_pull and (
                code == 0
                or (
                    code == 409
                    and (
                        (pull_reply and pull_reply.retiring)
                        or msg["turn"] == self.last_interrupted
                    )
                )
            ):
                self.cancelled_pulls += 1
            elif code is not None:
                key = f"{stage}/{code}"
                self.rejections[key] = self.rejections.get(key, 0) + 1
            self.readers -= 1

    async def exchange(self, msg):
        op = msg.get("op")
        if self.done.is_set():
            raise web.HTTPGone()
        # End is terminal for this one-use launch, even if it races confirmation.
        if op == "end":
            code = msg.get("result", 0)
            if type(code) is not int or not 0 <= code <= 6:
                raise web.HTTPBadRequest()
            self.watch_failure = (
                numeric_failure(msg.get("failure")) if code >= 4 else {}
            )
            cause = msg.get("stopCause")
            if (
                code == 1
                and type(cause) is int
                and cause in STOP_CAUSES
                and type(msg["turn"]) is int
                and 0 <= msg["turn"] <= 1000000
            ):
                self.stop_detail = dict(
                    stopCause=STOP_CAUSES[cause], stopTurn=msg["turn"]
                )
                if self.duplex and isinstance(msg.get("mic"), dict):
                    for key in (
                        "micBatches",
                        "micElapsedMS",
                        "micRestarts",
                        "graphChanges",
                    ):
                        value = msg["mic"].get(key)
                        if type(value) is int and 0 <= value <= 100000000:
                            self.stop_detail[key] = value
            self.reason = code
            self.close()
            return dict(last=True)
        if msg["turn"] != self.turn or (self.limit and self.turn > self.limit):
            raise web.HTTPConflict()
        if op == "ping":
            return dict(last=True)
        if self.reply and self.reply.retiring:
            raise web.HTTPConflict()
        if op == "interrupt" and self.duplex and self.reply:
            old = self.reply
            if old.next_index == 0:
                raise web.HTTPConflict()
            metrics = msg.get("metrics")
            if (
                not isinstance(metrics, dict)
                or set(metrics) - {"guardedBatches"}
                != {"speechAtMS", "stopWorkMS", "monitorBatches"}
                or any(
                    type(v) not in (int, float) or not 0 <= v <= 180000
                    for v in metrics.values()
                )
            ):
                raise web.HTTPBadRequest()
            old.retiring = True
            old.cancel()
            # Do not permit the next turn to start while the old agent
            # still owns the recognizer or an open completion stream.
            _, pending = await asyncio.wait([old.task], timeout=3)
            if pending:
                self.close()
                raise web.HTTPGatewayTimeout()
            if self.done.is_set() or self.reply is not old:
                raise web.HTTPGone()
            if old.question:
                self.history = (
                    self.history
                    + [
                        dict(role="user", content=old.question),
                        dict(
                            role="assistant", content="[Response interrupted by user]"
                        ),
                    ]
                )[-12:]
            self.reply = None
            self.last_interrupted = old.turn
            self.interrupted += 1
            self.turn += 1
            self.activity = time.monotonic()
            selected = {
                k: old.stats[k]
                for k in (
                    "samples",
                    "sttMS",
                    "firstTokenMS",
                    "firstSentenceMS",
                    "generationDoneMS",
                    "context",
                    "macChunks",
                )
                if k in old.stats
                and type(old.stats[k]) in (float, int)
                and 0 <= old.stats[k] < 1e7
            }
            self.report(turn=old.turn, interrupted=True, **selected, **metrics)
            return dict(last=True)
        if op == "push" and self.reply is None:
            try:
                start = time.monotonic()
                data = msg.get("_payload")
                if data is None:
                    data = base64.b64decode(msg["audio"], validate=True)
                pcm = decode(data, msg["samples"])
                timings = msg.get("_timings", {})
                timings["macDecodeMS"] = ms(start)
                timings["macPreReplyMS"] = round(
                    max(0, ms(msg.get("_start", start)) - timings.get("macBodyMS", 0)),
                    2,
                )
            except (KeyError, TypeError, ValueError):
                raise web.HTTPBadRequest() from None
            self.activity = time.monotonic()
            self.accepted += 1
            self.reply = Reply(
                self.turn,
                self.agent,
                pcm,
                tuple(self.history),
                dict(turn=self.turn, samples=msg["samples"], **timings),
                slots=self.slots,
            )
            return await self.reply.read(0)
        if (
            op == "pull"
            and self.reply
            and type(msg.get("index")) is int
            and msg["index"] > 0
        ):
            reply = await self.reply.read(msg["index"])
            self.activity = time.monotonic()
            return reply
        if op == "played" and self.reply:
            pair = self.reply.confirm(msg)
            self.history = (self.history + pair)[-12:]
            stats = self.reply.stats
            self.reply = None
            self.turn += 1
            self.confirmed += 1
            self.activity = time.monotonic()
            self.report(**stats)
            return dict(last=True)
        raise web.HTTPConflict()

    def close(self):
        reply, self.reply = self.reply, None
        self.history.clear()
        self.done.set()
        if reply:
            self.closing = reply.task
            reply.cancel()
            self.report(
                turn=self.turn,
                abandoned=True,
                failed="error" in reply.stats,
                error=reply.stats.get("error"),
                asrFailure=reply.stats.get("asrFailure"),
            )

    async def wait(self, idle=180, *, start_window=None):
        # Start the device grace period after installation and launch.
        started = time.monotonic()
        try:
            while not self.done.is_set():
                waiting = (
                    start_window is not None
                    and not self.first_request
                    and not self.accepted
                )
                deadline = started + start_window if waiting else self.activity + idle
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Conversation expired")
                try:
                    await asyncio.wait_for(self.done.wait(), min(remaining, idle))
                except TimeoutError:
                    pass
        finally:
            self.close()
            if self.closing:
                _, pending = await asyncio.wait([self.closing], timeout=6)
                if pending:
                    self.closing.cancel()
                    raise TimeoutError("Producer shutdown timed out")
