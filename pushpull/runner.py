"""Launch a disposable local HTTPS conversation, always silent on the simulator."""

import argparse
import json
import os
import asyncio
import base64
import io
from pathlib import Path
import struct
import wave

from aiohttp import web
from loguru import logger
import numpy as np

from callcheck.phonellm import backend
from direct.pipeline import emit
from direct.launch import launch
from direct.transcribe import credentials, fixture, QUESTION, FOLLOW_UP
from .agent import Agent, PLANETS, STACK, recognition
from .session import Conversation
from .host import Host


PROMPTS = {"questions": [QUESTION, FOLLOW_UP], "planets": [PLANETS], "stack": [STACK]}


def fixtures(kind):
    if kind in PROMPTS:
        result = []
        for text in PROMPTS[kind]:
            with wave.open(io.BytesIO(fixture(text))) as stream:
                pcm = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")
                # Synthetic speech only. Downsample 48 kHz to 16 kHz.
                clip = pcm.reshape(-1, 3).mean(axis=1).astype("<i2").tobytes()
                result.append(clip[: len(clip) // 2560 * 2560])
    else:
        pack = Path(".build/endpoint/endpoint.bin").read_bytes()
        result = []
        while pack:
            size = 2 * struct.unpack_from("<I", pack)[0]
            result.append(pack[4 : 4 + size])
            pack = pack[4 + size :]
        if kind == "pair":
            result = result[:2]
        else:
            result = [
                result[
                    ["complete", "resume", "fallback", "silent", "rapid", "long"].index(
                        kind
                    )
                ]
            ]
    return [base64.b64encode(item).decode() for item in result]


class TestSession(Conversation):
    """Simulator-only deterministic faults injected after authentication."""

    fault = None
    injected = False

    async def _poll(self, request):
        response = await super()._poll(request)
        if not self.injected and self.accepted == 1 and not self.done.is_set():
            self.injected = True
            if self.fault == "disconnect":
                request.transport.abort()
            elif self.fault == "bad-tag":
                data = response.body
                response.body = data[:-1] + bytes([data[-1] ^ 1])
        return response

    async def exchange(self, msg):
        if msg["op"] == "push":
            if self.fault == "push-http" and msg["turn"] == 4:
                raise web.HTTPRequestTimeout()
            if self.fault == "timeout":
                await asyncio.sleep(5)
            if self.fault == "malformed":
                await super().exchange(msg)
                return dict(text=123, last=True)
        if self.fault == "bad-reply" and msg["op"] == "push":
            data = await super().exchange(msg)
            data["text"] = "Different reply."
            return data
        if self.fault == "lost-ack" and msg["op"] == "played":
            await super().exchange(msg)
            raise web.HTTPGatewayTimeout()
        if self.fault == "lost-sentence" and msg["op"] == "pull":
            await super().exchange(msg)
            raise web.HTTPServiceUnavailable()
        return await super().exchange(msg)


async def run(args):
    logger.remove()
    sim = args.mode == "sim"
    live = args.nemotron or args.env_file is not None
    if args.duplex:
        if args.transport not in (None, "stream"):
            raise ValueError("Duplex mode uses streaming HTTPS")
        args.transport = "stream"
    elif not args.transport:
        args.transport = "baseline"
    if not sim and (
        not live or not args.phonellm or not args.ngrok or args.fault or args.fixture
    ):
        raise ValueError("Hardware requires live providers, ngrok and no test faults")
    if args.fault and (live or args.phonellm or args.ngrok):
        raise ValueError("Fault injection requires local fixtures")
    key = credentials(args.env_file) if args.env_file else None
    turns = args.turns if args.turns is not None else (2 if sim else 0)
    if args.fault == "push-http":
        turns = 4
    if args.interrupt_at is not None and (
        not sim or not args.duplex or args.fault or not 1 <= args.interrupt_at < turns
    ):
        raise ValueError("Inject speech only on a non-final simulator duplex turn")
    if args.interrupt_before_reply and args.interrupt_at is None:
        raise ValueError("Specify --interrupt-at for a delayed first reply")
    if turns < int(sim):
        raise ValueError("Invalid turn count")
    repeat = args.sessions is not None
    if args.fixture == "stack" and not (
        sim and repeat and args.nemotron == "en-cuda" and args.phonellm
    ):
        raise ValueError(
            "Stack fixture requires a repeatable simulator launch with English CUDA and PhoneLLM"
        )
    if repeat and (
        args.sessions < int(sim)
        or (args.fault and (args.fault != "cancel-reply" or args.sessions < 2))
        or args.interrupt_at
        or (not sim and args.sessions != 0)
    ):
        raise ValueError(
            "Use --sessions 0 on device or a positive simulator count (only cancel-reply can precede a restart)"
        )
    bundle = (
        "org.example.PhononChat.sim" if sim else os.environ["PHONON_WATCH_BUNDLE_ID"]
    )
    rows = []

    def report(**row):
        rows.append(row)
        emit(**row)

    async with (
        recognition(key, nemotron=args.nemotron) as service,
        backend(args.phonellm) as client,
    ):
        kind = args.fixture or ("questions" if live else "pair")
        agent = Agent(
            service,
            client,
            gap=args.gap,
            recognizer=args.nemotron or ("gradium" if key else "fixture"),
            duplex=args.duplex,
            questions=PROMPTS.get(kind) if sim and live else None,
        )
        if repeat:

            def receipt(**row):
                if sim and row.get("durationMS"):
                    rows.append(row)
                emit(**row)

            async def extended_fixture(pcm, history, push, stats):
                question = await agent(pcm, history, push, stats)
                push(" Three. Four. Five. Six.")
                return question

            session = Host(
                extended_fixture if args.fault else agent,
                receipt,
                limit=turns,
                duplex=args.duplex,
                count=args.sessions,
            )
        elif sim and args.fault:
            session = TestSession(agent, report, limit=turns, duplex=args.duplex)
            session.fault = args.fault
        else:
            session = Conversation(
                agent,
                report,
                limit=turns,
                duplex=args.duplex,
                slots=24 if args.phonellm else 4,
            )
        if not repeat and not sim and args.duplex:
            session.on_open = lambda turn: emit(case="upload-open", turn=turn)
        async with session.serve(
            "127.0.0.1",
            ngrok=args.ngrok,
            cancel_disconnected=True,
            start_handler=session.start if repeat else None,
        ) as config:
            config.update(
                turns=turns,
                sessions=args.sessions,
                nemotron=bool(args.nemotron),
                transport=args.transport,
                duplex=args.duplex,
            )
            if sim:
                config.update(
                    fixtures=fixtures(kind),
                    fault=args.fault,
                    interruptAt=args.interrupt_at,
                    interruptBeforeReply=args.interrupt_before_reply,
                )
            file = None
            try:
                file = await asyncio.to_thread(
                    launch, sim, args.target, config, bundle=bundle
                )
                emit(
                    case="launched",
                    mode=args.transport,
                    duplex=args.duplex,
                    sim=sim,
                    ngrok=args.ngrok,
                    gradium=bool(key),
                    nemotron=args.nemotron,
                    phonellm=args.phonellm,
                )
                if repeat:
                    if sim:
                        await asyncio.wait_for(
                            session.done.wait(), 100 * turns * args.sessions
                        )
                        stops = int(args.fault == "cancel-reply")
                        if stops and (
                            session.receipts[0].get("stopCause") != "button"
                            or session.receipts[0]["confirmed"]
                            or any(r["sentences"] != 6 for r in rows)
                        ):
                            raise AssertionError(
                                "Expected a stop and a fresh six-segment reply"
                            )
                        if kind == "stack" and any(
                            not r.get("stackMatched") for r in rows
                        ):
                            raise AssertionError(
                                "Missing deployment facts in synthetic stack answer"
                            )
                        if (
                            len(rows) != turns * (args.sessions - stops)
                            or any(
                                item["result"] != 0
                                or item["confirmed"] != turns
                                or item["accepted"] != turns
                                for item in session.receipts[stops:]
                            )
                            or any(
                                row["turn"] != i % turns + 1
                                or row["context"] != min(i % turns, 6)
                                for i, row in enumerate(rows)
                            )
                        ):
                            raise AssertionError(
                                "Conversations failed or shared history"
                            )
                        emit(
                            case="verified",
                            conversations=session.completed,
                            replies=len(rows),
                        )
                    else:
                        await session.done.wait()
                    return
                try:
                    await session.wait(
                        65 if sim else 180,
                        start_window=600 if not sim and args.duplex else None,
                    )
                except TimeoutError:
                    emit(
                        case="expired",
                        confirmed=session.confirmed,
                        **session.diagnostics(),
                    )
                    raise
            finally:
                if repeat:
                    await session.shutdown()
                else:
                    session.close()
                if file:
                    file.unlink(missing_ok=True)
    if args.fault in {"push-http", "timeout", "disconnect", "bad-tag", "malformed"}:
        detail = session.watch_failure
        expected = {
            "push-http": (3, 3, 3, 408),
            "timeout": (0, 0, 2, None),
            "disconnect": (0, 1, 2, None),
            "bad-tag": (0, 1, 4, 200),
            "malformed": (0, 1, 5, 200),
        }
        completed, accepted, stage, http = expected[args.fault]
        if not (
            session.reason == 4
            and session.confirmed == completed
            and len(rows) == session.accepted == accepted
            and detail.get("operation") == 1
            and detail.get("turn") == completed + 1
            and detail.get("stage") == stage
            and detail.get("http") == http
            and detail.get("sentBytes", 0) > 0
            and (args.fault != "timeout" or detail.get("urlError") == -1001)
            and (args.fault != "disconnect" or detail.get("urlError", 0) < 0)
            and (args.fault != "push-http" or session.rejections.get("4/408") == 1)
        ):
            emit(
                case="unexpected",
                confirmed=session.confirmed,
                result=session.reason,
                **session.diagnostics(),
            )
            raise AssertionError("Missing or inaccurate diagnostic")
    elif args.fault or args.fixture == "silent":
        expected = {
            "cancel-wait": 1,
            "cancel-input": 1,
            "inactive-input": 1,
            "cancel-reply": 1,
            "lost-sentence": 5,
            "bad-reply": 6,
            "lost-ack": 6,
            None: 2,
        }[args.fault]
        if expected == 1:
            cause = "inactive" if args.fault == "inactive-input" else "button"
            if (
                session.stop_detail.get("stopCause") != cause
                or session.stop_detail.get("stopTurn") != 1
            ):
                raise AssertionError("Missing cancellation detail")
        if (
            session.confirmed != int(args.fault == "lost-ack")
            or session.reason != expected
            or len(rows)
            != int(args.fault not in (None, "cancel-input", "inactive-input"))
            or (
                args.fault not in (None, "lost-ack", "cancel-input", "inactive-input")
                and not rows[0].get("abandoned")
            )
        ):
            raise AssertionError("Unexpected cancellation outcome")
    elif sim:
        cuts = int(args.interrupt_at is not None)
        if (
            session.reason != 0
            or session.confirmed != turns - cuts
            or session.interrupted != cuts
            or len(rows) != turns
        ):
            raise AssertionError("Incomplete simulation")
        for i, row in enumerate(rows):
            if i + 1 == args.interrupt_at:
                if (
                    not row.get("interrupted")
                    or not row.get("monitorBatches")
                    or row["turn"] != i + 1
                ):
                    raise AssertionError("Expected local VAD interruption")
                if not args.interrupt_before_reply and row.get("guardedBatches") != 6:
                    raise AssertionError("Startup echo was not suppressed")
                if args.interrupt_before_reply and row["speechAtMS"] > 25:
                    raise AssertionError("Expected interruption before speaking")
                continue
            if args.duplex and (row.get("duplex") != 1 or "micCloseMS" in row):
                raise AssertionError("Expected persistent mic")
            if i == args.interrupt_at and "speechToListenMS" not in row:
                raise AssertionError("Missing interruption handoff")
            mode = args.transport
            code = (
                i % 3
                if mode == "compare"
                else ["baseline", "warm", "stream"].index(mode)
            )
            if (
                row.get("transport") != code
                or not row.get("requestBytes")
                or "macDecodeMS" not in row
            ):
                raise AssertionError("Missing upload receipt")
            if code == 2 and not row.get("macChunks"):
                raise AssertionError("Missing streamed Opus frames")
            if code == 1 and not args.ngrok and not row.get("warmBeforePush"):
                raise AssertionError("Expected warmup before push")
            if code and row["samples"] > 32000 and not row.get("preparedBytes"):
                raise AssertionError("Expected incremental encoding")
            if (
                row["turn"] != i + 1
                or row["context"] != min(i, 6)
                or row["durationMS"] <= 0
                or "renderMS" in row
                or row.get("offlineRenderMS", -1) < 0
                or not row.get("endpointMS")
                or row["firstPCMFromDecisionMS"] <= 0
                or abs(
                    row.get("displayedResponseMS", -1)
                    - (row["endpointMS"] + row["firstPCMFromDecisionMS"])
                )
                > 0.501
            ):
                raise AssertionError("Unexpected playback receipt")
            if (
                not args.phonellm
                and args.gap >= 0.35
                and (
                    row["sentences"] != 2
                    or row["firstSegmentChunks"] < 2
                    or row["offlineFromDecisionMS"] >= row["replyCompleteMS"]
                    or row["offlineFromDecisionMS"]
                    >= row["firstSegmentEndPCMFromDecisionMS"]
                )
            ):
                raise AssertionError(
                    "Expected incremental synthesis and render before completion"
                )
            if live and kind in PROMPTS and not row["fixtureEquivalent"]:
                raise AssertionError("Synthetic transcript mismatch")
            if (
                live
                and args.phonellm
                and kind == "questions"
                and not row["expectedColor"]
            ):
                raise AssertionError("Expected answer missing")
            if kind in ("pair", "complete", "resume", "fallback", "long"):
                case = ("complete", "resume")[i % 2] if kind == "pair" else kind
                # Derive sample counts from the local Pipecat reference because
                # the system speech voice can vary across machines. Keep the
                # expected decision sequence independent of the Rust result.
                resumed, fallback = {
                    "complete": (0, 0),
                    "resume": (1, 0),
                    "fallback": (0, 1),
                    "long": (2, 1),
                }[case]
                reference = json.loads(
                    Path(".build/endpoint/reference.json").read_text()
                )
                events = next(x["events"] for x in reference if x["name"] == case)
                if (
                    len(events) != resumed + 1
                    or any(e["score"] > 0.5 for e in events[:-1])
                    or int(events[-1]["score"] <= 0.5) != fallback
                ):
                    raise AssertionError(
                        "Synthetic voice changed the reference turn pattern"
                    )
                expected = (events[-1]["frames"], resumed, fallback)
                if (row["samples"], row["resumed"], row["fallback"]) != expected:
                    raise AssertionError("Unexpected endpoint boundary")
    if args.fault in ("lost-ack", "lost-sentence"):
        expected = (3, 504) if args.fault == "lost-ack" else (2, 503)
        if (
            session.watch_failure.get("operation"),
            session.watch_failure.get("http"),
        ) != expected:
            raise AssertionError("Missing follow-up error diagnostic")
    emit(
        case="done",
        confirmed=session.confirmed,
        result=session.reason,
        **session.diagnostics(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("sim", "device"))
    parser.add_argument("target")
    parser.add_argument("--turns", type=int)
    parser.add_argument(
        "--sessions", type=int, help="Keep the pairing open (0 on device)."
    )
    parser.add_argument("--duplex", action="store_true")
    parser.add_argument("--interrupt-at", type=int)
    parser.add_argument("--interrupt-before-reply", action="store_true")
    parser.add_argument(
        "--transport",
        choices=("baseline", "warm", "stream", "compare"),
        default=None,
    )
    parser.add_argument("--ngrok", action="store_true")
    parser.add_argument("--phonellm", action="store_true")
    stt = parser.add_mutually_exclusive_group()
    stt.add_argument("--env-file", type=Path)
    stt.add_argument(
        "--nemotron",
        choices=("en", "en-cuda", "3.5"),
        help="Use local Nemotron ASR over SSH",
    )
    parser.add_argument(
        "--fixture",
        choices=(
            "questions",
            "planets",
            "stack",
            "pair",
            "complete",
            "resume",
            "fallback",
            "silent",
            "rapid",
            "long",
        ),
    )
    parser.add_argument(
        "--fault",
        choices=(
            "push-http",
            "timeout",
            "disconnect",
            "bad-tag",
            "malformed",
            "cancel-input",
            "inactive-input",
            "cancel-reply",
            "cancel-wait",
            "bad-reply",
            "lost-sentence",
            "lost-ack",
        ),
    )
    parser.add_argument("--gap", type=float, default=0.45)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
