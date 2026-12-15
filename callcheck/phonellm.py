"""One private SSH forward per call. No listener on the Mac's TCP interfaces."""

import asyncio
import json
import os
import re
import tempfile
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from types import SimpleNamespace

import aiohttp

from direct.answers import PROMPT, speakable
from .latency import SentenceProbe

MODEL = os.environ.get("PHONON_LLM_MODEL", "phonellm-mini-a2rc3-nvfp4")
ALIAS = os.environ.get("PHONON_LLM_ALIAS", MODEL)
ROOT = os.environ.get("PHONON_LLM_ROOT", "/model")
BASE = "http://localhost/v1"


class UnusableReply(ValueError):
    """The provider did not complete a usable answer. Earlier clauses may have played."""


async def completion(lines, probe, *, on_delta=None):
    """Validate SSE. Only the opt-in sentence consumer may see deltas before DONE."""
    parts = []
    stopped = False
    size = 0
    async for line in lines:
        size += len(line)
        if size > 131072:
            raise ValueError("Excessive model response")
        if not line.strip() or line.startswith(b":"):
            continue
        if not line.startswith(b"data:"):
            raise ValueError("Invalid model stream")
        data = line[5:].strip()
        if data == b"[DONE]":
            if not stopped:
                break
            await probe.observe(SimpleNamespace(type="response.completed"))
            content = "".join(parts)
            if "<" in content or ">" in content:
                raise ValueError("Unexpected model markup")
            if on_delta is not None:
                return content
            try:
                return speakable(content)
            except ValueError as exc:
                raise UnusableReply("Invalid spoken length") from exc
        item = json.loads(data)
        if (
            not isinstance(item, dict)
            or "error" in item
            or item.get("model") not in (MODEL, ALIAS)
        ):
            raise ValueError("Unexpected model response")
        choices = item.get("choices")
        if (
            not isinstance(choices, list)
            or len(choices) != 1
            or not isinstance(choices[0], dict)
        ):
            raise ValueError("Invalid choice")
        choice = choices[0]
        delta = choice.get("delta")
        if not isinstance(delta, dict) or (
            delta.get("content") is not None and not isinstance(delta["content"], str)
        ):
            raise ValueError("Invalid delta")
        if (
            stopped
            or choice.get("index") != 0
            or delta.get("refusal")
            or delta.get("tool_calls")
            or delta.get("reasoning")
            or delta.get("reasoning_content")
        ):
            raise ValueError("Unexpected output")
        reason = choice.get("finish_reason")
        if reason == "length":
            raise UnusableReply("Truncated model response")
        if reason not in (None, "stop"):
            raise ValueError("Unexpected stop reason")
        if token := delta.get("content"):
            if on_delta is not None:
                if (
                    "<" in token
                    or ">" in token
                    or any(not c.isprintable() and c not in "\r\n\t" for c in token)
                ):
                    raise ValueError("Unexpected model markup")
                on_delta(token)
            parts.append(token)
            await probe.observe(
                SimpleNamespace(type="response.output_text.delta", delta=token)
            )
        if reason is not None:
            await probe.observe(SimpleNamespace(type="response.output_text.done"))
            stopped = True
    raise ValueError("Incomplete PhoneLLM stream")


async def infer(client, text, history, *, on_delta=None, prompt=PROMPT, max_tokens=96):
    if len(history) % 2 or any(
        m.get("role") != ("user", "assistant")[i % 2] for i, m in enumerate(history)
    ):
        raise ValueError("Invalid confirmed history")
    messages = [
        dict(role="system", content=prompt),
        *history,
        dict(role="user", content=text),
    ]
    # Bound even pathological byte-token histories, preserving whole confirmed pairs.
    while (
        len(messages) > 2 and sum(len(m["content"].encode()) for m in messages) > 24000
    ):
        del messages[1:3]
    payload = dict(
        model=MODEL,
        messages=messages,
        stream=True,
        temperature=0,
        max_tokens=max_tokens,
        chat_template_kwargs={"enable_thinking": False},
    )
    probe = SentenceProbe()
    async with client.post(
        BASE + "/chat/completions", json=payload, allow_redirects=False
    ) as response:
        if response.status != 200 or response.content_type != "text/event-stream":
            raise RuntimeError("PhoneLLM unavailable")
        return await completion(response.content, probe, on_delta=on_delta), probe


@asynccontextmanager
async def backend(enabled):
    if not enabled:
        yield None
        return
    async with inference_client("LLM", 8080, timeout=9) as client:
        async with client.get(BASE + "/models", allow_redirects=False) as response:
            if response.status != 200:
                raise RuntimeError("Model discovery failed")
            # vLLM reports the first serving alias in streamed deltas.
            aliases = {m["id"]: m["root"] for m in (await response.json())["data"]}
            if (
                not MODEL
                or not ALIAS
                or not ROOT
                or aliases.get(MODEL) != ROOT
                or aliases.get(ALIAS) != aliases[MODEL]
            ):
                raise RuntimeError("Expected PhoneLLM checkpoint unavailable")
        yield client


@asynccontextmanager
async def inference_client(service, port, *, timeout):
    """Private Unix socket to one loopback-only inference service over SSH."""
    host = os.environ[f"PHONON_{service}_HOST"]
    port = int(os.environ.get(f"PHONON_{service}_PORT", port))
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", host) or not 1 <= port <= 65535:
        raise ValueError("Set an SSH host alias and a valid port")
    with tempfile.TemporaryDirectory(dir="/private/tmp") as root:
        path = Path(root) / "inference"
        process = await asyncio.create_subprocess_exec(
            "ssh",
            "-NT",
            "-S",
            "none",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=2",
            "-o",
            "ConnectTimeout=5",
            "-o",
            "ExitOnForwardFailure=yes",
            "-L",
            f"{path}:127.0.0.1:{port}",
            host,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            async with asyncio.timeout(7):
                while not path.is_socket():
                    if process.returncode is not None:
                        raise ConnectionError("Inference tunnel failed")
                    await asyncio.sleep(0.05)
            async with aiohttp.ClientSession(
                connector=aiohttp.UnixConnector(path=str(path)),
                timeout=aiohttp.ClientTimeout(total=timeout),
            ) as client:
                yield client
        finally:
            if process.returncode is None:
                with suppress(ProcessLookupError):
                    process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), 2)
                except (TimeoutError, asyncio.CancelledError) as error:
                    if process.returncode is None:
                        with suppress(ProcessLookupError):
                            process.kill()
                    await asyncio.shield(process.wait())
                    if isinstance(error, asyncio.CancelledError):
                        raise
