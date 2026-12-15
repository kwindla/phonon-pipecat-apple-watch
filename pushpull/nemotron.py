"""Whole-turn Nemotron ASR over SSH. No provider fallback or server-side VAD."""

import asyncio
import io
import json
import wave

import aiohttp
from pipecat.frames.frames import TranscriptionFrame
from pipecat.services.stt_service import STTService
from pipecat.utils.time import time_now_iso8601

BASE = "http://localhost/v1"
# NeMo-Speech.cpp 0.2.0 /v1/models includes a leading dot for this English GGUF.
MODELS = {
    "en": (18084, ".nemotron-speech-streaming-en-0.6b.q8_0.gguf"),
    "en-cuda": (18085, ".nemotron-speech-streaming-en-0.6b.q8_0.gguf"),
    "3.5": (8082, "base-f16"),
}


async def read_json(response):
    if response.status != 200 or response.content_type != "application/json":
        raise ConnectionError("Unexpected Nemotron response")
    data = bytearray()
    async for part in response.content.iter_chunked(4096):
        data.extend(part)
        if len(data) > 32768:
            raise ValueError("Oversized Nemotron response")
    try:
        result = json.loads(data)
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ValueError("Invalid Nemotron response") from None
    if not isinstance(result, dict) or "error" in result:
        raise ValueError("Invalid Nemotron response")
    return result


async def verify(client, model, device):
    # The server uses its loaded checkpoint regardless of the POST model field.
    async with client.get(BASE + "/models", allow_redirects=False) as response:
        models = (await read_json(response)).get("data")
    if (
        not isinstance(models, list)
        or len(models) != 1
        or not isinstance(models[0], dict)
    ):
        raise ConnectionError("Missing Nemotron model")
    if (
        models[0].get("id") != model
        or models[0].get("capability") != "transcription"
        or models[0].get("device") != device
    ):
        raise ConnectionError("Expected base ASR unavailable")


class OneTurnNemotron(STTService):
    """The Watch has already segmented the input into one complete PCM frame."""

    def __init__(self, client, model, device="cpu"):
        super().__init__(audio_passthrough=False, sample_rate=16000)
        self.client = client
        self.model = model
        self.device = device
        self.failure = None
        self.pending = None
        self.result = asyncio.get_running_loop().create_future()

    async def finish(self):
        # The Pipecat audio worker can be awaiting a stalled POST when the
        # Watch ends the session. Release the HTTP request before worker teardown.
        try:
            return await asyncio.wait_for(self.result, 24)
        finally:
            if self.pending is not None and not self.pending.done():
                self.pending.cancel()

    async def run_stt(self, audio):
        try:
            if self.result.done():
                return
            self.pending = asyncio.create_task(self._request(audio))
            async with asyncio.timeout(20):
                text = await self.pending
            if self.result.done():
                return
            yield TranscriptionFrame(
                text=text, user_id="", timestamp=time_now_iso8601(), finalized=True
            )
            if not self.result.done():
                self.result.set_result(text)
        except asyncio.CancelledError:
            if asyncio.current_task().cancelling() or not self.result.cancelled():
                raise
        except TimeoutError:
            self.failure = "timeout"
        except (aiohttp.ClientError, ConnectionError):
            self.failure = "transport"
        except ValueError:
            self.failure = "invalid"
        except Exception:
            self.failure = "internal"
        finally:
            self.pending = None
            if not self.result.done():
                self.result.set_result(None)

    async def _request(self, audio):
        await verify(self.client, self.model, self.device)
        if self.result.done():
            raise asyncio.CancelledError
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "NONE"))
            wav.writeframes(audio)
        form = aiohttp.FormData()
        form.add_field(
            "file", buf.getvalue(), filename="turn.wav", content_type="audio/wav"
        )
        form.add_field("language", "en")
        form.add_field("model", self.model)
        async with self.client.post(
            BASE + "/audio/transcriptions", data=form, allow_redirects=False
        ) as response:
            text = (await read_json(response)).get("text")
        if not isinstance(text, str) or not text.strip() or len(text.encode()) > 8000:
            raise ValueError("Invalid transcript")
        return text.strip()
