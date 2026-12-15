"""Tap-to-record Watch sessions. No audio files, transcripts or API keys in logs."""

import asyncio
import io
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
import wave

from dotenv import dotenv_values
from pipecat.frames.frames import (
    InterimTranscriptionFrame,
    TranscriptionFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.services.gradium.stt import GradiumSTTService
from websockets.protocol import State

from .pipeline import wait_for

BLOCKS = 100
PHRASE = "The blue bicycle is parked beside the old stone bridge."
QUESTION = "What color is the sky on a clear sunny day?"
FOLLOW_UP = "What color did you just mention?"


def fixture_checks(reference, text):
    """Keep the literal result alongside the spoken-word comparison."""
    expected = re.findall("[a-z]+", reference.lower())
    actual = re.findall("[a-z]+", text.lower())
    normalized = ["color" if token == "colour" else token for token in actual]
    return dict(
        fixtureMatched=actual == expected, fixtureEquivalent=normalized == expected
    )


def fixture(phrase=PHRASE):
    """Generated speech in a simulator-only WAV. Never open a Mac microphone."""
    with tempfile.TemporaryDirectory() as root:
        path = Path(root) / "phrase.wav"
        subprocess.run(
            [
                "say",
                "-o",
                str(path),
                "--file-format=WAVE",
                "--data-format=LEI16@48000",
                phrase,
            ],
            check=True,
            timeout=15,
        )
        with wave.open(str(path)) as audio:
            if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (
                1,
                2,
                48000,
            ):
                raise ValueError("Unexpected speech fixture format")
            data = audio.readframes(audio.getnframes())
    if not data or len(data) > 7 * 96000:
        raise ValueError("Unexpected speech duration")
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setparams((1, 2, 48000, 0, "NONE", "not compressed"))
        wav.writeframes(bytes(24000) + data + bytes(9 * 96000 - len(data) - 24000))
    return output.getvalue()


class _CheckedSocket:
    """Observe write failures before Pipecat 1.18 logs and suppresses them."""

    def __init__(self, socket, fail):
        self.socket = socket
        self.fail = fail

    def __getattr__(self, name):
        return getattr(self.socket, name)

    def __aiter__(self):
        return self.socket.__aiter__()

    async def send(self, *args, **kwargs):
        try:
            return await self.socket.send(*args, **kwargs)
        except Exception:
            self.fail()
            raise


class OneTurnGradium(GradiumSTTService):
    """Collect every committed Gradium segment for one Watch recording."""

    def __init__(self, key):
        super().__init__(
            api_key=key,
            sample_rate=16000,
            reconnect_on_error=False,
            settings=self.Settings(delay_in_frames=8),
        )
        self.sent_batches = 0
        self.first_token = None
        self.transcript = ""
        self.segments = 0
        self.finalized = asyncio.Event()
        self._terminal_flush = None
        self._confirmed_flush = None
        self.failed = False

    def _fail(self):
        self.failed = True
        self.finalized.set()

    async def _websocket_connect(self, *args, **kwargs):
        socket = await super()._websocket_connect(*args, **kwargs)
        return _CheckedSocket(socket, self._fail)

    async def push_error(self, *args, **kwargs):
        self._fail()
        await super().push_error(*args, **kwargs)

    def connected(self):
        return (
            not self.failed
            and self._websocket is not None
            and self._websocket.state is State.OPEN
            and self.is_usable
        )

    async def run_stt(self, audio):
        if len(audio) != 2560 or not self.connected():
            self._fail()
            raise RuntimeError("Gradium input unavailable")
        async for frame in super().run_stt(audio):
            yield frame
        if not self.connected() or self._audio_buffer:
            self._fail()
            raise ConnectionError("Gradium audio send failed")
        self.sent_batches += 1

    async def _handle_text(self, text):
        # A token beyond Pipecat's terminal aggregation window invalidates
        # the snapshot. Never silently deliver a reply still being generated.
        if self.finalized.is_set():
            self._fail()
            return
        await super()._handle_text(text)

    async def push_frame(self, frame, *args, **kwargs):
        if (
            isinstance(frame, InterimTranscriptionFrame)
            and frame.text.strip()
            and self.first_token is None
        ):
            self.first_token = time.monotonic()
        # Interim frames are cumulative hypotheses. Only append the committed
        # segments, which may span multiple speech pauses within one question.
        if isinstance(frame, TranscriptionFrame) and frame.text.strip():
            self.transcript = (self.transcript + " " + frame.text).strip()
            self.segments += 1
        await super().push_frame(frame, *args, **kwargs)

    def confirm_finalize(self):
        # Pipecat 1.18 calls this only for a matching flush_id. Older
        # acknowledgements also schedule aggregation, but cannot end capture.
        super().confirm_finalize()
        self._confirmed_flush = self._flush_counter

    async def _finalize_accumulated_text(self):
        confirmed = self._confirmed_flush
        await super()._finalize_accumulated_text()
        # The service waits for trailing tokens and emits no text on silence.
        if (
            self._terminal_flush is not None
            and confirmed == self._confirmed_flush == self._flush_counter
            and self._flush_counter >= self._terminal_flush
        ):
            if self._accumulated_text:
                self._fail()
                return
            self.finalized.set()

    async def finish(self, count, *, flush_timeout=6, drain_timeout=2):
        await wait_for(
            lambda: self.failed or self.sent_batches == count,
            "Gradium audio drain",
            drain_timeout,
        )
        if not self.connected() or self._terminal_flush is not None:
            raise ConnectionError("Gradium flush failed")
        # A system frame can overtake PCM. Queue the capture boundary only
        # after all verified batches have passed through the STT sender.
        self._terminal_flush = self._flush_counter + 1
        await self.queue_frame(VADUserStoppedSpeakingFrame(stop_secs=0.0))
        await asyncio.wait_for(self.finalized.wait(), flush_timeout)
        if self.failed:
            raise ConnectionError("Gradium stream failed")
        return self.transcript


def credentials(env_file, name="GRADIUM_API_KEY"):
    key = (
        dotenv_values(env_file, interpolate=False).get(name)
        if env_file
        else os.environ.get(name)
    )
    if not key:
        raise ValueError(f"Configure {name} on the Mac")
    return key
