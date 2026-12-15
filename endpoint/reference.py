"""Prepare deterministic PCM and a Mac reference without running live services."""

import subprocess
import tempfile
import wave
from pathlib import Path
import json
import struct
import asyncio
import numpy as np
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from loguru import logger

logger.remove()
d = Path(".build/endpoint")
d.mkdir(parents=True, exist_ok=True)


def held_out():
    phrases = [
        "How long does it take to get there?",
        "I would like to go to the store, but I need to finish this first.",
        "Yes.",
        "Why?",
        "Let me think about that for a moment.",
        "If I take the train instead of the bus, when will I arrive?",
        "The first thing I want to do is",
        "What I meant was, um, could you give me another example?",
    ]
    with tempfile.TemporaryDirectory() as tmp:
        for i, phrase in enumerate(phrases):
            path = Path(tmp) / f"{i}.wav"
            subprocess.run(
                ["say", "-o", str(path), "--data-format=LEI16@16000", phrase],
                check=True,
            )
            with wave.open(str(path)) as file:
                assert (
                    file.getnchannels(),
                    file.getsampwidth(),
                    file.getframerate(),
                ) == (1, 2, 16000)
                x = np.frombuffer(file.readframes(file.getnframes()), dtype="<i2")
            end = np.flatnonzero(np.abs(x.astype(int)) > 100)[-1] + 1
            for cut in [63, 100]:
                yield f"holdout-{i}-{cut}", np.pad(x[: end * cut // 100], (0, 3200))


class CallSilero(SileroVADAnalyzer):
    """Bring the quiet three-channel Watch downmix into the detector's useful range."""

    async def analyze_audio(self, buffer):
        # Only scale the analyzer's copy. Preserve the verified samples for Gradium.
        pcm = np.frombuffer(buffer, dtype="<i2").astype(np.int32)
        peak = int(np.abs(pcm).max(initial=0))
        gain = min(16, max(1, 30000 // max(1, peak)))
        normalized = (pcm * gain).astype("<i2")
        return await super().analyze_audio(normalized.tobytes())


clips = dict(held_out())


def quiet(n):
    return np.zeros(n * 1280, dtype="<i2")


def clip(i, cut=100):
    return clips[f"holdout-{i}-{cut}"]


examples = [
    ("complete", [clip(0)]),
    ("resume", [clip(0, 63), quiet(6), clip(0)]),
    ("fallback", [clip(0, 63)]),
    ("silent", []),
    ("rapid", [clip(0), quiet(2), clip(0)]),
    ("long", [clip(1, 63), quiet(6), clip(5, 63), quiet(6), clip(0)]),
]
model = LocalSmartTurnAnalyzerV3()
model._log_data = False
model.set_sample_rate(16000)


class Measured(CallSilero):
    """Observe the reference's actual per-frame speech boundary before batching."""

    through = 0
    last_speech = 0

    def voice_confidence(self, audio):
        self.confidence = super().voice_confidence(audio)
        return self.confidence

    def _get_smoothed_volume(self, audio):
        volume = super()._get_smoothed_volume(audio)
        self.through += len(audio) // 2
        if (
            self.confidence >= self._params.confidence
            and volume >= self._params.min_volume
        ):
            self.last_speech = self.through
        return volume


async def reference(x):
    vad = Measured(params=VADParams(stop_secs=0.2, min_volume=0.35))
    vad.set_sample_rate(16000)
    events = []
    begin = None
    pending = False
    for k, batch in enumerate(x.reshape(-1, 1280), 1):
        state = (await vad.analyze_audio(batch.tobytes())).name.lower()
        if state == "speaking":
            if begin is None:
                begin = max(0, k * 1280 - 16000)
            pending = False
        if state == "quiet" and begin is not None and not pending:
            stop = vad.last_speech + 3200
            if vad.through < stop:
                continue
            p = model._predict_endpoint(x[begin:stop].astype(np.float32) / 32768)[
                "probability"
            ]
            events.append(
                dict(
                    batch=k,
                    score=p,
                    frames=stop - begin,
                    stop=stop,
                    lastSpeech=vad.last_speech,
                )
            )
            # Check the exact input boundaries for every candidate in the
            # local synthetic test pack. No recordings in the fixture generator.
            assert stop - vad.last_speech == 3200 and stop <= vad.through
            pending = True
    await vad.cleanup()
    return events


async def main():
    result = []
    with (d / "endpoint.bin").open("wb") as f:
        for name, pieces in examples:
            x = np.concatenate([quiet(7), *pieces, quiet(52)])
            x = x[: len(x) // 1280 * 1280]
            events = await reference(x)
            print(
                name,
                len(x) // 1280,
                [(e["batch"], round(e["score"], 5)) for e in events],
            )
            result.append(dict(name=name, events=events))
            f.write(struct.pack("<I", len(x)))
            f.write(x.tobytes())
    (d / "reference.json").write_text(json.dumps(result))


asyncio.run(main())
