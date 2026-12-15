"""One unpaced Pipecat input stream per already-endpointed Watch turn."""

import asyncio
import base64
from contextlib import asynccontextmanager
import json
import time

from pipecat.frames.frames import InputAudioRawFrame
from websockets.asyncio.server import serve

from callcheck import phonellm
from .nemotron import MODELS, OneTurnNemotron, verify
from direct.pipeline import pipeline
from direct.opus import Decoder
from direct.transcribe import FOLLOW_UP, QUESTION, OneTurnGradium, fixture_checks


# The complete capture already includes 200 ms of real quiet. Extra context
# belongs exclusively to Gradium. Feed it in a burst, never into either VAD.
# Six more 80 ms frames give >=680 ms including real quiet, covering the
# configured 8-frame delay. Recheck final words if that setting changes.
STT_TAIL_BLOCKS = 6
STACK = "Describe your tech stack."
PLANETS = "In two short sentences tell me one fact about Mars and one fact about Venus."


def voice_prompt(recognizer, *, duplex=False):
    """Use the selected services as the source of truth for stack questions."""
    speech = {
        "en-cuda": "NVIDIA Nemotron 3 Speech English 0.6B Q8 transcribes each complete utterance on the GPU on a Linux inference server.",
        "en": "NVIDIA Nemotron 3 Speech English 0.6B Q8 transcribes each complete utterance on the CPU on a Linux inference server.",
        "3.5": "NVIDIA Nemotron 3.5 ASR transcribes each complete utterance on the CPU on a Linux inference server.",
        "gradium": "Gradium's cloud service transcribes the speech.",
        "fixture": "A local test fixture on the Mac supplies the transcript.",
    }[recognizer]
    mode = (
        " Apple voice processing handles echo control. The microphone stays on during replies so the wearer can interrupt."
        if duplex
        else " The microphone closes while answers play."
    )
    return (
        "Your name is Phonon. You are the Pipecat voice assistant on Apple Watch. "
        "PhoneLLM is your language model. "
        "The user's messages are automatic transcripts of speech. Silently resolve likely "
        "mishearings, homophones and false starts from context. In questions about this "
        "project, 'pie pea cat' means Pipecat and 'phone L L M' means PhoneLLM. "
        "Always say the intended name directly without repeating the mistaken spelling. "
        "Respect the speaker's latest correction. If different interpretations would change the answer and the intended "
        "meaning is unclear, ask a clarifying question. "
        "Speak naturally in English. Your words are read aloud. Avoid markdown, URLs and emoji. "
        "You have no tools to take actions. "
        "Use the following first-person description for questions about the full stack or what runs where. "
        "Mention all the models for a full overview. For a specific question answer only the relevant part. "
        "My name is Phonon. I'm a voice agent built with Pipecat. "
        "On the Apple Watch, Silero VAD detects speech, Pipecat Smart Turn 3.2 detects the end of a turn, "
        "and Gradium's Phonon 5M plus 3M Q8 synthesizes my voice locally. All three run in Rust. "
        "The Mac runs the Pipecat pipeline and manages the conversation history. "
        "It receives encrypted Opus audio over HTTPS from the Watch and streams my reply text back. "
        + speech
        + " PhoneLLM Mini Alpha 2 RC3 in NVFP4 generates my answers on the GPU on a Linux inference server. "
        "The Watch speaks those answers using Phonon's Reuben voice. " + mode
    )


def ms(start):
    return round(1000 * (time.monotonic() - start), 2)


def decode(payload, samples):
    # 104 samples of codec delay, independently asserted by native/WatchOpus.
    # Flush the encoder tail before trimming, including frame-aligned endings.
    if type(samples) is not int or not 3200 < samples <= 480000:
        raise ValueError("Invalid turn length")
    if len(payload) != ((samples + 104 + 319) // 320) * 40:
        raise ValueError("Incomplete Opus")
    decoder = Decoder()
    try:
        pcm = decoder.decode(payload)[208 : 208 + 2 * samples]
        if len(pcm) != 2 * samples:
            raise ValueError("Incomplete PCM")
        return pcm
    finally:
        decoder.close()


async def transcribe(pcm, service, stats):
    start = time.monotonic()
    async with pipeline(service) as source:
        stats["connectMS"] = ms(start)
        if isinstance(service, OneTurnNemotron):
            blocks = 1
            stats["sttTailMS"] = 0
            await source.push_audio_frame(
                InputAudioRawFrame(audio=pcm, sample_rate=16000, num_channels=1)
            )
            text = await service.finish()
            if not text:
                stats["asrFailure"] = service.failure or "cancelled"
                if service.failure == "invalid":
                    raise ValueError("Missing or invalid final transcript")
                raise ConnectionError("Nemotron unavailable")
        else:
            if not service.connected():
                raise ConnectionError("Gradium unavailable")
            # The terminal flush alone dropped the final word in two fixtures.
            blocks = (len(pcm) + 2559) // 2560 + STT_TAIL_BLOCKS
            stats["sttTailMS"] = STT_TAIL_BLOCKS * 80
            for offset in range(0, blocks * 2560, 2560):
                frame = InputAudioRawFrame(
                    audio=pcm[offset : offset + 2560].ljust(2560, b"\0"),
                    sample_rate=16000,
                    num_channels=1,
                )
                await source.push_audio_frame(frame)
            text = await service.finish(
                blocks, flush_timeout=24, drain_timeout=max(2, blocks / 64)
            )
        stats.update(sttMS=ms(start), blocks=blocks)
    if isinstance(service, OneTurnGradium) and service.failed:
        raise ConnectionError("Gradium failed")
    if not text.strip() or len(text.encode()) > 8000:
        raise ValueError("Missing or invalid final transcript")
    return text.strip()


@asynccontextmanager
async def recognition(key, *, nemotron=None):
    if nemotron:
        if key is not None:
            raise ValueError("Select a single recognizer")
        port, model = MODELS[nemotron]
        device = "cuda" if nemotron == "en-cuda" else "cpu"
        async with phonellm.inference_client("ASR", port, timeout=20) as client:
            await verify(client, model, device)
            yield lambda: OneTurnNemotron(client, model, device)
        return
    if key:
        yield lambda: OneTurnGradium(key)
        return

    # Exercise the real Gradium service over a private loopback WebSocket.
    count = 0

    async def fixture(socket):
        nonlocal count
        setup = json.loads(await socket.recv())
        if setup.get("input_format") != "pcm_16000":
            raise ValueError("Unexpected format")
        phrase = [QUESTION, FOLLOW_UP][count % 2]
        count += 1
        await socket.send('{"type":"ready"}')
        blocks = 0
        async for data in socket:
            msg = json.loads(data)
            if msg["type"] == "audio":
                pcm = base64.b64decode(msg["audio"], validate=True)
                if len(pcm) != 2560:
                    raise ValueError("Unexpected PCM size")
                blocks += 1
            if msg["type"] == "flush" and blocks:
                await socket.send(json.dumps(dict(type="text", text=phrase)))
                await socket.send(
                    json.dumps(dict(type="flushed", flush_id=msg["flush_id"]))
                )

    async with serve(fixture, "127.0.0.1", 0) as server:

        def service():
            stt = OneTurnGradium("offline")
            stt._api_endpoint_base_url = (
                f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
            )
            return stt

        yield service


class Agent:
    def __init__(
        self,
        service,
        client,
        *,
        gap=0.35,
        questions=None,
        recognizer="fixture",
        duplex=False,
    ):
        self.prompt = voice_prompt(recognizer, duplex=duplex)
        self.service = service
        self.client = client
        self.gap = gap
        self.questions = questions

    async def __call__(self, pcm, history, push, stats):
        question = await transcribe(pcm, self.service(), stats)
        if asyncio.current_task().cancelling():
            raise asyncio.CancelledError
        if hasattr(push, "transcribed"):
            push.transcribed(question)
        stats.update(words=len(question.split()), context=len(history) // 2)
        if self.questions:
            expected = self.questions[(stats["turn"] - 1) % len(self.questions)]
            stats.update(fixture_checks(expected, question))
        start = time.monotonic()

        def delta(token):
            stats.setdefault("firstTokenMS", ms(start))
            push(token)

        if self.client is not None:
            prompt = self.prompt
            if any(
                m["role"] == "assistant"
                and m["content"] == "[Response interrupted by user]"
                for m in history
            ):
                prompt += (
                    " An interruption marker means your previous answer was cut short. "
                    "Never read the marker aloud. Respond to the latest request."
                )
            answer, _ = await phonellm.infer(
                self.client,
                question,
                history,
                on_delta=delta,
                prompt=prompt,
                max_tokens=256,
            )
            if self.questions and self.questions[0] == STACK:
                normalized = "".join(answer.lower().split())
                stats["stackMatched"] = all(
                    name in normalized
                    for name in (
                        "watch",
                        "mac",
                        "linux",
                        "pipecat",
                        "nemotron",
                        "phonellm",
                        "phonon",
                        "silero",
                        "smartturn",
                    )
                )
            if self.questions and self.questions[0] == QUESTION:
                stats["expectedColor"] = "blue" in answer.casefold()
        else:
            delta("I mentioned blue. " if history else "The sky is blue. ")
            await asyncio.sleep(self.gap)
            delta("That is the short answer.")
        stats["llmMS"] = ms(start)
        return question
