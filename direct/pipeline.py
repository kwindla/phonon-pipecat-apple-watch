import asyncio
from contextlib import asynccontextmanager
import json
import time

from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import (
    PipelineWorker,
    PipelineParams,
    ProcessorUnusablePolicy,
)
from pipecat.workers.runner import WorkerRunner

from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_transport import TransportParams


class WatchInput(BaseInputTransport):
    accepting_audio = False

    async def pause(self, frame):
        self.accepting_audio = False
        await super().pause(frame)

    async def stop(self, frame):
        self.accepting_audio = False
        await super().stop(frame)

    async def cancel(self, frame):
        self.accepting_audio = False
        await super().cancel(frame)

    async def cleanup(self):
        self.accepting_audio = False
        await super().cleanup()

    async def start(self, frame):
        await super().start(frame)
        await self.set_transport_ready(frame)
        self.accepting_audio = True


def emit(**data):
    print(json.dumps(data, allow_nan=False), flush=True)


async def wait_for(test, label, seconds=8):
    deadline = time.monotonic() + seconds
    while not test():
        if time.monotonic() >= deadline:
            raise TimeoutError(label)
        await asyncio.sleep(0.003)


@asynccontextmanager
async def pipeline(service):
    source = WatchInput(
        TransportParams(
            audio_in_enabled=True, audio_in_sample_rate=16000, audio_in_passthrough=True
        )
    )
    worker = PipelineWorker(
        Pipeline([source, service]),
        params=PipelineParams(audio_in_sample_rate=16000),
        processor_unusable_policy=ProcessorUnusablePolicy.CANCEL,
        idle_timeout_secs=None,
        enable_rtvi=False,
    )
    ready = asyncio.Event()

    @worker.event_handler("on_pipeline_started")
    async def started(*args):
        ready.set()

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    task = asyncio.create_task(runner.run())
    try:
        await asyncio.wait_for(ready.wait(), 10)
        yield source
        if service.is_usable and not task.done():
            await asyncio.wait_for(worker.end(), 8)
        elif not task.done():
            await runner.cancel()
        await asyncio.wait_for(asyncio.shield(task), 10)
    finally:
        if not task.done():
            await runner.cancel()
            await asyncio.wait_for(task, 8)
