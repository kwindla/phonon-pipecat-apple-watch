"""One developer pairing, with isolated short-lived conversations."""

import asyncio
import base64

from aiohttp import web

from .session import Conversation
from .streaming import MEDIA


class Host(Conversation):
    """The pairing key can only start a conversation. It cannot submit turns."""

    def __init__(self, agent, emit, *, limit=0, duplex=False, count=0, idle=180):
        super().__init__(agent, emit, limit=limit, duplex=duplex)
        self.count = count
        self.idle = idle
        self.serial = 0
        self.child = None
        self.monitor = None
        self.lock = asyncio.Lock()
        self.completed = 0
        self.receipts = []

    async def start(self, request):
        if (
            request.content_type == MEDIA
            or not 28 <= (request.content_length or 0) <= 1024
        ):
            raise web.HTTPBadRequest()
        return await super()._poll(request)

    async def _poll(self, request):
        # Pin this request to its original conversation across all awaits.
        child = self.child
        if child is None or child.done.is_set():
            raise web.HTTPGone()
        return await child._poll(request)

    async def exchange(self, msg):
        serial = msg.get("turn")
        if (
            msg.get("op") != "start"
            or type(serial) is not int
            or not 0 < serial < 2**53
        ):
            raise web.HTTPBadRequest()
        async with self.lock:
            if self.done.is_set() or serial <= self.serial:
                raise web.HTTPConflict()
            await self.retire()
            if self.done.is_set():
                raise web.HTTPGone()

            self.serial = serial

            def report(**row):
                self.report(conversation=serial, **row)

            child = Conversation(
                self.agent, report, limit=self.limit, duplex=self.duplex, slots=24
            )
            self.child = child
            child.on_open = lambda turn: report(case="upload-open", turn=turn)
            self.monitor = asyncio.create_task(self.observe(child, report))
            report(case="started")
            return dict(
                last=True, run=child.run, key=base64.b64encode(child._key).decode()
            )

    async def observe(self, child, report):
        try:
            outcome = "done"
            try:
                await child.wait(self.idle)
            except TimeoutError:
                outcome = (
                    "failed"
                    if child.closing and not child.closing.done()
                    else "expired"
                )
            result = dict(
                case=outcome,
                confirmed=child.confirmed,
                result=child.reason,
                **child.diagnostics(),
            )
            report(**result)
            self.completed += 1
            if self.count:
                self.receipts.append(result)
                if self.completed >= self.count:
                    self.done.set()
        finally:
            child.close()

    async def retire(self):
        if self.child is not None:
            self.child.close()
            try:
                await asyncio.shield(self.monitor)
            finally:
                # A cancelled HTTP request must not orphan an active drain.
                if self.monitor.done():
                    self.monitor = self.child = None

    async def shutdown(self):
        self.done.set()
        async with self.lock:
            await self.retire()
        self.close()
