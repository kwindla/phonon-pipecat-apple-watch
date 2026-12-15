import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from .phonellm import ALIAS, MODEL, completion


def row(text="", reason=None, model=MODEL, **extra):
    choice = dict(index=0, delta=dict(content=text, **extra), finish_reason=reason)
    return b"data: " + json.dumps(dict(model=model, choices=[choice])).encode()


DONE = b"data: [DONE]"


async def read(*rows):
    async def stream():
        for chunk in rows:
            yield chunk

    return await completion(stream(), SimpleNamespace(observe=AsyncMock()))


class PhoneTests(unittest.IsolatedAsyncioTestCase):
    async def test_alias_and_deltas(self):
        result = await read(
            row("The", model=ALIAS), row(" sky."), row(reason="stop"), DONE
        )
        self.assertEqual(result, "The sky.")

    async def test_no_partial_or_reasoning(self):
        for rows in (
            (row("text"),),
            (row(0), row("text", "stop"), DONE),
            (row("text", "stop", refusal="blocked"), DONE),
            (row("text", "stop", reasoning_content="hidden"), DONE),
            (b'data: {"model":"fixture","choices":null}', DONE),
            (b":" + b"x" * 131072, DONE),
            (row("text", "stop"),),
            (row("text", "length"), DONE),
            (row("x", "stop", model="unexpected"), DONE),
            (row("x", "stop", reasoning="hidden"), DONE),
            (row("<think>"), row("x", "stop"), DONE),
            (row("x" * 161, "stop"), DONE),
            (row("x", "stop"), row("y"), DONE),
        ):
            with self.assertRaises(ValueError):
                await read(*rows)

    async def test_history_trim_and_completion(self):
        from .phonellm import infer
        from unittest.mock import MagicMock

        async def stream():
            for item in (row("Mars."), row(reason="stop"), DONE):
                yield item

        client = MagicMock()
        response = client.post.return_value.__aenter__.return_value
        response.status = 200
        response.content_type = "text/event-stream"
        response.content = stream()
        pair = [
            dict(role="user", content="x" * 4096),
            dict(role="assistant", content="Answer."),
        ]
        reply, _ = await infer(client, "Question?", pair * 12)
        self.assertEqual(reply, "Mars.")
        kwargs = client.post.call_args.kwargs
        self.assertFalse(kwargs["allow_redirects"])
        self.assertEqual(kwargs["json"]["model"], MODEL)
        messages = kwargs["json"]["messages"]
        self.assertEqual(messages[-1]["content"], "Question?")
        self.assertEqual(messages[-3:-1], pair)
        self.assertLess(len(messages), 26)
        self.assertEqual(len(messages) % 2, 0)
        with self.assertRaises(ValueError):
            await infer(client, "Question?", pair[:1])

    async def test_reject_redirects_and_non_stream(self):
        from .phonellm import infer
        from unittest.mock import MagicMock

        for code, kind in ((302, "text/event-stream"), (200, "text/html")):
            client = MagicMock()
            response = client.post.return_value.__aenter__.return_value
            response.status = code
            response.content_type = kind
            with self.assertRaises(RuntimeError):
                await infer(client, "Question?", [])
