import time
from pipecat.utils.text.simple_text_aggregator import SimpleTextAggregator


class SentenceProbe:
    """Run the installed Pipecat sentence boundary logic without speaking partial text."""

    def __init__(self):
        self.first = self.sentence = self.text_done = self.complete = None
        self.flushed = self.failed = False
        try:
            self.aggregator = SimpleTextAggregator(language="en")
        except Exception:
            self.failed = True

    async def observe(self, event):
        if self.failed:
            return
        now = time.monotonic()
        try:
            if event.type == "response.output_text.delta":
                if event.delta.strip() and self.first is None:
                    self.first = now
                if self.sentence is None:
                    async for part in self.aggregator.aggregate(event.delta):
                        if part.text.strip() and self.sentence is None:
                            self.sentence = time.monotonic()
            elif event.type == "response.output_text.done":
                self.text_done = now
            elif event.type == "response.completed":
                self.complete = now
                if self.sentence is None and await self.aggregator.flush():
                    self.sentence = now
                    self.flushed = True
        except Exception:
            # A tokenizer failure must not affect speech.
            self.failed = True

    def offsets(self, start, end):
        if self.failed or any(
            t is None or not start <= t <= end
            for t in (self.first, self.sentence, self.complete)
        ):
            return {"excluded": "probeFailed" if self.failed else "milestoneRange"}
        result = dict(
            firstTextMS=round((self.first - start) * 1000, 1),
            firstSentenceMS=round((self.sentence - start) * 1000, 1),
            completionMS=round((self.complete - start) * 1000, 1),
            sentenceLeadMS=round(max(0, self.complete - self.sentence) * 1000, 1),
            onFlush=self.flushed,
        )
        if self.text_done is not None and start <= self.text_done <= end:
            result["textDoneMS"] = round((self.text_done - start) * 1000, 1)
        return result
