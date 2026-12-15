"""Bounded English clause commits from one ordered, append-only agent response."""

import re
import threading
import time
from concurrent.futures import Future

# Wait for visible whitespace before deciding that a dot ends a sentence.
# Conservative for titles, initials, common abbreviations and dotted acronyms.
_SUFFIX = re.compile(
    r"(?i)(?:^|\s)(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|etc|fig|no|ph\.d|e\.g|i\.e|(?:[a-z]\.)*[a-z])\.$"
)
_STOP = re.compile(r"""[.?!]+["'”’)]*(?=\s)""")


class ClauseStream:
    """Use a fresh instance per turn. Four slots match PhononKit's audio buffers."""

    def __init__(self, *, slots=4):
        if not 1 <= slots <= 24:
            raise ValueError("Invalid clause budget")
        self.slots = tuple(Future() for _ in range(slots))
        self._lock = threading.RLock()
        self._buffer = ""
        self.committed_at = []
        self._index = 0
        self._sequence = 0
        self.finished = False
        self.cancelled = False
        self._notify = None
        self._claimed = False

    def bind(self, notify):
        with self._lock:
            if self._claimed or self.cancelled:
                raise ValueError("Stream already used or cancelled")
            self._claimed = True
            self._notify = notify

    def _emit(self, value):
        if not value or len(value) > 160 or self._index == len(self.slots):
            raise ValueError("Turn exceeds its clause budget")
        slot = self.slots[self._index]
        self._index += 1
        self.committed_at.append(time.monotonic())
        slot.set_result(value)

    def push(self, sequence, delta, *, final=False):
        """Reject missing, late and duplicate deltas without silently repeating text."""
        with self._lock:
            if (
                self.finished
                or self.cancelled
                or type(sequence) is not int
                or sequence != self._sequence
            ):
                raise ValueError("Closed stream or unexpected sequence")
            if not isinstance(delta, str) or "\0" in delta or len(delta) > 640:
                raise ValueError("Invalid text delta")
            self._sequence += 1
            self._buffer += delta
            try:
                while self._index < len(self.slots) - 1:
                    cut = None
                    for match in _STOP.finditer(self._buffer):
                        part = self._buffer[: match.end()].strip()
                        if _SUFFIX.search(part):
                            continue
                        cut = match.end()
                        break
                    if (cut is None or cut > 160) and len(self._buffer) > 160:
                        # Avoid cutting inside a token. Keep enough room for the final tail.
                        cut = max(
                            (
                                i
                                for i, c in enumerate(self._buffer[:161])
                                if c.isspace()
                            ),
                            default=-1,
                        )
                        if cut < 1:
                            raise ValueError("No safe clause boundary")
                    if cut is None:
                        break
                    self._emit(self._buffer[:cut].strip())
                    self._buffer = self._buffer[cut:].lstrip()
                if len(self._buffer) > 160:
                    raise ValueError("Turn exceeds remaining space")
                if final:
                    if self._buffer.strip():
                        self._emit(self._buffer.strip())
                    if not self._index:
                        raise ValueError("Empty response")
                    self._buffer = ""
                    self.finished = True
                    if self._index < len(self.slots):
                        self.slots[self._index].set_result(None)
            except ValueError:
                self.cancel()
                raise

    def cancel(self):
        with self._lock:
            self.cancelled = True
            self._buffer = ""
            for slot in self.slots:
                slot.cancel()
            if self._notify:
                self._notify(None)
