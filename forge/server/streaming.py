"""Incremental detokenization with stop strings, and Server-Sent Events framing.

Text is re-decoded from all generated ids at each step (simple and always right for byte-level BPE;
the cost is small next to a model step). Text is held back while it ends in an incomplete UTF-8
sequence (decoded as U+FFFD) or could still be the start of a stop string.
"""

from __future__ import annotations

import json
from collections.abc import Callable

REPLACEMENT = "�"


class Detokenizer:
    def __init__(self, decode: Callable[[list[int]], str], stop: list[str] | None = None):
        self.decode = decode
        self.stop = stop or []
        self.ids: list[int] = []
        self.emitted = 0  # characters of the text already returned
        self.stopped = False  # a stop string was found; the text is final
        self.text = ""

    def add(self, token: int) -> str:
        """Add one generated token; return the newly safe text (may be empty)."""
        if self.stopped:
            return ""
        self.ids.append(token)
        text = self.decode(self.ids)
        cut = self._first_stop(text)
        if cut is not None:
            self.stopped = True
            self.text = text[:cut]
            return self._take(len(self.text))
        self.text = text
        safe = len(text)
        if text.endswith(REPLACEMENT):
            safe = len(text.rstrip(REPLACEMENT))
        safe = min(safe, len(text) - self._stop_prefix_len(text))
        return self._take(safe)

    def finish(self) -> str:
        """Generation ended: release whatever was held back (unless a stop string cut the text)."""
        return self._take(len(self.text))

    def _take(self, upto: int) -> str:
        if upto <= self.emitted:
            return ""
        out = self.text[self.emitted : upto]
        self.emitted = upto
        return out

    def _first_stop(self, text: str) -> int | None:
        # Only search the region that can contain a new match: a stop string ending in new text.
        longest = max((len(s) for s in self.stop), default=0)
        start = max(0, self.emitted - longest)
        hits = [i for s in self.stop if (i := text.find(s, start)) != -1]
        return min(hits) if hits else None

    def _stop_prefix_len(self, text: str) -> int:
        """Length of the longest suffix of `text` that is a proper prefix of some stop string."""
        best = 0
        for s in self.stop:
            for k in range(min(len(s) - 1, len(text)), best, -1):
                if text.endswith(s[:k]):
                    best = k
                    break
        return best


def sse(data: dict | str) -> str:
    payload = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return f"data: {payload}\n\n"
