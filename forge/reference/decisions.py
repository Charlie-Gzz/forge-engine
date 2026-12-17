"""Decision log: one line per scheduler or KV-cache decision.

The C++ core must write byte-identical logs for the same seeded event sequence (level L1D),
so the format is deliberately plain: `kind key=value key=value`, fields in the order given, integer
lists comma-joined with no spaces, empty lists as `-`.
"""

from __future__ import annotations


def _fmt(value) -> str:
    if isinstance(value, (list, tuple)):
        return ",".join(str(v) for v in value) if value else "-"
    if isinstance(value, bool):
        return "1" if value else "0"
    return str(value)


class DecisionLog:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.lines: list[str] = []

    def emit(self, kind: str, **fields) -> None:
        if self.enabled:
            parts = [kind] + [f"{k}={_fmt(v)}" for k, v in fields.items()]
            self.lines.append(" ".join(parts))

    def text(self) -> str:
        return "\n".join(self.lines) + ("\n" if self.lines else "")
