"""Record the KV block map step by step for the replay site.

Block tables only grow at the end while a request runs, and a request's table disappears all at once when it
finishes or is paused. So each row stores only what changed since the last row: the blocks appended to each
table and the requests whose tables were dropped. A replay rebuilds every table exactly from these rows.

Row: {"step": n, "t_us": t, "free": free_blocks, "grow": {"rid": [block ids]}, "drop": [rid, ...]}
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator


class KvRecorder:
    def __init__(self) -> None:
        self.tables: dict[int, list[int]] = {}

    def observe(self, step: int, t_us: int, tables: dict[int, list[int]], free: int) -> dict | None:
        """Compare with the last tables; return the change row, or None if nothing changed."""
        grow: dict[str, list[int]] = {}
        drop = sorted(rid for rid in self.tables if rid not in tables)
        for rid, table in tables.items():
            old = self.tables.get(rid, [])
            if table[: len(old)] != old:  # the table was rebuilt (freed and refilled between two rows)
                drop.append(rid)
                old = []
            if len(table) > len(old):
                grow[str(rid)] = list(table[len(old) :])
        self.tables = {rid: list(table) for rid, table in tables.items()}
        if not grow and not drop:
            return None
        return {"step": step, "t_us": t_us, "free": free, "grow": grow, "drop": drop}


def replay(rows: Iterable[dict]) -> Iterator[tuple[dict, dict[int, list[int]]]]:
    """Yield (row, tables after the row) for each row. The site's JavaScript does the same."""
    tables: dict[int, list[int]] = {}
    for row in rows:
        for rid in row["drop"]:
            tables.pop(rid, None)
        for rid, blocks in row["grow"].items():
            tables.setdefault(int(rid), []).extend(blocks)
        yield row, tables


class KvLog:
    """Write recorder rows to a JSON lines file, line-buffered so a crash keeps what was written."""

    def __init__(self, path: str) -> None:
        self.recorder = KvRecorder()
        self.file = open(path, "a", buffering=1, encoding="utf-8")  # closed by close()

    def observe(self, step: int, t_us: int, tables: dict[int, list[int]], free: int) -> None:
        row = self.recorder.observe(step, t_us, tables, free)
        if row is not None:
            self.file.write(json.dumps(row, separators=(",", ":")) + "\n")

    def close(self) -> None:
        self.file.close()
