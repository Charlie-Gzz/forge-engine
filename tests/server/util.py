"""Start a real Forge server (API process + engine process) for tests, and wait on engine stats."""

from __future__ import annotations

import time
from contextlib import contextmanager

import httpx

from forge.cli import LocalServer, parser

TINY_ARGS = [
    "--model", "tiny", "--num-blocks", "64", "--block-size", "8", "--max-model-len", "512",
    "--max-seqs", "8", "--max-batched-tokens", "64", "--aging-ms", "500",
]  # fmt: skip


@contextmanager
def server(extra: list[str] | None = None):
    args = parser().parse_args(["serve", *TINY_ARGS, *(extra or [])])
    with LocalServer(args) as url:
        yield url


def wait_idle(url: str, timeout_s: float = 30.0) -> dict:
    """Wait until the engine has nothing running or waiting and every KV block is free again."""
    deadline = time.monotonic() + timeout_s
    called = time.time()
    stats: dict = {}
    while time.monotonic() < deadline:
        stats = httpx.get(f"{url}/forge/stats").json()["engine"]
        fresh = stats.get("time", 0) > called  # snapshots are published every 0.25 s
        idle = fresh and stats.get("running") == 0 and stats.get("waiting") == 0
        if idle and stats["kv_blocks_free"] == stats["kv_blocks_total"] and stats["kv_live_sequences"] == 0:
            return stats
        time.sleep(0.1)
    raise AssertionError(f"engine did not go idle: {stats}")
