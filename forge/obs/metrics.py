"""Prometheus metrics for the API server (`/metrics`). One registry per app, so tests can make many."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10, 20, 60)


class Metrics:
    def __init__(self):
        r = self.registry = CollectorRegistry()
        self.requests = Counter("forge_requests", "Finished requests", ["lane", "finish_reason"], registry=r)
        self.rejected = Counter("forge_requests_rejected", "Requests rejected before running", registry=r)
        self.prompt_tokens = Counter("forge_prompt_tokens", "Prompt tokens of admitted requests", registry=r)
        self.generation_tokens = Counter("forge_generation_tokens", "Generated tokens", registry=r)
        self.ttft = Histogram(
            "forge_time_to_first_token_seconds", "Time to first token", ["lane"], buckets=LATENCY_BUCKETS, registry=r
        )
        self.itl = Histogram(
            "forge_inter_token_latency_seconds", "Time between tokens", ["lane"], buckets=LATENCY_BUCKETS, registry=r
        )
        self.e2e = Histogram(
            "forge_request_latency_seconds", "Request latency, arrival to last token", ["lane"],
            buckets=LATENCY_BUCKETS, registry=r,
        )  # fmt: skip
        self.engine = {
            name: Gauge(f"forge_engine_{name}", help_, registry=r)
            for name, help_ in [
                ("running", "Requests running in the engine"),
                ("waiting", "Requests waiting in the engine"),
                ("kv_blocks_total", "KV cache blocks"),
                ("kv_blocks_free", "KV cache blocks free or evictable"),
                ("steps", "Engine steps since start"),
                ("preemptions", "Preemptions since start"),
                ("kv_usage", "Share of KV cache blocks in use (not free or evictable), 0 to 1"),
                ("torch_allocated_mib", "GPU memory in live PyTorch tensors (MiB)"),
                ("torch_reserved_mib", "GPU memory held by PyTorch's caching allocator (MiB)"),
            ]
        }

    def update_engine(self, stats: dict) -> None:
        if stats.get("kv_blocks_total"):  # the same fraction vLLM exports, so monitoring tools can read both
            stats = {**stats, "kv_usage": 1 - stats.get("kv_blocks_free", 0) / stats["kv_blocks_total"]}
        for name, gauge in self.engine.items():
            if name in stats:
                gauge.set(stats[name])

    def render(self) -> bytes:
        return generate_latest(self.registry)
