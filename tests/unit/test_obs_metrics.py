"""Prometheus gauges from engine stats, including the KV usage fraction monitoring tools read."""

from forge.obs.metrics import Metrics


def scrape(m: Metrics) -> dict[str, float]:
    out = {}
    for line in m.render().decode().splitlines():
        if line and not line.startswith("#"):
            name, value = line.rsplit(" ", 1)
            out[name] = float(value)
    return out


def test_kv_usage_is_the_share_of_blocks_not_free():
    m = Metrics()
    m.update_engine({"running": 3, "waiting": 1, "kv_blocks_total": 400, "kv_blocks_free": 100, "preemptions": 2})
    s = scrape(m)
    assert s["forge_engine_kv_usage"] == 0.75
    assert s["forge_engine_running"] == 3 and s["forge_engine_preemptions"] == 2


def test_no_kv_total_leaves_usage_unset():
    m = Metrics()
    m.update_engine({"running": 1})
    assert scrape(m)["forge_engine_kv_usage"] == 0.0  # a gauge starts at 0 and is not written


def test_allocator_gauges_follow_engine_stats():
    m = Metrics()
    m.update_engine({"torch_allocated_mib": 9123.5, "torch_reserved_mib": 9600.0})
    s = scrape(m)
    assert s["forge_engine_torch_allocated_mib"] == 9123.5
    assert s["forge_engine_torch_reserved_mib"] == 9600.0


def test_allocator_stats_empty_without_cuda(monkeypatch):
    import torch

    from forge.server.engine_client import allocator_stats

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert allocator_stats() == {}
