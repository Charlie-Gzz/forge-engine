"""GPU memory and power sampling through NVML, in a background thread (host or container)."""

from __future__ import annotations

import math
import threading
import time


class GpuSampler:
    def __init__(self, interval_s: float = 0.25, index: int = 0):
        self.interval_s = interval_s
        self.index = index
        self.samples: list[tuple[float, int, float]] = []  # (perf_counter s, memory used MiB, power W)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.available = True

    _handle = None

    def read(self) -> tuple[int, float] | None:
        try:
            import pynvml

            if self._handle is None:
                pynvml.nvmlInit()
                self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.index)
            mem = pynvml.nvmlDeviceGetMemoryInfo(self._handle).used // 2**20
            power = pynvml.nvmlDeviceGetPowerUsage(self._handle) / 1000.0
            return mem, power
        except Exception:  # NVML missing (CI) or not exposed: memory numbers are reported as absent
            self.available = False
            return None

    def __enter__(self) -> GpuSampler:
        def loop():
            while not self._stop.is_set():
                r = self.read()
                if r is None:
                    return
                self.samples.append((time.perf_counter(), r[0], round(r[1], 1)))
                self._stop.wait(self.interval_s)

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(5)

    def peak_mib(self, start: float = -math.inf, end: float = math.inf) -> int | None:
        return max((m for t, m, _ in self.samples if start <= t <= end), default=None)

    def energy_j(self, start: float, end: float) -> float | None:
        """Board energy over [start, end] (perf_counter seconds): trapezoid over the power samples."""
        pts = [(t, p) for t, _, p in self.samples if start <= t <= end]
        if len(pts) < 2:
            return None
        return sum((t1 - t0) * (p0 + p1) / 2 for (t0, p0), (t1, p1) in zip(pts, pts[1:], strict=False))

    def mean_power_w(self, start: float, end: float) -> float | None:
        pts = [p for t, _, p in self.samples if start <= t <= end]
        return sum(pts) / len(pts) if pts else None
