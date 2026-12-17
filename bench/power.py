"""Host-side GPU power sampler for the energy meter and the clock offset to a Forge server.

NVML runs on the Windows host (WSL 2 containers don't expose it). Power comes from the instantaneous
field (`NVML_FI_DEV_POWER_INSTANT`, milliwatts), not `nvmlDeviceGetPowerUsage`, which is a 1 s average
on this GPU. Samples are taken every 50 ms with wall-clock times; the sensor itself refreshes about every
250 ms (docs/METHOD.md, section 9), so the trace is right over windows, not within a single step.
"""

from __future__ import annotations

import threading
import time

import httpx

from forge.obs.energy import clock_offset


class PowerSampler:
    def __init__(self, interval_s: float = 0.05, index: int = 0):
        import pynvml

        self.nvml = pynvml
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        self.interval_s = interval_s
        self.samples: list[tuple[float, float]] = []  # (wall-clock s, watts)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.field = pynvml.NVML_FI_DEV_POWER_INSTANT
        if self._read_instant() is None:
            self.field = None  # fall back to the averaged reading, noted in the results
        self.source = "NVML_FI_DEV_POWER_INSTANT" if self.field is not None else "nvmlDeviceGetPowerUsage (1 s average)"

    def _read_instant(self) -> float | None:
        v = self.nvml.nvmlDeviceGetFieldValues(self.handle, [self.nvml.NVML_FI_DEV_POWER_INSTANT])[0]
        return v.value.uiVal / 1000.0 if v.nvmlReturn == 0 else None

    def read(self) -> float:
        if self.field is not None:
            w = self._read_instant()
            if w is not None:
                return w
        return self.nvml.nvmlDeviceGetPowerUsage(self.handle) / 1000.0

    def __enter__(self) -> PowerSampler:
        def loop():
            next_t = time.perf_counter()
            while not self._stop.is_set():
                self.samples.append((time.time(), self.read()))
                next_t += self.interval_s
                self._stop.wait(max(0.0, next_t - time.perf_counter()))

        self._thread = threading.Thread(target=loop, name="power-sampler", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(5)

    def between(self, a: float, b: float, margin_s: float = 1.0) -> list[tuple[float, float]]:
        return [(t, w) for t, w in self.samples if a - margin_s <= t <= b + margin_s]


def server_clock_offset(url: str, rounds: int = 20) -> dict:
    """Offset (server wall clock - host wall clock) from the shortest of `rounds` GET /forge/clock trips."""
    trips = []
    with httpx.Client(timeout=5) as http:
        for _ in range(rounds):
            t0 = time.time()
            remote = http.get(f"{url}/forge/clock").json()["time"]
            trips.append((t0, remote, time.time()))
    offset, rtt = clock_offset(trips)
    return {"offset_s": offset, "rtt_s": rtt, "rounds": rounds}
