"""L1 for the energy meter: integration, the split rule, conservation, clock offset."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from forge.obs.energy import Calibration, PowerTrace, Step, clock_offset, cost_usd, split, step_items

CAL = Calibration(idle_w=50.0, w_prefill=1.0, w_decode=4.0)


def square_wave(busy: list[tuple[float, float, float]], idle: float = 50.0, end: float = 10.0, dt: float = 0.001):
    """Samples every dt: `idle` watts, plus extra watts inside each (start, end, extra) interval."""
    out = []
    n = int(end / dt) + 1
    for i in range(n):
        t = i * dt
        out.append((t, idle + sum(x for a, b, x in busy if a <= t < b)))
    return out


def test_integral_of_a_line_and_flat_ends():
    tr = PowerTrace([(1.0, 10.0), (3.0, 30.0)])
    assert tr.energy(1.0, 3.0) == pytest.approx(40.0)
    assert tr.energy(2.0, 3.0) == pytest.approx(25.0)  # 20 W to 30 W over 1 s
    assert tr.energy(0.0, 1.0) == pytest.approx(10.0)  # held flat before the first sample
    assert tr.energy(3.0, 5.0) == pytest.approx(60.0)
    assert tr.power(2.5) == pytest.approx(25.0)


def test_split_by_weighted_tokens_and_conservation():
    tr = PowerTrace(square_wave([(1.0, 2.0, 100.0), (3.0, 4.0, 200.0)]))
    steps = [
        Step(1.0, 2.0, ((1, 100, 0), (2, 0, 25))),  # weights 100 and 100: 50 J each
        Step(3.0, 4.0, ((2, 0, 10), (3, 0, 40))),  # weights 40 and 160: 40 J and 160 J
    ]
    s = split(steps, tr, CAL, (0.0, 10.0))
    assert s.requests[1] == pytest.approx(50.0, rel=1e-2)
    assert s.requests[2] == pytest.approx(90.0, rel=1e-2)
    assert s.requests[3] == pytest.approx(160.0, rel=1e-2)
    assert s.parts[1] == pytest.approx([50.0, 0.0], rel=1e-2)  # all prompt work
    assert s.parts[2] == pytest.approx([0.0, 90.0], rel=1e-2)  # all decode
    assert s.idle_j == pytest.approx(500.0)
    assert abs(s.conservation_error) < 1e-3


def test_energy_outside_steps_breaks_conservation():
    tr = PowerTrace(square_wave([(1.0, 2.0, 100.0)]))
    late = [Step(1.5, 2.5, ((1, 10, 0),))]  # misaligned by 0.5 s: half the dynamic energy is outside
    s = split(late, tr, CAL, (0.0, 10.0))
    assert s.requests[1] == pytest.approx(50.0, rel=1e-2)
    assert s.conservation_error == pytest.approx(-50.0 / 600.0, rel=1e-2)


def test_steps_are_clipped_to_the_window():
    tr = PowerTrace(square_wave([(0.0, 10.0, 100.0)]))
    s = split([Step(-1.0, 1.0, ((1, 1, 0),))], tr, CAL, (0.0, 10.0))
    assert s.requests[1] == pytest.approx(100.0, rel=1e-2)  # only the second inside the window


def test_step_items_prefill_and_decode():
    it = SimpleNamespace
    items = [it(request_id=1, start=0, num_tokens=64), it(request_id=2, start=20, num_tokens=1),
             it(request_id=3, start=4, num_tokens=1), it(request_id=4, start=0, num_tokens=30)]  # fmt: skip
    prompt = {1: 100, 2: 20, 3: 5, 4: 25}  # 3: last prompt token alone; 4: recompute after preemption
    assert step_items(items, prompt) == ((1, 64, 0), (2, 0, 1), (3, 1, 0), (4, 30, 0))


def test_cost_and_clock_offset():
    assert cost_usd(3.6e6, 0.1817) == pytest.approx(0.1817)
    rtts = [(10.0, 15.004, 10.010), (20.0, 25.001, 20.002), (30.0, 35.0, 30.020)]
    offset, rtt = clock_offset(rtts)
    assert offset == pytest.approx(5.0) and rtt == pytest.approx(0.002)


def test_frozen_calibration_loads():
    """config/energy.yaml's calibration block is exactly the Calibration fields (bench.replay_build uses
    Calibration(**cal)), with positive weights."""
    cfg = yaml.safe_load((Path(__file__).resolve().parents[2] / "config" / "energy.yaml").read_text(encoding="utf-8"))
    cal = Calibration(**cfg["calibration"])
    assert cal.idle_w > 0 and cal.w_prefill > 0 and cal.w_decode > 0
