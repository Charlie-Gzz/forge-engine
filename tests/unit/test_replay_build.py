"""Replay site builder: one recorded run's files become the site's JSON, on one clock."""

import json

import pytest

from bench.replay_build import build, measured, next_api_id, write_site
from forge.obs.events import GlassBox
from forge.obs.replay import box_record
from forge.server.engine_client import WARMUP_ID
from tests.unit.test_glassbox import simple_request

WALL = 1_000.0  # server wall clock = engine clock + WALL seconds
OFFSET = 2.5  # server wall - host wall
CAL = {"idle_w": 50.0, "w_prefill": 0.01, "w_decode": 0.1}


def write_run(tmp_path, with_power=True):
    box = GlassBox()
    simple_request(box, rid=1, arrive=0, admit=10, prompt=100, out=5, first_step=1, step_ms=20)
    simple_request(box, rid=2, arrive=200, admit=210, prompt=40, out=3, first_step=6, step_ms=20)
    rec = box_record(box)
    (tmp_path / "record.json").write_text(json.dumps(rec))
    steps = []
    for step, start, end, _, _ in rec["spans"]:
        rid = 1 if step <= 5 else 2
        prefill = step in (1, 6)
        items = [[rid, 100 if rid == 1 else 40, 0]] if prefill else [[rid, 0, 1]]
        steps.append({"step": step, "t0": start / 1e6 + WALL, "t1": end / 1e6 + WALL, "items": items})
    (tmp_path / "steps.jsonl").write_text("".join(json.dumps(s) + "\n" for s in steps))
    kv = [{"step": 1, "t_us": 30_000, "free": 10, "grow": {"1": [0, 1, 2, 3, 4, 5, 6]}, "drop": []},
          {"step": 5, "t_us": 110_000, "free": 17, "grow": {}, "drop": [1]}]  # fmt: skip
    (tmp_path / "kv.jsonl").write_text("".join(json.dumps(r) + "\n" for r in kv))
    if with_power:  # 150 W flat, host clock, covering the whole run
        power = [[WALL - OFFSET - 1 + 0.05 * i, 150.0] for i in range(60)]
        (tmp_path / "power.jsonl").write_text("".join(json.dumps(p) + "\n" for p in power))
    run = {"name": "t", "title": "Test", "blurb": "", "recorded_utc": "2026-12-11T00:00:00Z", "engine": {},
           "workload": "chat", "clock": {"offset_s": OFFSET}, "calibration": CAL}  # fmt: skip
    (tmp_path / "run.json").write_text(json.dumps(run))


def test_times_are_seconds_since_first_arrival(tmp_path):
    write_run(tmp_path)
    data = build(tmp_path)
    r1, r2 = data["requests"]
    assert r1["arrive"] == 0.0 and r1["admit"] == [0.01]
    assert r1["segments"][0] == [0.01, 0.03, "prefill", 100]
    assert r1["segments"][1][2] == "decode" and r1["end"] == pytest.approx(0.11)
    assert r2["arrive"] == 0.2 and r2["out"] == 3 and r2["reason"] == "length"
    assert data["steps"][0] == [0.01, 0.03, 100, 0, 1]
    assert data["kv"][0][0] == 0.01  # at the start of the step that allocated the blocks
    assert data["kv"][1] == [0.09, 17, {}, [1]]
    assert data["steps_without_split"] == 0


def test_power_on_the_engine_clock_and_energy_split(tmp_path):
    write_run(tmp_path)
    data = build(tmp_path)
    # the first host sample is 1 s before engine time 0
    assert data["power"][0][0] == pytest.approx(-1.0, abs=1e-3)
    e = data["energy"]
    # window 0.01 to 0.27 s at 150 W = 39 J; idle 50 W x 0.26 s = 13 J; steps cover 0.16 s, so 16 J dynamic.
    # The 0.1 s gap between the requests is above idle power but in no step: (16 + 13 - 39) / 39.
    assert e["total_j"] == pytest.approx(39.0, abs=0.1) and e["requests_j"] == pytest.approx(16.0, abs=0.1)
    assert e["conservation_error"] == pytest.approx(-10 / 39, abs=1e-3)
    p1, d1 = data["requests"][0]["energy_j"]
    assert p1 > 0 and d1 > 0  # request 1 has a prefill step and decode steps
    assert sum(p + d for p, d in (r["energy_j"] for r in data["requests"])) == pytest.approx(e["requests_j"], abs=0.1)


def test_no_power_means_no_energy(tmp_path):
    write_run(tmp_path, with_power=False)
    data = build(tmp_path)
    assert data["energy"] is None and data["power"] == []
    assert "energy_j" not in data["requests"][0]


def test_warm_up_requests_are_dropped(tmp_path):
    write_run(tmp_path)
    run = json.loads((tmp_path / "run.json").read_text())
    (tmp_path / "run.json").write_text(json.dumps({**run, "first_rid": 2}))
    data = build(tmp_path)
    assert [r["id"] for r in data["requests"]] == [2]
    assert data["requests"][0]["arrive"] == 0.0
    assert [s[0] for s in data["steps"]] == [0.01, 0.03, 0.05]  # request 2's three steps, from its arrival
    assert data["kv"] == []
    assert sum(data["requests"][0]["energy_j"]) == pytest.approx(data["energy"]["requests_j"], abs=0.1)


def test_engine_warm_up_ids_are_not_api_ids():
    """The engine's start-up warm-up requests (ids from WARMUP_ID) stay in the raw record; they must not
    set first_rid (found on the first real recording: first_rid came out as 2**62 + 1)."""
    reqs = [{"id": 0}, {"id": 2}, {"id": WARMUP_ID}, {"id": WARMUP_ID + 1}]
    assert next_api_id(reqs) == 3
    assert next_api_id([{"id": WARMUP_ID}]) == 0
    assert [r["id"] for r in measured([*reqs, {"id": 3}, {"id": 7}], 3)] == [3, 7]


def test_site_files_are_script_calls(tmp_path):
    src = tmp_path / "src"
    (src / "a").mkdir(parents=True)
    write_run(src / "a")
    write_site(["a"], src, tmp_path / "site")
    js = (tmp_path / "site" / "replays" / "a.js").read_text()
    assert js.startswith("forgeReplay({") and js.endswith("});\n")
    assert json.loads(js[len("forgeReplay(") : -3])["name"] == "t"
    index = (tmp_path / "site" / "replays" / "index.js").read_text()
    assert index == 'forgeReplayIndex([{"name": "a", "title": "Test"}]);\n'
