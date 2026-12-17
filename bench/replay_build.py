"""Turn recorded runs (bench/record_replay.py) into the replay site's data files.

Inputs, all in results/replays/<name>/:
  run.json      scenario, engine info, clock offset (server - host), energy calibration
  record.json   GET /forge/trace?format=raw: step spans and request timelines, engine clock (us)
  steps.jsonl   the server's steps log: per step, server wall-clock times and (rid, prefill, decode) items
  kv.jsonl      the server's KV log: block table change rows, engine clock (us)
  power.jsonl   host power samples: [host wall-clock s, watts]

Output times are seconds since the first request arrived, on the engine clock. The engine clock and the
server's wall clock are tied together by step: the median of (steps log t0 - span start) over all steps.

    python -m bench.replay_build [quiet busy pressure lanes]   -> site/replays/<name>.js and index.js
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from forge.obs.energy import Calibration, PowerTrace, Step, split
from forge.server.engine_client import WARMUP_ID

REPO = Path(__file__).resolve().parents[1]


def read_jsonl(path: Path) -> list:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def next_api_id(requests: list[dict]) -> int:
    """The id the API gives its next request: one past the largest API id in a raw record. The engine's
    own warm-up requests (ids from WARMUP_ID) are in the record too and must not count."""
    return max((r["id"] for r in requests if r["id"] < WARMUP_ID), default=-1) + 1


def measured(requests: list[dict], first_rid: int) -> list[dict]:
    """A scenario's own requests: API ids from first_rid on. Drops the scenario's warm-up requests (below
    first_rid) and the engine's start-up warm-up (WARMUP_ID and up)."""
    return [r for r in requests if first_rid <= r["id"] < WARMUP_ID]


def build(run_dir: Path) -> dict:
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    rec = json.loads((run_dir / "record.json").read_text(encoding="utf-8"))
    steps_log = read_jsonl(run_dir / "steps.jsonl")
    kv_rows = read_jsonl(run_dir / "kv.jsonl")
    power = read_jsonl(run_dir / "power.jsonl")

    spans = {s[0]: s for s in rec["spans"]}
    requests = sorted(measured(rec["requests"], run.get("first_rid", 0)), key=lambda r: r["arrival_us"])
    if not requests:
        raise ValueError(f"{run_dir}: no recorded requests in record.json")
    t_zero = requests[0]["arrival_us"]

    def t(us: float) -> float:
        return round((us - t_zero) / 1e6, 4)

    def span_t(step: int, end: bool) -> float | None:
        s = spans.get(step)
        return None if s is None else t(s[2] if end else s[1])

    # engine clock (us) <-> server wall clock (s)
    pairs = [row["t0"] - spans[row["step"]][1] / 1e6 for row in steps_log if row["step"] in spans]
    wall_minus_engine = statistics.median(pairs) if pairs else None

    out_requests = []
    for r in requests:
        admits = r["admissions"]
        pauses = []
        for step, t_us, reason in r["preemptions"]:
            resumed = next((a[1] for a in admits if a[0] > step), None)
            pauses.append([t(t_us), t(resumed) if resumed is not None else None, reason])
        segs = []
        for phase, a, b, tokens in r["segments"]:
            t0, t1 = span_t(a, False), span_t(b, True)
            if t0 is not None and t1 is not None:
                segs.append([t0, t1, phase, tokens])
        finish = r["finish"]
        end = span_t(finish[0], True) if finish else (t(r["cancelled_us"]) if r["cancelled_us"] is not None else None)
        out_requests.append({
            "id": r["id"],
            "lane": r["lane"],
            "prompt": r["prompt_tokens"],
            "cached": admits[0][2] if admits else 0,
            "out": finish[1] if finish else None,
            "arrive": t(r["arrival_us"]),
            "admit": [t(a[1]) for a in admits],
            "segments": segs,
            "pauses": pauses,
            "end": end,
            "reason": finish[2] if finish else ("cancelled" if r["cancelled_us"] is not None else None),
        })  # fmt: skip

    if not steps_log:
        raise ValueError(f"{run_dir}: steps.jsonl is missing or empty (start the server with --steps-log)")
    items_by_step = {row["step"]: row["items"] for row in steps_log}
    out_steps, missing = [], 0
    for step, start_us, end_us, tokens, n_items in rec["spans"]:
        if start_us < t_zero:
            continue  # warm-up
        items = items_by_step.get(step)
        if items is None:  # not in the steps log: the split is unknown, so all tokens count as prompt work
            missing += 1
            items = [(0, tokens, 0)]
        prefill = sum(p for _, p, _ in items)
        decode = sum(d for _, _, d in items)
        out_steps.append([t(start_us), t(end_us), prefill, decode, n_items])

    # A KV row is written after its step ran, but block tables change when the step is planned: place each
    # row at its step's start, so a long prefill's blocks show while it runs (finished requests' blocks then
    # go at the start of their last step, one decode step early).
    def kv_time(row: dict) -> int:
        span = spans.get(row["step"])
        return span[1] if span is not None else row["t_us"]

    out_kv = [[t(kv_time(row)), row["free"], row["grow"], row["drop"]] for row in kv_rows if kv_time(row) >= t_zero]

    energy = None
    out_power = []
    cal = run.get("calibration")
    offset = run.get("clock", {}).get("offset_s")  # server wall - host wall
    if power and offset is not None and wall_minus_engine is not None:
        to_server = [(h + offset, w) for h, w in power]
        out_power = [[t((s - wall_minus_engine) * 1e6), round(w, 1)] for s, w in to_server]
        if cal:
            trace = PowerTrace(to_server)
            start_wall = t_zero / 1e6 + wall_minus_engine
            steps = [Step(row["t0"], row["t1"], tuple(tuple(i) for i in row["items"]))
                     for row in steps_log if row["t0"] >= start_wall]  # fmt: skip
            window = (steps[0].t0, steps[-1].t1)
            res = split(steps, trace, Calibration(**cal), window)
            for r in out_requests:
                part = res.parts.get(r["id"])
                r["energy_j"] = [round(part[0], 3), round(part[1], 3)] if part is not None else None  # prefill, decode
            energy = {
                "requests_j": round(sum(res.requests.values()), 1),
                "idle_j": round(res.idle_j, 1),
                "total_j": round(res.total_j, 1),
                "window_s": round(res.window_s, 3),
                "conservation_error": round(res.conservation_error, 4),
                "calibration": cal,
            }

    return {
        "name": run["name"],
        "title": run["title"],
        "blurb": run["blurb"],
        "recorded_utc": run["recorded_utc"],
        "engine": run["engine"],
        "workload": run["workload"],
        "duration_s": max([s[1] for s in out_steps] + [r["end"] or 0 for r in out_requests]),
        "requests": out_requests,
        "steps": out_steps,
        "kv": out_kv,
        "power": out_power,
        "energy": energy,
        "dropped_events": rec.get("dropped_events", 0),
        "steps_without_split": missing,
    }


def write_site(names: list[str], src: Path, site: Path) -> None:
    """site/replays/<name>.js for each run and site/replays/index.js listing them, in the given order."""
    out = site / "replays"
    out.mkdir(parents=True, exist_ok=True)
    listing = []
    for name in names:
        data = build(src / name)
        body = json.dumps(data, separators=(",", ":"))
        (out / f"{name}.js").write_text(f"forgeReplay({body});\n", encoding="utf-8", newline="\n")
        listing.append({"name": name, "title": data["title"]})
        print(f"{name}: {len(data['requests'])} requests, {len(data['steps'])} steps, {len(data['kv'])} KV rows, "
              f"{len(body) / 1e6:.2f} MB")  # fmt: skip
    (out / "index.js").write_text(f"forgeReplayIndex({json.dumps(listing)});\n", encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", default=["quiet", "busy", "pressure", "lanes"])
    ap.add_argument("--src", type=Path, default=REPO / "results" / "replays")
    ap.add_argument("--site", type=Path, default=REPO / "site")
    args = ap.parse_args(argv)
    write_site(args.names, args.src, args.site)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
