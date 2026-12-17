"""KV block map recorder: change rows rebuild the tables exactly."""

import json
import random

from forge.obs.kv_record import KvLog, KvRecorder, replay


def test_rows_hold_only_changes():
    rec = KvRecorder()
    assert rec.observe(1, 10, {1: [0, 1]}, 6) == {"step": 1, "t_us": 10, "free": 6, "grow": {"1": [0, 1]}, "drop": []}
    assert rec.observe(2, 20, {1: [0, 1]}, 6) is None
    row = rec.observe(3, 30, {1: [0, 1, 2], 2: [0, 3]}, 4)
    assert row["grow"] == {"1": [2], "2": [0, 3]} and row["drop"] == []
    row = rec.observe(4, 40, {2: [0, 3]}, 7)
    assert row["grow"] == {} and row["drop"] == [1]


def test_rebuilt_table_is_dropped_then_regrown():
    rec = KvRecorder()
    rec.observe(1, 10, {5: [4, 5, 6]}, 1)
    row = rec.observe(2, 20, {5: [7]}, 3)
    assert row["drop"] == [5] and row["grow"] == {"5": [7]}
    assert list(replay([row]))[-1][1] == {5: [7]}


def test_random_round_trip():
    rng = random.Random(7)
    rec = KvRecorder()
    truth: dict[int, list[int]] = {}
    rows, snapshots = [], []
    next_block = 0
    for step in range(400):
        for rid in list(truth):
            r = rng.random()
            if r < 0.1:
                del truth[rid]  # finished or paused
            elif r < 0.15:
                truth[rid] = [next_block]  # freed and refilled between rows
                next_block += 1
            elif r < 0.6:
                truth[rid].append(next_block)
                next_block += 1
        if rng.random() < 0.3:
            shared = list(next(iter(truth.values()), []))[:2]  # a prefix-cache hit reuses blocks
            truth[step + 1000] = shared + [next_block]
            next_block += 1
        row = rec.observe(step, step * 10, {k: list(v) for k, v in truth.items()}, 0)
        if row is not None:
            rows.append(row)
            snapshots.append({k: list(v) for k, v in truth.items()})
    rebuilt = [{k: list(v) for k, v in tables.items()} for _, tables in replay(rows)]
    assert rebuilt == snapshots


def test_log_writes_json_lines(tmp_path):
    path = tmp_path / "kv.jsonl"
    log = KvLog(str(path))
    log.observe(1, 10, {1: [0]}, 3)
    log.observe(2, 20, {1: [0]}, 3)
    log.observe(3, 30, {}, 4)
    log.close()
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["step"] for r in lines] == [1, 3]
    assert lines[1]["drop"] == [1]
