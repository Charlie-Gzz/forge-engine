"""Tensor parallelism on Modal: TP=1 vs TP=2 for Qwen3-8B FP8 on `L4:2`.

Two steps, each its own `modal run` (so each one is guarded and logged on its own ledger row):
    uv run --python 3.12 --no-project --with modal==1.6.4 --with pyyaml modal run modal_runs/tp.py --step fetch
    uv run --python 3.12 --no-project --with modal==1.6.4 --with pyyaml modal run modal_runs/tp.py --step run

The GPU comes from FORGE_TP_GPU (default L4:2; the fallback is L40S:2). It is read at import and baked into
the image's environment, so the container defines the function with the same GPU as the client.

fetch: a CPU function downloads the pinned checkpoint (results/models.json) into the Volume. No GPU.
run:   builds Forge's ops for the card's architecture only (sm_89 for L4), then runs bench/tp_bench.py under
       torchrun on both GPUs. Raw output stays on the Volume and in workdirs/tp/ (never committed); the repo
       gets results/tp_<gpu>.json (timings, the TP=2 vs TP=1 comparison, GPU name and driver).

Queue limit: multi-GPU containers can wait for hours. The function writes a marker as soon
as it starts; if the marker is not there QUEUE_LIMIT_S after launch, the local client is interrupted, which
stops the app (queue time is not billed). Each launch has its own attempt id, so an old marker cannot count.
Fallback order: L4:2, L40S:2, then A10:2 (BF16 Qwen3-4B; not wired here).
The image is built from a `git archive` snapshot of HEAD (see modal_runs/sanitizer.py for why). Commit first.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal

PURPOSE, TIMEOUT_S, FETCH_TIMEOUT_S = "tp", 1800, 1200
GPUS = {"L4:2": "89", "L40S:2": "89"}  # GPU string -> the only CUDA architecture the image compiles
QUEUE_LIMIT_S = 1800
MODEL = "qwen3-8b-fp8"
ALLOW = ["*.json", "*.safetensors", "*.txt", "*.jinja"]
TELEMETRY_OFF = {"HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1"}

REPO = Path(__file__).resolve().parents[1]  # local paths are only read when the image is built
SNAP = REPO / "workdirs" / "tp" / "src"
PATHS = ["CMakeLists.txt", "pyproject.toml", "cmake", "core", "ops", "forge", "bench/__init__.py", "bench/tp_bench.py",
         "config/l3_thresholds.yaml", "tests/model/prompts.json"]  # fmt: skip
PIN = json.loads((REPO / "results" / "models.json").read_text())[MODEL] if modal.is_local() else {}
COMMIT = None
GPU = os.environ.get("FORGE_TP_GPU", "L4:2")

if modal.is_local():
    import io
    import shutil
    import subprocess
    import sys
    import tarfile

    sys.path.insert(0, str(REPO))
    from modal_runs.guard import require

    # The step is not known before the entrypoint parses its arguments, so both are checked here: a refusal of
    # either stops the script. fetch is development spend; the 2-GPU run is a final measured run.
    require(f"{PURPOSE}-fetch", "dev", "none", FETCH_TIMEOUT_S)
    if GPU not in GPUS:
        raise SystemExit(f"FORGE_TP_GPU must be one of {sorted(GPUS)}")
    require(PURPOSE, "reserve", GPU, TIMEOUT_S)
    COMMIT = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True).strip()
    shutil.rmtree(SNAP, ignore_errors=True)
    SNAP.mkdir(parents=True)
    tar = subprocess.run(["git", "archive", "HEAD", *PATHS], cwd=REPO, capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        t.extractall(SNAP, filter="data")

SRC = "/src"
ARCH = GPUS[GPU]
fetch_image = modal.Image.debian_slim(python_version="3.12").env(TELEMETRY_OFF).pip_install("huggingface-hub==2.7.0")
image = (
    modal.Image.from_registry("nvidia/cuda:13.0.3-devel-ubuntu24.04", add_python="3.12")
    .env({**TELEMETRY_OFF, "TORCH_CUDA_ARCH_LIST": f"{ARCH[0]}.{ARCH[1]}", "FORGE_TP_GPU": GPU})
    .apt_install("cmake", "ninja-build", "build-essential")
    .pip_install(
        "torch==2.14.1", index_url="https://download.pytorch.org/whl/cu130", extra_index_url="https://pypi.org/simple"
    )  # fmt: skip
    .pip_install("numpy==2.5.5", "safetensors==0.8.0", "tokenizers==0.23.3", "jinja2==3.1.6", "pyyaml==6.0.4")
    .add_local_dir(str(SNAP), SRC, copy=True, ignore=["**/__pycache__", "**/*.so", "**/*.pyc"])
    .run_commands(
        f"cmake -S {SRC} -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release -DFORGE_BUILD_PYTHON=OFF "
        f"-DFORGE_BUILD_TESTS=OFF -DFORGE_BUILD_OPS=ON -DCMAKE_CUDA_ARCHITECTURES={ARCH}",
        "cmake --build /build -j 8",
        f"cp /build/ops/_ops.so {SRC}/forge/_ops.so",
    )
)
app = modal.App("forge-tp", tags={"project": "forge-engine", "purpose": PURPOSE})
volume = modal.Volume.from_name("forge-vol", create_if_missing=True)


@app.function(image=fetch_image, volumes={"/vol": volume}, cpu=2, timeout=FETCH_TIMEOUT_S, max_containers=1, retries=0)
def fetch(repo_id: str, revision: str) -> dict:
    from huggingface_hub import snapshot_download

    target = Path("/vol/models") / MODEL / revision
    snapshot_download(repo_id, revision=revision, allow_patterns=ALLOW, local_dir=str(target))
    volume.commit()
    files = sorted(p for p in target.rglob("*") if p.is_file() and ".cache" not in p.parts)
    return {"files": len(files), "bytes": sum(p.stat().st_size for p in files)}


@app.function(image=image, gpu=GPU, volumes={"/vol": volume}, timeout=TIMEOUT_S, max_containers=1, retries=0,
              memory=49152)  # fmt: skip
def run(attempt: str, revision: str) -> dict:
    import os
    import subprocess
    import time

    out_dir = Path("/vol/tp") / attempt
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "started").write_text(str(time.time()))
    volume.commit()
    model = Path("/vol/models") / MODEL / revision
    if not (model / "config.json").is_file():
        raise RuntimeError(f"{model} is missing: run `--step fetch` first")
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip().splitlines()  # fmt: skip
    cmd = ["python", "-m", "torch.distributed.run", "--standalone", "--nproc-per-node", "2", "-m", "bench.tp_bench",
           "--model", str(model), "--out", str(out_dir / "tp.json")]  # fmt: skip
    t0 = time.monotonic()
    r = subprocess.run(cmd, cwd=SRC, capture_output=True, text=True, timeout=TIMEOUT_S - 300,
                       env={**os.environ, "PYTHONPATH": SRC, "OMP_NUM_THREADS": "4"})  # fmt: skip
    log = r.stdout + r.stderr
    (out_dir / "run.log").write_text(log)
    volume.commit()
    result = json.loads((out_dir / "tp.json").read_text()) if r.returncode == 0 else None
    return {"exit_code": r.returncode, "seconds": round(time.monotonic() - t0, 1), "gpus": smi, "result": result,
            "log_tail": log[-6000:]}  # fmt: skip


@app.local_entrypoint()
def main(step: str = "run", tag: str = "m15") -> None:
    import _thread
    import datetime as dt
    import threading

    if step == "fetch":
        print(fetch.remote(PIN["id"], PIN["revision"]))
        return
    if step != "run":
        raise SystemExit("--step must be fetch or run")

    attempt = f"{tag}-{dt.datetime.now(dt.UTC):%Y%m%dT%H%M%SZ}"

    def started() -> bool:
        try:
            return any(e.path.endswith("started") for e in volume.listdir(f"tp/{attempt}"))
        except modal.exception.NotFoundError:
            return False

    def queue_watchdog():
        if not started():
            print(f"no container after {QUEUE_LIMIT_S} s in the queue: stopping")
            _thread.interrupt_main()

    watchdog = threading.Timer(QUEUE_LIMIT_S, queue_watchdog)
    watchdog.daemon = True
    watchdog.start()
    res = run.remote(attempt, PIN["revision"])
    watchdog.cancel()
    raw = REPO / "workdirs" / "tp"
    raw.mkdir(parents=True, exist_ok=True)
    (raw / f"{tag}.json").write_text(json.dumps(res, indent=1))  # with the log tail; stays out of git
    public = {
        "recorded_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "commit": COMMIT,
        "modal_gpu": GPU,
        "attempt": attempt,
        "model": f"{PIN['id']}@{PIN['revision'][:10]}",
        "gpus": res["gpus"],
        "exit_code": res["exit_code"],
        "seconds": res["seconds"],
        "result": res["result"],
    }
    name = GPU.replace(":", "x")
    (REPO / "results" / f"tp_{name}.json").write_text(json.dumps(public, indent=1) + "\n")
    print(json.dumps({k: v for k, v in public.items() if k != "result"}, indent=1))
    print(json.dumps(res["result"], indent=1) if res["result"] else res["log_tail"])
