"""Bigger model on one Modal RTX PRO 6000: Qwen3-14B FP8.

Two steps, each its own `modal run` (each one guarded and logged on its own ledger row):
    uv run --python 3.12 --no-project --with modal==1.6.4 --with pyyaml modal run modal_runs/big_model.py --step fetch
    uv run --python 3.12 --no-project --with modal==1.6.4 --with pyyaml modal run modal_runs/big_model.py --step run

fetch: a CPU function downloads the pinned 14B checkpoint (results/models.json) into the Volume. No GPU.
run:   builds Forge (C++ host core and the sm_120 kernels, CUTLASS included) for this card only, then runs
       bench/big_model.py: the L3 subset against an FP8 reference built with transformers, and one step-timing
       point, with the 8B checkpoint already on the Volume (from the TP run) timed the same way for comparison.
       Raw output stays on the Volume and in workdirs/big_model/ (never committed); the repo gets
       results/big_model_rtx_pro_6000.json.
The compute-sanitizer pass of the sm_120 kernel suites is modal_runs/sanitizer.py with FORGE_SAN_GPU=RTX-PRO-6000.

Queue limit as in modal_runs/tp.py: if the function has not started QUEUE_LIMIT_S after launch, the client is
interrupted, which stops the app (queue time is not billed). The image is built from a `git archive` snapshot
of HEAD (see modal_runs/sanitizer.py for why). Commit first.
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

PURPOSE, GPU, TIMEOUT_S, FETCH_TIMEOUT_S = "big-model", "RTX-PRO-6000", 1800, 1200
QUEUE_LIMIT_S = 1200
MODEL, COMPARE = "qwen3-14b-fp8", "qwen3-8b-fp8"
ALLOW = ["*.json", "*.safetensors", "*.txt", "*.jinja"]
TELEMETRY_OFF = {"HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1"}
CUTLASS = ("v4.8.1", "2c85f497547eb441f0fe80bfb0fb2e6f9add1719")  # the dev container's pin (cmake/deps.cmake)

REPO = Path(__file__).resolve().parents[1]  # local paths are only read when the image is built
SNAP = REPO / "workdirs" / "big_model" / "src"
PATHS = ["CMakeLists.txt", "pyproject.toml", "cmake", "core", "core_py", "ops", "forge", "bench/__init__.py",
         "bench/big_model.py", "config", "tests/__init__.py", "tests/model"]  # fmt: skip
PINS = json.loads((REPO / "results" / "models.json").read_text()) if modal.is_local() else {}
COMMIT = None

if modal.is_local():
    import io
    import shutil
    import subprocess
    import sys
    import tarfile

    sys.path.insert(0, str(REPO))
    from modal_runs.guard import require

    # The step is not known before the entrypoint parses its arguments, so both are checked here: a refusal of
    # either stops the script. fetch is development spend; the GPU run is a final measured run.
    require(f"{PURPOSE}-fetch", "dev", "none", FETCH_TIMEOUT_S)
    require(PURPOSE, "reserve", GPU, TIMEOUT_S)
    COMMIT = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True).strip()
    shutil.rmtree(SNAP, ignore_errors=True)
    SNAP.mkdir(parents=True)
    tar = subprocess.run(["git", "archive", "HEAD", *PATHS], cwd=REPO, capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        t.extractall(SNAP, filter="data")

SRC = "/src"
fetch_image = modal.Image.debian_slim(python_version="3.12").env(TELEMETRY_OFF).pip_install("huggingface-hub==2.7.0")
image = (
    modal.Image.from_registry("nvidia/cuda:13.0.3-devel-ubuntu24.04", add_python="3.12")
    .env({**TELEMETRY_OFF, "TORCH_CUDA_ARCH_LIST": "12.0", "FORGE_DEPS_DIR": "/opt/deps", "USE_HUB_KERNELS": "0"})
    .apt_install("cmake", "ninja-build", "build-essential", "git")
    .run_commands(
        f"git clone --depth 1 --branch {CUTLASS[0]} https://github.com/NVIDIA/cutlass.git /opt/deps/cutlass",
        f"git -C /opt/deps/cutlass rev-parse HEAD | grep -q {CUTLASS[1]}",
    )
    .pip_install(
        "torch==2.14.1", index_url="https://download.pytorch.org/whl/cu130", extra_index_url="https://pypi.org/simple"
    )  # fmt: skip
    .pip_install(
        "numpy==2.5.5",
        "safetensors==0.8.0",
        "tokenizers==0.23.3",
        "transformers==5.27.0",
        "jinja2==3.1.6",
        "pyyaml==6.0.4",
        "nanobind==3.1.0",
    )  # fmt: skip
    .add_local_dir(str(SNAP), SRC, copy=True, ignore=["**/__pycache__", "**/*.so", "**/*.pyc"])
    .run_commands(
        # The grammar engine (xgrammar) is not used here, so it is not built.
        f"cmake -S {SRC} -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release -DFORGE_BUILD_PYTHON=ON -DFORGE_GRAMMAR=OFF "
        "-DFORGE_BUILD_TESTS=OFF -DFORGE_BUILD_OPS=ON -DCMAKE_CUDA_ARCHITECTURES=120",
        "cmake --build /build -j 8",
        f"cp /build/ops/_ops.so /build/core_py/_core*.so {SRC}/forge/",
    )
)
app = modal.App("forge-big-model", tags={"project": "forge-engine", "purpose": PURPOSE})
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
              memory=65536)  # fmt: skip
def run(attempt: str, revision: str, compare_revision: str) -> dict:
    import os
    import subprocess
    import time

    out_dir = Path("/vol/big_model") / attempt
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "started").write_text(str(time.time()))
    volume.commit()
    model = Path("/vol/models") / MODEL / revision
    other = Path("/vol/models") / COMPARE / compare_revision
    for path in (model, other):
        if not (path / "config.json").is_file():
            raise RuntimeError(f"{path} is missing: run `--step fetch` first (the 8B comes from modal_runs/tp.py)")
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip().splitlines()  # fmt: skip
    cmd = ["python", "-m", "bench.big_model", "--model", str(model), "--label", MODEL, "--compare-model", str(other),
           "--compare-label", COMPARE, "--out", str(out_dir / "big_model.json")]  # fmt: skip
    t0 = time.monotonic()
    r = subprocess.run(cmd, cwd=SRC, capture_output=True, text=True, timeout=TIMEOUT_S - 240,
                       env={**os.environ, "PYTHONPATH": SRC, "HF_HUB_OFFLINE": "1"})  # fmt: skip
    log = r.stdout + r.stderr
    (out_dir / "run.log").write_text(log)
    volume.commit()
    result = json.loads((out_dir / "big_model.json").read_text()) if r.returncode == 0 else None
    return {"exit_code": r.returncode, "seconds": round(time.monotonic() - t0, 1), "gpus": smi, "result": result,
            "log_tail": log[-6000:]}  # fmt: skip


@app.local_entrypoint()
def main(step: str = "run", tag: str = "m15") -> None:
    import _thread
    import datetime as dt
    import threading

    pin, other = PINS[MODEL], PINS[COMPARE]
    if step == "fetch":
        print(fetch.remote(pin["id"], pin["revision"]))
        return
    if step != "run":
        raise SystemExit("--step must be fetch or run")

    attempt = f"{tag}-{dt.datetime.now(dt.UTC):%Y%m%dT%H%M%SZ}"

    def started() -> bool:
        try:
            return any(e.path.endswith("started") for e in volume.listdir(f"big_model/{attempt}"))
        except modal.exception.NotFoundError:
            return False

    def queue_watchdog():
        if not started():
            print(f"no container after {QUEUE_LIMIT_S} s in the queue: stopping")
            _thread.interrupt_main()

    watchdog = threading.Timer(QUEUE_LIMIT_S, queue_watchdog)
    watchdog.daemon = True
    watchdog.start()
    res = run.remote(attempt, pin["revision"], other["revision"])
    watchdog.cancel()
    raw = REPO / "workdirs" / "big_model"
    raw.mkdir(parents=True, exist_ok=True)
    (raw / f"{tag}.json").write_text(json.dumps(res, indent=1))  # with the log tail; stays out of git
    public = {
        "recorded_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "commit": COMMIT,
        "modal_gpu": GPU,
        "attempt": attempt,
        "model": f"{pin['id']}@{pin['revision'][:10]}",
        "compare_model": f"{other['id']}@{other['revision'][:10]}",
        "gpus": res["gpus"],
        "exit_code": res["exit_code"],
        "seconds": res["seconds"],
        "result": res["result"],
    }
    (REPO / "results" / "big_model_rtx_pro_6000.json").write_text(json.dumps(public, indent=1) + "\n")
    print(json.dumps({k: v for k, v in public.items() if k != "result"}, indent=1))
    print(json.dumps(res["result"], indent=1) if res["result"] else res["log_tail"])
