"""compute-sanitizer over the L2 kernel suites on a Modal L4 or RTX PRO 6000.

compute-sanitizer cannot attach on this PC (WSL 2 needs a Windows debugger setting this build does not
change), so the same kernels are built for the L4 (sm_89) and the whole L2 suite runs
under memcheck and initcheck in one call (the default) and racecheck in a call of its own (it is slow).
With FORGE_SAN_GPU=RTX-PRO-6000 the kernels are built for sm_120 instead, the target the RTX 5080 runs, CUTLASS
FP8 GEMM included (a compute-sanitizer pass of the sm_120 kernel suites). The GPU is read at
import and baked into the image's environment, so the container defines the function with the same GPU.

Run from the repo root on the host (see modal_runs/README.md):
    uv run --python 3.12 --no-project --with modal==1.6.4 --with pyyaml modal run modal_runs/sanitizer.py
        [--tag m9] [--tools racecheck] [--suites tests/kernels/test_l2_bitmask.py,tests/kernels/test_l2_speculative.py]

The image is built from a `git archive` snapshot of HEAD in workdirs/sanitizer/src, not the working tree:
an edit made while the client uploads would otherwise abort the build (it did once, 2026-12-11), and the
result should name the commit it checked. Commit before launching.

Raw sanitizer output goes to the Volume and to workdirs/sanitizer/ (never committed); the repo gets only
the summary in results/sanitizer_<tag>.json (tool, exit code, error count, test counts, duration).
"""

import os
from pathlib import Path

import modal

PURPOSE, BUCKET, TIMEOUT_S = "sanitizer", "dev", 1800
ARCHS = {"L4": "89", "RTX-PRO-6000": "120"}  # GPU string -> the only CUDA architecture the image compiles
CUTLASS = ("v4.8.1", "2c85f497547eb441f0fe80bfb0fb2e6f9add1719")  # the dev container's pin (cmake/deps.cmake)
GPU = os.environ.get("FORGE_SAN_GPU", "L4")
if GPU not in ARCHS:
    raise SystemExit(f"FORGE_SAN_GPU must be one of {sorted(ARCHS)}")
ARCH = ARCHS[GPU]
# Per tool: (seconds allowed, extra environment, extra sanitizer flags). The caching allocator is off under
# memcheck so an out-of-bounds access inside a cached block is still caught. racecheck checks only Forge's
# kernels (mangled names contain `5forge3ops`): the first run spent its 600 s printing hazards from PyTorch's
# own memory-efficient attention, which the tests use as the reference, and never finished. Filtered, it is
# still slow (99 of 101 tests in 600 s, no hazards), so it runs alone: `modal run ... --tools racecheck`.
# initcheck is NOT filtered: this sanitizer (2025.3) does not track memory written by filtered-out kernels, so
# with the filter every Forge kernel reading a tensor PyTorch wrote (torch.randn in the tests) was reported as an
# uninitialized read (run m10_m13_r2, 2026-12-12). Instead it prints every error without backtraces, and the
# verdict is the list of kernels named: on the speculative suite the first 100 of 38,293 were all PyTorch's topk.
FORGE_ONLY = ["--kernel-name", "kns=5forge3ops"]
ALL_ERRORS = ["--print-limit", "0", "--show-backtrace", "no"]
TOOLS = {
    "memcheck": (720, {"PYTORCH_NO_CUDA_MEMORY_CACHING": "1"}, []),
    "racecheck": (1500, {}, FORGE_ONLY),  # hazards are within one kernel, so filtering loses nothing
    "initcheck": (1200, {}, ALL_ERRORS),
}

REPO = Path(__file__).resolve().parents[1]  # local paths are only read when the image is built
SNAP = REPO / "workdirs" / "sanitizer" / "src"
PATHS = ["CMakeLists.txt", "pyproject.toml", "cmake", "core", "ops", "forge", "tests/__init__.py", "tests/kernels"]
COMMIT = None

if modal.is_local():
    import io
    import shutil
    import subprocess
    import sys
    import tarfile

    sys.path.insert(0, str(REPO))
    from modal_runs.guard import require

    require(PURPOSE, BUCKET, GPU, TIMEOUT_S)
    COMMIT = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True).strip()
    shutil.rmtree(SNAP, ignore_errors=True)
    SNAP.mkdir(parents=True)
    tar = subprocess.run(["git", "archive", "HEAD", *PATHS], cwd=REPO, capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        t.extractall(SNAP, filter="data")

SRC = "/src"
_ignore = ["**/__pycache__", "**/*.so", "**/*.pyc"]
image = (
    modal.Image.from_registry("nvidia/cuda:13.0.3-devel-ubuntu24.04", add_python="3.12")
    .env(
        {
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "DO_NOT_TRACK": "1",
            "TORCH_CUDA_ARCH_LIST": f"{ARCH[:-1]}.{ARCH[-1]}",
            "FORGE_SAN_GPU": GPU,
            "FORGE_DEPS_DIR": "/opt/deps",
        }
    )  # fmt: skip
    .apt_install("cmake", "ninja-build", "build-essential", "git")
    .pip_install(
        "torch==2.14.1", index_url="https://download.pytorch.org/whl/cu130", extra_index_url="https://pypi.org/simple"
    )  # fmt: skip
    .pip_install("numpy==2.5.5", "pytest==9.2.0", "pytest-timeout==2.4.0")
    .run_commands(  # CUTLASS's FP8 GEMM is built only for sm_120 (ops/CMakeLists.txt)
        *(
            [
                f"git clone --depth 1 --branch {CUTLASS[0]} https://github.com/NVIDIA/cutlass.git /opt/deps/cutlass",
                f"git -C /opt/deps/cutlass rev-parse HEAD | grep -q {CUTLASS[1]}",
            ]
            if ARCH == "120"
            else ["true"]
        )
    )
    .add_local_file(str(SNAP / "CMakeLists.txt"), f"{SRC}/CMakeLists.txt", copy=True)
    .add_local_file(str(SNAP / "pyproject.toml"), f"{SRC}/pyproject.toml", copy=True)
    .add_local_dir(str(SNAP / "cmake"), f"{SRC}/cmake", copy=True, ignore=_ignore)
    .add_local_dir(str(SNAP / "core"), f"{SRC}/core", copy=True, ignore=_ignore)
    .add_local_dir(str(SNAP / "ops"), f"{SRC}/ops", copy=True, ignore=_ignore)
    .add_local_dir(str(SNAP / "forge"), f"{SRC}/forge", copy=True, ignore=_ignore)
    .add_local_file(str(SNAP / "tests" / "__init__.py"), f"{SRC}/tests/__init__.py", copy=True)
    .add_local_dir(str(SNAP / "tests" / "kernels"), f"{SRC}/tests/kernels", copy=True, ignore=_ignore)
    .run_commands(
        f"cmake -S {SRC} -B /build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DFORGE_BUILD_PYTHON=OFF "
        f"-DFORGE_BUILD_TESTS=OFF -DFORGE_BUILD_OPS=ON -DCMAKE_CUDA_ARCHITECTURES={ARCH}",
        "cmake --build /build -j 8",
        f"cp /build/ops/_ops.so {SRC}/forge/_ops.so",
    )
)
app = modal.App("forge-sanitizer", tags={"project": "forge-engine", "purpose": PURPOSE})
volume = modal.Volume.from_name("forge-vol", create_if_missing=True)


@app.function(image=image, gpu=GPU, volumes={"/vol": volume}, timeout=TIMEOUT_S, max_containers=1, retries=0)
def sanitize(tag: str, tools: list[str], suites: list[str]) -> dict:
    import os
    import re
    import subprocess
    import time
    from collections import Counter

    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()  # fmt: skip
    out_dir = Path("/vol/sanitizer") / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {"gpu_and_driver": gpu, "arch": f"sm_{ARCH}", "tools": {}}
    for tool in tools:
        limit, extra_env, flags = TOOLS[tool]
        # addopts cleared: verbose test names show where a timed-out tool stopped; --durations names the slow tests
        cmd = ["compute-sanitizer", "--tool", tool, *flags, "--error-exitcode", "99", "--target-processes", "all",
               "python", "-m", "pytest", "-o", "addopts=", "-p", "no:cacheprovider", "-v", "--durations=8",
               "-m", "gpu", *suites]  # fmt: skip
        t0 = time.monotonic()
        try:
            r = subprocess.run(cmd, cwd=SRC, capture_output=True, text=True, timeout=limit,
                               env={**os.environ, **extra_env})  # fmt: skip
            log, code, timed_out = r.stdout + r.stderr, r.returncode, False
        except subprocess.TimeoutExpired as e:
            log = (e.stdout or b"").decode(errors="replace") + (e.stderr or b"").decode(errors="replace")
            code, timed_out = None, True
        (out_dir / f"{tool}.log").write_text(log)
        volume.commit()
        summary = re.findall(r"ERROR SUMMARY: (\d+) errors?", log)
        # racecheck prints its own line: "RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)"
        races = re.findall(r"RACECHECK SUMMARY: (\d+) hazards? displayed \((\d+) errors?, (\d+) warnings?\)", log)
        # the kernels named by the printed errors (memcheck and racecheck print the first 100, initcheck all)
        kernels = Counter(re.findall(r"^=+\s+at (?:void )?([\w:]+)", log, flags=re.M))
        tests = re.findall(r"(\d+ (?:passed|failed|skipped|errors?)(?:, \d+ \w+)*) in [\d.]+s", log)
        result["tools"][tool] = {
            "exit_code": code,
            "timed_out": timed_out,
            "seconds": round(time.monotonic() - t0, 1),
            "error_summary_lines": [int(x) for x in summary],
            "racecheck_summary_lines": [{"hazards": int(h), "errors": int(e), "warnings": int(w)} for h, e, w in races],
            "printed_error_kernels": dict(kernels.most_common()),
            "forge_kernels_with_errors": sorted(k for k in kernels if k.startswith("forge::")),
            "pytest": tests[-1] if tests else None,
            "log_tail": log[-8000:],
        }
    return result


@app.local_entrypoint()
def main(tag: str = "m9", tools: str = "memcheck,initcheck", suites: str = "tests/kernels/test_l2_kernels.py") -> None:
    import datetime as dt
    import json

    chosen = tools.split(",")
    unknown = set(chosen) - TOOLS.keys()
    if unknown:
        raise SystemExit(f"unknown tools: {sorted(unknown)}")
    if sum(TOOLS[t][0] for t in chosen) > TIMEOUT_S - 300:  # leave room for container start and the build check
        raise SystemExit(f"{chosen} need more than the {TIMEOUT_S} s function timeout; run them separately")
    files = suites.split(",")
    missing = [f for f in files if not (REPO / f).is_file()]
    if missing:
        raise SystemExit(f"no such test files: {missing}")
    res = sanitize.remote(tag, chosen, files)
    raw = REPO / "workdirs" / "sanitizer"
    raw.mkdir(parents=True, exist_ok=True)
    (raw / f"{tag}.json").write_text(json.dumps(res, indent=1))  # with log tails; stays out of git
    public = {
        "recorded_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "commit": COMMIT,
        "where": f"Modal {GPU} (sm_{ARCH} build of the same kernels), CUDA 13.0 toolkit",
        "suite": files[0] if len(files) == 1 else files,
        "tools": {t: {k: v for k, v in d.items() if k != "log_tail"} for t, d in res["tools"].items()},
    }
    (REPO / "results" / f"sanitizer_{tag}.json").write_text(json.dumps(public, indent=1) + "\n")
    for tool, d in public["tools"].items():
        print(tool, d)
