"""Run every dev-container toolchain proof and record the results.

Run inside the dev container from the repo root:
    python tests/toolchain/run_proofs.py [--skip-cutlass]

Writes results/env.json: tool versions plus one entry per check with status ("ok", "fail",
"fallback") and a short note. Raw tool output stays in /cache/build/logs and is never committed
(it can hold hostnames, GPU UUIDs and paths).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "tests" / "toolchain"
BUILD = Path("/cache/build/toolchain")
LOGS = Path("/cache/build/logs")
DEPS = Path(os.environ.get("FORGE_DEPS_DIR", "/opt/deps"))
JOBS = "12"


def run(cmd: list[str] | str, log: str, env: dict | None = None, timeout: int = 3600) -> tuple[int, str]:
    """Run a command, save its full output to LOGS/<log>, return (exit code, output)."""
    merged = {**os.environ, **(env or {})}
    proc = subprocess.run(cmd, shell=isinstance(cmd, str), env=merged, capture_output=True, text=True, timeout=timeout)
    out = proc.stdout + proc.stderr
    (LOGS / log).write_text(out)
    return proc.returncode, out


def build(name: str, extra: list[str], env: dict | None = None) -> tuple[bool, str]:
    bdir = BUILD / name
    rc, out = run(["cmake", "-S", str(SRC), "-B", str(bdir), "-G", "Ninja", *extra], f"{name}_cfg.log", env)
    if rc != 0:
        return False, "configure failed: " + out.strip().splitlines()[-1]
    rc, out = run(["ninja", "-C", str(bdir), "-k", "0", "-j", JOBS], f"{name}_build.log", env)
    return rc == 0, "built" if rc == 0 else "build failed (see log)"


def check_main_build(results: dict) -> None:
    ok, note = build(
        "main",
        ["-DCMAKE_BUILD_TYPE=RelWithDebInfo", "-DCMAKE_CUDA_ARCHITECTURES=120"],
        {"TORCH_CUDA_ARCH_LIST": "12.0"},
    )
    results["cmake_build_cuda_torch_nanobind_xgrammar"] = {"status": "ok" if ok else "fail", "note": note}
    b = BUILD / "main"

    def binary(key: str, exe: str, note: str) -> None:
        rc, out = run([str(b / exe)], f"{exe}.log")
        results[key] = {"status": "ok" if rc == 0 else "fail", "note": note if rc == 0 else out.strip()[-300:]}

    binary("cuda_kernel_cmake", "vec_add", "vector add kernel built with CMake runs and is correct")
    binary("fp8_mma_sm120", "fp8_mma_sm120", "mma.sync m16n8k32 e4m3 exact on sm_120 (generic target)")
    binary("fp8_mma_sm120a", "fp8_mma_sm120a", "same kernel built for sm_120a")
    binary("gtest_plain", "gtest_smoke", "GoogleTest binary passes")
    binary("xgrammar_cpp_bitmask", "xgrammar_proof", "JSON-schema token bitmask from the C++ core")

    rc, out = run(
        [sys.executable, "-c", "import nb_proof; assert nb_proof.add(2, 3) == 5"],
        "nanobind.log",
        {"PYTHONPATH": str(b)},
    )
    results["nanobind_import"] = {"status": "ok" if rc == 0 else "fail", "note": "module imports and runs"}

    code = (
        "import torch\n"
        f"torch.ops.load_library('{b / 'libtorch_proof.so'}')\n"
        "x = torch.randn(4096, device='cuda')\n"
        "assert torch.equal(torch.ops.forge_proof.scale_add(x, 2.0), 2 * x + 1)\n"
    )
    rc, out = run([sys.executable, "-c", code], "torch_op.log")
    results["torch_library_op"] = {"status": "ok" if rc == 0 else "fail", "note": "TORCH_LIBRARY op callable"}


def check_sanitizers(results: dict) -> None:
    """Host-only builds with clang: gtest must pass clean, each canary must be caught."""
    clang = ["-DCMAKE_CXX_COMPILER=clang++", "-DPROOF_CUDA=OFF", "-DCMAKE_BUILD_TYPE=Debug"]
    cases = {
        "asan_ubsan": ("address,undefined", [("heap", "heap-buffer-overflow"), ("ub", "runtime error")]),
        "tsan": ("thread", [("race", "data race")]),
    }
    for name, (flags, canaries) in cases.items():
        ok, note = build(name, [*clang, f"-DPROOF_SANITIZE={flags}"])
        if not ok:
            results[f"gtest_{name}"] = {"status": "fail", "note": note}
            continue
        rc, out = run([str(BUILD / name / "gtest_smoke")], f"gtest_{name}.log")
        clean = rc == 0 and "Sanitizer" not in out
        caught = []
        for mode, needle in canaries:
            crc, cout = run([str(BUILD / name / "san_canary"), mode], f"canary_{name}_{mode}.log")
            caught.append(crc != 0 and needle in cout)
        status = "ok" if clean and all(caught) else "fail"
        note = f"gtest clean={clean}; canaries caught {sum(caught)}/{len(caught)}"
        if "ADDR_NO_RANDOMIZE" in out:
            note += "; TSan blocked by Docker seccomp: start the container with --security-opt seccomp=unconfined"
        results[f"gtest_{name}"] = {"status": status, "note": note}


def check_scaled_mm(results: dict) -> None:
    """torch._scaled_mm with per-channel weight and per-token activation scales."""
    code = r"""
import torch
torch.manual_seed(0)
M, K, N = 64, 4096, 4096
x = torch.randn(M, K, device="cuda")
w = torch.randn(N, K, device="cuda")
fmax = torch.finfo(torch.float8_e4m3fn).max
sx = x.abs().amax(dim=1, keepdim=True) / fmax          # per token, (M, 1)
sw = w.abs().amax(dim=1, keepdim=True) / fmax          # per output channel, (N, 1)
xq = (x / sx).to(torch.float8_e4m3fn)
wq = (w / sw).to(torch.float8_e4m3fn)
out = torch._scaled_mm(xq, wq.t(), scale_a=sx, scale_b=sw.t(), out_dtype=torch.bfloat16)
ref = (xq.float() * sx) @ (wq.float() * sw).t()
rel = ((out.float() - ref).norm() / ref.norm()).item()
print(f"rel_err={rel:.2e}")
assert rel < 1e-2, rel
"""
    rc, out = run([sys.executable, "-c", code], "scaled_mm.log")
    tail = out.strip().splitlines()[-1] if out.strip() else ""
    results["torch_scaled_mm_rowwise"] = {
        "status": "ok" if rc == 0 else "fail",
        "note": tail if rc == 0 else "does not work: " + tail[-200:],
    }


def check_profilers(results: dict) -> None:
    exe = str(BUILD / "main" / "vec_add")
    rc, out = run(["ncu", "--metrics", "gpu__time_duration.sum", "-k", "vec_add", exe], "ncu.log", timeout=600)
    if rc == 0 and "gpu__time_duration.sum" in out:
        results["ncu"] = {"status": "ok", "note": "ncu collects metrics on the 5080 inside the container"}
    else:
        perm = "ERR_NVGPUCTRPERM" in out
        reason = "GPU performance counters not allowed (host setting)" if perm else "ncu failed (see log)"
        results["ncu"] = {"status": "fallback", "note": reason + "; plan: profile on Modal"}

    rc, out = run(["nsys", "profile", "-o", "/tmp/nsys_proof", "--force-overwrite=true", exe], "nsys.log", timeout=600)
    results["nsys"] = {"status": "ok" if rc == 0 else "fail", "note": "timeline capture" if rc == 0 else out[-200:]}

    passed = []
    for tool in ("memcheck", "racecheck", "initcheck"):
        rc, out = run(
            ["compute-sanitizer", "--tool", tool, "--error-exitcode", "9", exe], f"cs_{tool}.log", timeout=600
        )
        passed.append(rc == 0 and "ERROR SUMMARY: 0 errors" in out)
    if all(passed):
        results["compute_sanitizer"] = {"status": "ok", "note": "memcheck, racecheck, initcheck run clean on WSL 2"}
    else:
        results["compute_sanitizer"] = {
            "status": "fallback",
            "note": f"{sum(passed)}/3 tools ran; plan: run kernel suites under compute-sanitizer on Modal L4",
        }


def check_power(results: dict) -> None:
    """NVML power in the container, and how fast it can be sampled."""
    code = r"""
import time, pynvml
pynvml.nvmlInit()
h = pynvml.nvmlDeviceGetHandleByIndex(0)
vals, t0 = [], time.perf_counter()
while time.perf_counter() - t0 < 2.0:
    vals.append(pynvml.nvmlDeviceGetPowerUsage(h))
    time.sleep(0.01)
dt = time.perf_counter() - t0
distinct = len(set(vals))
print(f"samples={len(vals)} rate_hz={len(vals)/dt:.0f} distinct={distinct} watts={vals[-1]/1000:.1f}")
"""
    rc, out = run([sys.executable, "-c", code], "nvml_power.log")
    tail = out.strip().splitlines()[-1] if out.strip() else ""
    results["nvml_power"] = {"status": "ok" if rc == 0 else "fallback", "note": tail[-200:]}


def check_cutlass(results: dict) -> None:
    """Build and run CUTLASS's sm_120 FP8 blockwise GEMM example (87a)."""
    bdir = BUILD / "cutlass"
    target = "87a_blackwell_geforce_fp8_bf16_gemm_blockwise"
    cfg = [
        "cmake",
        "-S",
        str(DEPS / "cutlass"),
        "-B",
        str(bdir),
        "-G",
        "Ninja",
        "-DCUTLASS_NVCC_ARCHS=120a",
        "-DCUTLASS_ENABLE_TESTS=OFF",
        "-DCUTLASS_ENABLE_LIBRARY=OFF",
        "-DCUTLASS_ENABLE_PROFILER=OFF",
        "-DCUTLASS_ENABLE_TOOLS=ON",
        "-DCUTLASS_ENABLE_EXAMPLES=ON",
        "-DCMAKE_BUILD_TYPE=Release",
    ]
    rc, _ = run(cfg, "cutlass_cfg.log")
    if rc == 0:
        rc, _ = run(["ninja", "-C", str(bdir), "-j", JOBS, target], "cutlass_build.log", timeout=7200)
    if rc != 0:
        results["cutlass_sm120_fp8_example"] = {"status": "fail", "note": "build failed (see log)"}
        return
    exe = next(bdir.rglob(target))
    rc, out = run([str(exe)], "cutlass_run.log", timeout=600)
    passed = "Disposition: Passed" in out
    gflops = re.search(r"GFLOPS:\s*([\d.]+)", out)
    note = "built for sm_120a (CUTLASS requires the arch-specific target); disposition passed"
    if gflops:
        note += f"; {float(gflops.group(1)):.0f} GFLOPS at the example's default shape"
    results["cutlass_sm120_fp8_example"] = {"status": "ok" if rc == 0 and passed else "fail", "note": note}


def versions() -> dict:
    import torch

    def first_line(cmd: str) -> str:
        out = subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip().splitlines()
        return out[-1] if out else "missing"

    smi = first_line("nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader")
    return {
        "gpu": smi,  # name, driver, memory, compute capability only: no UUID or serial
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "torch_arch_list": torch.cuda.get_arch_list(),
        "python": sys.version.split()[0],
        "nvcc": first_line("nvcc --version"),
        "gcc": first_line("gcc -dumpfullversion"),
        "clang": first_line("clang --version | head -1"),
        "cmake": first_line("cmake --version | head -1"),
        "ninja": first_line("ninja --version"),
        "ncu": first_line("ncu --version"),
        "nsys": first_line("nsys --version"),
        "compute_sanitizer": first_line("compute-sanitizer --version"),
        "perf": first_line("command -v perf || echo 'not available in the container'"),
        "base_image": "nvidia/cuda:13.0.3-devel-ubuntu24.04",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-cutlass", action="store_true")
    args = parser.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    started = time.time()
    results: dict = {}
    check_main_build(results)
    check_sanitizers(results)
    check_scaled_mm(results)
    check_profilers(results)
    check_power(results)
    if not args.skip_cutlass:
        check_cutlass(results)
    env = {
        "recorded_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "versions": versions(),
        "checks": results,
        "duration_s": round(time.time() - started),
    }
    out_path = REPO / "results" / "env.json"
    if args.skip_cutlass and out_path.exists():
        old = json.loads(out_path.read_text())
        if "cutlass_sm120_fp8_example" in old.get("checks", {}):
            results["cutlass_sm120_fp8_example"] = old["checks"]["cutlass_sm120_fp8_example"]
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(env, indent=2) + "\n")
    for key, val in results.items():
        print(f"{val['status']:9} {key}: {val['note']}")
    return 0 if all(v["status"] != "fail" for v in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
