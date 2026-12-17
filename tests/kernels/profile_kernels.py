"""Nsight Compute profile of every Forge kernel at Qwen3-8B shapes (percent of peak: docs/METHOD.md, section 2).

    python -m tests.kernels.profile_kernels            (dev container with --gpus all; GPU otherwise idle)
        -> results/ncu_kernels.json (summary only; raw ncu CSV stays in /cache/ncu, never committed)

Each case runs in its own process under ncu: inputs are built first, then the op is called once, and ncu
profiles only Forge's kernels (`forge::ops::` in the demangled name) with caches flushed before each
kernel (ncu's default) and clocks left free (`--clock-control none`), so the GPU runs at the clock it
really uses; the measured SM and DRAM clocks are recorded next to the percentages.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import json
import math
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results" / "ncu_kernels.json"
RAW = Path("/cache/ncu")
HIDDEN, INTER, HQ, HKV, D, BLOCK = 4096, 12288, 32, 8, 128, 16
PEAK_DRAM_GB_S = 960.0  # RTX 5080: 30 Gbps GDDR7 on a 256-bit bus (NVIDIA spec)
METRICS = [
    "gpu__time_duration.sum",
    "dram__bytes.sum",  # read + write (GB203 names: dram__bytes_op_read / _op_write)
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "gpc__cycles_elapsed.avg.per_second",
    "dram__cycles_elapsed.avg.per_second",
    "launch__grid_size",
    "launch__registers_per_thread",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
]


def cases() -> dict:
    """name -> function(ops) that builds inputs and returns a zero-argument call."""
    import torch

    dev, dt_ = "cuda", torch.bfloat16

    def norm(tokens):
        def make(ops):
            x, r = (
                torch.randn(tokens, HIDDEN, device=dev, dtype=dt_),
                torch.randn(tokens, HIDDEN, device=dev, dtype=dt_),
            )
            w = torch.randn(HIDDEN, device=dev, dtype=dt_)
            return lambda: ops.fused_add_rms_norm(x, r, w, 1e-6)

        return make

    def rope(tokens):
        def make(ops):
            q, k = torch.randn(tokens, HQ, D, device=dev, dtype=dt_), torch.randn(tokens, HKV, D, device=dev, dtype=dt_)
            qw, kw = torch.randn(D, device=dev, dtype=dt_), torch.randn(D, device=dev, dtype=dt_)
            pos = torch.arange(tokens, device=dev)
            return lambda: ops.qk_norm_rope(q, k, qw, kw, pos, 1e6, 1e-6)

        return make

    def silu(tokens):
        def make(ops):
            g, u = torch.randn(tokens, INTER, device=dev, dtype=dt_), torch.randn(tokens, INTER, device=dev, dtype=dt_)
            return lambda: ops.silu_mul(g, u)

        return make

    def decode(seqs, ctx):
        def make(ops):
            per = math.ceil(ctx / BLOCK)
            kc = torch.randn(seqs * per, BLOCK, HKV, D, device=dev, dtype=dt_)
            vc = torch.randn_like(kc)
            tables = torch.arange(seqs * per, dtype=torch.int32, device=dev).view(seqs, per)
            lens = torch.full((seqs,), ctx, dtype=torch.int32, device=dev)
            q = torch.randn(seqs, HQ, D, device=dev, dtype=dt_)
            return lambda: ops.paged_decode_attention(q, kc, vc, tables, lens, ctx, 1 / math.sqrt(D))

        return make

    def prefill(start, n):
        def make(ops):
            blocks = math.ceil((start + n) / BLOCK)
            kc = torch.randn(blocks, BLOCK, HKV, D, device=dev, dtype=dt_)
            vc = torch.randn_like(kc)
            table = torch.arange(blocks, dtype=torch.int32, device=dev)[None]
            cu = torch.tensor([0, n], dtype=torch.int32, device=dev)
            qs = torch.tensor([start], dtype=torch.int32, device=dev)
            q = torch.randn(n, HQ, D, device=dev, dtype=dt_)
            return lambda: ops.prefill_attention(q, kc, vc, table, cu, qs, n, 1 / math.sqrt(D))

        return make

    def gemm(tokens, n, k):
        def make(ops):
            w = torch.randn(n, k, device=dev)
            sw = w.abs().amax(dim=1) / 448.0
            wq = (w / sw[:, None]).to(torch.float8_e4m3fn).contiguous()
            x = torch.randn(tokens, k, device=dev, dtype=dt_)

            def call():
                xq, sx = ops.quantize_fp8_per_token(x)
                gemm_op = ops.fp8_gemm if tokens <= 64 else ops.fp8_gemm_cutlass
                return gemm_op(xq, sx.view(-1), wq, sw)

            return call

        return make

    def cublas(tokens, n, k):
        """cuBLASLt through torch._scaled_mm (what FP8Linear runs), input already quantized: the GEMM alone."""

        def make(ops):
            w = torch.randn(n, k, device=dev)
            sw = w.abs().amax(dim=1) / 448.0
            wq = (w / sw[:, None]).to(torch.float8_e4m3fn).contiguous()
            xq, sx = ops.quantize_fp8_per_token(torch.randn(tokens, k, device=dev, dtype=dt_))
            sa, sb = sx.reshape(-1, 1).float(), sw.reshape(1, -1).float()
            return lambda: torch._scaled_mm(xq, wq.t(), scale_a=sa, scale_b=sb, out_dtype=dt_)

        return make

    def sample(rows):
        def make(ops):
            logits = torch.randn(rows, 151_936, device=dev) * 3
            t = torch.full((rows,), 0.8, device=dev)
            k = torch.full((rows,), 50, dtype=torch.int32, device=dev)
            p = torch.full((rows,), 0.95, device=dev)
            seeds, offs = torch.arange(rows, device=dev), torch.zeros(rows, dtype=torch.long, device=dev)
            return lambda: ops.sample(logits, t, k, p, seeds, offs)

        return make

    c = {}
    for tokens in (1, 64):
        c[f"fused_add_rms_norm {tokens}x{HIDDEN}"] = norm(tokens)
        c[f"qk_norm_rope {tokens} tokens"] = rope(tokens)
        c[f"silu_mul {tokens}x{INTER}"] = silu(tokens)
    for seqs, ctx in ((1, 8192), (16, 2048), (64, 2048)):
        c[f"paged_decode_attention {seqs} seqs x {ctx}"] = decode(seqs, ctx)
    for start, n in ((0, 2048), (6144, 2048)):
        c[f"prefill_attention {n} after {start}"] = prefill(start, n)
    for tokens in (1, 16, 64):
        for n, k in ((HIDDEN, HIDDEN), (INTER, HIDDEN), (HIDDEN, INTER)):
            c[f"fp8_linear {tokens} tokens {n}x{k}"] = gemm(tokens, n, k)
    for n, k in ((HIDDEN, HIDDEN), (INTER, HIDDEN), (HIDDEN, INTER)):  # CUTLASS (skipped when not built)
        c[f"fp8_linear_cutlass 2048 tokens {n}x{k}"] = gemm(2048, n, k)
    for tokens in (1, 64, 2048):
        for n, k in ((HIDDEN, HIDDEN), (INTER, HIDDEN), (HIDDEN, INTER)):
            c[f"fp8_gemm_cublas {tokens} tokens {n}x{k}"] = cublas(tokens, n, k)
    c["sample 64 rows top-k/top-p"] = sample(64)
    return c


def run_case(name: str) -> None:
    import torch

    from forge import ops as forge_ops

    ops = forge_ops.load()
    call = cases()[name](ops)
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_push("profile")  # ncu profiles only kernels inside this range (not input set-up)
    call()
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()


def work(name: str) -> dict:
    """Analytic FLOPs of the whole op and the tensor-core peak that applies (None: memory-bound by design)."""
    words = name.split()
    if words[0].startswith(("fp8_linear", "fp8_gemm")):
        n, k = (int(v) for v in words[-1].split("x"))
        return {"flops": 2 * int(words[1]) * n * k, "peak": "fp8"}
    if words[0] == "prefill_attention":  # causal: query i attends to start + i + 1 keys; QK^T and PV
        n, start = int(words[1]), int(words[3])
        keys = n * start + n * (n + 1) // 2
        return {"flops": 4 * HQ * D * keys, "peak": "bf16"}
    if words[0] == "paged_decode_attention":
        seqs, ctx = int(words[1]), int(words[4])
        return {"flops": 4 * HQ * D * seqs * ctx, "peak": None}
    return {"flops": None, "peak": None}


def short_name(demangled: str) -> str:
    """'void forge::ops::(anonymous namespace)::prefill_bf16_kernel<128>(...)' -> 'prefill_bf16_kernel'; cuBLAS and
    CUTLASS kernels come out as 'device_kernel' or their nvjet name."""
    name = demangled.replace("(anonymous namespace)::", "").replace("<unnamed>::", "").split("<")[0].split("(")[0]
    words = name.split("::")[-1].split()
    return words[-1] if words else demangled[:60]


def profile(name: str) -> list[dict]:
    names = "regex:." if name.startswith("fp8_gemm_cublas") else "regex:forge::ops::|cutlass::"
    cmd = ["ncu", "--target-processes", "all", "--nvtx", "--nvtx-include", "profile/", "--kernel-name-base",
           "demangled", "--kernel-name", names, "--clock-control", "none", "--metrics", ",".join(METRICS), "--csv",
           "--page", "raw", sys.executable, "-m", "tests.kernels.profile_kernels", "--case", name]  # fmt: skip
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / (name.replace(" ", "_").replace("/", "-") + ".csv")).write_text(r.stdout + r.stderr)
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith('"')]
    if r.returncode != 0 or len(lines) < 3:
        raise RuntimeError(f"ncu failed for {name!r} (exit {r.returncode}): {r.stderr[-800:]}")
    rows = list(csv.DictReader(io.StringIO("\n".join([lines[0], *lines[2:]]))))  # line 1 holds units
    out = []
    for row in rows:
        num = {m: float(row[m].replace(",", "")) for m in METRICS}
        ns = num["gpu__time_duration.sum"]
        nbytes = num["dram__bytes.sum"]
        out.append({
            "kernel": short_name(row["Kernel Name"]),
            "us": round(ns / 1e3, 2),
            "dram_gb_s": round(nbytes / ns, 1),
            "dram_pct_of_spec_peak": round(100 * nbytes / ns / PEAK_DRAM_GB_S, 1),
            "ncu_dram_pct_of_peak": round(num["dram__throughput.avg.pct_of_peak_sustained_elapsed"], 1),
            "ncu_sm_pct_of_peak": round(num["sm__throughput.avg.pct_of_peak_sustained_elapsed"], 1),
            "achieved_occupancy_pct": round(num["sm__warps_active.avg.pct_of_peak_sustained_active"], 1),
            "sm_clock_mhz": round(num["gpc__cycles_elapsed.avg.per_second"] / 1e6),
            "dram_clock_mhz": round(num["dram__cycles_elapsed.avg.per_second"] / 1e6),
            "grid": int(num["launch__grid_size"]),
            "registers": int(num["launch__registers_per_thread"]),
        })  # fmt: skip
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m tests.kernels.profile_kernels")
    p.add_argument("--case", help="run one case (used by ncu); without it, profile every case")
    a = p.parse_args(argv)
    if a.case:
        run_case(a.case)
        return 0
    results = {}
    from forge import ops as forge_ops

    has_cutlass = bool(forge_ops.load().cutlass_available())  # a CPU-side op: no CUDA context in this process
    for name in cases():
        if name.startswith("fp8_linear_cutlass") and not has_cutlass:
            continue
        results[name] = profile(name)
        print(name, json.dumps(results[name]), flush=True)
    OUT.write_text(json.dumps({
        "recorded_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tool": "Nsight Compute, --clock-control none, caches flushed per kernel (default), BF16 / FP8 inputs",
        "peak_dram_gb_s_spec": PEAK_DRAM_GB_S,
        "note": "dram_pct_of_spec_peak = measured bytes / time / 960 GB/s; ncu_*_pct = ncu's own percent of peak",
        "peaks": "config/gpu_peaks.yaml (NVIDIA spec at the boost clock; scale by measured sm_clock_mhz)",
        "work": {name: work(name) for name in results},
        "cases": results}, indent=1) + "\n")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
