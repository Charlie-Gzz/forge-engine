"""Engines under test, as containers started from the host (frozen flags: docs/METHOD.md, section 3).

Each engine serves Qwen3-8B on http://127.0.0.1:8000 with the same max context (8,192) and the same
KV capacity (20,992 tokens: what vLLM gets at --gpu-memory-utilization 0.85 on this card next to
the desktop, measured at setup). What each engine actually loaded is parsed from its startup log;
the raw log stays in workdirs/ (never committed).
"""

from __future__ import annotations

import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx

REPO = Path(__file__).resolve().parents[2]
LOGS = REPO / "workdirs" / "logs" / "engines"
PORT = 8000
KV_TOKENS = 20992
FP8_ID, FP8_REV = "RedHatAI/Qwen3-8B-FP8-dynamic", "890802947aff79ff55e36f966e60a332a61e52cb"
GGUF = "/cache/hf/hub/models--Qwen--Qwen3-8B-GGUF/snapshots/7c41481f57cb95916b40956ab2f0b139b296d974/Qwen3-8B-Q8_0.gguf"
VLLM_IMAGE = "vllm/vllm-openai:v0.34.0"
LLAMA_IMAGE = "ghcr.io/ggml-org/llama.cpp@sha256:a244c8039485013a25560c6d66805920538dd127586ad1d373653ac7f4266505"
NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}
TELEMETRY_OFF = {"VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
                 "HF_HUB_OFFLINE": "1"}  # fmt: skip
# The compile cache lives on the volume so restarts don't recompile.
VLLM_ENV = {"HF_HOME": "/cache/hf", "VLLM_CACHE_ROOT": "/cache/vllm", **TELEMETRY_OFF}


@dataclass(frozen=True)
class EngineSpec:
    name: str
    label: str  # for charts
    image: str
    args: list[str]
    model: str  # the `model` field clients send
    extra: dict  # extra request body fields
    env: dict = field(default_factory=dict)
    mount_repo: bool = False
    docker_flags: list[str] = field(default_factory=list)
    startup_timeout_s: float = 900.0


VLLM_COMMON = [FP8_ID, "--revision", FP8_REV, "--max-model-len", "8192", "--gpu-memory-utilization", "0.85",
               "--host", "0.0.0.0", "--port", str(PORT)]  # fmt: skip

ENGINES: dict[str, EngineSpec] = {
    "forge_py": EngineSpec(
        name="forge_py", label="Forge (Python reference)", image="forge-dev:0.1",
        args=["forge", "serve", "--model", "qwen3-8b-fp8", "--num-blocks", str(KV_TOKENS // 16), "--block-size", "16",
              "--max-model-len", "8192", "--max-seqs", "64", "--max-batched-tokens", "2048",
              "--kv-backend", "python", "--scheduler-backend", "python", "--kernels", "reference",
              "--host", "0.0.0.0", "--port", str(PORT)],
        model="qwen3-8b-fp8", extra={"lane": "interactive"}, env={"HF_HUB_OFFLINE": "1"}, mount_repo=True,
    ),
    # The full C++/CUDA path. Same serve flags as forge_py, with the C++ and CUDA backends.
    "forge_cpp": EngineSpec(
        name="forge_cpp", label="Forge (C++/CUDA)", image="forge-dev:0.1",
        args=["forge", "serve", "--model", "qwen3-8b-fp8", "--num-blocks", str(KV_TOKENS // 16), "--block-size", "16",
              "--max-model-len", "8192", "--max-seqs", "64", "--max-batched-tokens", "2048",
              "--kv-backend", "cpp", "--scheduler-backend", "cpp", "--kernels", "cuda",
              "--host", "0.0.0.0", "--port", str(PORT)],
        model="qwen3-8b-fp8", extra={"lane": "interactive"}, env={"HF_HUB_OFFLINE": "1"}, mount_repo=True,
    ),
    "vllm_default": EngineSpec(
        name="vllm_default", label="vLLM 0.34 (defaults)", image=VLLM_IMAGE, args=VLLM_COMMON,
        model=FP8_ID, extra=NO_THINKING, env=VLLM_ENV, docker_flags=["--ipc=host"],
    ),
    "vllm_matched": EngineSpec(
        name="vllm_matched", label="vLLM 0.34 (Forge's limits)", image=VLLM_IMAGE,
        args=[*VLLM_COMMON, "--max-num-seqs", "64", "--max-num-batched-tokens", "2048"],
        model=FP8_ID, extra=NO_THINKING, env=VLLM_ENV, docker_flags=["--ipc=host"],
    ),
    "llamacpp": EngineSpec(
        name="llamacpp", label="llama.cpp b13151 (Q8_0)", image=LLAMA_IMAGE,
        # -kvu: one KV pool shared by all 64 slots (without it each slot gets n_ctx/64 tokens)
        args=["-m", GGUF, "--alias", "qwen3-8b-q8_0", "-ngl", "99", "-c", str(KV_TOKENS), "-np", "64", "-kvu",
              "--jinja", "--host", "0.0.0.0", "--port", str(PORT)],
        model="qwen3-8b-q8_0", extra=NO_THINKING, startup_timeout_s=300.0,
    ),
}  # fmt: skip


# Ablation variants of forge_cpp (docs/METHOD.md, section 4): one feature switched back to its reference path at a time.
# Each is a separate engine name, so its points land in their own result folders.
ABLATIONS: dict[str, tuple[str, dict[str, str], list[str]]] = {
    # name: (label, flag replacements in forge_cpp args, flags added)
    "py_kv_scheduler": (
        "Python KV manager + scheduler",
        {"--kv-backend": "python", "--scheduler-backend": "python"},
        [],
    ),
    "py_scheduler": ("Python scheduler", {"--scheduler-backend": "python"}, []),
    "ref_kernels": ("PyTorch reference kernels", {"--kernels": "reference"}, []),
    "no_graphs": ("no CUDA graphs", {}, ["--no-cuda-graphs"]),
    "no_fp8_gemm": ("cuBLASLt for every FP8 layer", {}, ["--no-fp8-gemm"]),
    "no_cutlass_gemm": ("cuBLASLt above 64 tokens", {}, ["--no-cutlass-gemm"]),
    "no_prefill_kernel": ("gather + SDPA prefill", {}, ["--no-prefill-kernel"]),
    "no_prefix_cache": ("no prefix cache", {}, ["--no-prefix-cache"]),
    "no_glass_box": ("no glass box", {}, ["--no-glass-box"]),
}


def _ablation(name: str, label: str, replace: dict[str, str], add: list[str]) -> EngineSpec:
    base = ENGINES["forge_cpp"]
    args = list(base.args)
    for flag, value in replace.items():
        args[args.index(flag) + 1] = value
    i = args.index("--host")
    args[i:i] = add
    return EngineSpec(
        name=f"forge_cpp__{name}",
        label=f"Forge (C++/CUDA), {label}",
        image=base.image,
        args=args,
        model=base.model,
        extra=base.extra,
        env=base.env,
        mount_repo=True,
    )


ENGINES.update({f"forge_cpp__{n}": _ablation(n, *v) for n, v in ABLATIONS.items()})

# Speculative decoding is a feature added, not one switched off: its own engine, not an ablation.
_spec = _ablation("spec", "speculative decoding (qwen3-0.6b draft, k = 4)", {}, ["--speculative"])
ENGINES["forge_cpp_spec"] = EngineSpec(**{**vars(_spec), "name": "forge_cpp_spec"})

# With the draft loaded, 1312 blocks do not fit on the 16 GB card (the server now refuses them). Post-fix
# pair (docs/METHOD.md, section 5): speculation at the most blocks that fit, and forge_cpp at the same size.
SPEC_FIT_BLOCKS = 836


def _blocks(base: EngineSpec, name: str, label: str) -> EngineSpec:
    args = list(base.args)
    args[args.index("--num-blocks") + 1] = str(SPEC_FIT_BLOCKS)
    return EngineSpec(**{**vars(base), "name": name, "label": label, "args": args})


ENGINES["forge_cpp_spec_fit"] = _blocks(
    ENGINES["forge_cpp_spec"], "forge_cpp_spec_fit", f"Forge (C++/CUDA), speculative, {SPEC_FIT_BLOCKS} KV blocks"
)
ENGINES["forge_cpp_kv836"] = _blocks(
    ENGINES["forge_cpp"], "forge_cpp_kv836", f"Forge (C++/CUDA), {SPEC_FIT_BLOCKS} KV blocks"
)

# Priority-lane evaluation: the same server, but the load generator sends no lane, so every request
# gets the server's default lane (interactive) and the batch job competes with chat traffic as an equal.
_nolanes = ENGINES["forge_cpp"]
ENGINES["forge_cpp__no_lanes"] = EngineSpec(**{**vars(_nolanes), "name": "forge_cpp__no_lanes",
                                               "label": "Forge (C++/CUDA), no lanes", "extra": {}})  # fmt: skip


def container_name(spec: EngineSpec) -> str:
    return f"forge-bench-{spec.name}"


def docker_run_command(spec: EngineSpec) -> list[str]:
    cmd = ["docker", "run", "-d", "--name", container_name(spec), "--label", "project=forge-engine", "--gpus", "all",
           "-p", f"127.0.0.1:{PORT}:{PORT}", "-v", "forge-cache:/cache", *spec.docker_flags]  # fmt: skip
    if spec.mount_repo:
        cmd += ["-v", f"{REPO}:/work"]
    for k, v in spec.env.items():
        cmd += ["-e", f"{k}={v}"]
    return [*cmd, spec.image, *spec.args]


def running(spec: EngineSpec) -> bool:
    out = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", container_name(spec)],
                         capture_output=True, text=True)  # fmt: skip
    return out.stdout.strip() == "true"


def stop(spec: EngineSpec) -> None:
    subprocess.run(["docker", "rm", "-f", container_name(spec)], capture_output=True)


def start(spec: EngineSpec) -> float:
    """Start the container and wait until /health answers 200. Returns seconds to healthy."""
    stop(spec)
    t0 = time.monotonic()
    subprocess.run(docker_run_command(spec), check=True, capture_output=True)
    deadline = t0 + spec.startup_timeout_s
    while time.monotonic() < deadline:
        if not running(spec):
            save_log(spec, "failed")
            raise RuntimeError(f"{spec.name}: container exited during startup (log in {LOGS})")
        try:
            if httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=2).status_code == 200:
                return round(time.monotonic() - t0, 1)
        except httpx.HTTPError:
            pass
        time.sleep(2)
    save_log(spec, "timeout")
    raise TimeoutError(f"{spec.name}: not healthy after {spec.startup_timeout_s} s")


def save_log(spec: EngineSpec, tag: str) -> str:
    LOGS.mkdir(parents=True, exist_ok=True)
    out = subprocess.run(["docker", "logs", container_name(spec)], capture_output=True, text=True,
                         encoding="utf-8", errors="replace")  # fmt: skip
    text = out.stdout + out.stderr
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    (LOGS / f"{spec.name}-{tag}-{stamp}.log").write_text(text, encoding="utf-8")
    return text


def image_digest(image: str) -> str:
    out = subprocess.run(["docker", "image", "inspect", "-f", "{{.Id}}", image], capture_output=True, text=True)
    return out.stdout.strip()


# ---- what each engine actually loaded ----------------------------------------------------------
PATTERNS = {
    "vllm": {
        "version": r"LLM engine \(v([\w.+-]+)\)",
        "batched_tokens_compile_range": r"compile range \(1, (\d+)\)",
        "kv_cache_blocks": r"Extended KV cache to (\d+) blocks",
        "kv_cache_tokens": r"GPU KV cache size: ([\d,]+) tokens",
        "max_concurrency_at_max_len": r"Maximum concurrency for [\d,]+ tokens per request: ([\d.]+)x",
        "weights_gib": r"Model loading took ([\d.]+) GiB",
        "linear_kernel": r"Selected (\w+) for (\w+)",
        "attention_backend": r"\b(FLASH_ATTN|FLASHINFER|TRITON_ATTN|FLEX_ATTENTION|XFORMERS)\b",
        "prefix_caching": r"enable_prefix_caching=(\w+)",
        "max_num_seqs": r"max_num_seqs=(\d+)",
        "max_num_batched_tokens": r"max_num_batched_tokens=(\d+)",
        "chunked_prefill": r"enable_chunked_prefill=(\w+)",
        "cuda_graph_mode": r"'cudagraph_mode': <CUDAGraphMode\.(\w+)",
        "kv_cache_dtype": r"kv_cache_dtype=(\w+)",
        "non_default_args": r"non-default args: (\{.*\})",
    },
    "llamacpp": {
        "n_slots": r"n_slots = (\d+)",
        "n_ctx_slot": r"n_ctx_slot = (\d+)",
        "kv_unified": r"kv_unified = '(\w+)'",
        "warning_ctx_rounding": r"(n_ctx is not divisible[^\n]*)",
    },
}


def parse_facts(kind: str, log: str) -> dict:
    facts = {}
    for key, pat in PATTERNS[kind].items():
        m = re.search(pat, log)
        if m:
            facts[key] = " / ".join(g for g in m.groups() if g) if len(m.groups()) > 1 else m.group(1)
    return facts


def loaded_facts(spec: EngineSpec) -> dict:
    """Facts from the running engine: startup log (baselines) or /forge/stats (Forge)."""
    facts: dict = {"image_id": image_digest(spec.image)}
    if spec.name.startswith("forge"):
        info = httpx.get(f"http://127.0.0.1:{PORT}/forge/stats", timeout=5).json()["info"]
        facts.update(info)
    else:
        log = save_log(spec, "startup")
        facts.update(parse_facts("vllm" if spec.name.startswith("vllm") else "llamacpp", log))
    if spec.name == "llamacpp":  # its default log level hides the context setup; /props has it
        props = httpx.get(f"http://127.0.0.1:{PORT}/props", timeout=5).json()
        facts.update(build=props.get("build_info"), n_ctx=props["default_generation_settings"].get("n_ctx"),
                     total_slots=props.get("total_slots"), model_ftype=props.get("model_ftype"))  # fmt: skip
    return facts
