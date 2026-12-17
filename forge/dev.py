"""Developer tasks, run inside the dev container: `python -m forge.dev <task>`.

Tasks:
  download-models   download every model in config/models.yaml into the HF cache, pin revisions
  check-models      tokenizer identity (draft vs target), KV bytes per token, sizes
  memory-budget     free GPU memory and weight sizes -> results/memory_budget.json (run with the GPU idle)
  build             build the C++/CUDA targets (CMake preset) and copy forge/_core*.so and forge/_ops.so
                    into the source tree, so every `docker run --rm` container can import them
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
MODELS_YAML = REPO / "config" / "models.yaml"
MODELS_JSON = REPO / "results" / "models.json"


def load_models() -> dict:
    return yaml.safe_load(MODELS_YAML.read_text())["models"]


def load_pins() -> dict:
    return json.loads(MODELS_JSON.read_text()) if MODELS_JSON.exists() else {}


def save_pins(pins: dict) -> None:
    MODELS_JSON.parent.mkdir(exist_ok=True)
    MODELS_JSON.write_text(json.dumps(pins, indent=2, sort_keys=True) + "\n")


def download_models(names: list[str]) -> int:
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    pins = load_pins()
    for name, spec in load_models().items():
        if (names and name not in names) or (not names and spec.get("modal_only")):
            continue
        pinned = pins.get(name, {}).get("revision")
        info = api.model_info(spec["id"], revision=pinned, files_metadata=True)
        revision = info.sha
        path = Path(snapshot_download(spec["id"], revision=revision, allow_patterns=spec["allow"]))
        size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        license_id = (info.card_data or {}).get("license") if info.card_data else None
        pins[name] = {
            "id": spec["id"],
            "revision": revision,
            "license": license_id,
            "size_bytes": size,
            "url": f"https://huggingface.co/{spec['id']}",
            "role": spec["role"],
        }
        save_pins(pins)  # after each model, so a crash keeps what finished
        print(f"{name}: {spec['id']}@{revision[:10]} {size / 2**30:.2f} GiB license={license_id}")
    return 0


def local_path(name: str) -> Path:
    from huggingface_hub import snapshot_download

    pin = load_pins()[name]
    # Same allow-list as the download, or the hub reports the partial snapshot as incomplete.
    allow = load_models()[name]["allow"]
    return Path(snapshot_download(pin["id"], revision=pin["revision"], allow_patterns=allow, local_files_only=True))


def kv_bytes_per_token(config: dict, dtype_bytes: int = 2) -> int:
    head_dim = config.get("head_dim") or config["hidden_size"] // config["num_attention_heads"]
    return 2 * config["num_hidden_layers"] * config["num_key_value_heads"] * head_dim * dtype_bytes


def check_models() -> int:
    from tokenizers import Tokenizer

    report: dict = {}
    for name in ("qwen3-8b-fp8", "qwen3-8b", "qwen3-1.7b", "qwen3-0.6b"):
        path = local_path(name)
        cfg = json.loads((path / "config.json").read_text())
        tok_file = path / "tokenizer.json"
        report[name] = {
            "vocab_size_config": cfg["vocab_size"],
            "layers": cfg["num_hidden_layers"],
            "kv_heads": cfg["num_key_value_heads"],
            "head_dim": cfg.get("head_dim"),
            "tie_word_embeddings": cfg.get("tie_word_embeddings"),
            "kv_bytes_per_token_bf16": kv_bytes_per_token(cfg),
            "vocab_file_sha256": hashlib.sha256(tok_file.read_bytes()).hexdigest(),
            "tokenizer_vocab": Tokenizer.from_file(str(tok_file)).get_vocab_size(with_added_tokens=True),
        }
    target, draft = report["qwen3-8b-fp8"], report["qwen3-0.6b"]
    same_file = target["vocab_file_sha256"] == draft["vocab_file_sha256"]
    # Same file is the strongest check; if the files differ, compare the token-to-id maps.
    same_vocab = same_file or (
        Tokenizer.from_file(str(local_path("qwen3-8b-fp8") / "tokenizer.json")).get_vocab(with_added_tokens=True)
        == Tokenizer.from_file(str(local_path("qwen3-0.6b") / "tokenizer.json")).get_vocab(with_added_tokens=True)
    )
    report["draft_vs_target"] = {
        "tokenizer_file_identical": same_file,
        "vocab_map_identical": same_vocab,
        "config_vocab_size_equal": target["vocab_size_config"] == draft["vocab_size_config"],
    }
    out = REPO / "results" / "model_checks.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["draft_vs_target"], indent=2))
    for name, r in report.items():
        if "layers" in r:
            print(
                f"{name}: KV {r['kv_bytes_per_token_bf16'] / 1024:.0f} KiB/token BF16, vocab {r['vocab_size_config']}"
            )
    return 0 if same_vocab else 1


def safetensors_bytes_by_dtype(path: Path) -> dict[str, int]:
    """Sum tensor sizes per dtype from safetensors headers (no weights loaded)."""
    totals: dict[str, int] = {}
    for f in sorted(path.glob("*.safetensors")):
        with f.open("rb") as fh:
            n = int.from_bytes(fh.read(8), "little")
            header = json.loads(fh.read(n))
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            start, end = meta["data_offsets"]
            totals[meta["dtype"]] = totals.get(meta["dtype"], 0) + end - start
    return totals


def memory_budget() -> int:
    """Measure the Qwen3-8B FP8 memory budget on this GPU.

    Desktop use and the CUDA context come from NVML (before vs after this process creates its context);
    weights and the activation peak of one 2,048-token prefill step (the planned step budget, logits for
    the last token only) come from PyTorch's allocator. CUDA graph pools are an estimate.
    Run with the GPU otherwise idle.
    """
    import pynvml
    import torch

    from forge.model.qwen3 import Qwen3

    gib = 2**30
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    info = pynvml.nvmlDeviceGetMemoryInfo(handle)
    total, used_before = info.total, info.used
    torch.zeros(1, device="cuda")
    torch.cuda.synchronize()
    context = pynvml.nvmlDeviceGetMemoryInfo(handle).used - used_before - torch.cuda.memory_reserved()

    path = local_path("qwen3-8b-fp8")
    model = Qwen3.load(path, dtype=torch.bfloat16)
    weights = torch.cuda.memory_allocated()
    step_tokens = 2048
    cache = model.new_cache(1, step_tokens)
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    ids = torch.randint(0, model.cfg.vocab_size, (1, step_tokens), device="cuda")
    model.forward(ids, torch.arange(step_tokens, device="cuda")[None], cache, last_only=True)
    torch.cuda.synchronize()
    activations = torch.cuda.max_memory_allocated() - base
    outside_allocator = pynvml.nvmlDeviceGetMemoryInfo(handle).used - used_before - torch.cuda.memory_reserved()
    graph_pools_estimate = int(0.25 * gib)

    cfg = json.loads((path / "config.json").read_text())
    kv_bf16 = kv_bytes_per_token(cfg, 2)
    left = total - used_before - outside_allocator - weights - activations - graph_pools_estimate
    budget = {
        "measured": {
            "gpu_total_gib": round(total / gib, 2),
            "desktop_and_other_processes_gib": round(used_before / gib, 2),
            "cuda_context_gib": round(context / gib, 2),
            "outside_torch_allocator_after_prefill_gib": round(outside_allocator / gib, 2),
            "weights_gib": round(weights / gib, 2),
            "weights_gib_by_dtype": {k: round(v / gib, 2) for k, v in safetensors_bytes_by_dtype(path).items()},
            "prefill_step_tokens": step_tokens,
            "prefill_activation_peak_gib": round(activations / gib, 2),
            "kv_bytes_per_token_bf16": kv_bf16,
            "kv_bytes_per_token_fp8": kv_bf16 // 2,
        },
        "estimated_until_m9": {"cuda_graph_pools_gib": round(graph_pools_estimate / gib, 2)},
        "kv_cache_gib": round(left / gib, 2),
        "kv_tokens_bf16": int(left // kv_bf16),
        "kv_tokens_fp8": int(left // (kv_bf16 // 2)),
        "note": "The engine sizes its KV cache from free memory measured at startup, never from this file.",
    }
    out = REPO / "results" / "memory_budget.json"
    out.write_text(json.dumps(budget, indent=2) + "\n")
    print(json.dumps(budget, indent=2))
    return 0


def build(preset: str, jobs: int, host_only: bool) -> int:
    """cmake --preset <preset> into /cache/build (fast disk), then copy the Python-loadable artifacts."""
    bdir = Path(os.environ.get("FORGE_BUILD_ROOT", "/cache/build/cmake")) / preset
    # Set the ops option both ways: CMake caches it, so a --host-only build would otherwise leave the
    # next full build silently skipping the CUDA ops.
    ops = "OFF" if host_only else "ON"
    cfg = ["cmake", "--preset", preset, "-B", str(bdir), "-DFORGE_BUILD_TESTS=ON", f"-DFORGE_BUILD_OPS={ops}"]
    for cmd in (cfg, ["cmake", "--build", str(bdir), "-j", str(jobs)]):
        print("+", " ".join(cmd), flush=True)
        if subprocess.run(cmd, cwd=REPO).returncode != 0:
            return 1
    copied = []
    for pattern in ("core_py/_core*.so", "ops/_ops.so"):
        for f in bdir.glob(pattern):
            shutil.copy2(f, REPO / "forge" / f.name)
            copied.append(f.name)
    print("copied into forge/:", ", ".join(copied) or "nothing")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m forge.dev")
    sub = parser.add_subparsers(dest="task", required=True)
    dl = sub.add_parser("download-models")
    dl.add_argument("names", nargs="*", help="subset of config/models.yaml keys (default: all)")
    sub.add_parser("check-models")
    sub.add_parser("memory-budget")
    b = sub.add_parser("build")
    b.add_argument("--preset", default="dev")
    b.add_argument("--jobs", type=int, default=12)  # leaves the PC responsive
    b.add_argument("--host-only", action="store_true", help="skip the CUDA ops")
    args = parser.parse_args(argv)
    if args.task == "build":
        return build(args.preset, args.jobs, args.host_only)
    if args.task == "download-models":
        return download_models(args.names)
    if args.task == "check-models":
        return check_models()
    if args.task == "memory-budget":
        return memory_budget()
    return 2


if __name__ == "__main__":
    sys.exit(main())
