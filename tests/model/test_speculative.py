"""Speculative decoding end to end: greedy output with speculation must equal greedy output without it,
on the same engine path (C++ host core, CUDA kernels, CUDA graphs). Draft: Qwen3-0.6B BF16. Needs the GPU.

fp32 targets are gated (identical tokens on every prompt). For the FP8 8B target the verify step runs
more rows through the FP8 GEMMs than a plain decode step, so a near-tie can resolve differently; its
result is recorded in results/spec_greedy.json and reported, as with batch invariance (L3).
"""

import importlib
import json

import pytest

pytestmark = pytest.mark.gpu

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU", allow_module_level=True)

Engine = importlib.import_module("forge.reference.engine").Engine  # after the GPU check
SchedulerConfig = importlib.import_module("forge.reference.scheduler").SchedulerConfig
golden = importlib.import_module("tests.model.golden")
l3 = importlib.import_module("tests.model.l3")
refs = importlib.import_module("tests.model.refs")

BLOCK = 16
FULL = {"kv_backend": "cpp", "scheduler_backend": "cpp", "kernels": "cuda", "cuda_graphs": True}
OUT = refs.result_path("spec_greedy.json")  # results/ only with FORGE_WRITE_RESULTS=1
_DRAFT = {}


def draft():
    if "m" not in _DRAFT:
        _DRAFT["m"] = l3.load_forge("qwen3-0.6b", "bf16")
    return _DRAFT["m"]


def generate(model, prompts, spec: bool, max_batch: int, k: int = 4) -> tuple[list[list[int]], dict]:
    total = sum(-(-(len(p) + golden.NEW_TOKENS + k) // BLOCK) for p in prompts)
    kw = {"draft": draft(), "spec_k": k, "spec_max_batch": max_batch} if spec else {}
    engine = Engine(model, total, BLOCK, scheduler=SchedulerConfig(max_batched_tokens=256), clock=lambda: 0,
                    **FULL, **kw)  # fmt: skip
    # Staggered lengths (64 down to 34 tokens) so the batch drains at the end and a small spec_max_batch
    # still sees decode steps it applies to; with equal lengths every request finishes on the same step.
    ids = [engine.add_request(p, golden.NEW_TOKENS - 2 * i, ignore_eos=True) for i, p in enumerate(prompts)]
    engine.run_until_done()
    stats = engine.spec.stats() if spec else {}
    return [engine.request(i).output for i in ids], stats


def compare(target: str, mode: str, max_batch: int) -> dict:
    ref = refs.reference(target, mode)
    model = l3.load_forge(target, mode)
    plain, _ = generate(model, ref.prompt_ids, spec=False, max_batch=max_batch)
    spec, stats = generate(model, ref.prompt_ids, spec=True, max_batch=max_batch)
    flips = [golden.first_divergence(s, p) for s, p in zip(spec, plain, strict=True)]
    del model
    refs.free_gpu()
    return {"target": target, "mode": mode, "draft": "qwen3-0.6b bf16", "spec_max_batch": max_batch,
            "prompts": len(flips), "identical": sum(f is None for f in flips),
            "first_flip_positions": [f for f in flips if f is not None], **stats}  # fmt: skip


def record(r: dict) -> None:
    data = json.loads(OUT.read_text()) if OUT.exists() else {}
    data[f"{r['target']}/{r['mode']}/max_batch={r['spec_max_batch']}"] = r
    OUT.write_text(json.dumps(data, indent=1) + "\n")


@pytest.mark.parametrize("max_batch", [64, 4])  # every decode step speculates / only once the batch drains
def test_fp32_greedy_identical_with_speculation(max_batch):
    r = compare("qwen3-1.7b", "fp32", max_batch)
    record(r)
    assert r["spec_steps"] > 0, r
    assert r["identical"] == r["prompts"], r


def test_fp8_8b_greedy_with_speculation_is_recorded():
    r = compare("qwen3-8b-fp8", "fp8", 64)
    record(r)
    assert r["spec_steps"] > 0 and 0 < r["acceptance_rate"] <= 1, r
