"""L4 stress on Qwen3-0.6B BF16 (GPU, local only). Each request's logits are compared with its solo run
(the contiguous reference model, batch 1, teacher-forced on the same tokens) against the frozen BF16 L3
thresholds; the invariants of tests/stress/l4.py must hold exactly."""

import os

import pytest
import torch

from tests.model import l3
from tests.stress import l4

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")]

REQUESTS = int(os.environ.get("FORGE_L4_GPU_REQUESTS", "1000"))
SPECIAL_START = 151643  # ids from here up are special tokens; prompts use ordinary ids only
IM_END = 151645


def workload(seed: int, requests: int) -> l4.Workload:
    # 96 blocks of 16 = 1,536 tokens of KV for up to 32 sequences: constant memory pressure.
    return l4.Workload(
        seed=seed, requests=requests, vocab=SPECIAL_START, num_blocks=96, block_size=16, max_prompt=200,
        max_new=48, stop_id=IM_END, max_batched_tokens=256, max_seqs=32, aging_ms=500, arrivals_per_step=0.5,
        batch_lane_frac=0.5,
    )  # fmt: skip


class SoloComparison:
    """Accumulates top-1 agreement and KL(solo || stress) over every generated position."""

    def __init__(self, model):
        self.model = model
        self.agree = 0
        self.positions = 0
        self.kls: list[torch.Tensor] = []
        self.gaps: list[torch.Tensor] = []  # solo top-1 minus top-2 logit where the two disagree
        self.all_gaps: list[torch.Tensor] = []

    @torch.inference_mode()
    def __call__(self, rid: int, spec: l4.Spec, output: list[int], rows: list[torch.Tensor]) -> None:
        assert len(rows) == len(output), f"request {rid}: {len(rows)} logits rows for {len(output)} tokens"
        if not output:
            return
        seq = spec.prompt + output[:-1]
        p = len(spec.prompt)
        dev = self.model.embed.device
        index = torch.arange(p - 1, len(seq), device=dev)
        solo = self.model.forward(
            torch.tensor([seq], device=dev), torch.arange(len(seq), device=dev)[None], logits_index=index
        )[0].float()
        stress = torch.stack(rows).to(dev)
        solo_lp, stress_lp = torch.log_softmax(solo, -1), torch.log_softmax(stress, -1)
        self.kls.append((solo_lp.exp() * (solo_lp - stress_lp)).sum(-1).cpu())
        same = solo.argmax(-1) == stress.argmax(-1)
        top2 = solo.topk(2, dim=-1).values
        gap = (top2[:, 0] - top2[:, 1]).cpu()
        self.gaps.append(gap[~same.cpu()])
        self.all_gaps.append(gap)
        self.agree += int(same.sum())
        self.positions += len(output)

    def metrics(self) -> dict:
        kl, gaps = torch.cat(self.kls), torch.cat(self.gaps)
        return {
            "positions": self.positions,
            "top1_disagree_pct": round(100 * (1 - self.agree / self.positions), 4),
            "mean_kl": float(kl.mean()),
            "p99_kl": float(kl.quantile(0.99)),
            "max_kl": float(kl.max()),
            "disagree_top2_gap_median": float(gaps.median()) if gaps.numel() else None,
            "disagree_top2_gap_max": float(gaps.max()) if gaps.numel() else None,
            "all_top2_gap_median": float(torch.cat(self.all_gaps).median()),
        }


@pytest.fixture(scope="module")
def result():
    torch.backends.cuda.matmul.allow_tf32 = False
    model = l3.load_forge("qwen3-0.6b", "bf16")
    w = workload(seed=3, requests=REQUESTS)
    compare = SoloComparison(model)
    r = l4.run(model, w, on_done=compare)
    yield w, r, compare.metrics()
    del model


def test_runs_clean(result):
    w, r, _ = result
    l4.check_clean(w, r)


def test_workload_exercises_every_path(result):
    _, r, _ = result
    s, n = r.stats, REQUESTS
    assert s["preempt_memory"] >= n // 50, s
    assert s["preempt_lane"] >= n // 100, s
    assert s["prefill_chunks"] >= n // 20, s
    assert s["admits_with_prefix_hit"] >= n // 20, s
    assert s["cancelled_mid_stream"] >= n // 100, s


def test_outputs_match_solo_runs(result):
    _, _, m = result
    assert l3.passes(m, "bf16"), m
