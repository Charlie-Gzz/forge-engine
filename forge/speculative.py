"""Speculative decoding: a small draft model proposes k tokens, the target verifies them in one step.

The draft (Qwen3-0.6B, BF16) runs on Forge's CUDA path with its own paged KV cache of a fixed token budget
(8,192 tokens). Each request keeps a draft state: its blocks and how many of its tokens the
draft has in cache. A round first catches the draft up on tokens it has not seen (the prompt on the first
round, then the one or two tokens emitted since), then runs k - 1 one-token steps; each step's filtered
distribution q is kept for the target's acceptance test (forge.ops spec_verify, see
ops/sampling/speculative.cu).

When the budget is full, the states of requests not in the current step are dropped, least recently used
first; a request that still does not fit is not drafted this step.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from forge.model.qwen3 import Qwen3
from forge.reference.runner import SeqBatchItem


@dataclass
class _DraftSeq:
    blocks: list[int] = field(default_factory=list)
    seen: int = 0  # tokens of the request whose draft KV is in the cache (positions 0 .. seen - 1)
    last_used: int = 0


@dataclass
class Proposal:
    rids: list[int]  # requests that drafted, in order
    tokens: torch.Tensor  # (len(rids), k) int64 on the GPU
    probs: torch.Tensor  # (len(rids) * k, vocab) fp32: q for each drafted position, request-major


class Drafter:
    def __init__(self, model: Qwen3, budget_tokens: int = 8192, block_size: int = 16, cuda_graphs: bool = True):
        from forge.runner_cuda import KernelRunner

        self.block_size = block_size
        num_blocks = budget_tokens // block_size
        self.runner = KernelRunner(model, num_blocks, block_size, cuda_graphs=cuda_graphs, max_model_len=budget_tokens)
        if cuda_graphs:
            self.runner.capture_all_graphs()
        self.ops = self.runner.ops
        self.free = list(range(num_blocks))
        self.seqs: dict[int, _DraftSeq] = {}
        self.clock = 0

    # ---- cache bookkeeping -------------------------------------------------------------------------
    def drop(self, rid: int) -> None:
        state = self.seqs.pop(rid, None)
        if state is not None:
            self.free.extend(state.blocks)

    def keep_only(self, alive: set[int]) -> None:
        """Free the states of requests that finished, were cancelled or are gone."""
        for rid in [r for r in self.seqs if r not in alive]:
            self.drop(rid)

    def _reserve(self, rid: int, tokens: int, protected: set[int]) -> bool:
        state = self.seqs.setdefault(rid, _DraftSeq())
        need = math.ceil(tokens / self.block_size) - len(state.blocks)
        victims = sorted((s.last_used, r) for r, s in self.seqs.items() if r not in protected and r != rid)
        while need > len(self.free) and victims:
            self.drop(victims.pop(0)[1])
        if need > len(self.free):
            return False
        for _ in range(max(0, need)):
            state.blocks.append(self.free.pop())
        return True

    def rollback(self, rid: int, valid: int) -> None:
        """After verification: only the first `valid` positions of the draft cache match the request."""
        state = self.seqs.get(rid)
        if state is not None:
            state.seen = min(state.seen, valid)

    # ---- one round ---------------------------------------------------------------------------------
    @torch.inference_mode()
    def propose(self, contexts: dict[int, list[int]], k: int, sampling: dict[int, tuple]) -> Proposal | None:
        """contexts: request id -> every token up to and including the one being decoded this step.
        sampling: request id -> (temperature, top_k, top_p, seed, offset). Returns None if no request fits."""
        self.clock += 1
        protected = set(contexts)
        rids = []
        for rid, ctx in contexts.items():
            # the draft will hold the context plus d_1 .. d_{k-1}; d_k is never fed back
            if self._reserve(rid, len(ctx) + k - 1, protected):
                rids.append(rid)
                self.seqs[rid].last_used = self.clock
            else:
                self.drop(rid)
        if not rids:
            return None
        dev = self.runner.model.embed.device
        params = [sampling[r] for r in rids]
        temp = torch.tensor([p[0] for p in params], dtype=torch.float32, device=dev)
        top_k = torch.tensor([p[1] for p in params], dtype=torch.int32, device=dev)
        top_p = torch.tensor([p[2] for p in params], dtype=torch.float32, device=dev)
        seeds = torch.tensor([p[3] for p in params], dtype=torch.int64, device=dev)
        offsets = torch.tensor([p[4] for p in params], dtype=torch.int64, device=dev)

        batch = []
        for rid in rids:
            ctx, state = contexts[rid], self.seqs[rid]
            batch.append(SeqBatchItem(ctx[state.seen :], state.seen, list(state.blocks), True))
            state.seen = len(ctx)
        tokens, probs = [], []
        for j in range(k):
            logits = self.runner.execute(batch)
            q = self.ops.filtered_probs(logits, temp, top_k, top_p)
            d = self.ops.sample_probs(q, seeds, offsets + j)
            tokens.append(d)
            probs.append(q)
            if j == k - 1:
                break
            d_list = d.tolist()
            batch = []
            for rid, tok in zip(rids, d_list, strict=True):
                state = self.seqs[rid]
                batch.append(SeqBatchItem([tok], state.seen, list(state.blocks), True))
                state.seen += 1
        return Proposal(rids, torch.stack(tokens, dim=1), torch.stack(probs, dim=1).reshape(len(rids) * k, -1))


class SpecDecoder:
    """Runs a decode step with speculation: draft, verify in one target step, accept on the GPU, then feed
    the accepted tokens to the unchanged scheduler one at a time (docs/METHOD.md, section 5)."""

    def __init__(self, engine, drafter: Drafter, k: int = 4, max_batch: int = 8):
        self.engine = engine
        self.drafter = drafter
        self.k = k
        self.max_batch = max_batch
        self.proposed = 0  # drafted tokens sent to verification
        self.accepted = 0  # of those, accepted
        self.steps = 0  # steps run with speculation
        self.emitted = 0  # tokens emitted by those steps

    def applies(self, plan) -> bool:
        """Only small, pure decode steps: one token per item, each sampling. Larger batches run plainly."""
        return 0 < len(plan.items) <= self.max_batch and all(i.num_tokens == 1 and i.sample for i in plan.items)

    @torch.inference_mode()
    def step(self, plan) -> list:
        from forge.reference.engine import TokenOutput
        from forge.reference.scheduler import Status, StepItem, StepPlan

        eng = self.engine
        reqs = eng.scheduler.requests
        self.drafter.keep_only({r.id for r in eng.scheduler.running})
        contexts, sampling, room = {}, {}, {}
        for it in plan.items:
            rid, pos = it.request_id, it.start  # pos: position of the token decoded this step
            req = reqs[rid]
            n = min(self.k, req.max_tokens - len(req.output) - 1)  # never draft past max_tokens
            if n <= 0 or not eng.kv.allocate(rid, pos + 1 + n):
                continue
            p = eng.params[rid]
            contexts[rid] = req.all_tokens()[: pos + 1]
            sampling[rid] = (p.temperature, p.top_k, p.top_p, p.seed if p.seed is not None else rid, len(req.output))
            room[rid] = n
        prop = self.drafter.propose(contexts, self.k, sampling) if contexts else None
        drafted = dict(zip(prop.rids, prop.tokens.tolist(), strict=True)) if prop is not None else {}
        prop_row = {rid: i for i, rid in enumerate(prop.rids)} if prop is not None else {}

        batch, ns, q_rows = [], [], []
        for it in plan.items:
            rid, pos = it.request_id, it.start
            d = drafted.get(rid, [])[: room.get(rid, 0)]
            batch.append(SeqBatchItem(reqs[rid].all_tokens()[pos : pos + 1] + d, pos, list(eng.kv.table(rid)), True))
            ns.append(len(d))
            q_rows.extend(prop_row[rid] * self.k + j for j in range(len(d)))
        logits = eng.runner.execute(batch, all_logits=True)

        dev = logits.device
        vocab = logits.shape[1]
        rids = [it.request_id for it in plan.items]
        ps = [eng.params[r] for r in rids]
        kmax = max(ns)
        draft_tokens = torch.zeros(len(rids), max(kmax, 1), dtype=torch.int64)
        for i, it in enumerate(plan.items):
            for j, tok in enumerate(drafted.get(it.request_id, [])[: ns[i]]):
                draft_tokens[i, j] = tok
        if q_rows:
            q = prop.probs[torch.tensor(q_rows, device=dev)]
        else:
            q = torch.zeros(0, vocab, device=dev)
        cu = [0]
        for n in ns:
            cu.append(cu[-1] + n + 1)
        tokens, n_acc = self.drafter.ops.spec_verify(
            logits.contiguous(),
            q.contiguous(),
            draft_tokens.to(dev),
            torch.tensor(cu, dtype=torch.int32, device=dev),
            torch.tensor([p.temperature for p in ps], dtype=torch.float32, device=dev),
            torch.tensor([p.top_k for p in ps], dtype=torch.int32, device=dev),
            torch.tensor([p.top_p for p in ps], dtype=torch.float32, device=dev),
            torch.tensor([p.seed if p.seed is not None else r for p, r in zip(ps, rids, strict=True)], device=dev),
            torch.tensor([len(reqs[r].output) for r in rids], device=dev),
        )
        tokens, n_acc = tokens.tolist(), n_acc.tolist()

        self.steps += 1
        outputs = []
        for i, it in enumerate(plan.items):
            rid, pos = it.request_id, it.start
            self.proposed += ns[i]
            self.accepted += n_acc[i]
            self.drafter.rollback(rid, pos + n_acc[i] + 1)  # draft KV holds t_0, d_1 .. d_{n_acc}
            for j, tok in enumerate(tokens[i][: n_acc[i] + 1]):
                if reqs[rid].status != Status.RUNNING:
                    break  # cancelled while the step ran, or finished on an earlier token
                finished = eng.scheduler.update(StepPlan([StepItem(rid, pos + j, 1, True)], [], []), {rid: tok})
                done = bool(finished)
                outputs.append(TokenOutput(rid, tok, done, reqs[rid].finish_reason if done else None))
                self.emitted += 1
                if done:
                    eng.params.pop(rid, None)
                    eng.generators.pop(rid, None)
                    self.drafter.drop(rid)
        return outputs

    def stats(self) -> dict:
        return {
            "spec_steps": self.steps,
            "proposed": self.proposed,
            "accepted": self.accepted,
            "acceptance_rate": round(self.accepted / self.proposed, 4) if self.proposed else None,
            "tokens_per_spec_step": round(self.emitted / self.steps, 3) if self.steps else None,
        }
