"""Python reference engine: scheduler + KV cache manager + paged runner + sampler, one step at a time.

engine = Engine.from_model(model, num_blocks=2048)
rid = engine.add_request(prompt_ids, max_tokens=64)
while engine.has_work():
    for out in engine.step():
        ...
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass

import torch

from forge.model.qwen3 import Qwen3
from forge.obs.energy import step_items
from forge.obs.events import GlassBox
from forge.obs.explain import explain, load_thresholds
from forge.obs.kv_record import KvLog
from forge.reference.decisions import DecisionLog
from forge.reference.kv import KVCacheManager
from forge.reference.runner import PagedKVStore, ReferenceRunner, SeqBatchItem
from forge.reference.sampling import SamplingParams, make_generator, sample_one
from forge.reference.scheduler import Lane, Request, Scheduler, SchedulerConfig, Status, StepPlan

GREEDY = SamplingParams()
DEFAULT_SCHEDULER = SchedulerConfig()
# Host core backends for the KV cache manager and the scheduler. The C++ scheduler needs the
# C++ KV manager; any C++ part logs through the C++ DecisionLog.
BACKENDS = ("python", "cpp")
# Model runner: the PyTorch reference, or Forge's CUDA kernels with sampling on the GPU.
KERNELS = ("reference", "cuda")


@dataclass(frozen=True)
class TokenOutput:
    request_id: int
    token: int
    finished: bool
    finish_reason: str | None


class RequestRejected(ValueError):
    """The request can never run (too long for the context limit or for the whole KV cache)."""


def monotonic_ms() -> int:
    return time.monotonic_ns() // 1_000_000


def auto_num_blocks(model: Qwen3, block_size: int, reserve_gib: float = 1.0) -> int:
    """Blocks that fit in free GPU memory now, keeping `reserve_gib` for activations and workspaces."""
    free, _ = torch.cuda.mem_get_info()
    usable = free - int(reserve_gib * 2**30)
    return max(0, usable // PagedKVStore.bytes_per_block(model, block_size))


class Engine:
    def __init__(
        self,
        model: Qwen3,
        num_blocks: int,
        block_size: int = 16,
        scheduler: SchedulerConfig = DEFAULT_SCHEDULER,
        prefix_cache: bool = True,
        max_model_len: int = 8192,
        clock: Callable[[], int] = monotonic_ms,
        log: DecisionLog | None = None,
        kv_backend: str = "python",
        scheduler_backend: str = "python",
        kernels: str = "reference",
        cuda_graphs: bool = False,
        fp8_gemm: bool = True,
        prefill_kernel: bool = True,
        cutlass_gemm: bool = True,
        glass_box: bool = True,
        draft: Qwen3 | None = None,
        spec_k: int = 4,
        spec_max_batch: int = 8,
        draft_kv_tokens: int = 8192,
        steps_log: str | None = None,
        constraints=None,
        kv_log: str | None = None,
    ):
        if kv_backend not in BACKENDS or scheduler_backend not in BACKENDS:
            raise ValueError(f"backends must be in {BACKENDS}: got kv={kv_backend!r}, scheduler={scheduler_backend!r}")
        if scheduler_backend == "cpp" and kv_backend != "cpp":
            raise ValueError("the C++ scheduler needs the C++ KV cache manager (kv_backend='cpp')")
        self.kv_backend, self.scheduler_backend = kv_backend, scheduler_backend
        if kv_backend == "python":
            self.log = log or DecisionLog(enabled=False)
            self.kv = KVCacheManager(num_blocks, block_size, prefix_cache, self.log)
            self.scheduler = Scheduler(self.kv, scheduler, self.log)
        else:
            from forge import core

            _core = core.load()
            self.log = log if log is not None else _core.DecisionLog(enabled=False)  # must be the C++ log
            self.kv = _core.KVCacheManager(num_blocks, block_size, prefix_cache, self.log)
            if scheduler_backend == "cpp":
                from forge.cpp_backend import CppScheduler

                self.scheduler = CppScheduler(self.kv, scheduler, self.log)
            else:
                self.scheduler = Scheduler(self.kv, scheduler, self.log)
        if kernels not in KERNELS:
            raise ValueError(f"kernels must be one of {KERNELS}, not {kernels!r}")
        self.kernels = kernels
        if kernels == "cuda":
            from forge.runner_cuda import KernelRunner

            self.runner = KernelRunner(
                model,
                num_blocks,
                block_size,
                fp8_gemm=fp8_gemm,
                cutlass_gemm=cutlass_gemm,
                prefill_kernel=prefill_kernel,
                cuda_graphs=cuda_graphs,
                max_model_len=max_model_len,
            )
        else:
            self.runner = ReferenceRunner(model, num_blocks, block_size)
        self.constraints = constraints  # forge.grammar.Constraints, or None: no structured output
        self.grammar_rejects = 0  # sampled tokens a matcher refused (should stay 0: the mask allowed them)
        self.spec = None  # speculative decoding: a draft model proposes, the target verifies
        if draft is not None:
            if kernels != "cuda":
                raise ValueError("speculative decoding needs kernels='cuda'")
            from forge.speculative import Drafter, SpecDecoder

            drafter = Drafter(draft, draft_kv_tokens, block_size, cuda_graphs=cuda_graphs)
            self.spec = SpecDecoder(self, drafter, k=spec_k, max_batch=spec_max_batch)
        self.max_model_len = max_model_len
        self.clock = clock
        # Step spans need finer than milliseconds; with a test clock they use its milliseconds.
        self.clock_us = (lambda: time.monotonic_ns() // 1000) if clock is monotonic_ms else (lambda: clock() * 1000)
        self.box = GlassBox() if glass_box else None
        # Energy meter: one JSON line per step, wall-clock times, line-buffered so a crash keeps it.
        self.steps_log = open(steps_log, "a", buffering=1, encoding="utf-8") if steps_log else None
        self._wall_offset = time.time() - time.monotonic()
        # Replay site: the block tables after each step, as change rows on the glass-box clock.
        self.kv_log = KvLog(kv_log) if kv_log else None
        self.box_thresholds = load_thresholds() if glass_box else {}
        self.params: dict[int, SamplingParams] = {}
        self.generators: dict[int, torch.Generator | None] = {}
        self.next_id = 0
        # Optional hook: called with (request_id, fp32 logits) for every sampled token (stress tests).
        self.logits_observer: Callable[[int, torch.Tensor], None] | None = None

    @classmethod
    def from_model(cls, model: Qwen3, num_blocks: int | None = None, block_size: int = 16, **kwargs) -> Engine:
        n = num_blocks if num_blocks is not None else auto_num_blocks(model, block_size)
        return cls(model, n, block_size, **kwargs)

    # ---- requests ------------------------------------------------------------------------------
    def add_request(
        self,
        prompt: list[int],
        max_tokens: int,
        sampling: SamplingParams = GREEDY,
        lane: Lane = Lane.INTERACTIVE,
        stop_ids: frozenset[int] = frozenset(),
        ignore_eos: bool = False,
        request_id: int | None = None,
        grammar: tuple[str, str] | None = None,
    ) -> int:
        """grammar: (kind, spec) for structured output, kind "json_schema" (spec = the schema as JSON) or
        "json_object"."""
        total = len(prompt) + max_tokens
        if not prompt:
            raise RequestRejected("empty prompt")
        if grammar is not None and self.constraints is None:
            raise RequestRejected("structured output is not available (built without the grammar engine)")
        if grammar is not None and ignore_eos:
            raise RequestRejected("structured output needs the stop token: ignore_eos must be false")
        if total > self.max_model_len:
            raise RequestRejected(
                f"prompt ({len(prompt)}) + max_tokens ({max_tokens}) > max context {self.max_model_len}"
            )
        if total > self.kv.num_blocks * self.kv.block_size:
            raise RequestRejected(
                f"request needs {total} tokens of KV cache; the cache holds {self.kv.num_blocks * self.kv.block_size}"
            )
        rid = request_id if request_id is not None else self.next_id
        if grammar is not None:
            try:
                self.constraints.add(rid, *grammar)
            except ValueError as e:
                raise RequestRejected(f"invalid response_format: {e}") from e
        self.next_id = max(self.next_id, rid + 1)
        req = Request(rid, list(prompt), max_tokens, lane, self.clock(), frozenset(stop_ids), ignore_eos)
        self.scheduler.add(req)
        self.params[rid] = sampling
        self.generators[rid] = make_generator(sampling, rid, self.runner.model.embed.device)
        return rid

    def abort(self, request_id: int) -> None:
        self.scheduler.cancel(request_id)
        self.params.pop(request_id, None)
        self.generators.pop(request_id, None)
        if self.constraints is not None:
            self.constraints.remove(request_id)

    def has_work(self) -> bool:
        return self.scheduler.has_work()

    def request(self, request_id: int) -> Request:
        return self.scheduler.requests[request_id]

    # ---- one step ------------------------------------------------------------------------------
    def step(self) -> list[TokenOutput]:
        start_us = self.clock_us()
        plan = self.scheduler.schedule(self.clock())
        if not plan.items:
            self._observe(plan, start_us, set())
            return []
        constrained = self.constraints is not None and self.constraints.active(it.request_id for it in plan.items)
        if self.spec is not None and not constrained and self.spec.applies(plan):
            outputs = self.spec.step(plan)
            self._observe(plan, start_us, {o.request_id for o in outputs if o.finished})
            return outputs
        reqs = self.scheduler.requests
        batch = [
            SeqBatchItem(
                tokens=reqs[it.request_id].all_tokens()[it.start : it.start + it.num_tokens],
                start=it.start,
                table=list(self.kv.table(it.request_id)),
                want_logits=it.sample,
            )
            for it in plan.items
        ]
        logits = self.runner.execute(batch)
        rids = [it.request_id for it in plan.items if it.sample]
        if self.logits_observer is not None:
            for row, rid in enumerate(rids):
                self.logits_observer(rid, logits[row])
        if constrained:
            logits = logits.float().contiguous()
            self.constraints.apply(logits, rids)
        if self.kernels == "cuda":
            sampled = dict(zip(rids, self._sample_gpu(logits, rids), strict=True))
        else:
            sampled = {
                rid: sample_one(logits[row], self.params[rid], self.generators[rid]) for row, rid in enumerate(rids)
            }
        if constrained:
            for rid, tok in sampled.items():
                if rid in self.constraints and not self.constraints.accept(rid, tok):
                    self.grammar_rejects += 1
        finished = {r.id for r in self.scheduler.update(plan, sampled)}
        self._observe(plan, start_us, finished)
        outputs = []
        for rid, tok in sampled.items():
            req = reqs[rid]
            outputs.append(TokenOutput(rid, tok, rid in finished, req.finish_reason if rid in finished else None))
            if rid in finished:
                self.params.pop(rid, None)
                self.generators.pop(rid, None)
                if self.constraints is not None:
                    self.constraints.remove(rid)
        return outputs

    # ---- glass box -------------------------------------------------------------------------
    def _observe(self, plan: StepPlan, start_us: int, finished: set[int]) -> None:
        """Drain the scheduler's events and record the step's span; feed finished requests' decode
        speeds to the running median."""
        if self.steps_log is not None and plan.items:
            self._log_step(plan, start_us)
        if self.kv_log is not None:
            tables = {r.id: list(self.kv.table(r.id)) for r in self.scheduler.running}
            self.kv_log.observe(self.scheduler.step_index, self.clock_us(), tables, self.kv.num_free())
        if self.box is None:
            return
        self.box.add_events(self.scheduler.drain_events())
        self.box.add_span(self.scheduler.step_index, start_us, self.clock_us(), plan.num_tokens, len(plan.items))
        for rid in finished:
            tl = self.box.timelines.get(rid)
            if tl is not None:
                self.box.note_finished(self.box.summary(tl), self.box_thresholds["median_min_output_tokens"])

    def _log_step(self, plan: StepPlan, start_us: int) -> None:
        reqs = self.scheduler.requests
        prompt_len = {it.request_id: len(reqs[it.request_id].prompt) for it in plan.items}
        row = {
            "step": self.scheduler.step_index,
            "t0": round(start_us / 1e6 + self._wall_offset, 6),
            "t1": round(time.time(), 6),
            "items": step_items(plan.items, prompt_len),
        }
        self.steps_log.write(json.dumps(row, separators=(",", ":")) + "\n")

    def explain(self, request_id: int, ended_by_stop_string: bool = False) -> dict | None:
        """The request's timeline numbers and its plain-language explanation (None if not kept). The
        typical decode speed is the median of requests that finished in the last `median_window_s`,
        this one included. Call it from the thread that runs `step()`: the event ring has one consumer.
        `ended_by_stop_string`: the API cancelled it on a stop string, which is a normal finish."""
        if self.box is None:
            return None
        self.box.add_events(self.scheduler.drain_events())  # events since the last step (a cancel)
        tl = self.box.timelines.get(request_id)
        if tl is None:
            return None
        th = self.box_thresholds
        s = self.box.summary(tl)
        if ended_by_stop_string and s["finish_reason"] == "cancelled":
            s["finish_reason"] = "stop"
        median = self.box.median_decode(self.clock_us(), th["median_window_s"])
        return {"summary": s, "typical_decode_tok_s": median, "explanation": explain(s, median, th)}

    def _sample_gpu(self, logits: torch.Tensor, rids: list[int]) -> list[int]:
        """One kernel launch for the whole step. Seed: the request's seed (or its id), offset: tokens it
        has sampled so far, so each draw depends only on the request, not on the batch."""
        if not rids:
            return []
        dev = logits.device
        ps = [self.params[r] for r in rids]
        t = torch.tensor([p.temperature for p in ps], dtype=torch.float32, device=dev)
        k = torch.tensor([p.top_k for p in ps], dtype=torch.int32, device=dev)
        p_ = torch.tensor([p.top_p for p in ps], dtype=torch.float32, device=dev)
        seeds = torch.tensor([p.seed if p.seed is not None else r for p, r in zip(ps, rids, strict=True)], device=dev)
        offsets = torch.tensor([len(self.scheduler.requests[r].output) for r in rids], device=dev)
        return self.runner.ops.sample(logits.contiguous(), t, k, p_, seeds, offsets).tolist()

    def run_until_done(self, max_steps: int = 1_000_000) -> None:
        for _ in range(max_steps):
            if not self.has_work():
                return
            self.step()
        raise RuntimeError("engine did not finish within max_steps")

    def finished_requests(self) -> list[Request]:
        return [r for r in self.scheduler.requests.values() if r.status in (Status.FINISHED, Status.CANCELLED)]
