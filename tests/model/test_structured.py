"""Structured output on the real model: the frozen schema suite (tests/model/schema_suite.py) on
Qwen3-8B FP8, full C++/CUDA path. Every output is checked by tests/model/json_check.py; results, with
every failure and every truncation listed, go to results/structured_output.json when FORGE_WRITE_RESULTS=1
(a temporary folder otherwise). Needs the GPU.
"""

import json
import time

import pytest
import torch

from forge import core
from forge.grammar import Constraints, grammar_vocab
from forge.model.tokenizer import ChatTokenizer
from forge.reference.engine import Engine, auto_num_blocks
from forge.reference.sampling import SamplingParams
from tests.model import l3, refs
from tests.model.json_check import check_text
from tests.model.schema_suite import CASES, JSON_OBJECT_PROMPTS, MAX_TOKENS, SAMPLED

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")]

if not getattr(core.load(), "HAS_GRAMMAR", False):
    pytest.skip("forge._core without grammar", allow_module_level=True)

MODEL = "qwen3-8b-fp8"
OUT = refs.result_path("structured_output.json")  # results/ only with FORGE_WRITE_RESULTS=1
FULL = {"kv_backend": "cpp", "scheduler_backend": "cpp", "kernels": "cuda", "cuda_graphs": True}


def test_schema_suite():
    model = l3.load_forge(MODEL, "fp8")
    tok_dir = refs.model_dir(MODEL)
    tok = ChatTokenizer(tok_dir)
    vocab, stop = grammar_vocab(tok_dir)
    constraints = Constraints(vocab, model.cfg.vocab_size, stop)
    engine = Engine(model, auto_num_blocks(model, 16), 16, constraints=constraints, **FULL)
    jobs = []  # (case, schema or None, prompt, sampling)
    for name, schema, prompt in CASES:
        jobs.append((name, schema, prompt, SamplingParams()))
        jobs += [(name, schema, prompt, SamplingParams(t, 0, p, seed)) for t, p, seed in SAMPLED]
    for i, prompt in enumerate(JSON_OBJECT_PROMPTS):
        jobs.append((f"json_object_{i}", None, prompt, SamplingParams()))
        jobs += [(f"json_object_{i}", None, prompt, SamplingParams(t, 0, p, seed)) for t, p, seed in SAMPLED]
    ids = {}
    t0 = time.perf_counter()
    for j, (_, schema, prompt, sp) in enumerate(jobs):
        grammar = ("json_schema", json.dumps(schema)) if schema is not None else ("json_object", "")
        ids[j] = engine.add_request(tok.encode_chat([{"role": "user", "content": prompt}]), MAX_TOKENS, sp,
                                    stop_ids=frozenset(tok.stop_ids), grammar=grammar)  # fmt: skip
    engine.run_until_done()
    wall = time.perf_counter() - t0
    rows = []
    for j, (name, schema, _, sp) in enumerate(jobs):
        req = engine.request(ids[j])
        text = tok.decode(req.output)
        truncated = req.finish_reason == "length"
        problems = [] if truncated else check_text(text, schema)
        rows.append({"case": name, "temperature": sp.temperature, "seed": sp.seed, "finish": req.finish_reason,
                     "tokens": len(req.output), "valid": not truncated and not problems, "truncated": truncated,
                     "problems": problems, "text": text})  # fmt: skip
    result = {
        "model": MODEL,
        "outputs": len(rows),
        "valid": sum(r["valid"] for r in rows),
        "truncated": sum(r["truncated"] for r in rows),
        "invalid": sum(not r["valid"] and not r["truncated"] for r in rows),
        "grammar_rejects": engine.grammar_rejects,
        "mask_fill_s": round(constraints.fill_s, 3),
        "wall_s": round(wall, 2),
        "rows": rows,
    }
    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    assert result["invalid"] == 0, [r for r in rows if not r["valid"] and not r["truncated"]]
    assert engine.grammar_rejects == 0
