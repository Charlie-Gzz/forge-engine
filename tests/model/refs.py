"""Build or load cached transformers reference sets for L3. Prompt ids come from transformers' tokenizer."""

from __future__ import annotations

import gc
import json
import os
import tempfile
from pathlib import Path

import torch

from tests.model import golden, hf_reference

REPO = Path(__file__).resolve().parents[2]
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def result_path(name: str) -> Path:
    """Where a GPU test records its result: results/<name> only with FORGE_WRITE_RESULTS=1 (a deliberate
    recording run), else a temporary folder, so a plain test run leaves the working tree clean."""
    if os.environ.get("FORGE_WRITE_RESULTS") == "1":
        return REPO / "results" / name
    tmp = Path(tempfile.gettempdir()) / "forge-test-results"
    tmp.mkdir(exist_ok=True)
    return tmp / name


def model_dir(model_key: str) -> Path:
    from forge.dev import local_path

    return local_path(model_key)


def revision(model_key: str) -> str:
    return json.loads((REPO / "results" / "models.json").read_text())[model_key]["revision"]


def hf_prompt_ids(path: Path) -> list[list[int]]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(path))
    out = []
    for p in golden.prompts():
        ids = tok.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=True, add_generation_prompt=True, enable_thinking=False
        )
        out.append(list(ids["input_ids"] if hasattr(ids, "keys") else ids))
    return out


def load_hf(model_key: str, mode: str):
    path = model_dir(model_key)
    if mode == "fp8":
        return hf_reference.fp8_model(path)
    if model_key == "qwen3-8b":
        # 15.3 GiB of BF16 weights do not fit next to the desktop on 16 GB: offload part to CPU.
        return hf_reference.dense_model(path, DTYPES[mode], device_map="auto", max_memory={0: "11GiB", "cpu": "26GiB"})
    return hf_reference.dense_model(path, DTYPES[mode])


def reference(model_key: str, mode: str, model=None) -> golden.RefSet:
    """Cached reference set; built with transformers (loading `model` if not given) on a cache miss."""
    path = golden.ref_path(model_key, revision(model_key), mode)
    ref = golden.load_refset(path)
    if ref is not None:
        return ref
    own = model is None
    model = model or load_hf(model_key, mode)
    ref = golden.build_refset(
        hf_reference.logits_fn(model),
        hf_reference.greedy_fn(model, golden.NEW_TOKENS),
        hf_prompt_ids(model_dir(model_key)),
        device="cuda",
    )
    golden.save_refset(ref, path)
    if own:
        del model
        free_gpu()
    return ref


def free_gpu() -> None:
    gc.collect()
    torch.cuda.empty_cache()
