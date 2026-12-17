"""L3 golden tests: Forge's model vs transformers. Needs the GPU and the models."""

import importlib

import pytest

pytestmark = pytest.mark.gpu

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU", allow_module_level=True)

ChatTokenizer = importlib.import_module("forge.model.tokenizer").ChatTokenizer  # after the GPU check
golden = importlib.import_module("tests.model.golden")
l3 = importlib.import_module("tests.model.l3")
refs = importlib.import_module("tests.model.refs")

CACHE: dict = {}


def run(model_key: str, mode: str, fp8_mode: str = "scaled_mm") -> dict:
    key = (model_key, mode, fp8_mode)
    if key not in CACHE:
        CACHE[key] = l3.evaluate(model_key, mode, fp8_mode)
    return CACHE[key]


@pytest.mark.parametrize("model_key", ["qwen3-0.6b", "qwen3-8b-fp8"])
def test_chat_template_and_ids_match_transformers(model_key):
    path = refs.model_dir(model_key)
    ours = ChatTokenizer(path)
    expected = refs.hf_prompt_ids(path)
    got = [ours.encode_chat([{"role": "user", "content": p}]) for p in golden.prompts()]
    assert got == expected


@pytest.mark.parametrize("model_key", ["qwen3-0.6b", "qwen3-1.7b"])
def test_fp32_greedy_identical(model_key):
    r = run(model_key, "fp32")
    assert r["greedy"]["identical"] == r["greedy"]["prompts"], r["greedy"]


@pytest.mark.parametrize("model_key", ["qwen3-0.6b", "qwen3-1.7b"])
def test_bf16_within_thresholds(model_key):
    r = run(model_key, "bf16")
    assert l3.passes(r["vs_reference"], "bf16"), r["vs_reference"]


@pytest.mark.parametrize("fp8_mode", ["scaled_mm", "reference"])
def test_fp8_within_thresholds(fp8_mode):
    r = run("qwen3-8b-fp8", "fp8", fp8_mode)
    assert l3.passes(r["vs_reference"], "fp8"), r["vs_reference"]


@pytest.mark.parametrize(("model_key", "mode"), [("qwen3-1.7b", "bf16"), ("qwen3-8b-fp8", "fp8")])
def test_batch_invariance(model_key, mode):
    r = run(model_key, mode)
    assert l3.passes(r["batch_invariance"], mode), r["batch_invariance"]
