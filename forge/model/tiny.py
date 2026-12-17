"""A tiny randomly initialized Qwen3-shaped model and a matching byte-level tokenizer.

Used by CPU tests and CI, and by `forge serve --model tiny` for smoke runs without downloads. The
weights are random, so the text it writes is noise; the point is that every code path runs.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from forge.model.qwen3 import Qwen3
from forge.model.weights import Qwen3Config

VOCAB = 97  # small vocabulary for engine tests that work on token ids only
SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
TOKENIZER_VOCAB = 256 + len(SPECIALS)  # 256 byte tokens, then the specials
CHAT_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def tiny_config(layers: int = 2, vocab: int = VOCAB) -> Qwen3Config:
    return Qwen3Config(
        vocab_size=vocab, hidden_size=64, intermediate_size=128, num_layers=layers, num_heads=4, num_kv_heads=2,
        head_dim=16, rms_norm_eps=1e-6, rope_theta=10000.0, tie_word_embeddings=False, fp8=False,
    )  # fmt: skip


def tiny_tensors(cfg: Qwen3Config, seed: int = 0) -> dict[str, torch.Tensor]:
    """Random weights with the checkpoint's tensor names. Scaled so logits are spread (few near-ties)."""
    g = torch.Generator().manual_seed(seed)

    def rand(*shape, scale=0.08):
        return torch.randn(*shape, generator=g) * scale

    t = {
        "model.embed_tokens.weight": rand(cfg.vocab_size, cfg.hidden_size, scale=1.0),
        "model.norm.weight": 1 + rand(cfg.hidden_size, scale=0.2),
        "lm_head.weight": rand(cfg.vocab_size, cfg.hidden_size, scale=0.5),
    }
    q, kv = cfg.num_heads * cfg.head_dim, cfg.num_kv_heads * cfg.head_dim
    for i in range(cfg.num_layers):
        p = f"model.layers.{i}"
        t[f"{p}.input_layernorm.weight"] = 1 + rand(cfg.hidden_size, scale=0.2)
        t[f"{p}.post_attention_layernorm.weight"] = 1 + rand(cfg.hidden_size, scale=0.2)
        t[f"{p}.self_attn.q_norm.weight"] = 1 + rand(cfg.head_dim, scale=0.2)
        t[f"{p}.self_attn.k_norm.weight"] = 1 + rand(cfg.head_dim, scale=0.2)
        t[f"{p}.self_attn.q_proj.weight"] = rand(q, cfg.hidden_size)
        t[f"{p}.self_attn.k_proj.weight"] = rand(kv, cfg.hidden_size)
        t[f"{p}.self_attn.v_proj.weight"] = rand(kv, cfg.hidden_size)
        t[f"{p}.self_attn.o_proj.weight"] = rand(cfg.hidden_size, q)
        t[f"{p}.mlp.gate_proj.weight"] = rand(cfg.intermediate_size, cfg.hidden_size)
        t[f"{p}.mlp.up_proj.weight"] = rand(cfg.intermediate_size, cfg.hidden_size)
        t[f"{p}.mlp.down_proj.weight"] = rand(cfg.hidden_size, cfg.intermediate_size)
    return t


def tiny_model(seed: int = 0, layers: int = 2, vocab: int = VOCAB, device: str = "cpu") -> Qwen3:
    cfg = tiny_config(layers, vocab)
    tensors = {k: v.to(device) for k, v in tiny_tensors(cfg, seed).items()}
    return Qwen3(cfg, tensors, torch.float32, fp8_mode="reference")


def write_tiny_tokenizer(directory: Path) -> Path:
    """Byte-level BPE with no merges (one token per byte) plus Qwen-style specials and chat template."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from tokenizers.pre_tokenizers import ByteLevel

    directory.mkdir(parents=True, exist_ok=True)
    alphabet = ByteLevel.alphabet()
    vocab = {ch: i for i, ch in enumerate(sorted(alphabet))}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens(SPECIALS)
    assert tok.get_vocab_size() == TOKENIZER_VOCAB
    tok.save(str(directory / "tokenizer.json"))
    (directory / "tokenizer_config.json").write_text(json.dumps({"chat_template": CHAT_TEMPLATE}))
    eos = [tok.token_to_id("<|im_end|>"), tok.token_to_id("<|endoftext|>")]
    (directory / "generation_config.json").write_text(json.dumps({"eos_token_id": eos}))
    return directory
