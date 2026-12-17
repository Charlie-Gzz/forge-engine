# The model

[Guide index](README.md)

## What Forge runs
Qwen3 dense models: Qwen3-8B for the results (FP8 weights, the `RedHatAI/Qwen3-8B-FP8-dynamic` checkpoint),
Qwen3-1.7B and 0.6B for development, tests and speculative drafting. All Apache-2.0.

One layer of Qwen3, as Forge computes it:

```mermaid
flowchart TD
  H["h: hidden state (tokens x 4096)"] --> N1["RMSNorm"]
  N1 --> Q["q_proj"] & K["k_proj"] & V["v_proj"]
  Q --> QN["per-head RMSNorm + RoPE"]
  K --> KN["per-head RMSNorm + RoPE"]
  QN & KN & V --> A["attention over the paged KV cache<br/>32 query heads share 8 KV heads (GQA)"]
  A --> O["o_proj"] --> ADD1(("+")) 
  H --> ADD1
  ADD1 --> N2["RMSNorm"] --> G["gate_proj"] & U["up_proj"]
  G & U --> S["SwiGLU: silu(gate) x up"] --> D["down_proj"] --> ADD2(("+"))
  ADD1 --> ADD2
  ADD2 --> NEXT["next layer (36 in total), then RMSNorm and the LM head"]
```

## The reference model
`forge/model/qwen3.py` and `forge/model/layers.py` hold the whole model in plain PyTorch, written to be read:
RMSNorm in fp32, rotary embeddings in the "rotate half" layout with cos and sin built in fp32, grouped-query
attention through PyTorch's SDPA, and the SwiGLU MLP. Every faster path in Forge is tested against it, and it
is tested against Hugging Face transformers.

## FP8 weights
The FP8 checkpoint stores each projection's weights as `float8_e4m3fn` with one scale per output channel.
Activations are quantized on the fly, one scale per token (the largest absolute value in the row divided by
448, the largest FP8 value). The matrix multiply then runs on FP8 tensor cores and the two scales are
applied to the output. Weights take half the memory of BF16 and half the bandwidth, which is what decode
speed depends on.

## How "correct" is checked
Bit-identical output is not the goal: a different summation order changes the last bits, and in BF16 or FP8
a near-tie between two tokens can flip. Forge measures how much transformers disagrees with itself (the noise
floor: each sequence scored alone vs inside a padded batch of 8) and sets the limits from that, before testing
anything: twice the floor, or the floor plus a small margin, whichever is larger. Two metrics:

- **Top-1 disagreement**: the share of positions where the most likely next token differs from transformers.
- **Mean KL divergence** between the two next-token distributions.

The limits are frozen in `config/l3_thresholds.yaml`. Each path (reference and CUDA, BF16 and FP8) must stay
within them on a fixed set of 16 prompts with 64 tokens each. One case is over its limit and reported as such:
see [Limitations in the README](../../README.md#limitations).

## Where the code is
- `forge/model/`: model, layers, checkpoint loading (`weights.py`), tokenizer and chat template.
- `tests/model/`: the comparisons with transformers and the frozen prompt set.
