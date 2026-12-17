# Structured output: JSON that always parses

[Guide index](README.md)

## The problem
An app that asks a model for JSON needs JSON it can parse, every time. Asking nicely in the prompt works most
of the time; at scale, "most" means failures every day.

## Making invalid output impossible
With `response_format` set to a JSON Schema (or to `json_object` for any JSON object), Forge compiles the
schema into a grammar with xgrammar's C++ library. Before each token is sampled, every token that would break
the grammar gets a logit of minus infinity, so its probability is zero.

```mermaid
flowchart LR
  REQ["request with response_format"] --> C["compile the schema (xgrammar, cached)"]
  C --> M["matcher per request"]
  subgraph "every step"
    L["logits (GPU)"] --> MASK["bitmask kernel:<br/>disallowed tokens = -inf"]
    M -- "fill one bitmask row on the CPU<br/>(1 bit per token, ~19 KB)" --> MASK
    MASK --> SAMP["sampler (unchanged)"] --> TOK["token"]
    TOK -- "advance the matcher" --> M
  end
```

Details that matter:
- **Stop tokens** are allowed exactly when the JSON value is complete, so the output can neither stop halfway
  nor run on after the closing brace.
- **A safety counter**: after sampling, the matcher must accept the token. It always should (the mask allowed
  it); the engine counts refusals, and the tests require zero.
- **Only constrained rows pay**: the mask kernel runs over the constrained requests in the batch only.

## How it is checked
A fixed suite of schemas and `json_object` prompts runs greedy and with sampled seeds; every output is checked
by a separate JSON Schema checker written for the tests. Result with Qwen3-8B FP8: 48 of 48 outputs valid, none
cut off at the token limit.

The cost per token, with B requests sent at once (greedy, the suite's 12 prompts, median of 3 repetitions;
`results/structured_overhead.json`):

| Requests at once | Time per output token, free text / JSON Schema | Host time filling masks, per constrained token |
|---|---|---|
| 1 | 13.8 / 13.7 ms | 38 us |
| 8 | 14.6 / 14.3 ms | 8 us |
| 32 | 16.1 / 15.9 ms | 5 us |

So no measurable cost per token. Tokens per second over the burst are lower with a schema (860 against 1,218 at
32 requests) because the JSON answers are shorter (30 against 44 tokens on average): fewer tokens fill a burst
that lasts about as long as its longest answer.

## Where the code is
- `core/include/forge/grammar.hpp`, `core/src/grammar.cpp`: the C++ wrapper around xgrammar (its headers stay
  inside the `.cpp`).
- `forge/grammar.py`: per-step mask filling and token acceptance.
- `ops/sampling/bitmask.cu`: the mask kernel.

## Credit
Grammar compilation and matching are xgrammar's (Apache-2.0, MLC). Forge adds the batching, the mask kernel
and the engine wiring.
