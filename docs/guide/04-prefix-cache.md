# The prefix cache

[Guide index](README.md)

## The problem
Many requests start the same way: a long system prompt, a shared document, the earlier turns of a chat.
Computing the KV for that shared start again for every request wastes GPU time and makes the first token
late (TTFT grows with prompt length).

## Blocks as a tree
When a block is full and its KV is computed, the manager registers it under a hash of *every token up to and
including that block*: the hash of block k is computed from the hash of block k-1 and the 16 tokens of block
k (chained FNV-1a). Two requests share block k only if they agree on everything before it, so the cache is a
tree over blocks (a radix tree), stored as a flat hash map.

```mermaid
flowchart LR
  root(( )) --> S1["system prompt, block 1"] --> S2["system prompt, block 2"]
  S2 --> U1["user question A"] --> R1["answer A"]
  S2 --> U2["user question B"]
  S2 --> U3["user question C"] --> R3["answer C"]
```

A new request walks its prompt block by block, looks each hash up, and also compares the tokens (a hash
match alone could be a collision). Every matched block is reused: its reference count goes up and those
tokens are skipped by prefill. At most `(prompt_length - 1) // 16` blocks match, because the last prompt
token is always recomputed: its logits are needed to sample the first output token.

## Eviction
A cached block that no running request uses is *evictable*, not free. It keeps its KV in case another request
with the same prefix arrives. New blocks come from the free stack first; only when that is empty does the
manager evict, choosing the block with the oldest last use, deepest first on ties (a leaf goes before the
block it hangs from), then the lowest id.

## What it buys
On the shared-prefix workload (many requests with long common starts), the prefix cache is one of the
features measured by switching it off. The result is in the ablation chart on the [results page](../../site/results.html).

## Where the code is
- `core/src/kv_cache.cpp` (`lookup`, `commit`, eviction in `take_block`), `core/src/hash.cpp`.
- `forge/reference/kv.py`: the same rules in Python.
- The [replay site](../../site/index.html) shows shared blocks as dots in the KV cache panel.

## Credit
Block-level prefix sharing with a hash per block is the approach of vLLM's automatic prefix caching; the
radix-tree view comes from SGLang's RadixAttention (Zheng et al., 2024). The code is Forge's own.
