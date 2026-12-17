# The KV cache manager

[Guide index](README.md)

## The problem
To write token n+1, the model needs the keys and values (KV) of every earlier token, at every layer. Storing
them is what makes decoding cheap: each step computes KV for one new token and reads the rest. For Qwen3-8B
in BF16 that is 144 KB per token (36 layers x 8 KV heads x 128 dims x 2 tensors x 2 bytes), so a 16 GB card
holds only about 21,000 tokens of KV next to the model.

The naive layout gives each request one contiguous buffer sized for its longest possible output. Most of it
stays empty, and the free space left between requests becomes unusable fragments.

## Blocks
Forge splits the KV memory into fixed blocks of 16 tokens (paging, the idea behind vLLM's PagedAttention).
A request owns a *block table*: a list of block ids, one per 16 tokens it holds. Token `p` of a request lives
in block `table[p // 16]`, slot `p % 16`. Blocks are allocated as tokens are generated, so nothing is reserved
for output that never comes, and any free block fits any request.

```mermaid
flowchart LR
  subgraph Request A
    A0[block 7] --> A1[block 2] --> A2[block 9]
  end
  subgraph Request B
    B0[block 4] --> B1[block 2*]
  end
  subgraph GPU KV memory
    direction TB
    M["block 0 | 1 | 2* | 3 | 4 | ... | 9 | ..."]
  end
  A1 -. same block, ref count 2 .- B1
```

The manager does bookkeeping only. It never touches the KV tensors; it answers "which block ids does this
request use" and the model runner reads and writes those blocks.

## The rules
They are short, and they are written down because two implementations (Python and C++) must make exactly
the same choices (see [the C++/Python split](11-cpp-python-split-and-build.md)):

- **Free blocks are a stack.** Block 0 starts on top. A request that finishes pushes its blocks back tail
  first, so its first block is the next one handed out. The exact order matters only because both
  implementations must agree on it.
- **Reference counts.** A block can belong to several requests (shared prefixes, or a forked request). It is
  free only when its count drops to zero.
- **All or nothing.** Growing a table either gets every block it needs or changes nothing. The scheduler
  then decides what to do (usually: pause another request).
- **Copy on write.** Before writing into a block that another request also uses, the writer gets a private
  copy.
- **Invariants are checked.** `check_invariants()` recomputes every count and list from scratch and throws if
  anything disagrees. Tests call it after every operation.

## Where the code is
- `core/include/forge/kv_cache.hpp`, `core/src/kv_cache.cpp`: the C++ manager. Blocks are indices into one
  vector, counts are plain fields, requests are keyed by id. No pointers between blocks.
- `forge/reference/kv.py`: the Python reference with the same rules, used to check the C++ version.
- `forge/reference/runner.py` (`PagedKVStore`): the KV tensors, one per layer, shaped
  `(num_blocks, 16, kv_heads, head_dim)`.

## Credit
Paged KV memory follows the idea in *Efficient Memory Management for Large Language Model Serving with
PagedAttention* (Kwon et al., 2023, the vLLM paper). The code is Forge's own.
