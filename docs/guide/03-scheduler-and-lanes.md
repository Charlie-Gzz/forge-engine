# The scheduler and priority lanes

[Guide index](README.md)

## The problem
The GPU runs one step at a time: one forward pass over a batch of tokens. Some requests are still reading
their prompt (prefill, many tokens at once), others are writing output (decode, one token per step). The
scheduler decides, before every step, which requests take part and with how many tokens.

## Continuous batching and chunked prefill
Forge batches at the step level, not the request level: a request joins the batch the step after it arrives
and leaves the step it finishes, without waiting for the rest of a batch. Each step has a token budget
(`--max-batched-tokens`, 2,048 by default). Decodes cost one token each; a prompt longer than what is left of
the budget is split into chunks over several steps, so a long prompt never stalls everyone's next token for
a whole step.

## The rules, per step
```mermaid
flowchart TD
  L["0. Lane check: an interactive request is waiting and its first chunk does not fit?<br/>Pause running batch requests, lowest priority first, until it fits"] --> R
  R["1. Running requests, highest priority first:<br/>each gets the tokens it still needs, within the budget.<br/>No blocks left? Pause the lowest-priority running request and retry"] --> W
  W["2. Nothing paused in step 1? Admit waiting requests, highest priority first,<br/>while budget and sequence slots last. The first one that does not fit ends admission"] --> S
  S["Step plan: (request, first position, number of tokens, sample or not)"]
```

**Pausing** (preemption) frees a request's blocks and puts it back in the waiting queue. When it is admitted
again, its KV is recomputed from its tokens; the prefix cache often still holds most of it. Forge does not
copy KV to CPU memory (no swapping).

**No skipping ahead** in rule 2: if the first waiting request does not fit, smaller ones behind it wait too.
That keeps a long request from waiting forever behind a stream of short ones.

## Priority lanes
A request can say `"lane": "batch"` (an extension of the OpenAI API); everything else is interactive. The
priority key is `(rank, arrival time, id)`. Interactive requests have rank 0. Batch requests have rank 1 until
they have waited `--aging-ms` (5 s by default), then rank 0: aging keeps a batch job from starving.

What lanes change: who is admitted first, who is paused first when memory runs out (rule 1), and rule 0, which
pauses batch work to make room for an interactive request that would otherwise wait for free blocks.

What they cannot change: the step itself. If interactive traffic alone is more than the engine can serve,
lanes only reorder a queue that keeps growing. Forge's measurement shows exactly this (the lanes chart on the
[results page](../../site/results.html)).

## Where the code is
- `core/include/forge/scheduler.hpp`, `core/src/scheduler.cpp`: the C++ scheduler. It owns every request by
  value in one map; the queues and step plans hold ids.
- `forge/reference/scheduler.py`: the Python reference with the same rules, word for word in its docstring.
- `forge/reference/engine.py`: the loop around it: schedule, run the model, sample, update.

## Credit
Continuous batching follows Orca (Yu et al., OSDI 2022); chunked prefill follows Sarathi (Agrawal et al., 2023)
and vLLM's implementation of it. The lane and aging rules are Forge's own.
