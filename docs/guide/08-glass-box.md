# The glass box: why was this request slow?

[Guide index](README.md)

## The problem
A server's metrics say "p95 time to first token went up". They do not say why *your* request waited: a long
queue, no free KV memory, a long prompt ahead of it in the step, or being paused to make room for someone
else. The scheduler knows each of these when it happens, then forgets.

## Events, recorded without slowing the engine
The scheduler records what happens to each request: queued, admitted (and how much of the prompt came from
the prefix cache), each chunk computed, paused (and why: lane or memory), finished. It also records, at each
step, why the head of the queue was *not* admitted: token budget, sequence slots, KV blocks or memory.

In the C++ engine the events go into a fixed-size ring (`core/include/forge/event_ring.hpp`): one producer
(the engine loop) and one consumer (a drain thread), no locks and no allocation. When the ring is full, new
events are dropped and counted; the engine never waits for a slow reader.

```mermaid
flowchart LR
  E["engine loop<br/>(scheduler)"] -- "write slot, then publish head<br/>(release)" --> RING[("event ring<br/>65,536 slots")]
  RING -- "read head (acquire),<br/>copy events out" --> D["drain thread"]
  D --> SUM["per-request summary<br/>(queue time, cached tokens,<br/>pauses, step share)"]
  SUM --> X["explanation, trace, live view"]
```

## Explanations from fixed rules
`forge explain <response id>` (or `GET /forge/requests/<id>`) turns a request's summary into at most two
sentences, numbers first, largest delay first, for example that it waited 1.8 s in the queue because KV
memory was full, or that it was paused twice for interactive requests. The thresholds that decide what counts
as "unusual" are in `config/glassbox.yaml` and were fixed before any test scenario was run. When nothing
crossed a threshold, the answer says so.

`forge explain --trace trace.json` writes the recent history as a Chrome trace that Perfetto opens: one track
per request (queued, prompt, writing, paused) and one track for the GPU steps.

## What it costs
Recording is switched off with `--no-glass-box`, which is one of the ablation points: the cost of the glass
box is measured at every benchmark point, not assumed (see the [results page](../../site/results.html)).

## Where the code is
- `core/include/forge/event_ring.hpp`: the ring, with the memory-ordering argument in its comments.
- `forge/obs/events.py`, `forge/obs/explain.py`, `forge/obs/trace_export.py`: summaries, rules, trace.
- `config/glassbox.yaml`: the thresholds.
