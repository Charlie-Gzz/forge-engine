# The energy meter: joules per request

[Guide index](README.md)

## The problem
The GPU reports one number: board power, in watts, for the whole card. Many requests share every step. How
much energy did *one* request use?

## The rule
The rule was fixed before any request was measured (`config/energy.yaml`):

1. Power samples from NVML are interpolated linearly in time.
2. A step's energy is the integral of power over the step's start and end time.
3. Its *dynamic* part (step energy minus idle power x step duration) is split between the step's requests in
   proportion to `w_prefill x prefill tokens + w_decode x decode tokens`. The two weights come from a
   calibration run: how many extra joules one prefill token and one decode token cost on this card.
4. Idle energy (idle power x the whole window) is reported on its own and never charged to requests.

```mermaid
flowchart LR
  P["power samples (W), ~every 250 ms"] --> I["interpolate"] --> S["energy per step<br/>(integral over the step)"]
  S --> DYN["minus idle x duration"] --> SPLIT["split by token weights<br/>between the step's requests"]
  SPLIT --> REQ["joules per request,<br/>by phase (prefill, decode)"]
  I --> IDLE["idle energy, reported apart"]
```

## The check it has to pass
Conservation: requests plus idle must add up to the measured total. Energy that falls outside every step (the
gaps between steps, sensor lag, clock misalignment) shows up as a miss. The target was within 2%. On the four
recorded runs it missed by 2.4% to 4.4%: engine steps cover 93% to 95% of the wall time, and the GPU draws
above idle in the gaps, which the frozen rule does not charge to anyone. That result is reported as it is; the
rule was not changed after seeing it.

## What it costs
At full chat load on the RTX 5080, Forge C++ uses 0.092 J of GPU board energy per output token (vLLM: 0.070
J). At the US average residential price ($0.1817 per kWh, EIA, September 2026), 0.092 J is $0.0046 of
electricity per million output tokens. Hosted APIs for models of this size, read from the providers' pages on
2026-12-12 (`config/api_prices.yaml`):

| Provider | Model | $ per million input tokens | $ per million output tokens |
|---|---|---|---|
| Fireworks AI | 4B to 16B parameters (covers Qwen3-8B and 14B) | 0.20 | 0.20 |
| DeepInfra | Qwen3-14B | 0.12 | 0.24 |

These do not compare one to one. A hosted price pays for the hardware, the people running it and a margin;
the Forge figure is only the electricity of a GPU that is already bought, and only the board, not the rest of
the machine. What it does show: on owned hardware at full load, the electricity is a small part of the cost.

## Caveats
- The sensor refreshes about every 250 ms, while a decode step takes tens of milliseconds, so per-request
  numbers are estimates. Totals over many requests are much better than single requests.
- Board power covers the GPU card, not the CPU, memory or the rest of the machine.

## Where the code is
- `forge/obs/energy.py`: the split and the conservation check.
- `config/energy.yaml`: the frozen rule and calibration.
- The [replay site](../../site/index.html) shows energy per request next to the scheduler view.
