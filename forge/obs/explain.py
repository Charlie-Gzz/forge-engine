"""Plain-language explanation of one request, from its glass-box summary and fixed rules.

Thresholds come from config/glassbox.yaml (frozen before any scenario or suite result). At most
two sentences, numbers first, the largest delay first. When nothing crossed a threshold the answer is
"Nothing unusual: normal queue, normal speed." (or "Fast: ..." when most of the prompt was cached).
"""

from __future__ import annotations

from pathlib import Path

import yaml

CONFIG = Path(__file__).resolve().parents[2] / "config" / "glassbox.yaml"
NOTHING = "Nothing unusual: normal queue, normal speed."


def load_thresholds(path: Path = CONFIG) -> dict:
    return yaml.safe_load(path.read_text())


def duration(ms: float) -> str:
    return f"{ms:.0f} ms" if ms < 1000 else f"{ms / 1000:.1f} s"


def times(n: int) -> str:
    return {1: "once", 2: "twice"}.get(n, f"{n} times")


def wait_cause(reason: str | None, running: int | None, lane: str) -> str:
    others = f"{running} other conversations" if running is not None else "other conversations"
    if reason in ("blocks", "memory"):
        return f"GPU memory was full with {others}"
    if reason == "seats":
        return f"the batch was full ({others}, the most it runs at once)"
    if reason == "budget":
        return "the GPU was busy reading other prompts"
    if lane == "batch":
        return "chat requests went first (this one was in the batch lane)"
    return "other requests were ahead of it"


def explain(s: dict, median_tok_s: float | None, th: dict) -> str:
    """s: GlassBox.summary(timeline). median_tok_s: typical decode speed of recent requests."""
    if s["finish_reason"] == "cancelled":
        return "Cancelled by the client."
    found: list[tuple[float, str]] = []  # (delay in ms, sentence)
    wait = s["queue_wait_ms"]
    if wait is not None and wait >= th["slow_start_ms"]:
        cause = wait_cause(s["wait_reason"], s["running_while_waiting"], s["lane"])
        found.append((wait, f"Slow start: waited {duration(wait)} because {cause}."))
    pauses = [p for p in s["pauses"] if p[1] is not None]
    if pauses:
        total = sum(ms for _, ms in pauses) / 1e3
        if any(r == "lane" for r, _ in pauses):
            why = "to make room for chat requests (this one was in the batch lane)"
        else:
            why = "because GPU memory ran out; its work so far was recomputed"
        found.append((total, f"Paused {times(len(pauses))} for {duration(total)} {why}."))
    prefill = s["prefill_ms"]
    if prefill is not None and prefill >= th["long_prefill_ms"]:
        found.append((prefill, f"Its {s['prompt_tokens']:,}-token prompt took {duration(prefill)} to read."))
    speed = s["decode_tok_s"]
    if speed and median_tok_s and speed < th["slow_decode_ratio"] * median_tok_s:
        extra_ms = 1000 * (s["output_tokens"] - 1) * (1 / speed - 1 / median_tok_s)
        batch = f", with {s['mean_batch']:.0f} conversations sharing the GPU" if s["mean_batch"] else ""
        found.append(
            (
                extra_ms,
                f"Slower than usual while writing: {speed:.0f} tokens/s against {median_tok_s:.0f} typical{batch}.",
            )
        )
    if not found:
        ttft = s["ttft_ms"]
        share = s["cached_tokens"] / s["prompt_tokens"] if s["prompt_tokens"] else 0.0
        if ttft is not None and ttft <= th["fast_first_token_ms"] and share >= th["fast_cached_share"]:
            return (
                f"Fast: started in {duration(ttft)}. {100 * share:.0f}% of the prompt was already cached "
                "from earlier requests."
            )
        return NOTHING
    found.sort(key=lambda x: -x[0])
    sentences = [text for _, text in found[: th["max_sentences"]]]
    if len(sentences) < th["max_sentences"] and not any(text.startswith("Slower") for _, text in found):
        sentences.append("Then normal speed.")
    return " ".join(sentences)
