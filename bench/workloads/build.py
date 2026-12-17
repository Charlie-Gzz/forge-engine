"""Build the frozen benchmark workloads (docs/METHOD.md, section 3). Runs in the dev container:

    python -m bench.workloads.build

Sources are downloaded into /cache/data (never the repo) and pinned by sha256 in
bench/workloads/sources.json on first fetch; later builds verify the pins. Outputs are
bench/workloads/<name>.json.gz (gzip with mtime 0, so the bytes are reproducible) and
bench/workloads/manifest.json with the sha256 of each file.

Every request has a normalized arrival time `t` (mean gap 1.0, BurstGPT's burst pattern); the
harness divides by the load level's rate. Output lengths come from the first assistant reply in
oasst1 (Qwen3 tokens, clipped), and every engine is forced to that length (ignore_eos).
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import random
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
DATA = Path("/cache/data")
SOURCES = HERE / "sources.json"
OASST1_REVISION = "fdf72ae0827c1cda404aff25b6603abec9e3399b"  # THIRD_PARTY.md
BURSTGPT_URL = "https://github.com/HPMLL/BurstGPT/releases/download/v2.0/BurstGPT_without_fails_1.csv"
GUTENBERG = {  # public domain in the US; Project Gutenberg header and footer are stripped
    "pride_and_prejudice": 1342,
    "moby_dick": 2701,
    "frankenstein": 84,
    "sherlock_holmes": 1661,
    "tale_of_two_cities": 98,
    "war_and_peace": 2600,
}
TOKENIZER_MODEL = "qwen3-8b-fp8"
SEED = 20261211
MAX_PROMPT_TOKENS = 2048
OUT_MIN, OUT_MAX = 32, 512


# ---- sources ---------------------------------------------------------------------------------
def fetch(name: str, url: str) -> Path:
    """Download once into /cache/data; pin sha256 on first fetch, verify afterwards."""
    pins = json.loads(SOURCES.read_text()) if SOURCES.exists() else {}
    path = DATA / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "forge-bench/0.1"})
        with urllib.request.urlopen(req, timeout=300) as r, open(path.with_suffix(".part"), "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        path.with_suffix(".part").rename(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if name in pins:
        if pins[name]["sha256"] != digest:
            raise RuntimeError(f"{name}: sha256 {digest} does not match the pin {pins[name]['sha256']}")
    else:
        pins[name] = {"url": url, "sha256": digest, "bytes": path.stat().st_size}
        SOURCES.write_text(json.dumps(pins, indent=2, sort_keys=True) + "\n")
    return path


_GAPS: list[float] = []
GAP_CAP = 10.0  # clip gaps at 10x the trace's mean gap (removes idle hours; 1.6% of gaps)
STRETCH_CV: dict[int, float] = {}


def burst_gaps() -> list[float]:
    """All inter-arrival gaps of BurstGPT, de-quantized and clipped (rules frozen before any benchmark run).

    Timestamps have 1-second resolution (45% of gaps are 0), so each request is spread uniformly
    within its second (seeded). The trace also has idle periods of hours, so gaps are clipped at
    GAP_CAP x the trace mean."""
    if not _GAPS:
        path = fetch("burstgpt/BurstGPT_without_fails_1.csv", BURSTGPT_URL)
        with open(path, newline="") as f:
            stamps = sorted(float(row["Timestamp"]) for row in csv.DictReader(f))
        rng = random.Random(SEED)
        stamps = sorted(s + rng.random() for s in stamps)
        gaps = [b - a for a, b in zip(stamps, stamps[1:], strict=False)]
        cap = GAP_CAP * sum(gaps) / len(gaps)
        _GAPS.extend(min(g, cap) for g in gaps)
    return _GAPS


def arrivals(n: int, offset: int) -> list[float]:
    """Normalized arrival times (mean gap 1) for n requests, from gap `offset` of the trace.
    Workloads use different stretches from the busy part of the trace."""
    gaps = burst_gaps()[offset : offset + n]
    if len(gaps) < n:
        raise RuntimeError(f"BurstGPT stretch at {offset} has {len(gaps)} gaps, need {n}")
    mean = sum(gaps) / len(gaps)
    var = sum((g - mean) ** 2 for g in gaps) / len(gaps)
    STRETCH_CV[offset] = round(var**0.5 / mean, 3)
    t, out = 0.0, []
    for g in gaps:
        out.append(round(t, 6))
        t += g / mean
    return out


def gutenberg_text(name: str, number: int) -> str:
    path = fetch(f"gutenberg/pg{number}.txt", f"https://www.gutenberg.org/cache/epub/{number}/pg{number}.txt")
    text = path.read_text(encoding="utf-8-sig")
    start = text.find("*** START OF")
    end = text.find("*** END OF")
    if start == -1 or end == -1:
        raise RuntimeError(f"{name}: Project Gutenberg markers not found")
    return text[text.index("\n", start) + 1 : end].strip()


def oasst1_pairs(tok) -> list[tuple[str, int]]:
    """(first user message of a conversation, token length of its first assistant reply)."""
    from datasets import load_dataset

    ds = load_dataset("OpenAssistant/oasst1", revision=OASST1_REVISION)
    rows = [r for split in ("train", "validation") for r in ds[split]]
    first_reply: dict[str, str] = {}
    for r in sorted(rows, key=lambda r: r["rank"] if r["rank"] is not None else 99):
        if r["role"] == "assistant" and r["parent_id"] and r["parent_id"] not in first_reply:
            first_reply[r["parent_id"]] = r["text"]
    pairs = []
    for r in rows:
        if r["parent_id"] is None and r["role"] == "prompter" and r["message_id"] in first_reply:
            out = len(tok.encode(first_reply[r["message_id"]]))
            pairs.append((r["text"], min(OUT_MAX, max(OUT_MIN, out))))
    pairs.sort()  # dataset order does not matter; sorting makes the build independent of it
    return pairs


# ---- workloads -------------------------------------------------------------------------------
def chat_request(tok, i: int, t: float, messages: list[dict], max_tokens: int, lane: str = "interactive") -> dict:
    return {
        "id": i, "t": t, "messages": messages, "max_tokens": max_tokens, "lane": lane,
        "prompt_tokens": len(tok.encode_chat(messages)),
    }  # fmt: skip


def chunks(tok, texts: list[str], size: int) -> list[str]:
    """Consecutive pieces of about `size` tokens (cut at token boundaries, decoded back to text)."""
    out = []
    for text in texts:
        ids = tok.encode(text)
        for s in range(0, len(ids) - size, size):
            out.append(tok.decode(ids[s : s + size]))
    return out


def build(tok) -> dict[str, dict]:
    rng = random.Random(SEED)
    pairs = oasst1_pairs(tok)
    pairs = [p for p in pairs if len(tok.encode(p[0])) <= MAX_PROMPT_TOKENS]
    rng.shuffle(pairs)
    books = [gutenberg_text(n, k) for n, k in GUTENBERG.items()]
    workloads: dict[str, dict] = {}

    # chat: one long stream; load levels take consecutive slices of it.
    chat_pairs, rest = pairs[:6000], pairs[6000:]
    ts = arrivals(len(chat_pairs), offset=300_000)
    workloads["chat"] = {
        "description": "oasst1 first turns, BurstGPT arrivals, output length of the first reply (32 to 512)",
        "requests": [
            chat_request(tok, i, t, [{"role": "user", "content": q}], n)
            for i, (t, (q, n)) in enumerate(zip(ts, chat_pairs, strict=True))
        ],  # fmt: skip
    }

    # shared prefix vs no sharing: same lengths, same questions, same arrivals.
    docs = chunks(tok, books, 1000)
    rng.shuffle(docs)
    shared_docs, unique_docs = docs[:8], docs[8:]
    questions = [p for p in rest if len(tok.encode(p[0])) <= 256][:1500]
    rest = rest[len(questions) :]
    ts = arrivals(len(questions), offset=500_000)
    for name, pick in (("shared_prefix", lambda i: shared_docs[rng.randrange(8)]), ("no_sharing", None)):
        reqs = []
        for i, (t, (q, _)) in enumerate(zip(ts, questions, strict=True)):
            doc = pick(i) if pick else unique_docs[i % len(unique_docs)]
            msgs = [
                {"role": "system", "content": "Answer using this document.\n\n" + doc},
                {"role": "user", "content": q},
            ]
            reqs.append(chat_request(tok, i, t, msgs, 128))
        workloads[name] = {
            "description": ("8 shared 1,000-token documents as system prompts" if pick else
                            "a different 1,000-token document per request (control: caching must gain nothing)")
            + ", short oasst1 questions, 128 output tokens",
            "requests": reqs,
        }  # fmt: skip
    if len(questions) > len(unique_docs):
        raise RuntimeError(f"no_sharing needs {len(questions)} unique documents, have {len(unique_docs)}")

    # long prompt: 4,000 to 6,000-token passages, summarize.
    long_docs = []
    for size in (4000, 5000, 6000):
        long_docs += chunks(tok, books, size)
    rng.shuffle(long_docs)
    long_docs = long_docs[:400]
    ts = arrivals(len(long_docs), offset=100_000)
    workloads["long_prompt"] = {
        "description": "4,000 to 6,000-token book passages, summarize, 128 output tokens",
        "requests": [
            chat_request(
                tok, i, t, [{"role": "user", "content": d + "\n\nSummarize the passage above in three sentences."}], 128
            )
            for i, (t, d) in enumerate(zip(ts, long_docs, strict=True))
        ],  # fmt: skip
    }

    # batch job: closed loop, batch lane, all arrive at once.
    batch_pairs, rest = rest[:400], rest[400:]
    workloads["batch"] = {
        "description": "400 oasst1 first turns in the batch lane, closed loop (fixed concurrency), "
        "output of the first reply",
        "requests": [
            chat_request(tok, i, 0.0, [{"role": "user", "content": q}], n, "batch")
            for i, (q, n) in enumerate(batch_pairs)
        ],  # fmt: skip
    }

    # mixed lanes: interactive chat traffic plus a background batch job with long outputs.
    inter, rest = rest[:1500], rest[1500:]
    ts = arrivals(len(inter), offset=310_000)
    reqs = [
        chat_request(tok, i, t, [{"role": "user", "content": q}], n)
        for i, (t, (q, n)) in enumerate(zip(ts, inter, strict=True))
    ]
    reqs += [chat_request(tok, len(inter) + i, 0.0, [{"role": "user", "content": q}], OUT_MAX, "batch")
             for i, (q, _) in enumerate(rest[:400])]  # fmt: skip
    workloads["mixed_lanes"] = {
        "description": "interactive oasst1 chat (open loop) plus a background batch job of 512-token outputs "
        "(closed loop)",
        "requests": reqs,
    }
    return workloads


def write(workloads: dict[str, dict]) -> dict:
    manifest = {}
    for name, w in workloads.items():
        body = json.dumps({"name": name, **w}, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        path = HERE / f"{name}.json.gz"
        with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as gz:
            gz.write(body)
        manifest[name] = {
            "file": path.name,
            "sha256_json": hashlib.sha256(body).hexdigest(),
            "sha256_file": hashlib.sha256(path.read_bytes()).hexdigest(),
            "requests": len(w["requests"]),
        }
    manifest["_arrival_stretch_cv"] = {str(k): v for k, v in sorted(STRETCH_CV.items())}
    (HERE / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def main() -> int:
    from forge.dev import local_path
    from forge.model.tokenizer import ChatTokenizer

    tok = ChatTokenizer(local_path(TOKENIZER_MODEL))
    manifest = write(build(tok))
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
