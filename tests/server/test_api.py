"""The HTTP API end to end on the tiny model (CPU, runs in CI): OpenAI client, streaming, stop strings,
errors, client disconnects, metrics. Outputs are checked against the offline engine."""

import json

import httpx
import openai
import pytest

from forge.model.tiny import TOKENIZER_VOCAB, tiny_model
from forge.reference.engine import Engine
from tests.server.util import server, wait_idle

STOP_IDS = frozenset({256, 258})  # <|endoftext|>, <|im_end|> in the tiny tokenizer


@pytest.fixture(scope="module")
def url():
    with server() as u:
        yield u


@pytest.fixture(scope="module")
def oai(url):
    return openai.OpenAI(base_url=f"{url}/v1", api_key="unused")


def offline_greedy(prompt: list[int], max_tokens: int) -> list[int]:
    model = tiny_model(seed=0, vocab=TOKENIZER_VOCAB)
    engine = Engine(model, 64, 8, clock=lambda: 0)
    rid = engine.add_request(prompt, max_tokens, stop_ids=STOP_IDS)
    engine.run_until_done()
    return engine.request(rid).output


def test_health_and_models(url, oai):
    assert httpx.get(f"{url}/health").json() == {"status": "ok"}
    assert [m.id for m in oai.models.list().data] == ["tiny"]


def test_completion_token_ids_match_offline_engine(url):
    prompt = [5, 17, 99, 3, 42, 7, 7, 8, 120, 33, 1]
    body = {"model": "tiny", "prompt": prompt, "max_tokens": 12, "temperature": 0, "return_token_ids": True}
    r = httpx.post(f"{url}/v1/completions", json=body).json()
    choice = r["choices"][0]
    assert choice["token_ids"] == offline_greedy(prompt, 12)
    assert r["prompt_token_ids"] == prompt
    assert r["usage"]["completion_tokens"] == len(choice["token_ids"])


def test_chat_stream_equals_non_stream(oai):
    msgs = [{"role": "user", "content": "Hello there"}]
    full = oai.chat.completions.create(model="tiny", messages=msgs, max_tokens=20, temperature=0)
    chunks = list(
        oai.chat.completions.create(
            model="tiny", messages=msgs, max_tokens=20, temperature=0, stream=True,
            stream_options={"include_usage": True},
        )
    )  # fmt: skip
    text = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
    finish = [c.choices[0].finish_reason for c in chunks if c.choices and c.choices[0].finish_reason]
    assert text == full.choices[0].message.content
    assert finish == [full.choices[0].finish_reason]
    assert chunks[-1].usage.completion_tokens == full.usage.completion_tokens
    assert chunks[0].choices[0].delta.role == "assistant"


def test_stop_string_cuts_the_text(oai):
    kw = dict(model="tiny", prompt="abcdef", max_tokens=30, temperature=0, extra_body={"ignore_eos": True})
    text = oai.completions.create(**kw).choices[0].text
    stop = text[10:13]  # three characters from the middle of the greedy text
    cut = oai.completions.create(**kw, stop=[stop])
    assert cut.choices[0].text == text[: text.find(stop)]  # cut at the first occurrence
    assert cut.choices[0].finish_reason == "stop"


def test_seeded_sampling_is_reproducible(oai):
    kw = dict(model="tiny", prompt="seed test", max_tokens=16, temperature=0.9, top_p=0.95, seed=1234)
    a = oai.completions.create(**kw).choices[0].text
    b = oai.completions.create(**kw).choices[0].text
    assert a == b


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ({"model": "nope", "messages": [{"role": "user", "content": "x"}]}, 404),
        ({"model": "tiny", "messages": [{"role": "user", "content": "x"}], "max_tokens": 10_000}, 400),
        ({"model": "tiny", "messages": [{"role": "robot", "content": "x"}]}, 400),
        ({"model": "tiny", "messages": [{"role": "user", "content": "x"}], "n": 2}, 400),
        ({"model": "tiny", "messages": []}, 400),
    ],
)
def test_errors_use_openai_shape(url, body, status):
    r = httpx.post(f"{url}/v1/chat/completions", json=body)
    assert r.status_code == status
    assert set(r.json()["error"]) >= {"message", "type"}


@pytest.mark.parametrize("prompt", [[10**9], [-1], ""])
def test_bad_prompts_are_400_with_param(url, prompt):
    # These once raised APIError(param=...), which APIError did not accept: a 500 instead of a 400.
    r = httpx.post(f"{url}/v1/completions", json={"model": "tiny", "prompt": prompt, "max_tokens": 4})
    assert r.status_code == 400
    assert r.json()["error"]["param"] == "prompt"


@pytest.fixture(scope="module")
def long_url():
    # Room for 4,000-token generations (several seconds on CPU), so a disconnect always lands mid-request.
    with server(["--max-model-len", "4096", "--num-blocks", "600"]) as u:
        yield u


def test_stream_disconnect_aborts_and_frees_kv(long_url):
    url = long_url
    before = wait_idle(url)
    body = {"model": "tiny", "prompt": "long", "max_tokens": 4000, "ignore_eos": True, "stream": True, "temperature": 0}
    with httpx.stream("POST", f"{url}/v1/completions", json=body) as r:
        seen = 0
        for line in r.iter_lines():
            if line.startswith("data: {"):
                seen += 1
            if seen == 3:
                break  # leaving the block closes the connection mid-stream
    after = wait_idle(url)
    assert after["requests_aborted"] == before["requests_aborted"] + 1
    assert after["steps"] - before["steps"] < 3900, "the request ran to the end instead of being aborted"


def test_non_stream_disconnect_aborts(long_url):
    url = long_url
    before = wait_idle(url)
    body = {"model": "tiny", "prompt": "slow", "max_tokens": 4000, "ignore_eos": True, "temperature": 0}
    with pytest.raises(httpx.ReadTimeout):
        httpx.post(f"{url}/v1/completions", json=body, timeout=httpx.Timeout(0.3, connect=5))
    after = wait_idle(url)
    assert after["requests_aborted"] == before["requests_aborted"] + 1
    assert after["steps"] - before["steps"] < 3900, "the request ran to the end instead of being aborted"


def test_concurrent_requests_match_offline(url):
    import asyncio

    prompts = [[(7 * i + j) % 250 for j in range(3 + i % 11)] for i in range(24)]

    async def go():
        async with httpx.AsyncClient(timeout=60) as http:
            calls = [
                http.post(
                    f"{url}/v1/completions",
                    json={
                        "model": "tiny",
                        "prompt": p,
                        "max_tokens": 10,
                        "temperature": 0,
                        "return_token_ids": True,
                        "lane": "batch" if i % 3 == 0 else "interactive",
                    },
                )  # fmt: skip
                for i, p in enumerate(prompts)
            ]
            return [r.json()["choices"][0]["token_ids"] for r in await asyncio.gather(*calls)]

    got = asyncio.run(go())
    assert got == [offline_greedy(p, 10) for p in prompts]
    wait_idle(url)


def test_metrics_exposed(url):
    text = httpx.get(f"{url}/metrics").text
    for name in ["forge_requests_total", "forge_time_to_first_token_seconds_bucket", "forge_engine_kv_blocks_total"]:
        assert name in text
    assert json.loads(json.dumps(httpx.get(f"{url}/forge/stats").json()))["info"]["model"] == "tiny"
