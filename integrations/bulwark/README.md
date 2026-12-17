# Bulwark: an OpenAI-compatible upstream

Bulwark's upstream is `mock` or `anthropic`. This patch adds `openai-compatible`: any server with the OpenAI
chat API (Forge, vLLM, llama.cpp, or a Switchyard router in front of them) becomes the model behind Bulwark's
guards.

Pinned commit: `7826d7f8c6c419e14ea4e5f10b568761a6c60656`.

## What changes
- `gateway/upstreams/openai_compatible.py` (new): `complete` and `stream` over `POST /v1/chat/completions`
  with httpx. Streaming asks for usage in the last chunk (`stream_options.include_usage`); if the server does
  not send it, token counts fall back to Bulwark's 4-characters-per-token estimate. Network errors and non-200
  answers become `UpstreamError` (Bulwark answers 502), as with the Anthropic upstream.
- `gateway/config.py`: three settings, `OPENAI_BASE_URL`, `OPENAI_MODEL` (default `forge`), `OPENAI_API_KEY`
  (optional, sent as a bearer token).
- `gateway/upstreams/__init__.py`: `UPSTREAM=openai-compatible` picks it when `OPENAI_BASE_URL` is set;
  otherwise Bulwark falls back to `mock`, as it does when the Anthropic key is missing.
- `.env.example`: the new settings, commented out.
- `tests/test_openai_upstream.py` (new): a fake server (`httpx.MockTransport`) checks the request body,
  streaming deltas, usage, the estimate fallback and the error paths. No network, no model.

## Apply
```
git clone <bulwark repo> && cd Secure_llm_gateway
git checkout 7826d7f8c6c419e14ea4e5f10b568761a6c60656
git apply ../forge-engine/integrations/bulwark/openai-upstream.patch
uv run pytest tests/test_openai_upstream.py
```

## Run in front of Forge
```
forge serve --model qwen3-1.7b --port 8000          # in the Forge container; the served name is the model key
UPSTREAM=openai-compatible OPENAI_BASE_URL=http://127.0.0.1:8000 OPENAI_MODEL=qwen3-1.7b \
    uv run uvicorn gateway.main:app --port 8100
```
Cost numbers: Bulwark prices requests from `policy.yaml`; a model name it has no price for costs $0, which is
right for a local server.
