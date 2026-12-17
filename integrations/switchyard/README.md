# Switchyard: Forge as a replica

Switchyard's Go router sends OpenAI-style requests to any list of replica URLs (`-backends`, or
`POST /admin/replicas` while it runs). Forge serves the same API, so it joins as a replica with no code
change. The demo routes between Forge and a vLLM replica on one RTX 5080 with the small model
(Qwen3-1.7B: two 8B servers do not fit in 16 GB), each server held to about 40% of GPU memory (vLLM with
`--gpu-memory-utilization 0.4`, Forge with a fixed number of KV blocks: 1,500 blocks of 16 tokens is about
2.7 GB of KV next to 3.4 GB of weights).

Pinned commit: `5bc1b94d76ae0fb6adce460ea43c44e6a4090d50`.

## Two replicas behind the router
```
forge serve --model qwen3-1.7b --port 8001 --kernels cuda --kv-backend cpp --scheduler-backend cpp \
    --num-blocks 1500                                               # Forge container
docker run ... vllm/vllm-openai:v0.34.0 --model Qwen/Qwen3-1.7B --served-model-name qwen3-1.7b \
    --port 8002 --gpu-memory-utilization 0.4                       # same model name as Forge: the router
                                                                    # forwards the request body unchanged
router/bin/switchyard-router -listen 127.0.0.1:8080 -backends http://127.0.0.1:8001,http://127.0.0.1:8002 \
    -policy least-loaded -decision-log decisions.jsonl
```

## Full chain
Client, Bulwark (security gateway), Switchyard (router), then Forge and vLLM:
```
UPSTREAM=openai-compatible OPENAI_BASE_URL=http://127.0.0.1:8080 OPENAI_MODEL=qwen3-1.7b \
    uv run uvicorn gateway.main:app --port 8100                    # Bulwark, with integrations/bulwark applied
curl -s http://127.0.0.1:8100/v1/chat/completions -H 'content-type: application/json' \
    -d '{"model":"qwen3-1.7b","messages":[{"role":"user","content":"Hello"}]}'
```
One script starts all of it (Docker network, vLLM, Forge, the router built from your Switchyard checkout,
Bulwark on the host), sends the demo requests and removes everything at the end:
```
python integrations/chain/run_chain.py --switchyard <switchyard checkout> --bulwark <bulwark checkout, patched>
```
Recorded run (2026-12-12, `results/integrations/chain_demo.json`):
- Four requests sent at once: all answered; the least-loaded router sent two to Forge and two to vLLM.
- A prompt-injection attempt: blocked by Bulwark's rules guard; the router's decision log shows it never
  reached a replica.
- A prompt with an email address: Bulwark replaced it with `<EMAIL_ADDRESS>` before routing (to Forge).
- A streamed request: routed to Forge, streamed back through Bulwark.
- Two of the four parallel answers start with an empty `<think></think>` block. They are most likely vLLM's:
  it keeps Qwen3's thinking mode on by default, so the `/no_think` switch leaves an empty block, while Forge
  turns thinking off by default. A client behind a mixed pool sees both; set the same default on every
  replica (vLLM: `chat_template_kwargs`) if that matters.
- Bulwark's ML classifier was off (it needs a model download); its rules and PII guards were on.
