"""OpenAI-compatible request and response shapes (the subset Forge serves), plus Forge extensions.

Extensions (pass them with the OpenAI SDK's `extra_body`):
- `lane`: "interactive" (default) or "batch". Batch requests yield to interactive ones.
- `top_k`: top-k filter (0 = off).
- `ignore_eos`: keep generating past end-of-sequence tokens (benchmarks).
- `return_token_ids`: add `token_ids` (prompt and completion) to the response.
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StreamOptions(BaseModel):
    include_usage: bool = False


class ResponseFormat(BaseModel):
    """OpenAI's response_format: "text", "json_object", or "json_schema" with {"name", "schema", "strict"}."""

    model_config = ConfigDict(extra="ignore")

    type: Literal["text", "json_object", "json_schema"] = "text"
    json_schema: dict | None = None

    @model_validator(mode="after")
    def _schema_given(self):
        if self.type == "json_schema" and not isinstance((self.json_schema or {}).get("schema"), dict):
            raise ValueError("response_format json_schema needs json_schema.schema (an object)")
        return self

    def grammar(self) -> tuple[str, str] | None:
        if self.type == "json_object":
            return ("json_object", "")
        if self.type == "json_schema":
            return ("json_schema", json.dumps(self.json_schema["schema"]))
        return None


class _Common(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: str
    max_tokens: int | None = Field(default=None, ge=1)
    temperature: float = Field(default=1.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    top_k: int = Field(default=0, ge=0)
    seed: int | None = None
    stop: str | list[str] | None = None
    stream: bool = False
    stream_options: StreamOptions | None = None
    n: int = Field(default=1, ge=1, le=1)
    user: str | None = None
    lane: Literal["interactive", "batch"] = "interactive"
    ignore_eos: bool = False
    return_token_ids: bool = False
    forge: bool = False  # add the glass-box explanation ("forge" field) to the response
    response_format: ResponseFormat | None = None  # structured output

    def grammar(self) -> tuple[str, str] | None:
        return self.response_format.grammar() if self.response_format else None

    def stop_strings(self) -> list[str]:
        if self.stop is None:
            return []
        stops = [self.stop] if isinstance(self.stop, str) else self.stop
        return [s for s in stops if s]


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: Literal["system", "user", "assistant", "developer"]
    content: str | list[dict] | None = None

    def text(self) -> str:
        if self.content is None:
            return ""
        if isinstance(self.content, str):
            return self.content
        parts = []
        for part in self.content:
            if part.get("type") != "text":
                raise ValueError(f"unsupported content part type {part.get('type')!r} (text only)")
            parts.append(part.get("text", ""))
        return "".join(parts)


class ChatCompletionRequest(_Common):
    messages: list[ChatMessage] = Field(min_length=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    enable_thinking: bool = False  # Qwen3 thinking mode; off by default

    def limit(self) -> int | None:
        return self.max_completion_tokens or self.max_tokens


class CompletionRequest(_Common):
    prompt: str | list[int]
    max_tokens: int | None = Field(default=16, ge=1)  # OpenAI's default for completions

    @field_validator("prompt")
    @classmethod
    def _non_empty(cls, v):
        if len(v) == 0:
            raise ValueError("prompt must not be empty")
        return v

    def limit(self) -> int | None:
        return self.max_tokens


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:24]}"


def now() -> int:
    return int(time.time())


def usage(prompt_tokens: int, completion_tokens: int) -> dict:
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


def error_body(message: str, type_: str = "invalid_request_error", code: str | None = None, param=None) -> dict:
    return {"error": {"message": message, "type": type_, "param": param, "code": code}}
