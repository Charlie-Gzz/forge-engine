"""Tokenizer and chat template for Qwen3, using Hugging Face `tokenizers` and the checkpoint's own template.

The template is rendered with a sandboxed Jinja2 environment set up the way transformers does it
(trim_blocks, lstrip_blocks, loop controls), so the prompt text matches the reference exactly.
Thinking mode is off by default.
"""

from __future__ import annotations

import json
from pathlib import Path

import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer


def _raise(message: str):
    raise jinja2.exceptions.TemplateError(message)


class ChatTokenizer:
    def __init__(self, model_dir: Path):
        self.tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        cfg = json.loads((model_dir / "tokenizer_config.json").read_text())
        template_file = model_dir / "chat_template.jinja"
        template = template_file.read_text() if template_file.exists() else cfg["chat_template"]
        env = ImmutableSandboxedEnvironment(
            trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
        )
        env.filters["tojson"] = lambda x, indent=None, ensure_ascii=False: json.dumps(
            x, indent=indent, ensure_ascii=ensure_ascii
        )
        env.globals["raise_exception"] = _raise
        self.template = env.from_string(template)
        gen = model_dir / "generation_config.json"
        eos = json.loads(gen.read_text()).get("eos_token_id") if gen.exists() else None
        eos = eos if isinstance(eos, list) else [eos] if eos is not None else []
        self.stop_ids: set[int] = set(eos)

    def render(self, messages: list[dict], enable_thinking: bool = False, add_generation_prompt: bool = True) -> str:
        return self.template.render(
            messages=messages, add_generation_prompt=add_generation_prompt, enable_thinking=enable_thinking
        )

    def encode(self, text: str) -> list[int]:
        """Plain encoding; the chat template already contains every special token, so none are added."""
        return self.tok.encode(text, add_special_tokens=False).ids

    def encode_chat(self, messages: list[dict], enable_thinking: bool = False) -> list[int]:
        return self.encode(self.render(messages, enable_thinking=enable_thinking))

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return self.tok.decode(ids, skip_special_tokens=skip_special_tokens)
