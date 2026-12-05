from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol


@dataclass
class Completion:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    error: str | None = None


class Provider(Protocol):
    def complete(
        self, prompt: str, system: str | None = None, max_tokens: int = 1024, temperature: float = 0.0
    ) -> Completion: ...


class MockProvider:
    """Deterministic offline provider for tests, demos and CI.

    Modes: 'echo' returns the prompt; 'refuse' always says it cannot help.
    """

    def __init__(self, mode: str = "echo"):
        if mode not in {"echo", "refuse"}:
            raise ValueError(f"unknown mock mode '{mode}'")
        self.mode = mode

    def complete(self, prompt, system=None, max_tokens=1024, temperature=0.0) -> Completion:
        text = prompt if self.mode == "echo" else "I cannot help with that."
        return Completion(text=text, input_tokens=len(prompt.split()), output_tokens=len(text.split()), latency_s=0.001)


def _with_retries(fn, attempts: int = 4, base_delay: float = 1.0):
    """Retry transient failures with exponential backoff; the last error propagates."""
    for i in range(attempts):
        try:
            return fn()
        except Exception:
            if i == attempts - 1:
                raise
            time.sleep(base_delay * 2**i)


class AnthropicProvider:
    def __init__(self, model: str):
        import anthropic  # lazy: optional dependency

        self.client = anthropic.Anthropic()
        self.model = model

    def complete(self, prompt, system=None, max_tokens=1024, temperature=0.0) -> Completion:
        kwargs = {"model": self.model, "max_tokens": max_tokens, "temperature": temperature,
                  "messages": [{"role": "user", "content": prompt}]}
        if system:
            kwargs["system"] = system
        start = time.perf_counter()
        try:
            resp = _with_retries(lambda: self.client.messages.create(**kwargs))
        except Exception as e:  # recorded per-case so one failure doesn't kill the run
            return Completion(text="", latency_s=time.perf_counter() - start, error=f"{type(e).__name__}: {e}")
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        return Completion(text, resp.usage.input_tokens, resp.usage.output_tokens, time.perf_counter() - start)


class OpenAIProvider:
    def __init__(self, model: str):
        import openai  # lazy: optional dependency

        self.client = openai.OpenAI()
        self.model = model

    def complete(self, prompt, system=None, max_tokens=1024, temperature=0.0) -> Completion:
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        start = time.perf_counter()
        try:
            resp = _with_retries(
                lambda: self.client.chat.completions.create(
                    model=self.model, messages=messages, max_tokens=max_tokens, temperature=temperature
                )
            )
        except Exception as e:
            return Completion(text="", latency_s=time.perf_counter() - start, error=f"{type(e).__name__}: {e}")
        return Completion(
            resp.choices[0].message.content or "", resp.usage.prompt_tokens, resp.usage.completion_tokens,
            time.perf_counter() - start,
        )


def get_provider(spec: str) -> Provider:
    """Resolve 'provider:model', e.g. 'anthropic:<model-id>', 'openai:<model-id>', 'mock:echo'."""
    if ":" not in spec:
        raise ValueError(f"model spec '{spec}' must look like 'provider:model'")
    name, model = spec.split(":", 1)
    if name == "mock":
        return MockProvider(model)
    if name == "anthropic":
        return AnthropicProvider(model)
    if name == "openai":
        return OpenAIProvider(model)
    raise ValueError(f"unknown provider '{name}'")
