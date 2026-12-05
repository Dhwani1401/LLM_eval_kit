from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Assertion:
    type: str
    value: Any = None
    weight: float = 1.0
    options: dict[str, Any] = field(default_factory=dict)


@dataclass
class Case:
    id: str
    vars: dict[str, Any]
    asserts: list[Assertion]


@dataclass
class Prompt:
    id: str
    template: str
    system: str | None = None


@dataclass
class Suite:
    name: str
    prompts: list[Prompt]
    models: list[str]
    cases: list[Case]
    # {"model-spec": {"input_per_mtok": 1.0, "output_per_mtok": 5.0}}; user supplied, default 0.
    pricing: dict[str, dict[str, float]] = field(default_factory=dict)
    judge_model: str | None = None
    max_tokens: int = 1024
    temperature: float = 0.0
