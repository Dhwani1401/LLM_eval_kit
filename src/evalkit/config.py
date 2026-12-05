from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

from .models import Assertion, Case, Prompt, Suite

_VAR = re.compile(r"\{\{\s*(\w+)\s*\}\}")


def render(template: str, variables: dict[str, Any]) -> str:
    """Replace {{var}} placeholders. Missing variables raise, so typos fail loudly."""

    def sub(m: re.Match) -> str:
        key = m.group(1)
        if key not in variables:
            raise KeyError(f"template variable '{key}' not provided by case")
        return str(variables[key])

    return _VAR.sub(sub, template)


def _assertion(raw: dict[str, Any]) -> Assertion:
    raw = dict(raw)
    return Assertion(
        type=raw.pop("type"),
        value=raw.pop("value", None),
        weight=float(raw.pop("weight", 1.0)),
        options=raw,  # anything left (rubric, field, flags) is passed to the scorer
    )


def load_suite(path: str | Path) -> Suite:
    data = yaml.safe_load(Path(path).read_text())
    for key in ("prompts", "models", "cases"):
        if not data.get(key):
            raise ValueError(f"suite is missing required key '{key}'")

    prompts = [Prompt(id=p["id"], template=p["template"], system=p.get("system")) for p in data["prompts"]]
    cases = [
        Case(id=str(c["id"]), vars=c.get("vars", {}), asserts=[_assertion(a) for a in c.get("asserts", [])])
        for c in data["cases"]
    ]
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate case ids in suite")

    return Suite(
        name=data.get("name", Path(path).stem),
        prompts=prompts,
        models=list(data["models"]),
        cases=cases,
        pricing=data.get("pricing", {}),
        judge_model=data.get("judge_model"),
        max_tokens=int(data.get("max_tokens", 1024)),
        temperature=float(data.get("temperature", 0.0)),
    )
