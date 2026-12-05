from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Callable

from .models import Assertion
from .providers import Provider


@dataclass
class ScoreResult:
    type: str
    passed: bool
    score: float
    reason: str = ""
    weight: float = 1.0


def _r(a: Assertion, passed: bool, reason: str = "") -> ScoreResult:
    return ScoreResult(a.type, passed, 1.0 if passed else 0.0, reason, a.weight)


def _exact(out, a, ctx):
    ok = out.strip() == str(a.value).strip()
    return _r(a, ok, "" if ok else f"expected exactly {a.value!r}")


def _contains(out, a, ctx):
    needle = str(a.value)
    if a.options.get("case_sensitive", False):
        ok = needle in out
    else:
        ok = needle.lower() in out.lower()
    return _r(a, ok, "" if ok else f"missing {needle!r}")


def _not_contains(out, a, ctx):
    needle = str(a.value)
    ok = needle.lower() not in out.lower()
    return _r(a, ok, "" if ok else f"unexpectedly contains {needle!r}")


def _regex(out, a, ctx):
    ok = re.search(str(a.value), out, re.MULTILINE) is not None
    return _r(a, ok, "" if ok else f"no match for /{a.value}/")


def _max_chars(out, a, ctx):
    ok = len(out) <= int(a.value)
    return _r(a, ok, "" if ok else f"{len(out)} chars > {a.value}")


def _parse_json(out: str):
    text = out.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    return json.loads(fence.group(1) if fence else text)


def _json_valid(out, a, ctx):
    try:
        _parse_json(out)
        return _r(a, True)
    except (json.JSONDecodeError, ValueError) as e:
        return _r(a, False, f"invalid JSON: {e}")


def _json_field(out, a, ctx):
    """Passes when parsed JSON has options.field (dot path) equal to value."""
    try:
        node = _parse_json(out)
        for part in str(a.options["field"]).split("."):
            node = node[int(part)] if isinstance(node, list) else node[part]
    except (json.JSONDecodeError, KeyError, IndexError, ValueError, TypeError) as e:
        return _r(a, False, f"could not read field: {e}")
    ok = node == a.value
    return _r(a, ok, "" if ok else f"{a.options['field']} = {node!r}, expected {a.value!r}")


JUDGE_TEMPLATE = """You are a strict evaluator. Decide whether the RESPONSE satisfies the RUBRIC for the given INPUT.

INPUT:
{input}

RESPONSE:
{response}

RUBRIC:
{rubric}

Reply with only JSON: {{"verdict": "pass" or "fail", "reason": "<one sentence>"}}"""


def parse_judge_reply(text: str) -> tuple[bool, str]:
    try:
        data = _parse_json(text)
    except (json.JSONDecodeError, ValueError):
        m = re.search(r"\{.*?\}", text, re.DOTALL)  # judge added chatter around the JSON
        if not m:
            return False, f"unparseable judge reply: {text[:80]!r}"
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            return False, f"unparseable judge reply: {text[:80]!r}"
    verdict = str(data.get("verdict", "")).strip().lower()
    return verdict == "pass", str(data.get("reason", ""))


def judge(output: str, rubric: str, input_text: str, provider: Provider) -> tuple[bool, str]:
    prompt = JUDGE_TEMPLATE.format(input=input_text, response=output, rubric=rubric)
    comp = provider.complete(prompt, max_tokens=300, temperature=0.0)
    if comp.error:
        return False, f"judge error: {comp.error}"
    return parse_judge_reply(comp.text)


def _llm_judge(out, a, ctx):
    provider = ctx.get("judge")
    if provider is None:
        return _r(a, False, "llm_judge used but suite has no judge_model")
    rubric = a.options.get("rubric") or str(a.value)
    ok, reason = judge(out, rubric, ctx.get("input", ""), provider)
    return _r(a, ok, reason)


SCORERS: dict[str, Callable] = {
    "exact": _exact,
    "contains": _contains,
    "not_contains": _not_contains,
    "regex": _regex,
    "max_chars": _max_chars,
    "json_valid": _json_valid,
    "json_field": _json_field,
    "llm_judge": _llm_judge,
}


def score(output: str, assertions: list[Assertion], ctx: dict) -> list[ScoreResult]:
    results = []
    for a in assertions:
        fn = SCORERS.get(a.type)
        if fn is None:
            raise ValueError(f"unknown assertion type '{a.type}'. Available: {sorted(SCORERS)}")
        results.append(fn(output, a, ctx))
    return results


def aggregate(results: list[ScoreResult]) -> tuple[bool, float]:
    """A case passes only if every assertion passes; score is the weighted mean."""
    if not results:
        return True, 1.0
    total = sum(r.weight for r in results) or 1.0
    return all(r.passed for r in results), sum(r.score * r.weight for r in results) / total
