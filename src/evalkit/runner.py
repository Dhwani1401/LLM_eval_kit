from __future__ import annotations

import statistics
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

from .config import render
from .models import Suite
from .providers import Provider, get_provider
from .scorers import aggregate, score


@dataclass
class CaseResult:
    prompt_id: str
    model: str
    case_id: str
    output: str
    passed: bool
    score: float
    assertions: list[dict] = field(default_factory=list)
    latency_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    error: str | None = None


def cost_of(suite: Suite, model: str, in_tok: int, out_tok: int) -> float:
    p = suite.pricing.get(model, {})
    return (in_tok * p.get("input_per_mtok", 0.0) + out_tok * p.get("output_per_mtok", 0.0)) / 1_000_000


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = min(len(s) - 1, max(0, round(pct / 100 * (len(s) - 1))))
    return s[k]


def _run_one(suite: Suite, prompt, model: str, case, provider: Provider, judge: Provider | None) -> CaseResult:
    try:
        rendered = render(prompt.template, case.vars)
    except KeyError as e:
        return CaseResult(prompt.id, model, case.id, "", False, 0.0, error=f"template error: {e}")

    comp = provider.complete(rendered, prompt.system, suite.max_tokens, suite.temperature)
    cost = cost_of(suite, model, comp.input_tokens, comp.output_tokens)
    if comp.error:
        return CaseResult(prompt.id, model, case.id, "", False, 0.0, latency_s=comp.latency_s, cost_usd=cost, error=comp.error)

    results = score(comp.text, case.asserts, {"judge": judge, "input": rendered})
    passed, sc = aggregate(results)
    return CaseResult(
        prompt.id, model, case.id, comp.text, passed, sc,
        assertions=[asdict(r) for r in results], latency_s=comp.latency_s,
        input_tokens=comp.input_tokens, output_tokens=comp.output_tokens, cost_usd=cost,
    )


def summarize(results: list[CaseResult]) -> list[dict]:
    groups: dict[tuple[str, str], list[CaseResult]] = {}
    for r in results:
        groups.setdefault((r.prompt_id, r.model), []).append(r)
    rows = []
    for (pid, model), rs in sorted(groups.items()):
        lat = [r.latency_s for r in rs if not r.error]
        rows.append({
            "prompt": pid, "model": model, "cases": len(rs),
            "pass_rate": sum(r.passed for r in rs) / len(rs),
            "mean_score": statistics.fmean(r.score for r in rs),
            "errors": sum(1 for r in rs if r.error),
            "latency_p50_s": percentile(lat, 50), "latency_p95_s": percentile(lat, 95),
            "cost_usd": sum(r.cost_usd for r in rs),
        })
    return rows


def run_suite(suite: Suite, workers: int = 8) -> dict:
    providers = {m: get_provider(m) for m in suite.models}
    judge = get_provider(suite.judge_model) if suite.judge_model else None

    jobs = [(p, m, c) for p in suite.prompts for m in suite.models for c in suite.cases]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda j: _run_one(suite, j[0], j[1], j[2], providers[j[1]], judge), jobs))

    return {
        "suite": suite.name,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "summary": summarize(results),
        "results": [asdict(r) for r in results],
    }
