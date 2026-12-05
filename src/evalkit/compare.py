from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Comparison:
    deltas: list[dict]            # per (prompt, model): baseline vs current pass rate
    regressions: list[dict]       # cases that passed in baseline and fail now
    improvements: list[dict]
    failed: bool                  # True when any config dropped by more than max_drop


def compare_runs(baseline: dict, current: dict, max_drop: float = 0.0) -> Comparison:
    base_sum = {(r["prompt"], r["model"]): r for r in baseline["summary"]}
    deltas, failed = [], False
    for r in current["summary"]:
        key = (r["prompt"], r["model"])
        b = base_sum.get(key)
        if b is None:
            continue  # new config, nothing to compare against
        d = r["pass_rate"] - b["pass_rate"]
        regressed = d < -max_drop - 1e-9
        failed = failed or regressed
        deltas.append({
            "prompt": key[0], "model": key[1], "baseline": b["pass_rate"], "current": r["pass_rate"],
            "delta": d, "cost_delta_usd": r["cost_usd"] - b["cost_usd"],
            "p95_delta_s": r["latency_p95_s"] - b["latency_p95_s"], "regressed": regressed,
        })

    base_cases = {(x["prompt_id"], x["model"], x["case_id"]): x for x in baseline["results"]}
    regressions, improvements = [], []
    for x in current["results"]:
        b = base_cases.get((x["prompt_id"], x["model"], x["case_id"]))
        if b is None:
            continue
        item = {"prompt": x["prompt_id"], "model": x["model"], "case": x["case_id"]}
        if b["passed"] and not x["passed"]:
            regressions.append(item)
        elif not b["passed"] and x["passed"]:
            improvements.append(item)
    return Comparison(deltas, regressions, improvements, failed)
