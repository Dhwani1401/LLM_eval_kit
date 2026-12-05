from __future__ import annotations

import html


def markdown_report(run: dict) -> str:
    lines = [f"# Eval report: {run['suite']}", f"_{run['created_at']}_", "",
             "| prompt | model | cases | pass rate | errors | p50 (s) | p95 (s) | cost (USD) |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in run["summary"]:
        lines.append(f"| {r['prompt']} | {r['model']} | {r['cases']} | {r['pass_rate']:.1%} | {r['errors']} "
                     f"| {r['latency_p50_s']:.2f} | {r['latency_p95_s']:.2f} | {r['cost_usd']:.4f} |")
    failures = [x for x in run["results"] if not x["passed"]]
    if failures:
        lines += ["", f"## Failures ({len(failures)})"]
        for x in failures[:50]:
            why = x["error"] or "; ".join(a["reason"] for a in x["assertions"] if not a["passed"])
            lines.append(f"- `{x['prompt_id']}` / `{x['model']}` / `{x['case_id']}`: {why}")
    return "\n".join(lines) + "\n"


def html_report(run: dict) -> str:
    rows = "".join(
        f"<tr><td>{html.escape(r['prompt'])}</td><td>{html.escape(r['model'])}</td><td>{r['cases']}</td>"
        f"<td>{r['pass_rate']:.1%}</td><td>{r['errors']}</td><td>{r['latency_p50_s']:.2f}</td>"
        f"<td>{r['latency_p95_s']:.2f}</td><td>{r['cost_usd']:.4f}</td></tr>" for r in run["summary"]
    )
    return (
        "<!doctype html><meta charset='utf-8'><title>Eval report</title>"
        "<style>body{font:14px system-ui;margin:2rem}table{border-collapse:collapse}"
        "td,th{border:1px solid #ccc;padding:6px 10px;text-align:right}td:nth-child(-n+2),th:nth-child(-n+2){text-align:left}</style>"
        f"<h1>Eval report: {html.escape(run['suite'])}</h1><p>{html.escape(run['created_at'])}</p>"
        "<table><tr><th>prompt</th><th>model</th><th>cases</th><th>pass rate</th><th>errors</th>"
        f"<th>p50 (s)</th><th>p95 (s)</th><th>cost (USD)</th></tr>{rows}</table>"
    )
