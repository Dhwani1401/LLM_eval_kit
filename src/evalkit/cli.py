from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .calibrate import calibrate, load_labeled
from .compare import compare_runs
from .config import load_suite
from .providers import get_provider
from .report import html_report, markdown_report
from .runner import run_suite


def _load(path: str) -> dict:
    return json.loads(Path(path).read_text())


def cmd_run(args) -> int:
    run = run_suite(load_suite(args.suite), workers=args.workers)
    Path(args.out).write_text(json.dumps(run, indent=2))
    print(markdown_report(run))
    print(f"Saved run to {args.out}")
    return 0


def cmd_report(args) -> int:
    run = _load(args.run)
    Path(args.html).write_text(html_report(run)) if args.html else print(markdown_report(run))
    return 0


def cmd_compare(args) -> int:
    c = compare_runs(_load(args.baseline), _load(args.current), args.max_drop)
    for d in c.deltas:
        flag = "REGRESSED" if d["regressed"] else "ok"
        print(f"{d['prompt']} / {d['model']}: {d['baseline']:.1%} -> {d['current']:.1%} "
              f"({d['delta']:+.1%}) cost {d['cost_delta_usd']:+.4f} USD [{flag}]")
    for r in c.regressions:
        print(f"  regression: {r['prompt']} / {r['model']} / {r['case']}")
    return 1 if c.failed else 0


def cmd_calibrate(args) -> int:
    data = load_labeled(args.labeled)
    cal = calibrate(data["examples"], get_provider(args.judge), data.get("rubric", ""))
    print(f"n={cal.n}  agreement={cal.agreement:.1%}  cohen_kappa={cal.kappa:.3f}  confusion={cal.confusion}")
    for d in cal.disagreements[:20]:
        print(f"  disagreement {d['id']}: human={d['human']} judge={d['judge']} ({d['reason']})")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="evalkit", description="Evals for LLM apps")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run a suite")
    r.add_argument("suite"); r.add_argument("--out", default="run.json"); r.add_argument("--workers", type=int, default=8)
    r.set_defaults(fn=cmd_run)

    rp = sub.add_parser("report", help="render a saved run")
    rp.add_argument("run"); rp.add_argument("--html")
    rp.set_defaults(fn=cmd_report)

    c = sub.add_parser("compare", help="compare two runs; exits 1 on regression")
    c.add_argument("baseline"); c.add_argument("current"); c.add_argument("--max-drop", type=float, default=0.0)
    c.set_defaults(fn=cmd_compare)

    k = sub.add_parser("calibrate", help="measure judge agreement with human labels")
    k.add_argument("labeled"); k.add_argument("--judge", required=True, help="e.g. anthropic:<model-id>")
    k.set_defaults(fn=cmd_calibrate)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
