"""Measure how well an LLM judge agrees with human labels (agreement and Cohen's kappa)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from .providers import Provider
from .scorers import judge


@dataclass
class Calibration:
    n: int
    agreement: float
    kappa: float
    confusion: dict[str, int]   # keys: tp, fp, fn, tn (positive = "pass")
    disagreements: list[dict]


def cohens_kappa(human: list[bool], model: list[bool]) -> float:
    n = len(human)
    if n == 0:
        return 0.0
    observed = sum(h == m for h, m in zip(human, model)) / n
    p_h, p_m = sum(human) / n, sum(model) / n
    expected = p_h * p_m + (1 - p_h) * (1 - p_m)
    if expected == 1.0:
        return 1.0 if observed == 1.0 else 0.0
    return (observed - expected) / (1 - expected)


def calibrate(examples: list[dict], provider: Provider, default_rubric: str = "") -> Calibration:
    human, model, bad = [], [], []
    for ex in examples:
        verdict, reason = judge(ex["output"], ex.get("rubric", default_rubric), ex.get("input", ""), provider)
        h = str(ex["human"]).strip().lower() == "pass"
        human.append(h)
        model.append(verdict)
        if h != verdict:
            bad.append({"id": ex.get("id"), "human": h, "judge": verdict, "reason": reason})
    conf = {
        "tp": sum(h and m for h, m in zip(human, model)),
        "fp": sum((not h) and m for h, m in zip(human, model)),
        "fn": sum(h and (not m) for h, m in zip(human, model)),
        "tn": sum((not h) and (not m) for h, m in zip(human, model)),
    }
    n = len(human)
    return Calibration(n, sum(h == m for h, m in zip(human, model)) / n if n else 0.0,
                       cohens_kappa(human, model), conf, bad)


def load_labeled(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text())
