"""Build the end-to-end flow traces (4 flows x 2 examples) -> output/metrics/e2e_flows.{json,md}."""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import pandas as pd

from src.evaluation.flows import build_flows
from src.utils.device import load_config, out_dir
from src.valuation.scoring_service import ScoringService


def fmt(v):
    return ("yes" if v else "no") if isinstance(v, bool) else (f"{v:,.4g}" if isinstance(v, float) and abs(v) < 1 else f"{v:,.2f}" if isinstance(v, float) else str(v))


def render(fl: dict) -> str:
    L = ["# End-to-end flows (holdout examples)", "",
         "Examples are real holdout conversions picked by rule (illustrative, not random); the holdout-wide block at the end is the evidence.", ""]
    for f in fl["flows"]:
        L += [f"## Flow {f['id']} · {f['title']}", "", f"_{f['story']}_", ""]
        for e in f["examples"]:
            L += [f"### {e['label']} (`{e['conversion_id']}`)", ""]
            for s in e["stages"]:
                L += [f"**{s['stage']}** — {s['summary']}", "", "| metric | value |", "|---|---|"] + [f"| {k} | {fmt(v)} |" for k, v in s["metrics"].items()] + [""]
            L += ["**Overall · this example**", "", "| metric | value |", "|---|---|"] + [f"| {k} | {fmt(v)} |" for k, v in e["overall"].items()] + [""]
        L += [f"**Flow {f['id']} overall**", "", "| metric | value |", "|---|---|"] + [f"| {k} | {fmt(v)} |" for k, v in f["overall"].items()] + [""]
    L += ["## Overall · all examples", "", "| metric | value |", "|---|---|"] + [f"| {k} | {fmt(v)} |" for k, v in fl["overall_examples"].items()]
    L += ["", "## Holdout-wide reference", "", "| metric | value |", "|---|---|"] + [f"| {k} | {fmt(v)} |" for k, v in fl["holdout"].items()]
    return "\n".join(L)


def main():
    cfg = load_config()
    svc = ScoringService(cfg)
    ho = pd.read_parquet(out_dir(cfg, "data") / "holdout_scored.parquet")
    rep = json.loads((out_dir(cfg, "metrics") / "evaluation_report.json").read_text())
    fl = build_flows(svc, ho, rep)
    md = out_dir(cfg, "metrics")
    (md / "e2e_flows.json").write_text(json.dumps(fl, indent=2, default=str), encoding="utf-8")
    (md / "e2e_flows.md").write_text(render(fl), encoding="utf-8")
    print("wrote", md / "e2e_flows.json", "and e2e_flows.md")


if __name__ == "__main__":
    main()
