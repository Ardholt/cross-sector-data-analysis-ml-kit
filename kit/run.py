"""Run the whole pipeline: read the input fixtures, clean, model, write outputs.

Usage:  python -m kit.run --data data/raw --out outputs [--no-charts]

Outputs (all written inside --out):
  cleaning_log.csv                    every cleaning step, per sector
  metrics.csv                         model, baseline, difference and interval, per metric
  run_facts.json                      rows, periods and counts used by each sector
  <sector>_test_predictions.csv       every held-out row
  <sector>-summary.xlsx               summary workbook with formulas (one per sector)
  charts/<sector>.png                 one chart per sector (unless --no-charts)
"""

from __future__ import annotations

import argparse
import json
import os

import pandas as pd

from .clean import CleanLog, clean_clinic, clean_property, clean_retail
from .sectors import run_clinic, run_property, run_retail
from .workbook import write_sector_workbook

NOTE = ("Synthetic data for an invented business. Every record is generated; the effects in the data "
        "were planted by the generator, so these results show how the pipeline behaves, not how a "
        "real business would perform.")

INPUTS = {"retail": "retail_weekly_units.csv", "clinic": "clinic_appointments.csv",
          "property": "property_enquiries.csv"}


def run(data_dir: str, out_dir: str, charts: bool = True) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    log = CleanLog()
    raw = {k: pd.read_csv(os.path.join(data_dir, v)) for k, v in INPUTS.items()}
    cleaned = {
        "retail": clean_retail(raw["retail"], log),
        "clinic": clean_clinic(raw["clinic"], log),
        "property": clean_property(raw["property"], log),
    }
    results = {
        "retail": run_retail(cleaned["retail"]),
        "clinic": run_clinic(cleaned["clinic"]),
        "property": run_property(cleaned["property"]),
    }
    cleaning = log.to_frame()
    cleaning.to_csv(os.path.join(out_dir, "cleaning_log.csv"), index=False)

    metric_frames = []
    for key, r in results.items():
        mt = r.metrics.copy()
        mt.insert(0, "sector", r.slug)
        metric_frames.append(mt)
        r.predictions.to_csv(os.path.join(out_dir, f"{r.slug}_test_predictions.csv"), index=False)
        write_sector_workbook(os.path.join(out_dir, f"{r.slug}-summary.xlsx"), r, cleaning, NOTE)
    pd.concat(metric_frames, ignore_index=True).to_csv(
        os.path.join(out_dir, "metrics.csv"), index=False, float_format="%.4f")

    facts = {r.slug: r.facts for r in results.values()}
    with open(os.path.join(out_dir, "run_facts.json"), "w", encoding="utf-8") as fh:
        json.dump(facts, fh, indent=2, default=str)

    if charts:
        from . import charts as ch
        cdir = os.path.join(out_dir, "charts")
        os.makedirs(cdir, exist_ok=True)
        ch.retail_chart(results["retail"].tables["test_weeks_totals"],
                        os.path.join(cdir, "retail-demand.png"))
        ch.clinic_chart(results["clinic"].tables["calibration_deciles"],
                        results["clinic"].facts["base_rate_train"],
                        os.path.join(cdir, "clinic-no-shows.png"))
        ch.property_chart(results["property"].tables["viewing_rate_by_factor"],
                          os.path.join(cdir, "property-enquiries.png"))
    return {"results": results, "cleaning": cleaning}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Run the cross-sector analysis pipeline.")
    ap.add_argument("--data", default="data/raw")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--no-charts", action="store_true")
    args = ap.parse_args(argv)
    out = run(args.data, args.out, charts=not args.no_charts)
    for key, r in out["results"].items():
        print(f"== {r.name}: {r.target}")
        print(r.metrics.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print(f"   train {r.facts['train_rows']} rows ({r.facts['train_period']}), "
              f"test {r.facts['test_rows']} rows ({r.facts['test_period']})")


if __name__ == "__main__":
    main()
