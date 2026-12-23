import json
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

from kit.run import run

COMMITTED = Path(__file__).resolve().parents[1] / "outputs"
SECTORS = ["retail-demand", "clinic-no-shows", "property-enquiries"]


def test_pipeline_writes_outputs(data_dir, tmp_path):
    run(str(data_dir), str(tmp_path), charts=True)
    for slug in SECTORS:
        assert (tmp_path / f"{slug}_test_predictions.csv").stat().st_size > 0
        assert (tmp_path / f"{slug}-summary.xlsx").stat().st_size > 0
        assert (tmp_path / "charts" / f"{slug}.png").stat().st_size > 5000
    metrics = pd.read_csv(tmp_path / "metrics.csv")
    assert set(metrics["sector"]) == set(SECTORS)
    assert np.isfinite(metrics[["model", "baseline", "difference", "ci_low", "ci_high"]].to_numpy()).all()


def test_no_leakage_train_before_test(data_dir, tmp_path):
    run(str(data_dir), str(tmp_path), charts=False)
    facts = json.loads((tmp_path / "run_facts.json").read_text(encoding="utf-8"))
    for slug, f in facts.items():
        train_end = f["train_period"].split(" to ")[1]
        test_start = f["test_period"].split(" to ")[0]
        assert train_end < test_start, slug


def test_probabilities_and_predictions_are_sane(data_dir, tmp_path):
    run(str(data_dir), str(tmp_path), charts=False)
    for slug in ["clinic-no-shows", "property-enquiries"]:
        p = pd.read_csv(tmp_path / f"{slug}_test_predictions.csv")
        col = "model_prob"
        assert p[col].between(0, 1).all()
        assert len(p) > 100
    r = pd.read_csv(tmp_path / "retail-demand_test_predictions.csv")
    assert (r["model_pred"] >= 0).all()


def test_workbooks_carry_formulas(data_dir, tmp_path):
    run(str(data_dir), str(tmp_path), charts=False)
    for slug in SECTORS:
        wb = openpyxl.load_workbook(tmp_path / f"{slug}-summary.xlsx")
        assert wb.sheetnames == ["Summary", "Cleaning", "Tables", "Test predictions"]
        ws = wb["Summary"]
        assert str(ws["E7"].value).startswith("=C7-D7")
        assert str(ws["F7"].value).startswith("=IF(")


def test_committed_outputs_reproduce(data_dir, tmp_path):
    run(str(data_dir), str(tmp_path), charts=False)
    new = pd.read_csv(tmp_path / "metrics.csv")
    old = pd.read_csv(COMMITTED / "metrics.csv")
    pd.testing.assert_frame_equal(new, old, atol=1e-4, check_exact=False)
