"""Write one summary workbook per sector with live formulas (openpyxl).

Sheets:
  Summary          model vs naive baseline; differences, relative change and interval
                   columns are formulas, the metric values are written from the run
  Cleaning         the cleaning log for this sector; rows removed is a formula
  Tables           the summary tables; share-of-rows is a formula
  Test predictions every held-out row with the model and baseline prediction
"""

from __future__ import annotations

import math

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

HDR_FILL = PatternFill("solid", fgColor="2B3A42")
HDR_FONT = Font(bold=True, color="FFFFFF")
TITLE_FONT = Font(bold=True, size=14)
BOLD = Font(bold=True)
WRAP = Alignment(wrap_text=True, vertical="top")


def _val(v):
    if v is None:
        return None
    if isinstance(v, float) and math.isnan(v):
        return None
    if hasattr(v, "item"):
        return v.item()
    return v


def _header(ws, row: int, labels: list[str]) -> None:
    for j, lab in enumerate(labels, start=1):
        c = ws.cell(row=row, column=j, value=lab)
        c.fill = HDR_FILL
        c.font = HDR_FONT
        c.alignment = Alignment(wrap_text=True, vertical="center")


def _widths(ws, widths: list[int]) -> None:
    for j, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(j)].width = w


def write_sector_workbook(path: str, result, cleaning: pd.DataFrame, note: str) -> None:
    wb = Workbook()

    # Summary
    ws = wb.active
    ws.title = "Summary"
    ws["A1"] = f"{result.name}: model against a naive baseline"
    ws["A1"].font = TITLE_FONT
    ws["A2"] = note
    ws["A3"] = f"Target: {result.target}."
    ws["A4"] = f"Naive baseline: {result.baseline_name}."
    labels = ["Metric", "Direction", "Model", "Naive baseline", "Model minus baseline",
              "Improvement over baseline (positive = model better)",
              "95% interval low (model minus baseline)", "95% interval high (model minus baseline)"]
    _header(ws, 6, labels)
    r0 = 7
    for i, row in enumerate(result.metrics.itertuples(index=False)):
        r = r0 + i
        lower_better = row.direction.startswith("lower")
        ws.cell(r, 1, row.metric)
        ws.cell(r, 2, row.direction)
        ws.cell(r, 3, _val(row.model)).number_format = "0.0000"
        ws.cell(r, 4, _val(row.baseline)).number_format = "0.0000"
        ws.cell(r, 5, f"=C{r}-D{r}").number_format = "0.0000"
        if lower_better:
            ws.cell(r, 6, f'=IF(D{r}=0,"",(D{r}-C{r})/D{r})').number_format = "0.0%"
        else:
            ws.cell(r, 6, f'=IF(D{r}=0,"",(C{r}-D{r})/D{r})').number_format = "0.0%"
        ws.cell(r, 7, _val(row.ci_low)).number_format = "0.0000"
        ws.cell(r, 8, _val(row.ci_high)).number_format = "0.0000"
        for j in range(1, 9):
            ws.cell(r, j).alignment = WRAP
    end = r0 + len(result.metrics)
    ws.cell(end + 1, 1, "Interval: 2.5th to 97.5th percentile of 1,000 paired bootstrap resamples of the "
                        "held-out rows. An interval entirely above zero for a lower-is-better metric means "
                        "the model is worse.").alignment = WRAP
    f = result.facts
    fr = end + 3
    ws.cell(fr, 1, "Data used").font = BOLD
    facts_rows = [("Rows in cleaned table", f.get("rows_available")),
                  ("Training rows", f.get("train_rows")),
                  ("Held-out rows", f.get("test_rows")),
                  ("Training period", f.get("train_period")),
                  ("Held-out period", f.get("test_period"))]
    for k, (lab, v) in enumerate(facts_rows, start=1):
        ws.cell(fr + k, 1, lab)
        ws.cell(fr + k, 3, _val(v))
    _widths(ws, [44, 16, 12, 16, 18, 26, 22, 22])
    ws.freeze_panes = "A7"

    # Cleaning
    wc = wb.create_sheet("Cleaning")
    _header(wc, 1, ["Sector", "Step", "Rows in", "Rows out", "Rows affected", "Rows removed"])
    sub = cleaning[cleaning["sector"] == result.slug].reset_index(drop=True)
    for i, row in enumerate(sub.itertuples(index=False), start=2):
        wc.cell(i, 1, row.sector)
        wc.cell(i, 2, row.step)
        wc.cell(i, 3, int(row.rows_in))
        wc.cell(i, 4, int(row.rows_out))
        wc.cell(i, 5, int(row.rows_affected))
        wc.cell(i, 6, f"=C{i}-D{i}")
    _widths(wc, [18, 52, 12, 12, 14, 14])

    # Tables
    wt = wb.create_sheet("Tables")
    row = 1
    for name, t in result.tables.items():
        wt.cell(row, 1, name.replace("_", " ").capitalize()).font = BOLD
        row += 1
        cols = list(t.columns)
        _header(wt, row, cols)
        first = row + 1
        last = row + len(t)
        n_col = cols.index("n") + 1 if "n" in cols else None
        if n_col is not None:
            ws_col = len(cols) + 1
            c = wt.cell(row, ws_col, "Share of rows")
            c.fill = HDR_FILL
            c.font = HDR_FONT
            letter = get_column_letter(n_col)
            for i, rec in enumerate(t.itertuples(index=False), start=first):
                for j, v in enumerate(rec, start=1):
                    wt.cell(i, j, _val(v))
                wt.cell(i, ws_col, f"={letter}{i}/SUM({letter}${first}:{letter}${last})").number_format = "0.0%"
        else:
            for i, rec in enumerate(t.itertuples(index=False), start=first):
                for j, v in enumerate(rec, start=1):
                    wt.cell(i, j, _val(v))
        row = last + 2
    _widths(wt, [22, 22, 16, 14, 14, 14])

    # Test predictions
    wp = wb.create_sheet("Test predictions")
    preds = result.predictions
    _header(wp, 1, list(preds.columns))
    for i, rec in enumerate(preds.itertuples(index=False), start=2):
        for j, v in enumerate(rec, start=1):
            wp.cell(i, j, _val(v))
    _widths(wp, [16] * len(preds.columns))
    wp.freeze_panes = "A2"

    wb.save(path)
