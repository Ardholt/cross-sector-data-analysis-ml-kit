"""Cleaning rules for the three input fixtures.

Each step is logged with the rows going in, the rows coming out and the rows it touched,
so the cleaning log can be audited against the raw files. Missing values are kept as
missing here; the models decide how to handle them (training-period medians, or rows
dropped from modelling), and that choice is reported in the outputs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class CleanLog:
    rows: list = field(default_factory=list)

    def add(self, sector: str, step: str, rows_in: int, rows_out: int, rows_affected: int) -> None:
        self.rows.append({"sector": sector, "step": step, "rows_in": int(rows_in),
                          "rows_out": int(rows_out), "rows_affected": int(rows_affected)})

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=["sector", "step", "rows_in", "rows_out", "rows_affected"])


def _dedupe(df: pd.DataFrame, log: CleanLog, sector: str, subset=None) -> pd.DataFrame:
    before = len(df)
    out = df.drop_duplicates(subset=subset).reset_index(drop=True)
    label = ("exact duplicate rows removed" if subset is None
             else f"duplicate {subset[0].replace('_id', ' ID')} values removed")
    log.add(sector, label, before, len(out), before - len(out))
    return out


def clean_retail(raw: pd.DataFrame, log: CleanLog) -> pd.DataFrame:
    sector = "retail-demand"
    n = len(raw)
    df = raw.copy()
    tidy = df["store"].astype(str).str.strip().str.title()
    log.add(sector, "store names trimmed and title-cased", n, n, int((tidy != df["store"]).sum()))
    df["store"] = tidy
    df = _dedupe(df, log, sector)
    neg = df["units_sold"] < 0
    df["units_sold"] = df["units_sold"].astype("float").where(~neg)
    log.add(sector, "negative units set to missing", len(df), len(df), int(neg.sum()))
    log.add(sector, "units missing (kept; see modelling)", len(df), len(df),
            int(df["units_sold"].isna().sum()))
    df["week_start"] = pd.to_datetime(df["week_start"])
    df = df.sort_values(["store", "product_family", "week_start"]).reset_index(drop=True)
    return df


CLINIC_SLOTS = {"morning": "Morning", "afternoon": "Afternoon", "evening": "Evening"}
CLINIC_SMS = {"y": 1, "yes": 1, "n": 0, "no": 0}


def clean_clinic(raw: pd.DataFrame, log: CleanLog) -> pd.DataFrame:
    sector = "clinic-no-shows"
    n = len(raw)
    df = raw.copy()
    df = _dedupe(df, log, sector)
    df = _dedupe(df, log, sector, subset=["appointment_id"])
    slot_raw = df["slot"].astype(str)
    slot = slot_raw.str.strip().str.lower().map(CLINIC_SLOTS)
    log.add(sector, "slot labels trimmed and case-fixed", n, n, int((slot_raw != slot).sum()))
    log.add(sector, "unknown slot labels (should be 0)", n, n, int(slot.isna().sum()))
    df["slot"] = slot
    sms_raw = df["sms_reminder"].astype(str).str.strip()
    sms = sms_raw.str.lower().map(CLINIC_SMS)
    log.add(sector, "SMS reminder Y/N variants mapped to Yes/No", len(df), len(df),
            int((sms_raw != np.where(sms == 1, "Yes", "No")).sum()))
    df["sms"] = sms
    bad_age = ~df["age"].between(0, 110)
    df["age"] = df["age"].astype("float").where(~bad_age)
    log.add(sector, "ages outside 0-110 set to missing", len(df), len(df), int(bad_age.sum()))
    log.add(sector, "travel distance missing (kept; see modelling)", len(df), len(df),
            int(df["travel_km"].isna().sum()))
    df["appointment_date"] = pd.to_datetime(df["appointment_date"])
    return df.sort_values("appointment_date").reset_index(drop=True)


PROPERTY_CHANNELS = {"portal": "Portal", "website": "Website", "phone": "Phone", "referral": "Referral"}


def clean_property(raw: pd.DataFrame, log: CleanLog) -> pd.DataFrame:
    sector = "property-enquiries"
    n = len(raw)
    df = raw.copy()
    df = _dedupe(df, log, sector)
    df = _dedupe(df, log, sector, subset=["enquiry_id"])
    ch_raw = df["channel"].astype(str)
    ch = ch_raw.str.strip().str.lower().map(PROPERTY_CHANNELS)
    log.add(sector, "channel names trimmed and case-fixed", n, n, int((ch_raw != ch).sum()))
    df["channel"] = ch
    neg = df["first_response_hours"] < 0
    df["first_response_hours"] = df["first_response_hours"].astype("float").where(~neg)
    log.add(sector, "negative response hours set to missing", len(df), len(df), int(neg.sum()))
    log.add(sector, "response hours missing (kept; see modelling)", len(df), len(df),
            int(df["first_response_hours"].isna().sum()))
    df["enquiry_date"] = pd.to_datetime(df["enquiry_date"])
    return df.sort_values("enquiry_date").reset_index(drop=True)
