"""Seeded synthetic data for three invented businesses.

The businesses (Tallow Lane Homewares, Bramble Court Physiotherapy and Kettle Row
Lettings), their stores, clinic and branch are invented. Every person, record and
number here is generated. The generator plants simple, stated effects so that the
models have something to find. The size of each effect is a choice made in this file,
not a measurement of any real market.

The generator also adds the kinds of damage real exports have (duplicate rows,
missing values, sign errors, spelling variants) so that the cleaning step is exercised.

Usage:  python -m kit.synthetic --out data/raw --seed 20261223
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

SEED = 20261223

# Retail: weekly units per store and product family.
RETAIL_STORES = {"North Mill": 1.20, "Quay Street": 0.90, "Ferry Lane": 1.00,
                 "Old Market": 0.70, "Hollin Green": 1.10}
RETAIL_FAMILIES = {"Candles": 22.0, "Mugs": 14.0, "Throws": 6.0, "Planters": 9.0}
RETAIL_SEASONAL = {"Candles": 0.55, "Throws": 0.60, "Mugs": 0.15, "Planters": 0.25}
RETAIL_START = "2023-01-02"
RETAIL_WEEKS = 156

# Clinic and property: daily records over two years from this date.
DAILY_START = pd.Timestamp("2024-01-01")
DAILY_DAYS = 730
CLINIC_N = 4000
PROPERTY_N = 2500


def _seasonal(week_of_year: np.ndarray, amplitude: float) -> np.ndarray:
    """Demand multiplier peaking in early December (ISO week 49)."""
    return 1.0 + amplitude * np.cos(2 * np.pi * (week_of_year - 49) / 52)


def retail_weekly(seed: int = SEED) -> pd.DataFrame:
    """Clean weekly units by store and product family, before damage is added."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(RETAIL_START, periods=RETAIL_WEEKS, freq="W-MON")
    woy = dates.isocalendar().week.to_numpy().astype(int)
    rows = []
    for store, scale in RETAIL_STORES.items():
        for fam, base in RETAIL_FAMILIES.items():
            level = base * scale * np.exp(rng.normal(0, 0.10))
            promo = rng.random(RETAIL_WEEKS) < 0.08  # planned promotions, known in advance
            ar = 0.0
            for t in range(RETAIL_WEEKS):
                ar = 0.5 * ar + rng.normal(0, 0.12)  # week-to-week persistence
                lam = (level * _seasonal(woy[t], RETAIL_SEASONAL[fam])
                       * (1.35 if promo[t] else 1.0) * np.exp(ar))
                rows.append({"week_start": dates[t].strftime("%Y-%m-%d"), "store": store,
                             "product_family": fam, "units_sold": int(rng.poisson(lam)),
                             "promo_flag": int(promo[t])})
    return pd.DataFrame(rows)


def clinic_appointments(seed: int = SEED) -> pd.DataFrame:
    """Appointments with a no-show flag. Planted effects: lead time, prior no-shows,
    SMS reminder, evening slot, travel distance, age and Monday appointments."""
    rng = np.random.default_rng(seed + 1)
    n = CLINIC_N
    lead = rng.gamma(2.0, 9.0, n).round().astype(int)
    appt = DAILY_START + pd.to_timedelta(rng.integers(0, DAILY_DAYS, n), unit="D")
    booked = appt - pd.to_timedelta(lead, unit="D")
    age = rng.normal(47, 17, n).clip(18, 95).round().astype(int)
    prior = rng.poisson(2.0, n)
    prior_ns = rng.binomial(prior, 0.2)
    sms = rng.random(n) < 0.6
    slot = rng.choice(["Morning", "Afternoon", "Evening"], n, p=[0.45, 0.40, 0.15])
    travel = rng.gamma(2.0, 4.0, n).round(1)
    monday = np.asarray(appt.dayofweek == 0)
    logit = (-2.4 + 0.02 * lead + 0.30 * np.minimum(prior_ns, 3) - 0.70 * sms
             + 0.55 * (slot == "Evening") + 0.02 * travel - 0.012 * (age - 47)
             + 0.25 * monday)
    p = 1 / (1 + np.exp(-logit))
    no_show = (rng.random(n) < p).astype(int)
    return pd.DataFrame({
        "appointment_id": [f"CL-{i:05d}" for i in range(1, n + 1)],
        "booked_on": booked.strftime("%Y-%m-%d"),
        "appointment_date": appt.strftime("%Y-%m-%d"),
        "lead_time_days": lead,
        "age": age,
        "prior_visits": prior,
        "prior_no_shows": prior_ns,
        "sms_reminder": np.where(sms, "Yes", "No"),
        "slot": slot,
        "travel_km": travel,
        "no_show": no_show,
    })


def property_enquiries(seed: int = SEED) -> pd.DataFrame:
    """Lettings enquiries with a flag for a viewing booked within 7 days.
    Planted effects: first-response time, phone channel, bedrooms, rent, listing age."""
    rng = np.random.default_rng(seed + 2)
    n = PROPERTY_N
    date = DAILY_START + pd.to_timedelta(rng.integers(0, DAILY_DAYS, n), unit="D")
    channel = rng.choice(["Portal", "Website", "Phone", "Referral"], n, p=[0.5, 0.3, 0.12, 0.08])
    bedrooms = rng.choice([1, 2, 3, 4], n, p=[0.3, 0.4, 0.2, 0.1])
    rent = (650 + 350 * bedrooms + rng.normal(0, 180, n)).clip(550, 2800).round(0)
    listing_age = rng.gamma(1.5, 14.0, n).round().astype(int)
    response_h = rng.lognormal(mean=2.0, sigma=1.0, size=n).round(1)
    logit = (-0.2 - 0.4 * np.log1p(response_h) + 0.6 * (channel == "Phone")
             + 0.25 * (bedrooms >= 2) - 0.0008 * (rent - 1200) - 0.004 * listing_age)
    p = 1 / (1 + np.exp(-logit))
    viewing = (rng.random(n) < p).astype(int)
    return pd.DataFrame({
        "enquiry_id": [f"PE-{i:05d}" for i in range(1, n + 1)],
        "enquiry_date": date.strftime("%Y-%m-%d"),
        "channel": channel,
        "bedrooms": bedrooms,
        "monthly_rent_gbp": rent,
        "listing_age_days": listing_age,
        "first_response_hours": response_h,
        "viewing_booked_7d": viewing,
    })


def _dirty_retail(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    df = df.copy()
    df["units_sold"] = df["units_sold"].astype("Int64")
    n = len(df)
    neg = rng.choice(n, size=int(0.004 * n), replace=False)
    df.loc[neg, "units_sold"] = -df.loc[neg, "units_sold"]          # sign errors on returns
    miss = rng.choice(np.setdiff1d(np.arange(n), neg), size=int(0.012 * n), replace=False)
    df.loc[miss, "units_sold"] = pd.NA                               # missing counts
    odd = rng.choice(n, size=int(0.02 * n), replace=False)
    df.loc[odd, "store"] = df.loc[odd, "store"].str.upper() + " "   # spelling/case variants
    dup = rng.choice(n, size=int(0.005 * n), replace=False)
    return pd.concat([df, df.iloc[dup]], ignore_index=True)        # exports that repeat rows


def _dirty_clinic(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    df = df.copy()
    n = len(df)
    df["travel_km"] = df["travel_km"].astype(float)
    df.loc[rng.choice(n, size=int(0.03 * n), replace=False), "travel_km"] = np.nan
    df.loc[rng.choice(n, size=int(0.005 * n), replace=False), "age"] += 200  # typo: 247 etc.
    odd = rng.choice(n, size=int(0.02 * n), replace=False)
    df.loc[odd, "slot"] = df.loc[odd, "slot"].str.lower() + " "
    yn = rng.choice(n, size=int(0.03 * n), replace=False)
    df.loc[yn, "sms_reminder"] = df.loc[yn, "sms_reminder"].str[0]  # "Y" / "N"
    dup = rng.choice(n, size=int(0.005 * n), replace=False)
    return pd.concat([df, df.iloc[dup]], ignore_index=True)


def _dirty_property(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    df = df.copy()
    n = len(df)
    df["first_response_hours"] = df["first_response_hours"].astype(float)
    neg = rng.choice(n, size=int(0.005 * n), replace=False)
    df.loc[neg, "first_response_hours"] = -df.loc[neg, "first_response_hours"]
    rest = np.setdiff1d(np.arange(n), neg)
    df.loc[rng.choice(rest, size=int(0.02 * n), replace=False), "first_response_hours"] = np.nan
    odd = rng.choice(n, size=int(0.015 * n), replace=False)
    df.loc[odd, "channel"] = df.loc[odd, "channel"].str.upper() + " "
    dup = rng.choice(n, size=int(0.005 * n), replace=False)
    return pd.concat([df, df.iloc[dup]], ignore_index=True)


def write_inputs(out_dir: str, seed: int = SEED) -> dict:
    """Write the three input fixtures (with damage) and return their row counts."""
    os.makedirs(out_dir, exist_ok=True)
    frames = {
        "retail_weekly_units": _dirty_retail(retail_weekly(seed), np.random.default_rng(seed + 10)),
        "clinic_appointments": _dirty_clinic(clinic_appointments(seed), np.random.default_rng(seed + 11)),
        "property_enquiries": _dirty_property(property_enquiries(seed), np.random.default_rng(seed + 12)),
    }
    counts = {}
    for name, df in frames.items():
        df.to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)
        counts[name] = len(df)
    return counts


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args(argv)
    for name, n in write_inputs(args.out, args.seed).items():
        print(f"{name}: {n} rows")


if __name__ == "__main__":
    main()
