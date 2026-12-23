"""The three sector analyses: features, a time-ordered split, a model, a naive baseline.

Each function takes a cleaned table and returns a SectorResult. Every model is fitted on
the training period only (earlier dates) and scored on a later held-out period. Medians
used for imputation come from the training period too.

Naive baselines:
  retail-demand      last week's units for the same store and product ("repeat last week")
  clinic-no-shows    the training-period no-show rate, for every appointment
  property-enquiries the training-period viewing rate, for every enquiry
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import models as m

RETAIL_TEST_WEEKS = 26
TRAIN_SHARE = 0.8
BOOT = 1000


@dataclass
class SectorResult:
    slug: str
    name: str
    target: str
    baseline_name: str
    metrics: pd.DataFrame
    predictions: pd.DataFrame
    tables: dict = field(default_factory=dict)
    facts: dict = field(default_factory=dict)


def _metric_rows(rows: list) -> pd.DataFrame:
    """rows: (label, direction, metric_fn_name, model_value, baseline_value, (lo, hi))."""
    out = []
    for label, direction, model_v, base_v, ci in rows:
        out.append({"metric": label, "direction": direction, "model": model_v,
                    "baseline": base_v, "difference": model_v - base_v,
                    "ci_low": ci[0], "ci_high": ci[1]})
    return pd.DataFrame(out)


def _split_by_date(df: pd.DataFrame, col: str):
    cut = df[col].iloc[int(len(df) * TRAIN_SHARE)]
    return df[df[col] < cut].copy(), df[df[col] >= cut].copy(), cut


def _period(d: pd.DataFrame, col: str) -> tuple[str, str]:
    return str(d[col].min().date()), str(d[col].max().date())


# ---------- retail demand -------------------------------------------------

RETAIL_FEATS = ["lag1", "lag2", "mean4", "promo_flag", "sin_woy", "cos_woy",
                "is_candles", "is_mugs", "is_throws"]


def run_retail(clean: pd.DataFrame) -> SectorResult:
    df = clean.copy()
    g = df.groupby(["store", "product_family"], sort=False)["units_sold"]
    df["lag1"] = g.shift(1)
    df["lag2"] = g.shift(2)
    df["mean4"] = g.transform(lambda s: s.shift(1).rolling(4).mean())
    woy = df["week_start"].dt.isocalendar().week.astype(float).to_numpy()
    df["sin_woy"] = np.sin(2 * np.pi * woy / 52)
    df["cos_woy"] = np.cos(2 * np.pi * woy / 52)
    df["is_candles"] = (df["product_family"] == "Candles").astype(float)
    df["is_mugs"] = (df["product_family"] == "Mugs").astype(float)
    df["is_throws"] = (df["product_family"] == "Throws").astype(float)

    usable = df.dropna(subset=RETAIL_FEATS + ["units_sold"]).copy()
    weeks = np.sort(df["week_start"].unique())
    cut = pd.Timestamp(weeks[-RETAIL_TEST_WEEKS])
    train = usable[usable["week_start"] < cut]
    test = usable[usable["week_start"] >= cut].copy()

    beta = m.fit_ols(train[RETAIL_FEATS].to_numpy(), train["units_sold"].to_numpy())
    y = test["units_sold"].to_numpy(float)
    p_model = np.clip(m.predict_ols(beta, test[RETAIL_FEATS].to_numpy()), 0, None)
    p_base = test["lag1"].to_numpy(float)

    metrics = _metric_rows([
        ("Mean absolute error (units per series-week)", "lower is better",
         m.mae(y, p_model), m.mae(y, p_base),
         m.bootstrap_difference(y, p_model, p_base, m.mae, BOOT, seed=1)),
        ("Root mean squared error (units)", "lower is better",
         m.rmse(y, p_model), m.rmse(y, p_base),
         m.bootstrap_difference(y, p_model, p_base, m.rmse, BOOT, seed=2)),
    ])

    preds = pd.DataFrame({
        "week_start": test["week_start"].dt.strftime("%Y-%m-%d").to_numpy(),
        "store": test["store"].to_numpy(),
        "product_family": test["product_family"].to_numpy(),
        "promo_flag": test["promo_flag"].to_numpy(),
        "units_actual": y,
        "model_pred": np.round(p_model, 2),
        "baseline_pred": p_base,
    })

    weekly = preds.groupby("week_start")[["units_actual", "model_pred", "baseline_pred"]].sum().reset_index()

    train_for_eda = df[df["week_start"] < cut]
    fam = (train_for_eda.groupby(["product_family", "promo_flag"])["units_sold"]
           .agg(mean_units="mean", n="count").reset_index())
    fam["mean_units"] = fam["mean_units"].round(2)
    coef = pd.DataFrame({"feature": ["intercept"] + RETAIL_FEATS, "coefficient": np.round(beta, 4)})

    tr_from, tr_to = _period(train, "week_start")
    te_from, te_to = _period(test, "week_start")
    return SectorResult(
        slug="retail-demand", name="Tallow Lane Homewares (invented)",
        target="units sold per store and product family, per week",
        baseline_name="last week's units, same store and product",
        metrics=metrics, predictions=preds,
        tables={"units_by_family_and_promo": fam, "ols_coefficients": coef,
                "test_weeks_totals": weekly},
        facts={"rows_available": int(len(df)), "rows_modelled": int(len(usable)),
               "rows_dropped_missing_features": int(len(df) - len(usable)),
               "train_rows": int(len(train)), "test_rows": int(len(test)),
               "train_period": f"{tr_from} to {tr_to}", "test_period": f"{te_from} to {te_to}",
               "series": int(df.groupby(["store", "product_family"]).ngroups),
               "test_weeks": RETAIL_TEST_WEEKS})


# ---------- clinic no-shows -----------------------------------------------

CLINIC_FEATS = ["lead_time_days", "age", "prior_visits", "prior_no_shows", "sms", "travel_km",
                "slot_afternoon", "slot_evening", "monday"]


def _binary_metrics(y, p_model, p_base, boot_seed: int) -> pd.DataFrame:
    return _metric_rows([
        ("Log loss (lower is better)", "lower is better",
         m.log_loss(y, p_model), m.log_loss(y, p_base),
         m.bootstrap_difference(y, p_model, p_base, m.log_loss, BOOT, seed=boot_seed)),
        ("Brier score (lower is better)", "lower is better",
         m.brier(y, p_model), m.brier(y, p_base),
         m.bootstrap_difference(y, p_model, p_base, m.brier, BOOT, seed=boot_seed + 1)),
        ("ROC AUC (higher is better)", "higher is better",
         m.auc(y, p_model), m.auc(y, p_base),
         m.bootstrap_difference(y, p_model, p_base, m.auc, BOOT, seed=boot_seed + 2)),
    ])


def _calibration(y, p, groups: int = 10) -> pd.DataFrame:
    bins = pd.qcut(pd.Series(p), groups, labels=False, duplicates="drop")
    t = pd.DataFrame({"decile": bins.to_numpy() + 1, "pred": p, "y": y})
    out = t.groupby("decile").agg(predicted_rate=("pred", "mean"), observed_rate=("y", "mean"),
                                  n=("y", "count")).reset_index()
    return out.round(4)


def run_clinic(clean: pd.DataFrame) -> SectorResult:
    df = clean.copy()
    train, test, cut = _split_by_date(df, "appointment_date")
    med = train[["age", "travel_km"]].median()

    def feats(d: pd.DataFrame) -> np.ndarray:
        out = pd.DataFrame({
            "lead_time_days": d["lead_time_days"].astype(float),
            "age": d["age"].fillna(med["age"]),
            "prior_visits": d["prior_visits"].astype(float),
            "prior_no_shows": d["prior_no_shows"].astype(float),
            "sms": d["sms"].astype(float),
            "travel_km": d["travel_km"].fillna(med["travel_km"]),
            "slot_afternoon": (d["slot"] == "Afternoon").astype(float),
            "slot_evening": (d["slot"] == "Evening").astype(float),
            "monday": (d["appointment_date"].dt.dayofweek == 0).astype(float),
        })
        return out[CLINIC_FEATS].to_numpy(float)

    X_tr, X_te = feats(train), feats(test)
    mu, sd = m.standardise(X_tr)
    beta = m.fit_logistic((X_tr - mu) / sd, train["no_show"].to_numpy())
    y = test["no_show"].to_numpy(int)
    p_model = m.predict_logistic(beta, (X_te - mu) / sd)
    base_rate = float(train["no_show"].mean())
    p_base = np.full(len(test), base_rate)

    preds = pd.DataFrame({
        "appointment_id": test["appointment_id"].to_numpy(),
        "appointment_date": test["appointment_date"].dt.strftime("%Y-%m-%d").to_numpy(),
        "no_show_actual": y,
        "model_prob": np.round(p_model, 4),
        "baseline_prob": round(base_rate, 4),
    })

    tr = train.copy()
    tr["prior_group"] = np.minimum(tr["prior_no_shows"], 3).map({0: "0", 1: "1", 2: "2", 3: "3 or more"})
    rate_rows = []
    for factor, col in [("Appointment slot", "slot"), ("SMS reminder", "sms_reminder"),
                        ("Prior no-shows", "prior_group")]:
        g = tr.groupby(col)["no_show"].agg(no_show_rate="mean", n="count").reset_index()
        g.insert(0, "factor", factor)
        g = g.rename(columns={col: "level"})
        g["level"] = g["level"].astype(str)
        rate_rows.append(g)
    rates = pd.concat(rate_rows, ignore_index=True)
    rates["no_show_rate"] = rates["no_show_rate"].round(4)
    coef = pd.DataFrame({"feature": ["intercept"] + CLINIC_FEATS,
                         "coefficient_per_sd": np.round(beta, 4)})

    tr_from, tr_to = _period(train, "appointment_date")
    te_from, te_to = _period(test, "appointment_date")
    return SectorResult(
        slug="clinic-no-shows", name="Bramble Court Physiotherapy (invented)",
        target="appointment ends as a no-show (1) or is attended (0)",
        baseline_name="training-period no-show rate for every appointment",
        metrics=_binary_metrics(y, p_model, p_base, boot_seed=10),
        predictions=preds,
        tables={"no_show_rate_by_factor": rates, "logistic_coefficients": coef,
                "calibration_deciles": _calibration(y, p_model)},
        facts={"rows_available": int(len(df)), "train_rows": int(len(train)),
               "test_rows": int(len(test)), "train_period": f"{tr_from} to {tr_to}",
               "test_period": f"{te_from} to {te_to}", "base_rate_train": round(base_rate, 4),
               "test_no_show_rate": round(float(y.mean()), 4),
               "age_missing_filled": int(test["age"].isna().sum() + train["age"].isna().sum()),
               "travel_missing_filled": int(test["travel_km"].isna().sum() + train["travel_km"].isna().sum())})


# ---------- property enquiries --------------------------------------------

PROP_FEATS = ["log_response", "bedrooms", "rent_100", "listing_age_days",
              "is_phone", "is_website", "is_referral"]
RESPONSE_BANDS = [0, 2, 8, 24, 72, np.inf]
RESPONSE_LABELS = ["up to 2h", "2-8h", "8-24h", "24-72h", "over 72h"]


def run_property(clean: pd.DataFrame) -> SectorResult:
    df = clean.copy()
    train, test, cut = _split_by_date(df, "enquiry_date")
    med_resp = train["first_response_hours"].median()

    def feats(d: pd.DataFrame) -> np.ndarray:
        out = pd.DataFrame({
            "log_response": np.log1p(d["first_response_hours"].fillna(med_resp)),
            "bedrooms": d["bedrooms"].astype(float),
            "rent_100": d["monthly_rent_gbp"].astype(float) / 100.0,
            "listing_age_days": d["listing_age_days"].astype(float),
            "is_phone": (d["channel"] == "Phone").astype(float),
            "is_website": (d["channel"] == "Website").astype(float),
            "is_referral": (d["channel"] == "Referral").astype(float),
        })
        return out[PROP_FEATS].to_numpy(float)

    X_tr, X_te = feats(train), feats(test)
    mu, sd = m.standardise(X_tr)
    beta = m.fit_logistic((X_tr - mu) / sd, train["viewing_booked_7d"].to_numpy())
    y = test["viewing_booked_7d"].to_numpy(int)
    p_model = m.predict_logistic(beta, (X_te - mu) / sd)
    base_rate = float(train["viewing_booked_7d"].mean())
    p_base = np.full(len(test), base_rate)

    preds = pd.DataFrame({
        "enquiry_id": test["enquiry_id"].to_numpy(),
        "enquiry_date": test["enquiry_date"].dt.strftime("%Y-%m-%d").to_numpy(),
        "viewing_actual": y,
        "model_prob": np.round(p_model, 4),
        "baseline_prob": round(base_rate, 4),
    })

    tr = train.copy()
    tr["response_band"] = pd.cut(tr["first_response_hours"], RESPONSE_BANDS,
                                 labels=RESPONSE_LABELS).astype(str).replace("nan", "missing")
    rate_rows = []
    for factor, col in [("First response time", "response_band"), ("Channel", "channel")]:
        g = tr.groupby(col)["viewing_booked_7d"].agg(viewing_rate="mean", n="count").reset_index()
        g.insert(0, "factor", factor)
        g = g.rename(columns={col: "level"})
        g["level"] = g["level"].astype(str)
        rate_rows.append(g)
    rates = pd.concat(rate_rows, ignore_index=True)
    rates["viewing_rate"] = rates["viewing_rate"].round(4)
    coef = pd.DataFrame({"feature": ["intercept"] + PROP_FEATS,
                         "coefficient_per_sd": np.round(beta, 4)})

    tr_from, tr_to = _period(train, "enquiry_date")
    te_from, te_to = _period(test, "enquiry_date")
    return SectorResult(
        slug="property-enquiries", name="Kettle Row Lettings (invented)",
        target="a viewing is booked within 7 days of the enquiry (1) or not (0)",
        baseline_name="training-period viewing rate for every enquiry",
        metrics=_binary_metrics(y, p_model, p_base, boot_seed=20),
        predictions=preds,
        tables={"viewing_rate_by_factor": rates, "logistic_coefficients": coef,
                "calibration_deciles": _calibration(y, p_model)},
        facts={"rows_available": int(len(df)), "train_rows": int(len(train)),
               "test_rows": int(len(test)), "train_period": f"{tr_from} to {tr_to}",
               "test_period": f"{te_from} to {te_to}", "base_rate_train": round(base_rate, 4),
               "test_viewing_rate": round(float(y.mean()), 4),
               "response_missing_filled": int(test["first_response_hours"].isna().sum()
                                              + train["first_response_hours"].isna().sum())})


ALL_SECTORS = (("retail", run_retail), ("clinic", run_clinic), ("property", run_property))
