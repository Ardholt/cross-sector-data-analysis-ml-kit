import pandas as pd

from kit import synthetic as s
from kit.clean import CleanLog, clean_clinic, clean_property, clean_retail


def _load(data_dir, name):
    return pd.read_csv(data_dir / name)


def test_retail_cleaning(data_dir):
    log = CleanLog()
    out = clean_retail(_load(data_dir, "retail_weekly_units.csv"), log)
    assert set(out["store"]) == set(s.RETAIL_STORES)               # case and spaces fixed
    assert not out.duplicated(["store", "product_family", "week_start"]).any()
    assert (out["units_sold"].dropna() >= 0).all()                  # negatives became missing
    assert out["units_sold"].isna().any()                           # missing kept for modelling
    assert pd.api.types.is_datetime64_any_dtype(out["week_start"])


def test_clinic_cleaning(data_dir):
    log = CleanLog()
    out = clean_clinic(_load(data_dir, "clinic_appointments.csv"), log)
    assert set(out["slot"].dropna()) == {"Morning", "Afternoon", "Evening"}
    assert set(out["sms"].dropna().unique()) <= {0, 1}
    assert out["appointment_id"].is_unique
    assert out["age"].dropna().between(0, 110).all()
    assert out["travel_km"].isna().any()


def test_property_cleaning(data_dir):
    log = CleanLog()
    out = clean_property(_load(data_dir, "property_enquiries.csv"), log)
    assert set(out["channel"]) == {"Portal", "Website", "Phone", "Referral"}
    assert out["enquiry_id"].is_unique
    assert (out["first_response_hours"].dropna() >= 0).all()


def test_cleaning_log_is_consistent(data_dir):
    log = CleanLog()
    clean_retail(_load(data_dir, "retail_weekly_units.csv"), log)
    clean_clinic(_load(data_dir, "clinic_appointments.csv"), log)
    clean_property(_load(data_dir, "property_enquiries.csv"), log)
    frame = log.to_frame()
    assert (frame["rows_out"] <= frame["rows_in"]).all()
    assert (frame["rows_affected"] >= 0).all()
    dup = frame[frame["step"].str.contains("duplicate")]
    assert (dup["rows_in"] - dup["rows_out"] >= 0).all()
