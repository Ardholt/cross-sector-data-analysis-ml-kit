import filecmp

import numpy as np
import pandas as pd

from kit import synthetic as s


def test_generators_are_deterministic():
    pd.testing.assert_frame_equal(s.clinic_appointments(), s.clinic_appointments())
    pd.testing.assert_frame_equal(s.property_enquiries(), s.property_enquiries())
    pd.testing.assert_frame_equal(s.retail_weekly(), s.retail_weekly())


def test_written_inputs_are_repeatable(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    s.write_inputs(str(a))
    s.write_inputs(str(b))
    for name in ["retail_weekly_units.csv", "clinic_appointments.csv", "property_enquiries.csv"]:
        assert filecmp.cmp(a / name, b / name, shallow=False)


def test_shapes_and_planted_damage(tmp_path):
    counts = s.write_inputs(str(tmp_path))
    assert counts["retail_weekly_units"] == 3135   # 5 stores x 4 families x 156 weeks + damage rows
    retail = pd.read_csv(tmp_path / "retail_weekly_units.csv")
    assert len(retail) == counts["retail_weekly_units"]
    assert retail["units_sold"].isna().sum() > 0      # missing counts are present
    assert (retail["units_sold"] < 0).sum() > 0       # sign errors are present


def test_base_rates_are_plausible():
    no_show = s.clinic_appointments()["no_show"].mean()
    viewing = s.property_enquiries()["viewing_booked_7d"].mean()
    assert 0.05 < no_show < 0.25
    assert 0.15 < viewing < 0.5


def test_seasonal_term_is_finite_and_peaks_in_december():
    w = np.arange(1, 53)
    y = s._seasonal(w, 0.5)
    assert np.all(np.isfinite(y))
    assert 48 <= int(w[np.argmax(y)]) <= 50
