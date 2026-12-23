"""Tests for the partner-history features: hand-computed values and no read of transfers after day t."""

import numpy as np
import pandas as pd
import pytest

from earlymule.features.partner_history import FEATURES, features_for_days


def stream() -> pd.DataFrame:
    """Account 6: paid by 5 on days 1, 4, 10 (30 on day 10) and by 1 on day 9 (90); pays 7 on day 10, first on day 2."""
    return pd.DataFrame({"src": [5, 6, 5, 1, 5, 5, 6], "dst": [6, 7, 6, 6, 6, 6, 7], "day": [1, 2, 4, 9, 10, 10, 10],
                         "amount": [10.0, 5.0, 10.0, 90.0, 10.0, 20.0, 40.0]})


def test_hand_values():
    """Shares, ages and gap regularity of account 6 on day 10."""
    f = features_for_days(stream(), [10]).set_index("acct_id")
    # Window (3, 10]: pair 5 -> 6 moved 40 (days 4, 10; age 9, recurring), pair 1 -> 6 moved 90 (age 1, fresh)
    assert f.loc[6, "ph_in_amt_fresh_share"] == pytest.approx(90 / 130)
    assert f.loc[6, "ph_in_amt_recurring_share"] == pytest.approx(40 / 130)
    assert f.loc[6, "ph_in_partner_age_med"] == 5
    # Days 1, 4, 10 give gaps 3 and 6: standard deviation 1.5, mean 4.5
    assert f.loc[6, "ph_in_gap_cv_min"] == pytest.approx(1 / 3)
    # Pair 6 -> 7 started on day 2, before the window, with two transfer days only
    assert f.loc[6, ["ph_out_recurring_share", "ph_out_fresh_share", "ph_out_amt_fresh_share"]].tolist() == [0, 0, 0]
    assert f.loc[6, "ph_out_partner_age_med"] == 8
    # Sender 1 has no inflow, receiver 7 no outflow
    assert f.loc[1, "ph_out_amt_fresh_share"] == 1 and np.isnan(f.loc[1, "ph_in_partner_age_med"])
    assert np.isnan(f.loc[7, "ph_out_fresh_share"]) and np.isnan(f.loc[7, "ph_in_gap_cv_min"])
    assert set(f.index) == {1, 5, 6, 7}


def test_long_window_limits_the_schedule():
    """With a 7-day long window, day 1 of pair 5 -> 6 is out: two days left, so not recurring; its age is unchanged."""
    f = features_for_days(stream(), [10], long_window=7).set_index("acct_id")
    assert f.loc[6, "ph_in_amt_recurring_share"] == 0 and np.isnan(f.loc[6, "ph_in_gap_cv_min"])
    assert f.loc[5, "ph_out_partner_age_med"] == 9


def test_transfers_after_t_are_not_read():
    """Later transfers of old and new pairs leave day 10 unchanged."""
    base = features_for_days(stream(), [10])
    later = pd.concat([stream(), pd.DataFrame({"src": [5, 0, 6], "dst": [6, 6, 7], "day": [11, 12, 12], "amount": [99.0] * 3})])
    pd.testing.assert_frame_equal(base, features_for_days(later, [10]))
    assert list(base.columns) == ["acct_id", "snapshot", *FEATURES]
