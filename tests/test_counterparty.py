"""Tests for the counterparty features: values on a small stream and no read of transfers after day t."""

import numpy as np
import pandas as pd

from earlymule.features.counterparty import FEATURES, features_for_days


def stream() -> pd.DataFrame:
    """Sender 1 pays fresh accounts 2, 3, 4 on day 10; sender 5 pays 6 on days 1, 4, 8 and 10 (a schedule)."""
    return pd.DataFrame({"src": [5, 5, 5, 1, 1, 1, 5], "dst": [6, 6, 6, 2, 3, 4, 6], "day": [1, 4, 8, 10, 10, 10, 10]})


def test_fresh_fanout_and_recurring_partners():
    """Receiver 2's sender paid three fresh accounts; receiver 6's sender is recurring and not fresh."""
    f = features_for_days(stream(), [10]).set_index("acct_id")
    assert f.loc[2, "cp_src_fresh_max"] == 3 and f.loc[2, "cp_src_fresh_share_mean"] == 1.0
    assert f.loc[2, "cp_in_recurring_share"] == 0.0 and f.loc[2, "cp_in_new_long_share"] == 1.0
    # Pair 5 -> 6 started on day 1, before the 7-day window, and has 4 distinct days in 90
    assert f.loc[6, "cp_src_fresh_max"] == 0 and f.loc[6, "cp_in_recurring_share"] == 1.0
    assert f.loc[6, "cp_in_new_long_share"] == 1.0  # first seen on day 1, inside the 90-day window
    assert set(f.index) == {2, 3, 4, 6}


def test_transfers_after_t_are_not_read():
    """Adding transfers after day 10 (new fresh receivers of sender 5, a new sender of 2) leaves day 10 unchanged."""
    base = features_for_days(stream(), [10]).sort_values("acct_id").reset_index(drop=True)
    later = pd.concat([stream(), pd.DataFrame({"src": [5, 5, 9], "dst": [7, 8, 2], "day": [11, 12, 12]})])
    after = features_for_days(later, [10]).sort_values("acct_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(base, after)
    assert list(base.columns) == ["acct_id", "snapshot", *FEATURES]
    assert np.isfinite(base[FEATURES].to_numpy()).all()
