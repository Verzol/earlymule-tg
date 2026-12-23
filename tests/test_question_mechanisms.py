"""Tests for the mechanism tables: transfer counts at the decision day and the alert-timing outcome."""

import numpy as np
import pandas as pd

from earlymule.analysis.question_mechanisms import OUTCOMES, group_contrast, outcome, transfer_counts


def test_transfer_counts_split_at_the_window_and_ignore_later_transfers():
    """Decision day 40: day 10 is old (10 <= 40 - 30), days 11 and 40 are recent, day 41 is not read."""
    ev = pd.DataFrame({"src": [1, 2, 1, 1], "dst": [2, 1, 3, 3], "day": [10, 11, 40, 41]})
    c = transfer_counts(ev, pd.DataFrame({"decision_day": [40.0, 40.0]}, index=pd.Index([1, 9], name="acct_id")))
    assert c.loc[1].tolist() == [2, 1] and c.loc[9].tolist() == [0, 0]


def test_outcome_of_each_alert_day():
    """First outflow on day 5, completion on day 7: alerts on days 4, 5, 6, 8 and none."""
    d = pd.Series([4, 5, 6, 8, np.nan])
    t = pd.DataFrame({"detect_day": d, "first_illicit_outflow_day": 5.0, "before_forwarding": d.lt(5), "by_completion": d.le(7)})
    assert outcome(t).tolist() == [*OUTCOMES, OUTCOMES[3]]


def test_group_contrast_is_the_gap_between_the_group_gains():
    """Gain 1 on the one mule inside, 0.25 on average outside: contrast 0.75."""
    f = lambda hits: {"g": pd.DataFrame({"alert_id": range(5), "hit": hits}, index=range(5))}  # noqa: E731
    inside = pd.concat([pd.Series([True, False, False, False, False])], keys=["g"])
    r = group_contrast(f([1.0, 1.0, 0.0, 0.0, 0.0]), f([0.0] * 5), inside, 50)
    assert np.isclose(r["difference"], 0.75)
