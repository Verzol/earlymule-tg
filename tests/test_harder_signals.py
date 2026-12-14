"""Tests for the harder-data signal analysis: pass-through middles and who outranks a mule on its decision day."""

import pandas as pd

from earlymule.analysis.harder_signals import outranked, pass_through_accounts, pass_through_middles


def alert_tx() -> pd.DataFrame:
    """One pass-through group: 1 and 2 pay 3, 3 pays 4; one laundering transfer 7 -> 8."""
    return pd.DataFrame({"alert_id": [5, 5, 5, 9], "alert_type": ["pass_through"] * 3 + ["mule_relay_chain"],
                         "orig_acct": [1, 2, 3, 7], "bene_acct": [3, 3, 4, 8]})


def test_pass_through_middle_is_the_account_that_receives_and_sends():
    """Only 3 both receives and sends inside the alert; every account of the group is listed."""
    assert list(pass_through_middles(alert_tx())) == [3]
    assert sorted(pass_through_accounts(alert_tx())) == [1, 2, 3, 4]


def test_outranked_counts_accounts_above_the_mule_by_group():
    """Mule 20 forwards first on day 6, so it is ranked on day 5 below a middle, a sender, an active mule and a stranger."""
    mules = pd.DataFrame({"onset_day": [4, 1], "completion_day": [8, 9], "first_illicit_outflow_day": [6, 2]},
                         index=pd.Index([20, 21], name="acct_id"))
    scores = pd.DataFrame({"acct_id": [3, 1, 21, 99, 20, 50], "snapshot": 5, "score": [0.9, 0.8, 0.7, 0.6, 0.5, 0.1]})
    members = pd.Index([20, 21, 30])
    r = outranked(scores, mules, members, pd.Index([3]), pd.Index([1, 2, 3, 4]))
    row = r.set_index("acct_id").loc[20]
    assert row["rank"] == 5
    assert (row.pass_through_middle, row.pass_through_other, row.active_mule, row.other_member, row.other) == (1, 1, 1, 0, 1)
    # Mule 21 has its decision day on 1, which is not scored here
    assert 21 not in r.acct_id.tolist()
