"""Tests for the AMLSim loaders: legitimate pass-through alerts never reach the ground truth."""

import pandas as pd

from earlymule.data.amlsim import load_alert_accounts, load_alert_transactions


def test_pass_through_alerts_are_dropped(tmp_path):
    """Members and transfers of pass_through alerts are left out; laundering alerts are kept."""
    pd.DataFrame({"alert_id": [0, 1], "alert_type": ["mule_fan_in_out", "pass_through"], "acct_id": [5, 6]}).to_csv(
        tmp_path / "alert_accounts.csv", index=False)
    pd.DataFrame({"alert_id": [0, 1], "alert_type": ["mule_fan_in_out", "pass_through"], "tran_id": [1, 2],
                  "orig_acct": [4, 7], "bene_acct": [5, 6], "base_amt": [100.0, 200.0],
                  "tran_timestamp": ["2017-01-02T00:00:00Z", "2017-01-03T00:00:00Z"]}).to_csv(
        tmp_path / "alert_transactions.csv", index=False)
    assert load_alert_accounts(tmp_path).acct_id.tolist() == [5]
    tx = load_alert_transactions(tmp_path, pd.Timestamp("2017-01-01", tz="UTC"))
    assert tx.tran_id.tolist() == [1] and tx.day.tolist() == [1]
