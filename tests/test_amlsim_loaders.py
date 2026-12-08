"""Tests for the AMLSim loaders: legitimate pass-through alerts never reach the ground truth."""

import pandas as pd

from earlymule.data.amlsim import load_alert_accounts, load_alert_members, load_alert_transactions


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


def test_generator_members_drop_legit_alerts(tmp_path):
    """Generator members of pass_through and grooming alerts are left out, so planned edges cover laundering only."""
    pd.DataFrame({"alertID": [0, 0, 1, 2], "reason": ["mule_relay_chain", "mule_relay_chain", "pass_through", "grooming"],
                  "accountID": [5, 6, 7, 5], "isMain": [True, False, True, True], "layer": [0, 1, 1, 1]}).to_csv(
        tmp_path / "alert_members.csv", index=False)
    out = load_alert_members(tmp_path)
    assert out.alert_id.tolist() == [0, 0] and out.planned_layer.tolist() == [0, 1]
