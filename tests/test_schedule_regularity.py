"""Schedule regularity: a fixed weekly payer is fully regular, and leaving out the payment itself removes its trace."""

import numpy as np
import pandas as pd

from earlymule.analysis.schedule_regularity import off_schedule, regularity


def weekly_payer(extra: bool = False) -> pd.DataFrame:
    """Account 1 pays account 2 every 7 days; with extra, it also pays account 9 on day 200."""
    days = list(range(0, 420, 7))
    tx = pd.DataFrame({"orig_acct": 1, "bene_acct": 2, "day": days})
    if extra:
        tx = pd.concat([tx, pd.DataFrame({"orig_acct": [1], "bene_acct": [9], "day": [200]})], ignore_index=True)
    return tx


def test_fixed_schedule_is_fully_regular():
    r = regularity(weekly_payer())
    assert r["senders"] == 1 and r["weeks_with_usual_count"] == 1.0
    assert r["weekly_count_variation"] == 0.0 and r["gap_variation"] == 0.0


def test_extra_payment_shows_only_when_counted():
    tx = weekly_payer(extra=True)
    payment = tx[tx.bene_acct.eq(9)]
    counted, left_out = off_schedule(tx, payment, False)[0], off_schedule(tx, payment, True)[0]
    assert np.isclose(counted - left_out, 1 - 7 / 30)
    # Without the payment: one transfer in the week and four in the 30 days before day 200
    assert np.isclose(left_out, 1 - 4 * 7 / 30)
