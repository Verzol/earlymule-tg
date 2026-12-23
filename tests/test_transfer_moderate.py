"""Test that hold and end-of-day tables are aligned on the counted mules they share."""

import pandas as pd

from earlymule.analysis.transfer_moderate import align


def test_align_keeps_shared_counted_mules_in_one_order():
    """Account 3 is not counted, 4 and 5 are in one table only; 1 and 2 come out in the same order."""
    hold = pd.DataFrame({"acct_id": [2, 1, 3, 4], "can_precede_forwarding": [True, True, False, True]})
    day = pd.DataFrame({"acct_id": [1, 2, 3, 5], "can_precede_forwarding": [True] * 4})
    h, d = align(hold, day)
    assert h.acct_id.tolist() == d.acct_id.tolist() == [1, 2]
