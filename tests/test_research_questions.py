"""Tests for the research-question evidence: weighted ranking metrics against sklearn, and days gained."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from earlymule.analysis.research_questions import average_precision, days_gained, positive_rows, recall_at
from earlymule.evaluation.metrics import recall_at_k


def scores() -> pd.DataFrame:
    """300 rows over 5 days with coarse scores, so ties occur; a few rows have no label."""
    rng = np.random.default_rng(0)
    label = rng.choice([0.0, 1.0, np.nan], 300, p=[0.8, 0.15, 0.05])
    return pd.DataFrame({"acct_id": np.arange(300), "snapshot": np.repeat(np.arange(5), 60), "label": label,
                         "score": np.round(rng.normal(size=300) + np.nan_to_num(label), 1)})


def test_unit_weights_match_the_logged_metrics():
    """With every case drawn once, PR-AUC equals sklearn's and Recall@K equals metrics.recall_at_k."""
    f = scores()
    p = positive_rows(f, pd.Series(f.acct_id // 2, index=f.acct_id))
    one, lab = np.ones((1, len(p))), f[f.label.notna()]
    assert average_precision(p, one)[0] == pytest.approx(average_precision_score(lab.label, lab.score))
    assert recall_at(p, one, 10)[0] == pytest.approx(recall_at_k(f, 10))


def test_weights_act_as_repeated_mules():
    """Weight 2 on a mule-day equals listing it twice; weight 0 removes it."""
    f = scores()
    p = positive_rows(f, pd.Series(0, index=f.acct_id))
    w = np.random.default_rng(1).integers(0, 3, len(p))
    twice = p.loc[np.repeat(p.index, w)]
    assert average_precision(p, w[None, :].astype(float))[0] == pytest.approx(average_precision(twice, np.ones((1, len(twice))))[0])


def test_days_gained_counts_missed_mules_as_zero():
    """An alert two days before the first outflow gains 2; a late or missing alert gains 0."""
    t = pd.DataFrame({"detect_day": [3.0, 6.0, np.nan], "first_illicit_outflow_day": [5.0, 5.0, 5.0],
                      "before_forwarding": [True, False, False]})
    assert days_gained(t).tolist() == [2.0, 0.0, 0.0]
