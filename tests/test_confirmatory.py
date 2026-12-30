"""Tests for the confirmatory family: seed averaging, pooled case bootstrap, p-value and Holm."""

import numpy as np
import pandas as pd
import pytest

from earlymule.evaluation import confirmatory
from earlymule.evaluation.confirmatory import (hierarchical_bootstrap, holm, mule_differences, mule_means,
                                               two_sided_p, verdict)


def test_mule_means_and_differences():
    """A mule caught by two of three seeds counts 2/3; differences need the same mules on both sides."""
    t = {s: pd.DataFrame({"alert_id": [1, 2], "before_forwarding": [s < 2, True]}, index=[10, 20]) for s in range(3)}
    m = mule_means(t)
    assert m.hit.round(3).tolist() == [0.667, 1.0]
    d = mule_differences(m, m.assign(hit=0.0))
    assert d["diff"].round(3).tolist() == [0.667, 1.0]
    with pytest.raises(ValueError):
        mule_differences(m, m.iloc[:1])


def test_pooled_difference_weighs_draws_by_counted_mules():
    """Pooled point = summed difference over all mules / all mules; a constant difference has no spread."""
    diffs = {"g1": pd.DataFrame({"alert_id": [1, 1, 2], "diff": [1.0, 1.0, 1.0]}),
             "g2": pd.DataFrame({"alert_id": [5], "diff": [-1.0]})}
    point, boot = hierarchical_bootstrap(diffs, 200, 0)
    assert point == pytest.approx(0.5)
    same = {"g1": pd.DataFrame({"alert_id": [1, 2], "diff": [0.25, 0.25]})}
    assert np.allclose(hierarchical_bootstrap(same, 50, 0)[1], 0.25)


def test_p_value_and_holm():
    """Two-sided tail p; Holm multiplies the sorted p-values by m, m-1, ... and keeps them monotone."""
    assert two_sided_p(np.array([0.1, 0.2, 0.3, -0.1])) == 0.5
    assert two_sided_p(np.array([0.1, 0.2])) == 0.0
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.01, 0.04, 0.03], m=5) == pytest.approx([0.05, 0.12, 0.12])


def test_round_two_verdict_needs_the_sign_in_all_draws_but_one():
    """Better and worse mirror each other; three of five draws or a Holm p of 0.05 is not enough."""
    row = lambda d, p, pos: pd.Series({"difference": d, "p_holm": p, "draws_positive": pos, "draws_negative": 5 - pos})  # noqa: E731
    assert verdict(row(0.03, 0.01, 4), 5) == "better" and verdict(row(-0.03, 0.01, 1), 5) == "worse"
    assert verdict(row(0.03, 0.01, 3), 5) == verdict(row(-0.03, 0.01, 2), 5) == verdict(row(0.03, 0.05, 5), 5) == "not shown"


def test_round_three_tests_each_level_and_reports_late_detection_without_verdict(monkeypatch):
    """Ten verdicts with Holm over all of them, ten late-detection rows without one; hard draws must all agree."""
    rng = np.random.default_rng(0)

    def tables(run, draw, k):
        # The new model catches more mules before forwarding, except on one hard draw, and as many by completion
        better = run.startswith(confirmatory.NEW) and draw != "80K-harder-hard-g16"
        early = rng.random((3, 200)) < (0.9 if better else 0.3)
        return {s: pd.DataFrame({"alert_id": range(200), "before_forwarding": early[s], "by_completion": True},
                                index=pd.RangeIndex(200, name="acct_id")) for s in range(3)}

    monkeypatch.setattr(confirmatory, "seed_tables", tables)
    monkeypatch.setattr(confirmatory, "compare_tables", lambda *a: pd.DataFrame({"a_better": [True]}))
    table, by_draw = confirmatory.third_round(10, 200, 0)
    fam = table[table.family]
    assert len(fam) == 10 and len(table) == 20 and len(by_draw) == 2 * 5 * (5 + 3)
    assert (fam.verdict[fam.level.eq("moderate") & ~fam.comparison.str.startswith("4")] == "better").all()
    late = table[~table.family]
    assert (late.verdict == "").all() and late.p_holm.isna().all() and late.difference.eq(0).all()
    row = lambda pos: pd.Series({"difference": 0.1, "p_holm": 0.01, "draws_positive": pos, "draws_negative": 3 - pos})  # noqa: E731
    assert verdict(row(3), 3, 3) == "better" and verdict(row(2), 3, 3) == "not shown"
