"""Sequence, co-occurrence and leakage tests for the DyGFormer adaptation; skipped without torch and PyG (CPU env)."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from earlymule.models.dygformer import IN, OUT, DyGFormerAccount, cooccurrence, recent_interactions  # noqa: E402
from earlymule.models.graphsage import StatScaler, WindowGraph, score_days, train_epoch  # noqa: E402
from earlymule.models.tgn import Stream, rows_by_day  # noqa: E402

NODES = 8


def events(seed: int = 0) -> pd.DataFrame:
    """Random transfers among nodes 0-6 over days 0-11, several per day."""
    rng = np.random.default_rng(seed)
    n = 120
    return pd.DataFrame({"src": rng.integers(0, 7, n), "dst": rng.integers(0, 7, n), "day": rng.integers(0, 12, n),
                         "log_amount": rng.uniform(1, 9, n).astype("float32"), "dow": rng.integers(0, 7, n)})


def model(n_features: int = 0) -> DyGFormerAccount:
    """Small untrained model with fixed weights, in eval mode (no dropout)."""
    torch.manual_seed(0)
    return DyGFormerAccount(torch.zeros(NODES), dim=8, length=4, patch=2, channel=4, layers=1, heads=2, device="cpu",
                            n_features=n_features).eval()


def all_rows(days) -> dict:
    """Every node scored on every given day."""
    rows = pd.DataFrame([(a, d, a) for d in days for a in range(NODES)], columns=["acct_id", "snapshot", "node"])
    return rows_by_day(rows, "cpu")


def test_recent_interactions_keeps_newest_transfers_in_the_window():
    """Node 0: five transfers in the 5-day window of day 6 and one before it; the four newest are kept."""
    e = pd.DataFrame({"src": [0, 1, 0, 3, 0, 4], "dst": [5, 0, 2, 0, 3, 0], "day": [1, 2, 3, 5, 6, 6],
                      "log_amount": [1.0] * 6, "dow": [0] * 6})
    g = WindowGraph(Stream(e, 6, "cpu"), 6, 5, NODES)
    seq = recent_interactions(torch.tensor([0, 7]), g, NODES, 4)
    # Day 6 holds (0 -> 3) and (4 -> 0); the stream sorts same-day rows by src, so (4 -> 0) is the later row
    assert seq["nb"][0].tolist() == [4, 3, 3, 2] and seq["dir"][0].tolist() == [IN, OUT, IN, OUT]
    assert seq["day"][0].tolist() == [6, 6, 5, 3]
    assert not seq["pad"][0].any() and seq["pad"][1].all()


def test_cooccurrence_counts_partner_within_the_sequence():
    """Partner 3 appears twice, partner 4 once; padded slots count 0 and are not counted."""
    nb = torch.tensor([[3, 4, 3, 0]])
    pad = torch.tensor([[False, False, False, True]])
    assert cooccurrence(nb, pad).tolist() == [[2.0, 1.0, 2.0, 0.0]]


def test_scores_ignore_transfers_outside_the_window():
    """Scores of day t do not change when transfers after t, or before the window, are changed.

    The stream scales amounts with train-period statistics, so the train period ends at day t here, as in a real
    run where scored days come after it; transfers before the window change their partners, not their amounts.
    """
    e, m = events(), model()
    sc = StatScaler(Stream(e, 7, "cpu"), range(0, 8), 3, NODES)
    base = score_days(m, Stream(e, 7, "cpu"), sc, all_rows([7]), 3)
    later = e.assign(log_amount=np.where(e.day.gt(7), 99.0, e.log_amount), dst=np.where(e.day.gt(7), 0, e.dst))
    earlier = e.assign(src=np.where(e.day.lt(5), 0, e.src), dst=np.where(e.day.lt(5), 1, e.dst))
    for changed in (later, earlier):
        s = score_days(m, Stream(changed, 7, "cpu"), sc, all_rows([7]), 3)
        np.testing.assert_allclose(base.score, s.score, atol=1e-5)
    inside = e.assign(dst=np.where(e.day.eq(6), 0, e.dst))
    assert not np.allclose(base.score, score_days(m, Stream(inside, 7, "cpu"), sc, all_rows([7]), 3).score)


def test_account_without_transfers_gets_a_finite_score():
    """An account with no transfer in the window is scored (no NaN from an all-padded sequence)."""
    e, m = events(), model()
    sc = StatScaler(Stream(e, 11, "cpu"), range(0, 12), 3, NODES)
    s = score_days(m, Stream(e, 11, "cpu"), sc, all_rows([7]), 3)
    assert np.isfinite(s.score).all() and 7 in s.acct_id.tolist()


def test_train_epoch_with_features_gives_finite_loss():
    """One training pass with row features in the account head runs and returns a finite loss."""
    m = model(n_features=2).train()
    rows = pd.DataFrame({"acct_id": [1, 2, 3] * 4, "snapshot": np.repeat([2, 3, 4, 5], 3), "node": [1, 2, 3] * 4,
                         "label": [1.0, 0.0, 0.0] * 4})
    x = np.random.default_rng(0).normal(size=(12, 2)).astype(np.float32)
    stream = Stream(events(), 8, "cpu")
    sc = StatScaler(stream, range(0, 9), 3, NODES)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    loss = train_epoch(m, stream, sc, rows_by_day(rows, "cpu", x), {"window": 3, "train_negative_rate": 1.0}, opt,
                       np.random.default_rng(0))
    assert np.isfinite(loss) and loss > 0
