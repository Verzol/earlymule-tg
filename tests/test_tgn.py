"""Leakage and determinism tests for the minimal TGN; skipped where torch and PyG are not installed (CPU env)."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from earlymule.models.tgn import (FeatureScaler, NeighborBuffer, Stream, TGNAccount, account_loss,  # noqa: E402
                                  balanced_pos_weight, focal_loss, load_rows, read_features, rows_by_day,
                                  sample_negatives,
                                  score_pass, train_epoch)

NODES = 8  # node 7 never transfers


def events(seed: int = 0) -> pd.DataFrame:
    """Random transfers among nodes 0-6 over days 0-11, several per day."""
    rng = np.random.default_rng(seed)
    n = 120
    return pd.DataFrame({"src": rng.integers(0, 7, n), "dst": rng.integers(0, 7, n), "day": rng.integers(0, 12, n),
                         "log_amount": rng.uniform(1, 9, n).astype("float32"), "dow": rng.integers(0, 7, n)})


def model() -> TGNAccount:
    """Small untrained model with fixed weights."""
    torch.manual_seed(0)
    return TGNAccount(NODES, torch.zeros(NODES), dim=8, neighbors=3, device="cpu")


def all_rows(days) -> dict:
    """Every node scored on every given day."""
    rows = pd.DataFrame([(a, d, a) for d in days for a in range(NODES)], columns=["acct_id", "snapshot", "node"])
    return rows_by_day(rows, "cpu")


def test_scores_ignore_transfers_after_the_day():
    """Scores up to day 5 are the same when later transfers are removed or changed."""
    e, m = events(), model()
    full = score_pass(m, Stream(e, 3, "cpu"), {"s": all_rows(range(6))}, 5)["s"]
    cut = score_pass(m, Stream(e[e.day.le(5)], 3, "cpu"), {"s": all_rows(range(6))}, 5)["s"]
    changed = e.assign(log_amount=np.where(e.day.gt(5), 99.0, e.log_amount), dst=np.where(e.day.gt(5), 0, e.dst))
    moved = score_pass(m, Stream(changed, 3, "cpu"), {"s": all_rows(range(6))}, 5)["s"]
    np.testing.assert_allclose(full.score, cut.score, atol=1e-6)
    np.testing.assert_allclose(full.score, moved.score, atol=1e-6)


def test_same_day_order_does_not_matter():
    """Shuffling the stored rows gives the same scores: same-day transfers have no known order."""
    e, m = events(), model()
    a = score_pass(m, Stream(e, 8, "cpu"), {"s": all_rows(range(12))}, 11)["s"]
    b = score_pass(m, Stream(e.sample(frac=1, random_state=1), 8, "cpu"), {"s": all_rows(range(12))}, 11)["s"]
    np.testing.assert_allclose(a.score, b.score, atol=1e-6)


def test_memory_changes_only_with_own_transfers():
    """An account without transfers keeps an empty memory; accounts with transfers do not."""
    m = model()
    score_pass(m, Stream(events(), 8, "cpu"), {}, 11)
    assert torch.all(m.memory.memory[7] == 0) and m.memory.last_update[7] == 0
    assert torch.any(m.memory.memory[:7] != 0, dim=1).all()


def test_negatives_only_from_seen_accounts():
    """Negative destinations are drawn from accounts seen so far."""
    seen = torch.zeros(10, dtype=torch.bool)
    seen[[2, 5]] = True
    neg = sample_negatives(seen, 500, torch.Generator().manual_seed(0))
    assert set(neg.tolist()) == {2, 5}


def test_neighbor_buffer_keeps_newest_events():
    """With more same-batch events than slots, the newest ones stay, also across batches."""
    buf = NeighborBuffer(10, size=3, device="cpu")
    buf.insert(torch.zeros(5, dtype=torch.long), torch.tensor([1, 2, 3, 4, 5]))
    n_id, edge_index, e_id = buf(torch.tensor([0]))
    assert sorted(e_id.tolist()) == [2, 3, 4]
    buf.insert(torch.tensor([0]), torch.tensor([6]))
    _, _, e_id = buf(torch.tensor([0]))
    assert sorted(e_id.tolist()) == [3, 4, 5]


def test_train_epoch_gives_finite_loss():
    """One training pass with link and account losses runs and returns a finite loss."""
    m = model()
    rows = pd.DataFrame({"acct_id": [1, 2, 3] * 4, "snapshot": np.repeat([2, 3, 4, 5], 3), "node": [1, 2, 3] * 4,
                         "label": [1.0, 0.0, 0.0] * 4})
    cfg = {"link_weight": 1.0, "train_negative_rate": 1.0}
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    loss = train_epoch(m, Stream(events(), 8, "cpu"), rows_by_day(rows, "cpu"), 8, cfg, opt,
                       np.random.default_rng(0), torch.Generator().manual_seed(0))
    assert np.isfinite(loss) and loss > 0


def test_feature_scaler_uses_train_statistics():
    """Train rows set the scale; a missing value becomes 0 with a flag; a signed column skips log1p; a negative
    value in an unsigned column is rejected."""
    train = pd.DataFrame({"a": [0.0, 1.0, 3.0], "b": [1.0, np.nan, 1.0], "s": [-1.0, 0.0, 1.0]})
    sc = FeatureScaler(train)
    mean = sc.mean.copy()
    assert sc.width == 4  # a, b, s and the missing flag of b
    assert list(sc.signed) == [False, False, True]
    z = sc.transform(pd.DataFrame({"a": [100.0, 0.0], "b": [np.nan, 1.0], "s": [-1.0, 1.0]}))
    assert z[0, 1] == 0 and z[0, 3] == 1 and z[1, 3] == 0
    np.testing.assert_allclose(sc.transform(train)[:, 0].mean(), 0, atol=1e-6)
    np.testing.assert_allclose(z[:, 2], [-np.sqrt(1.5), np.sqrt(1.5)], atol=1e-6)  # (−1 − 0) / std([−1, 0, 1])
    # Transforming other rows never refits the scale
    np.testing.assert_array_equal(sc.mean, mean)
    with pytest.raises(ValueError):
        sc.transform(pd.DataFrame({"a": [-1.0], "b": [1.0], "s": [0.0]}))


def test_row_features_reach_the_score(tmp_path):
    """Features follow their rows by day; they change the score; misordered feature files are refused."""
    rows = pd.DataFrame({"acct_id": [1, 2, 1, 2], "snapshot": [3, 3, 4, 4], "node": [1, 2, 1, 2]})
    feats = rows[["acct_id", "snapshot"]].assign(f=[0.0, 5.0, 1.0, 9.0])
    rows.to_parquet(tmp_path / "rows_test.parquet")
    feats.to_parquet(tmp_path / "features_test.parquet")
    sc = FeatureScaler(feats[["f"]])
    by_day = load_rows(tmp_path, "test", sc, "cpu")
    np.testing.assert_allclose(by_day[4][3].numpy()[:, 0], sc.transform(feats[["f"]])[2:, 0])
    torch.manual_seed(0)
    m = TGNAccount(NODES, torch.zeros(NODES), dim=8, neighbors=3, device="cpu", n_features=sc.width)
    s = score_pass(m, Stream(events(), 8, "cpu"), {"s": by_day}, 4)["s"]
    zero = {d: (*v[:3], torch.zeros_like(v[3])) for d, v in by_day.items()}
    s0 = score_pass(m, Stream(events(), 8, "cpu"), {"s": zero}, 4)["s"]
    assert not np.allclose(s.score, s0.score)
    feats.iloc[[0, 1]] = feats.iloc[[1, 0]].to_numpy()
    feats.to_parquet(tmp_path / "features_test.parquet")
    with pytest.raises(ValueError):
        load_rows(tmp_path, "test", sc, "cpu")


def test_counterparty_columns_join_the_row_features(tmp_path):
    """cp_* columns are appended after the export features; a misordered or lagged counterparty file is refused."""
    rows = pd.DataFrame({"acct_id": [1, 2], "snapshot": [3, 3], "node": [1, 2]})
    feats = rows[["acct_id", "snapshot"]].assign(f=[0.0, 5.0])
    cp = rows[["acct_id", "snapshot"]].assign(cp_src_fresh_max=[2.0, 7.0])
    rows.to_parquet(tmp_path / "rows_test.parquet")
    feats.to_parquet(tmp_path / "features_test.parquet")
    cp.to_parquet(tmp_path / "features_cp_test.parquet")
    joined = read_features(tmp_path, "test", tmp_path)
    assert joined.columns.tolist() == ["acct_id", "snapshot", "f", "cp_src_fresh_max"]
    sc = FeatureScaler(joined.drop(columns=["acct_id", "snapshot"]))
    by_day = load_rows(tmp_path, "test", sc, "cpu", extra=tmp_path)
    np.testing.assert_allclose(by_day[3][3].numpy(), sc.transform(joined))
    with pytest.raises(ValueError):
        load_rows(tmp_path, "test", sc, "cpu", lag=7, extra=tmp_path)
    cp.iloc[::-1].to_parquet(tmp_path / "features_cp_test.parquet")
    with pytest.raises(ValueError):
        read_features(tmp_path, "test", tmp_path)


def test_train_epoch_with_features_gives_finite_loss():
    """One training pass with row features in the account head runs and returns a finite loss."""
    torch.manual_seed(0)
    m = TGNAccount(NODES, torch.zeros(NODES), dim=8, neighbors=3, device="cpu", n_features=2)
    rows = pd.DataFrame({"acct_id": [1, 2, 3] * 4, "snapshot": np.repeat([2, 3, 4, 5], 3), "node": [1, 2, 3] * 4,
                         "label": [1.0, 0.0, 0.0] * 4})
    x = np.random.default_rng(0).normal(size=(12, 2)).astype(np.float32)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    loss = train_epoch(m, Stream(events(), 8, "cpu"), rows_by_day(rows, "cpu", x), 8,
                       {"link_weight": 1.0, "train_negative_rate": 1.0}, opt, np.random.default_rng(0),
                       torch.Generator().manual_seed(0))
    assert np.isfinite(loss) and loss > 0


def test_without_graph_scores_ignore_transfers():
    """use_graph=False: scores depend on deposit and features only, and a training pass still runs."""
    torch.manual_seed(0)
    m = TGNAccount(NODES, torch.arange(NODES, dtype=torch.float), dim=8, neighbors=3, device="cpu", n_features=2,
                   use_graph=False)
    assert not hasattr(m, "memory")
    rows = pd.DataFrame({"acct_id": [1, 2, 3] * 4, "snapshot": np.repeat([2, 3, 4, 5], 3), "node": [1, 2, 3] * 4,
                         "label": [1.0, 0.0, 0.0] * 4})
    x = np.random.default_rng(0).normal(size=(12, 2)).astype(np.float32)
    a = score_pass(m, Stream(events(0), 8, "cpu"), {"s": rows_by_day(rows, "cpu", x)}, 5)["s"]
    b = score_pass(m, Stream(events(1), 8, "cpu"), {"s": rows_by_day(rows, "cpu", x)}, 5)["s"]
    np.testing.assert_allclose(a.score, b.score, atol=1e-6)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    loss = train_epoch(m, Stream(events(), 8, "cpu"), rows_by_day(rows, "cpu", x), 8,
                       {"link_weight": 1.0, "train_negative_rate": 1.0}, opt, np.random.default_rng(0),
                       torch.Generator().manual_seed(0))
    assert np.isfinite(loss) and loss > 0


def test_role_groups_split_inputs_by_window():
    """Every input lands in exactly one window group or the rest; flags follow their column."""
    from earlymule.models.tgn import role_groups
    names = ["n_in_1d", "fwd_0d_7d", "burst_30d", "n_out_7d_over_30d", "days_since_last_tx", "fwd_0d_7d__missing"]
    groups, rest = role_groups(names)
    assert groups == {"1d": [0], "7d": [1, 5], "30d": [2]} and rest == [3, 4]
    assert sorted(sum(groups.values(), rest)) == list(range(len(names)))


def test_role_vector_depends_only_on_its_window():
    """Changing a 7-day input changes r through the 7-day MLP only; the rest passes through untouched."""
    from earlymule.models.tgn import RoleEncoder
    torch.manual_seed(0)
    enc = RoleEncoder({"1d": [0], "7d": [1], "30d": [2]}, [3], dim=4).eval()
    x = torch.tensor([[0.5, 1.0, -0.5, 9.0]])
    r, alpha, rest = enc(x)
    assert r.shape == (1, 4) and alpha.shape == (1, 3) and rest.tolist() == [[9.0]]
    assert torch.allclose(alpha.sum(1), torch.ones(1))
    per_window = [enc.mlps[i](x[:, [i]]) for i in range(3)]
    x2 = x.clone()
    x2[0, 1] = 5.0
    per_window2 = [enc.mlps[i](x2[:, [i]]) for i in range(3)]
    assert torch.allclose(per_window[0], per_window2[0]) and torch.allclose(per_window[2], per_window2[2])
    assert not torch.allclose(per_window[1], per_window2[1])


def test_train_epoch_with_role_encoder_gives_finite_loss():
    """One training pass with the role encoder in the account head runs, returns a finite loss and logs r."""
    from earlymule.models.tgn import RoleEncoder
    torch.manual_seed(0)
    role = RoleEncoder({"1d": [0], "7d": [1], "30d": [2]}, [3], dim=4)
    m = TGNAccount(NODES, torch.zeros(NODES), dim=8, neighbors=3, device="cpu", n_features=4, role=role)
    rows = pd.DataFrame({"acct_id": [1, 2, 3] * 4, "snapshot": np.repeat([2, 3, 4, 5], 3), "node": [1, 2, 3] * 4,
                         "label": [1.0, 0.0, 0.0] * 4})
    x = np.random.default_rng(0).normal(size=(12, 4)).astype(np.float32)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    loss = train_epoch(m, Stream(events(), 8, "cpu"), rows_by_day(rows, "cpu", x), 8,
                       {"link_weight": 1.0, "train_negative_rate": 1.0}, opt, np.random.default_rng(0),
                       torch.Generator().manual_seed(0))
    assert np.isfinite(loss) and loss > 0
    score_pass(m, Stream(events(), 8, "cpu"), {"val": rows_by_day(rows, "cpu", x)}, 5)
    assert m.role_log["r_std_mean"] >= 0 and len(m.role_log["alpha_mean"]) == 3


def test_transition_reads_scale_differences():
    """q changes when the 1-day role moves away from the 7-day role, even if r is held fixed."""
    from earlymule.models.tgn import TransitionEncoder
    torch.manual_seed(0)
    enc = TransitionEncoder(dim=4).eval()
    r = torch.zeros(1, 4)
    same = torch.ones(1, 3, 4)
    switched = same.clone()
    switched[0, 0] = 3.0
    assert not torch.allclose(enc(r, same), enc(r, switched))


def test_full_model_steps_run_and_log_the_gate():
    """Role, transition and gated fusion stack; a missing step is refused; the gate is logged in [0, 1]."""
    from earlymule.models.tgn import GatedFusion, RoleEncoder, TransitionEncoder
    rows = pd.DataFrame({"acct_id": [1, 2, 3] * 4, "snapshot": np.repeat([2, 3, 4, 5], 3), "node": [1, 2, 3] * 4,
                         "label": [1.0, 0.0, 0.0] * 4})
    x = np.random.default_rng(0).normal(size=(12, 4)).astype(np.float32)
    groups = {"1d": [0], "7d": [1], "30d": [2]}
    with pytest.raises(ValueError):
        TGNAccount(NODES, torch.zeros(NODES), dim=8, neighbors=3, device="cpu", n_features=4,
                   transition=TransitionEncoder(4))
    for with_fusion in (False, True):
        torch.manual_seed(0)
        m = TGNAccount(NODES, torch.zeros(NODES), dim=8, neighbors=3, device="cpu", n_features=4,
                       role=RoleEncoder(groups, [3], dim=4), transition=TransitionEncoder(4),
                       fusion=GatedFusion(8, 4, 8) if with_fusion else None)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        loss = train_epoch(m, Stream(events(), 8, "cpu"), rows_by_day(rows, "cpu", x), 8,
                           {"link_weight": 1.0, "train_negative_rate": 1.0}, opt, np.random.default_rng(0),
                           torch.Generator().manual_seed(0))
        assert np.isfinite(loss) and loss > 0
        score_pass(m, Stream(events(), 8, "cpu"), {"val": rows_by_day(rows, "cpu", x)}, 5)
        assert ("gate_mean" in m.role_log) == with_fusion
        if with_fusion:
            assert 0 <= m.role_log["gate_mean"] <= 1


def test_full_model_scores_ignore_transfers_after_the_day():
    """The full model, like the TGN, gives the same day-5 scores when later transfers change."""
    from earlymule.models.tgn import GatedFusion, RoleEncoder, TransitionEncoder
    torch.manual_seed(0)
    m = TGNAccount(NODES, torch.zeros(NODES), dim=8, neighbors=3, device="cpu", n_features=4,
                   role=RoleEncoder({"1d": [0], "7d": [1], "30d": [2]}, [3], dim=4), transition=TransitionEncoder(4),
                   fusion=GatedFusion(8, 4, 8))
    rows = pd.DataFrame([(a, d, a) for d in range(6) for a in range(NODES)], columns=["acct_id", "snapshot", "node"])
    x = np.random.default_rng(0).normal(size=(len(rows), 4)).astype(np.float32)
    e = events()
    full = score_pass(m, Stream(e, 3, "cpu"), {"s": rows_by_day(rows, "cpu", x)}, 5)["s"]
    changed = e.assign(log_amount=np.where(e.day.gt(5), 99.0, e.log_amount), dst=np.where(e.day.gt(5), 0, e.dst))
    moved = score_pass(m, Stream(changed, 3, "cpu"), {"s": rows_by_day(rows, "cpu", x)}, 5)["s"]
    np.testing.assert_allclose(full.score, moved.score, atol=1e-6)


def test_temporal_transition_reads_the_lagged_role(tmp_path):
    """With lag rows the input is [x(t) ; x(t − 7)]; changing only the lagged half changes q, and a misordered lag
    file is refused."""
    from earlymule.models.tgn import RoleEncoder, TransitionEncoder
    rows = pd.DataFrame({"acct_id": [1, 2, 1, 2], "snapshot": [3, 3, 4, 4], "node": [1, 2, 1, 2]})
    cur = rows[["acct_id", "snapshot"]].assign(a_1d=[0.0, 5.0, 1.0, 9.0], b_7d=[1.0, 2.0, 3.0, 4.0], c_30d=[2.0] * 4,
                                               d=[0.0] * 4)
    lag = cur.assign(a_1d=[0.0] * 4)
    rows.to_parquet(tmp_path / "rows_test.parquet")
    cur.to_parquet(tmp_path / "features_test.parquet")
    lag.to_parquet(tmp_path / "features_lag7_test.parquet")
    sc = FeatureScaler(cur.drop(columns=["acct_id", "snapshot"]))
    by_day = load_rows(tmp_path, "test", sc, "cpu", lag=7)
    assert by_day[4][3].shape[1] == 2 * sc.width
    torch.manual_seed(0)
    m = TGNAccount(NODES, torch.zeros(NODES), dim=8, neighbors=3, device="cpu", n_features=sc.width,
                   role=RoleEncoder({"1d": [0], "7d": [1], "30d": [2]}, [3], dim=4),
                   transition=TransitionEncoder(4, temporal=True)).eval()
    s = score_pass(m, Stream(events(), 8, "cpu"), {"s": by_day}, 4)["s"]
    same = {d: (*v[:3], torch.cat([v[3][:, :sc.width], v[3][:, :sc.width]], dim=1)) for d, v in by_day.items()}
    s_same = score_pass(m, Stream(events(), 8, "cpu"), {"s": same}, 4)["s"]
    assert not np.allclose(s.score, s_same.score)
    lag.iloc[[0, 1]] = lag.iloc[[1, 0]].to_numpy()
    lag.to_parquet(tmp_path / "features_lag7_test.parquet")
    with pytest.raises(ValueError):
        load_rows(tmp_path, "test", sc, "cpu", lag=7)


def test_account_losses_reduce_to_bce():
    """Focal with gamma 0 and no alpha, and weighted BCE with weight 1, equal plain BCE; focal shrinks easy rows."""
    logits, y = torch.tensor([3.0, -2.0, 0.5, -4.0]), torch.tensor([1.0, 0.0, 0.0, 1.0])
    bce = account_loss({}, "cpu")(logits, y)
    assert torch.isclose(focal_loss(logits, y, 0.0, None), bce)
    assert torch.isclose(account_loss({"account_loss": "weighted_bce", "pos_weight": 1.0}, "cpu")(logits, y), bce)
    assert focal_loss(logits, y, 2.0, None) < bce
    with pytest.raises(ValueError):
        account_loss({"account_loss": "hinge"}, "cpu")


def test_balanced_pos_weight_counts_kept_negatives():
    """3 positives and 600 negatives at a 1% rate keep 6 negatives, so each positive weighs 2."""
    rows = pd.DataFrame({"acct_id": range(603), "snapshot": np.repeat([0, 1, 2], 201), "node": range(603),
                         "label": [1.0] + [0.0] * 200 + [1.0] + [0.0] * 200 + [1.0] + [0.0] * 200})
    assert balanced_pos_weight(rows_by_day(rows, "cpu"), 0.01) == pytest.approx(2.0)


@pytest.mark.parametrize("cfg", [{"account_loss": "weighted_bce", "pos_weight": 5.0},
                                 {"account_loss": "focal", "focal_gamma": 2.0, "focal_alpha": 0.25}])
def test_train_epoch_with_other_account_losses_gives_finite_loss(cfg):
    """Weighted BCE and focal loss train one pass with a finite loss."""
    m = model()
    rows = pd.DataFrame({"acct_id": [1, 2, 3] * 4, "snapshot": np.repeat([2, 3, 4, 5], 3), "node": [1, 2, 3] * 4,
                         "label": [1.0, 0.0, 0.0] * 4})
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    loss = train_epoch(m, Stream(events(), 8, "cpu"), rows_by_day(rows, "cpu"), 8,
                       {"link_weight": 1.0, "train_negative_rate": 1.0, **cfg}, opt,
                       np.random.default_rng(0), torch.Generator().manual_seed(0))
    assert np.isfinite(loss) and loss > 0


def test_dropped_labels_stay_out_of_the_loss():
    """Rows with a NaN label (mules left out under label scarcity) are never trained on; the loss stays finite."""
    m = model()
    rows = pd.DataFrame({"acct_id": [1, 2, 3] * 4, "snapshot": np.repeat([2, 3, 4, 5], 3), "node": [1, 2, 3] * 4,
                         "label": [np.nan, 0.0, 0.0] * 4})
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    loss = train_epoch(m, Stream(events(), 8, "cpu"), rows_by_day(rows, "cpu"), 8,
                       {"link_weight": 0.0, "train_negative_rate": 1.0}, opt,
                       np.random.default_rng(0), torch.Generator().manual_seed(0))
    assert np.isfinite(loss)


def sender_model(kind: str) -> TGNAccount:
    """Small model with the sender branch: role vectors of the senders, or their plain features."""
    from earlymule.models.tgn import RoleEncoder, TransitionEncoder
    torch.manual_seed(0)
    role = RoleEncoder({"1d": [0], "7d": [1], "30d": [2]}, [3], dim=4) if kind == "role" else None
    m = TGNAccount(NODES, torch.zeros(NODES), dim=8, neighbors=3, device="cpu", n_features=4, role=role,
                   transition=TransitionEncoder(4) if role else None, senders=kind, sender_slots=3, sender_window=4,
                   sender_dim=4)
    with torch.no_grad():
        m.senders.unknown += 0.7  # starts at 0; moved so that the test sees it
    return m


def sender_rows(days: int = 6, accounts=range(NODES)) -> tuple[pd.DataFrame, np.ndarray]:
    """Scored rows with four random features, one per account and day."""
    rows = pd.DataFrame([(a, d, a) for d in range(days) for a in accounts], columns=["acct_id", "snapshot", "node"])
    return rows, np.random.default_rng(0).normal(size=(len(rows), 4)).astype(np.float32)


def test_pair_history_counts_earlier_days_only():
    """Same-day repeats do not count, so the history is the same for every order within the day."""
    e = pd.DataFrame({"src": [1, 1, 1, 1], "dst": [2, 2, 2, 3], "day": [0, 4, 4, 5], "log_amount": [1.0, 2.0, 3.0, 4.0],
                      "dow": [0, 4, 4, 5]})
    pair = torch.expm1(Stream(e, 5, "cpu").pair)
    np.testing.assert_allclose(pair.numpy(), [[0, 0], [1, 4], [1, 4], [0, 0]], atol=1e-5)


def test_inflow_buffer_keeps_the_newest_senders():
    """Only receivers get entries, and the newest inflows stay."""
    from earlymule.models.tgn import InflowBuffer
    buf = InflowBuffer(6, size=2, device="cpu")
    buf.insert(torch.tensor([1, 2, 3]), torch.tensor([0, 0, 0]))
    assert sorted(buf.neighbors[0].tolist()) == [2, 3] and sorted(buf.e_id[0].tolist()) == [1, 2]
    assert (buf.e_id[1:] == -1).all()
    buf.insert(torch.tensor([4]), torch.tensor([0]))
    assert sorted(buf.e_id[0].tolist()) == [2, 3]


@pytest.mark.parametrize("kind", ["role", "raw"])
def test_sender_branch_ignores_the_future_and_same_day_order(kind):
    """Day-5 scores do not move when later transfers change or when the stored rows are shuffled."""
    m, e = sender_model(kind), events()
    rows, x = sender_rows()
    score = lambda ev: score_pass(m, Stream(ev, 3, "cpu"), {"s": rows_by_day(rows, "cpu", x)}, 5)["s"].score  # noqa: E731
    full = score(e)
    changed = e.assign(log_amount=np.where(e.day.gt(5), 99.0, e.log_amount), src=np.where(e.day.gt(5), 0, e.src))
    np.testing.assert_allclose(full, score(changed), atol=1e-6)
    np.testing.assert_allclose(full, score(e.sample(frac=1, random_state=1)), atol=1e-6)


@pytest.mark.parametrize("kind", ["role", "raw"])
def test_sender_branch_reads_senders_and_nothing_else(kind):
    """Account 0 moves with the features of its sender inside the window, not with those of its receiver, of an old
    sender or of a stranger."""
    m = sender_model(kind).eval()
    # Account 0: paid by 1 on day 5 and by 2 on day 0 (outside the 4-day window), pays 3; 4 and 5 are strangers
    e = pd.DataFrame({"src": [2, 4, 1, 0], "dst": [0, 5, 0, 3], "day": [0, 4, 5, 5], "log_amount": [1.0, 2.0, 3.0, 4.0],
                      "dow": [0] * 4})
    rows, x = sender_rows()
    at = lambda a, d: d * NODES + a  # noqa: E731
    score = lambda v: score_pass(m, Stream(e, 5, "cpu"), {"s": rows_by_day(rows, "cpu", v)}, 5)["s"].score[at(0, 5)]  # noqa: E731
    base = score(x)
    for other, moves in [(1, True), (2, False), (3, False), (4, False)]:
        v = x.copy()
        v[at(other, 5)] += 2.0
        assert (abs(score(v) - base) > 1e-6) == moves, other


def test_sender_ablations_hide_their_input():
    """edge: no sender's features matter; sender_pair=False: the pair history does not; no graph: the branch still runs."""
    e = pd.DataFrame({"src": [1, 1], "dst": [0, 0], "day": [2, 5], "log_amount": [1.0, 3.0], "dow": [0, 0]})
    rows, x = sender_rows()
    other = x.copy()
    other[5 * NODES + 1] += 2.0

    def score(m, v, pair=None):
        stream = Stream(e, 5, "cpu")
        stream.pair = stream.pair if pair is None else pair
        return score_pass(m, stream, {"s": rows_by_day(rows, "cpu", v)}, 5)["s"].score[5 * NODES]

    for kwargs, feature_moves, pair_moves in [({"senders": "edge"}, False, True), ({"senders": "raw"}, True, True),
                                              ({"senders": "raw", "sender_pair": False}, True, False),
                                              ({"senders": "raw", "use_graph": False}, True, True)]:
        torch.manual_seed(0)
        m = TGNAccount(NODES, torch.zeros(NODES), dim=8, neighbors=3, device="cpu", n_features=4, sender_slots=3,
                       sender_window=4, sender_dim=4, **kwargs)
        base = score(m, x)
        assert (abs(score(m, other) - base) > 1e-6) == feature_moves, kwargs
        assert (abs(score(m, x, torch.full((2, 2), 5.0)) - base) > 1e-6) == pair_moves, kwargs


def test_sender_without_features_is_unknown():
    """A sender that is not in the day's table gets the learned vector, and training reads the full table."""
    m = sender_model("role").eval()
    e = pd.DataFrame({"src": [1], "dst": [0], "day": [5], "log_amount": [3.0], "dow": [0]})
    stream = Stream(e, 5, "cpu")
    m.observe(slice(0, 1), stream)
    x = torch.randn(2, 4)
    alone = m.read_senders(torch.tensor([0]), stream, 5, (torch.tensor([0]), x[:1]))
    full = m.read_senders(torch.tensor([0]), stream, 5, (torch.tensor([0, 1]), x))
    assert alone[3].sum() == 1 and alone[1].sum() == 0 and full[1].sum() == 1
    assert (m._row == -1).all()


@pytest.mark.parametrize("kind", ["role", "raw", "edge"])
def test_train_epoch_with_senders_gives_finite_loss(kind):
    """One training pass runs, and the sender branch gets gradients."""
    m = sender_model(kind)
    rows, x = sender_rows(9, range(1, 6))
    rows["label"] = (rows.acct_id == 1).astype(float)
    before = m.senders.key.weight.clone()
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    loss = train_epoch(m, Stream(events(), 8, "cpu"), rows_by_day(rows, "cpu", x), 8,
                       {"link_weight": 1.0, "train_negative_rate": 0.5}, opt, np.random.default_rng(0),
                       torch.Generator().manual_seed(0))
    assert np.isfinite(loss) and loss > 0 and not torch.allclose(before, m.senders.key.weight)


def test_sender_branch_needs_its_encoders():
    """Role vectors of senders need the role encoder; plain ones exclude it."""
    from earlymule.models.tgn import RoleEncoder
    role = RoleEncoder({"1d": [0], "7d": [1], "30d": [2]}, [3], dim=4)
    for kwargs in ({"senders": "role"}, {"senders": "raw", "role": role}):
        with pytest.raises(ValueError):
            TGNAccount(NODES, torch.zeros(NODES), dim=8, neighbors=3, device="cpu", n_features=4, **kwargs)


def history_model(**kwargs) -> TGNAccount:
    """Small model without graph memory: one input per window and one outside, then the past of the 7- and 30-day inputs."""
    from earlymule.models.tgn import HistoryTransition, RoleEncoder
    torch.manual_seed(0)
    role = RoleEncoder({"1d": [0], "7d": [1], "30d": [2]}, [3], dim=4)
    return TGNAccount(NODES, torch.zeros(NODES), dim=8, neighbors=3, device="cpu", n_features=6, use_graph=False, role=role,
                      transition=HistoryTransition(4), senders="role", sender_slots=3, sender_window=4, sender_dim=4, **kwargs).eval()


def test_history_transition_is_neutral_without_change():
    """The differences are 0 when a window equals its own past, and each past input moves only its window."""
    m = history_model()
    x = torch.tensor([[0.3, -0.5, 0.8, 0.1, -0.5, 0.8]])
    seen = []
    m.transition.mlp.register_forward_pre_hook(lambda _, args: seen.append(args[0][0, 4:].detach().clone()))
    m.encode_role(x)
    assert torch.allclose(seen[0], torch.zeros(8))
    for column, part in ((4, slice(0, 4)), (5, slice(4, 8))):
        y = x.clone()
        y[0, column] += 3.0
        m.encode_role(y)
        other = slice(4, 8) if part.start == 0 else slice(0, 4)
        assert seen[-1][part].abs().sum() > 0 and seen[-1][other].abs().sum() == 0


def test_history_inputs_come_from_the_lagged_files(tmp_path):
    """load_rows appends the 7-day inputs of the lag-7 file and the 30-day inputs of the lag-30 file."""
    from earlymule.models.tgn import load_rows
    keys = pd.DataFrame({"acct_id": [1, 2], "snapshot": [40, 40]})
    cols = ["n_1d", "n_7d", "n_30d", "days_since"]
    frame = lambda v: pd.concat([keys, pd.DataFrame(v, columns=cols, dtype="float32")], axis=1)  # noqa: E731
    now = frame([[1, 2, 3, 4], [2, 4, 9, 1]])
    frame([[7, 5, 7, 7], [7, 6, 7, 7]]).to_parquet(tmp_path / "features_lag7_val.parquet")
    frame([[8, 8, 1, 8], [8, 8, 2, 8]]).to_parquet(tmp_path / "features_lag30_val.parquet")
    now.to_parquet(tmp_path / "features_val.parquet")
    keys.assign(node=[1, 2], label=[0.0, 1.0]).to_parquet(tmp_path / "rows_val.parquet")
    scaler = FeatureScaler(now[cols])
    x = load_rows(tmp_path, "val", scaler, "cpu", history=True)[40][3].numpy()
    z = lambda j, v: (np.log1p(v) - scaler.mean[j]) / scaler.std[j]  # noqa: E731
    np.testing.assert_allclose(x[:, :4], scaler.transform(now), rtol=1e-5)
    np.testing.assert_allclose(x[:, 4:], np.c_[z(1, np.array([5, 6])), z(2, np.array([1, 2]))], rtol=1e-5)


def test_sender_before_reads_the_day_before_the_transfer():
    """Account 0 is paid by 1 on day 4; its day-5 score reads the features of 1 on day 3 and on no other day."""
    from earlymule.models.tgn import RoleEncoder, TransitionEncoder
    torch.manual_seed(0)
    m = TGNAccount(NODES, torch.zeros(NODES), dim=8, neighbors=3, device="cpu", n_features=4, use_graph=False,
                   role=RoleEncoder({"1d": [0], "7d": [1], "30d": [2]}, [3], dim=4), transition=TransitionEncoder(4), senders="role",
                   sender_slots=3, sender_window=4, sender_dim=4, sender_before=True).eval()
    e = pd.DataFrame({"src": [1, 4], "dst": [0, 5], "day": [4, 5], "log_amount": [1.0, 2.0], "dow": [4, 5]})
    rows, x = sender_rows()

    def score(v):
        days = rows_by_day(rows, "cpu", v)
        m.tables = {d: (n, f) for d, (n, _, _, f) in days.items()}
        return score_pass(m, Stream(e, 5, "cpu"), {"s": days}, 5)["s"].score[5 * NODES]
    base = score(x)
    for day, moves in [(2, False), (3, True), (4, False), (5, False)]:
        v = x.copy()
        v[day * NODES + 1] += 2.0
        assert (abs(score(v) - base) > 1e-6) == moves, day
    m.tables = {}


def test_roles_of_senders_work_without_transition():
    """Role vectors alone describe the account and its senders, and training runs."""
    from earlymule.models.tgn import RoleEncoder
    torch.manual_seed(0)
    m = TGNAccount(NODES, torch.zeros(NODES), dim=8, neighbors=3, device="cpu", n_features=4, use_graph=False,
                   role=RoleEncoder({"1d": [0], "7d": [1], "30d": [2]}, [3], dim=4), senders="role", sender_slots=3, sender_window=4,
                   sender_dim=4)
    rows, x = sender_rows(9, range(1, 6))
    rows = rows.assign(label=(rows.acct_id == 2).astype(float))
    cfg = {"link_weight": 1.0, "train_negative_rate": 1.0}
    loss = train_epoch(m, Stream(events(), 8, "cpu"), rows_by_day(rows, "cpu", x), 8, cfg, torch.optim.Adam(m.parameters(), lr=1e-2),
                       np.random.default_rng(0), torch.Generator().manual_seed(0))
    assert np.isfinite(loss) and loss > 0
