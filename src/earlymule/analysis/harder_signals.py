"""Which signals still separate mules before their first outflow on the harder data (protocol section 12).

At the decision point (end of the day before a mule's first illicit outflow) each mule row of the export is compared
with random regular accounts outside every case on the same days, and on the harder levels with the middle accounts
of the legitimate pass-through groups. Single-feature ROC-AUC uses the export's 72 point-in-time features, so the
rows are exactly what the models score. With --model, mean |SHAP| of a saved LightGBM model on the mule rows. With --scores, who outranks each test mule on
its decision day in a saved test scoring (pass-through middles, other pass-through group accounts, active mules,
other case members, other accounts).
Input: data/processed/kaggle/<dataset>/ (rows_*, features_*, nodes), the dataset's ground truth and, for the harder
levels, alert_transactions.csv.
Output: reports/figures/harder_signals/<dataset>_{univariate,pass_through,shap,outranked}.csv, top rows printed.
Run: python -m earlymule.analysis.harder_signals --dataset <run> [--model <model.txt>] [--scores <scores_test.parquet>]
     [--controls 20] [--seed 0]
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from earlymule.analysis.eda import univariate_table
from earlymule.config import load_paths, repo_root
from earlymule.data.ground_truth import mule_table


def pass_through_accounts(alert_tx: pd.DataFrame) -> pd.Index:
    """Every account of a pass_through alert: senders, middle and receivers."""
    pt = alert_tx[alert_tx.alert_type.eq("pass_through")]
    return pd.Index(pd.unique(pd.concat([pt.orig_acct, pt.bene_acct])))


def outranked(scores: pd.DataFrame, mules: pd.DataFrame, members: pd.Index, middles: pd.Index,
              pt_all: pd.Index) -> pd.DataFrame:
    """Per test mule scored on its decision day: its daily rank and how many accounts of each group score above it.

    Groups: pass-through middles, other pass-through group accounts, mules active that day (onset to last completion),
    other case members, every other account.
    """
    s = scores.assign(rank=scores.groupby("snapshot").score.rank(ascending=False, method="first"))
    dec = (mules.first_illicit_outflow_day.dropna() - 1).astype(int)
    rows = []
    for acct, d in dec.items():
        day = s[s.snapshot.eq(d)]
        me = day[day.acct_id.eq(acct)]
        if me.empty:
            continue
        above = day.acct_id[day.score > me.score.iloc[0]]
        known = above[above.isin(mules.index)]
        active = known[(mules.onset_day.reindex(known).to_numpy() <= d) & (mules.completion_day.reindex(known).to_numpy() >= d)]
        rows.append({"acct_id": acct, "snapshot": d, "rank": int(me["rank"].iloc[0]), "n_scored": len(day),
                     "pass_through_middle": int(above.isin(middles).sum()),
                     "pass_through_other": int((above.isin(pt_all) & ~above.isin(middles) & ~above.isin(members)).sum()),
                     "active_mule": len(active),
                     "other_member": int((above.isin(members) & ~above.isin(mules.index)).sum()),
                     "other": int((~above.isin(members) & ~above.isin(pt_all)).sum())})
    return pd.DataFrame(rows)


def pass_through_middles(alert_tx: pd.DataFrame) -> pd.Index:
    """Accounts that both receive and send inside one pass_through alert (the group's middle account)."""
    pt = alert_tx[alert_tx.alert_type.eq("pass_through")]
    recv = pt[["alert_id", "bene_acct"]].rename(columns={"bene_acct": "acct_id"})
    send = pt[["alert_id", "orig_acct"]].rename(columns={"orig_acct": "acct_id"})
    return pd.Index(recv.merge(send).acct_id.unique())


def decision_rows(rows: pd.DataFrame, mules: pd.DataFrame, members: pd.Index, middles: pd.Index, n_controls: int,
                  seed: int) -> pd.DataFrame:
    """Scored rows at each mule's decision day, plus controls and pass-through middles on the same days.

    Args:
        rows: export rows (acct_id, snapshot) of all splits.
        mules: mule_table output (indexed by acct_id) with first_illicit_outflow_day.
        members: every case member, excluded from the controls.
        middles: pass-through middle accounts (empty on the main dataset).
    Returns:
        acct_id, snapshot, group in {mule, control, pass_through}.
    """
    rng = np.random.default_rng(seed)
    # 1. Mule rows: the day before the first illicit outflow, only when the mule is in the scored population then
    want = (mules.first_illicit_outflow_day.dropna() - 1).astype(int).rename("snapshot").reset_index()
    m = rows.merge(want, on=["acct_id", "snapshot"])
    days = m.snapshot.unique()
    day_rows = rows[rows.snapshot.isin(days)]
    # 2. Random regular non-members on the same days, n_controls per mule row of that day
    others = day_rows[~day_rows.acct_id.isin(members) & ~day_rows.acct_id.isin(middles)]
    per_day = m.snapshot.value_counts()
    ctrl = pd.concat([g.sample(min(len(g), per_day[d] * n_controls), random_state=int(rng.integers(1 << 31)))
                      for d, g in others.groupby("snapshot")])
    # 3. Pass-through middles scored on those days
    pt = day_rows[day_rows.acct_id.isin(middles)]
    return pd.concat([m.assign(group="mule"), ctrl.assign(group="control"), pt.assign(group="pass_through")],
                     ignore_index=True)[["acct_id", "snapshot", "group"]]


def attach_features(sel: pd.DataFrame, export) -> pd.DataFrame:
    """The 72 export features and initial_deposit of the selected rows (all splits searched)."""
    parts = []
    for split in ("train", "val", "test"):
        f = pd.read_parquet(export / f"features_{split}.parquet")
        parts.append(f.merge(sel, on=["acct_id", "snapshot"]))
    nodes = pd.read_parquet(export / "nodes.parquet")[["acct_id", "initial_deposit"]]
    return pd.concat(parts, ignore_index=True).merge(nodes, on="acct_id", how="left")


def shap_table(model_path: str, frame: pd.DataFrame) -> pd.DataFrame:
    """Mean |SHAP| (LightGBM pred_contrib) per feature on the mule rows, and its share of the total."""
    import lightgbm as lgb

    booster = lgb.Booster(model_file=model_path)
    names = booster.feature_name()
    x = frame.loc[frame.group.eq("mule"), names]
    contrib = np.abs(booster.predict(x, pred_contrib=True)[:, :-1]).mean(axis=0)
    out = pd.DataFrame({"feature": names, "mean_abs_shap": contrib})
    out["share"] = out.mean_abs_shap / out.mean_abs_shap.sum()
    return out.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def main() -> None:
    """Build the decision rows of one dataset and write the univariate, pass-through and SHAP tables."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", help="AMLSim run folder; default from configs/paths.yaml")
    parser.add_argument("--model", help="LightGBM model.txt to explain on the mule rows")
    parser.add_argument("--scores", help="saved test scores (scores_test.parquet) to rank the mules in")
    parser.add_argument("--controls", type=int, default=20, help="random regular non-members per mule row")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    paths = load_paths()
    paths = paths.with_dataset(args.dataset) if args.dataset else paths
    name = args.dataset or paths.dataset
    export = repo_root() / "data" / "processed" / "kaggle" / name

    # 1. Mules, case members and pass-through middles
    gt = pd.read_parquet(paths.dataset_processed / "ground_truth.parquet")
    mules = mule_table(gt)
    members = pd.Index(gt.acct_id.unique())
    raw = pd.read_csv(paths.dataset_dir / "alert_transactions.csv", usecols=["alert_id", "alert_type", "orig_acct",
                                                                             "bene_acct"])
    middles = pass_through_middles(raw) if raw.alert_type.eq("pass_through").any() else pd.Index([])
    rows = pd.concat([pd.read_parquet(export / f"rows_{s}.parquet", columns=["acct_id", "snapshot"])
                      for s in ("train", "val", "test")], ignore_index=True)

    # 2. Decision rows with their features
    frame = attach_features(decision_rows(rows, mules, members, middles, args.controls, args.seed), export)
    feats = [c for c in frame.columns if c not in ("acct_id", "snapshot", "group")]
    print(name, frame.group.value_counts().to_dict())

    # 3. Mules against random regular accounts, and against pass-through middles when there are any
    out = repo_root() / "reports" / "figures" / "harder_signals"
    out.mkdir(parents=True, exist_ok=True)
    uni = univariate_table(frame[frame.group.ne("pass_through")].assign(is_mule=lambda f: f.group.eq("mule")), feats)
    uni.to_csv(out / f"{name}_univariate.csv", index=False)
    print(uni[["feature", "roc_auc", "median_mule", "median_other"]].head(10).to_string(index=False))
    if frame.group.eq("pass_through").any():
        pt = univariate_table(frame[frame.group.ne("control")].assign(is_mule=lambda f: f.group.eq("mule")), feats)
        pt.to_csv(out / f"{name}_pass_through.csv", index=False)
        print("mules vs pass-through middles")
        print(pt[["feature", "roc_auc", "median_mule", "median_other"]].head(10).to_string(index=False))
    if args.model:
        sh = shap_table(args.model, frame)
        sh.to_csv(out / f"{name}_shap.csv", index=False)
        print(sh.head(10).to_string(index=False))
    if args.scores:
        # 4. Who fills the daily alert budget above the mules the model misses on their decision day
        pt_all = pass_through_accounts(raw) if len(middles) else pd.Index([])
        rk = outranked(pd.read_parquet(args.scores), mules, members, middles, pt_all)
        rk.to_csv(out / f"{name}_outranked.csv", index=False)
        missed = rk[rk["rank"] > 10]
        print("decision-day rank <= 10: %.3f; missed mules, median accounts above by group:" % (rk["rank"] <= 10).mean())
        print(missed.drop(columns=["acct_id", "snapshot", "rank", "n_scored"]).median().to_dict())


if __name__ == "__main__":
    main()
