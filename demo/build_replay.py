"""Precompute the sample cases of the Alert replay page: daily ranks of three models and the transfers around one account.

The main dataset uses the six cases of earlymule.analysis.case_study (reports/figures/case_study/cases.csv). The harder
levels use similar kinds of case, chosen by rule (pick_by_rule), ties to the lowest acct_id.
Inputs: saved test scores and detection tables of three seeds per model, ground truth, AMLSim transfers.
Output: demo/public/data/<dataset>/replay.json; for the main dataset also method.json, the one mule that the Methodology
page follows through every step.
Run (from the repository root, env earlymule): python demo/build_replay.py [--datasets main moderate hard]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from earlymule.analysis.error_analysis import alert_kind
from earlymule.analysis.harder_signals import pass_through_middles
from earlymule.config import load_paths, repo_root
from earlymule.data import amlsim
from earlymule.data.ground_truth import mule_table
from earlymule.evaluation.early_detection import daily_alerts
from earlymule.experiment_log import run_folder
from earlymule.models.tabular import load_config, load_inputs

OUT = Path(__file__).parent / "public" / "data"
DATASETS = {"main": "80K-earlymule-mule", "moderate": "80K-harder-moderate", "hard": "80K-harder-hard"}
SEEDS = (0, 1, 2)
BEFORE, AFTER = 30, 6  # days shown before and after the deciding day
SECOND_HOP = 3  # latest other transfers kept per direct partner
# Model key on the site -> dataset -> (run name, commit)
RUNS = {
    "lgbm": {"main": ("lgbm_abl_full", "956b8a1"), "moderate": ("lgbm_abl_full_80K-harder-moderate", "50e9a58"),
             "hard": ("lgbm_abl_full_80K-harder-hard", "50e9a58")},
    "lgbm_cp": {"main": ("lgbm_abl_full_cp", "6894b10"), "moderate": ("lgbm_abl_full_cp_80K-harder-moderate", "6894b10"),
                "hard": ("lgbm_abl_full_cp_80K-harder-hard", "6894b10")},
    "emtg": {"main": ("tgn_transition", "7bfcfb4"), "moderate": ("tgn_transition_80K-harder-moderate", "50e9a58"),
             "hard": ("tgn_transition_80K-harder-hard", "98331d6")},
}
# Methodology example: the case-study mule that the role transition catches in time and LightGBM alerts too early
EXAMPLE = {"acct": 466, "day": 661, "first": 630, "last": 690}
EXAMPLE_FEATURES = ["n_in", "amt_in", "peers_in", "new_share_in", "n_out", "imbalance"]
# Site names of the case-study cases
MAIN_NAMES = {"Typical catch": "Caught in time", "Timely with the role transition only": "Timely with EarlyMule-TG, too early with LightGBM",
              "Missed, known partner": "Too late, paid by a known partner", "Missed, new partner": "Too late, small sum and one day",
              "False alarm, ordinary account": "False alarm, ordinary account",
              "False alarm, destination of a case": "False alarm, exit of a case"}


def load_runs(key: str, k: int, cooldown: int, gt: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Detection rows of eligible mules, alerts with their kind, and daily ranks, over all models and seeds."""
    det, alerts, ranks = [], [], []
    for model, runs in RUNS.items():
        per_seed = []
        for s in SEEDS:
            folder = run_folder(*runs[key], s)
            d = pd.read_parquet(folder / "detection_test.parquet")
            det.append(d[d.k.eq(k) & d.can_precede_forwarding].assign(model=model, seed=s))
            scores = pd.read_parquet(folder / "scores_test.parquet", columns=["acct_id", "snapshot", "score"])
            a = daily_alerts(scores, k, cooldown)
            alerts.append(a.assign(kind=alert_kind(a, gt).to_numpy(), model=model, seed=s))
            per_seed.append(scores.groupby("snapshot").score.rank(ascending=False, method="first").astype("float32"))
        # Median rank over the seeds; the rows of a model's three score files are the same account-days
        base = scores[["acct_id", "snapshot"]].assign(model=model)
        base["rank"] = np.median(np.column_stack(per_seed), axis=1).astype("float32")
        ranks.append(base)
    return pd.concat(det), pd.concat(alerts), pd.concat(ranks)


def false_alarm(alerts: pd.DataFrame, keep: pd.Series) -> tuple[int, int]:
    """(acct_id, day) alerted by most runs on one day among the kept alerts."""
    n = alerts[keep].groupby(["acct_id", "snapshot"]).size()
    acct, day = n[n.eq(n.max())].index.sort_values()[0]
    return int(acct), int(day)


def pick_by_rule(det: pd.DataFrame, alerts: pd.DataFrame, middles: pd.Index) -> list[tuple[str, int, int]]:
    """(name, acct_id, deciding day) per kind of case on a harder level; mules decide on the day before the first outflow."""
    # Mules with too little history to be scored before the money leaves are left out: they have no rank to show
    g = det[~det.typology.eq("cycle") & det.rankable_before_forwarding].groupby("acct_id")
    m = g[["onset_day", "first_illicit_outflow_day", "completion_day"]].first()
    hits, last = g.before_forwarding.sum(), m.first_illicit_outflow_day - 1
    # 1. Runs that alert each mule from the first outflow to a few days later, and in the 30 days before its case
    a = alerts.merge(m, left_on="acct_id", right_index=True)
    count = lambda keep: a[keep].groupby("acct_id")[["model", "seed"]].apply(  # noqa: E731
        lambda x: len(x.drop_duplicates())).reindex(m.index, fill_value=0)
    late = count(a.snapshot.ge(a.first_illicit_outflow_day) & a.snapshot.le(a.first_illicit_outflow_day + AFTER))
    early = count(a.snapshot.lt(a.onset_day) & a.snapshot.ge(a.onset_day - BEFORE))
    first = lambda keep: int(m.index[keep].min())  # noqa: E731
    best = lambda x: x.eq(x.max())  # noqa: E731
    ordinary = alerts.kind.eq("ordinary account")
    # 2. Never in time (hits 0) splits by cause: alerted after the money left, alerted too early, or never near the top
    cases = [("Caught in time", first(best(hits))),
             ("Too late, after the money left", first(best(late.where(hits.eq(0) & early.eq(0), -1)))),
             ("Too early, then blocked by the 30-day rest", first(best(early.where(hits.eq(0) & late.eq(0), -1)))),
             ("Never alerted", first(hits.eq(0) & late.eq(0) & early.eq(0)))]
    return [(n, acct, int(last[acct])) for n, acct in cases] + [
        ("False alarm, pass-through account", *false_alarm(alerts, ordinary & alerts.acct_id.isin(middles))),
        ("False alarm, exit of a case", *false_alarm(alerts, alerts.kind.eq("member destination, during case")))]


def neighbourhood(tx: pd.DataFrame, acct: int, first: int, last: int, case: set[int]) -> list[list]:
    """Transfers within two steps of acct in [first, last] as [from, to, day, amount, illicit 0/1].

    Kept: every transfer of the account, the SECOND_HOP latest other transfers of each partner, and the illicit
    transfers of the account's own case.
    """
    w = tx[tx.day.between(first, last)]
    own = w[w.orig_acct.eq(acct) | w.bene_acct.eq(acct)]
    partners = pd.Index(pd.unique(own[["orig_acct", "bene_acct"]].to_numpy().ravel())).drop(acct, errors="ignore")
    rest = w[~w.index.isin(own.index) & (w.orig_acct.isin(partners) | w.bene_acct.isin(partners))]
    near = pd.concat([rest.assign(p=rest.orig_acct), rest.assign(p=rest.bene_acct)])
    near = near[near.p.isin(partners)].sort_values(["day", "seq"]).groupby("p").tail(SECOND_HOP)
    keep = own.index.union(near.index).union(w.index[w.seq.isin(case)])
    e = w.loc[keep].sort_values(["day", "seq"])
    return [[int(a), int(b), int(d), round(float(x)), int(i)]
            for a, b, d, x, i in zip(e.orig_acct, e.bene_acct, e.day, e.base_amt, e.illicit)]


def method_example(tx: pd.DataFrame, mules: pd.DataFrame, ranks: pd.DataFrame, agreed: pd.DataFrame, export: Path) -> dict:
    """The Methodology example: the mule's own transfers, milestones, window features on one day, ranks and alerts."""
    acct, day, first, last = (EXAMPLE[k] for k in ("acct", "day", "first", "last"))
    own = tx[(tx.orig_acct.eq(acct) | tx.bene_acct.eq(acct)) & tx.day.between(first, last)].sort_values(["day", "seq"])
    cols = [f"{f}_{w}d" for w in (1, 7, 30) for f in EXAMPLE_FEATURES]
    f = pd.read_parquet(export / "features_test.parquet", columns=["acct_id", "snapshot", *cols],
                        filters=[("acct_id", "==", acct), ("snapshot", "==", day)]).iloc[0]
    m = mules.loc[acct]
    r = ranks[ranks.acct_id.eq(acct) & ranks.snapshot.between(first, last)]
    a = agreed[agreed.acct_id.eq(acct) & agreed.snapshot.between(first, last)]
    return {**EXAMPLE, "onset": int(m.onset_day), "first_outflow": int(m.first_illicit_outflow_day), "completion": int(m.completion_day),
            "transfers": [[int(d), int(o == acct), round(float(x)), int(i)]
                          for d, o, x, i in zip(own.day, own.orig_acct, own.base_amt, own.illicit)],
            "features": {f"{w}": {n: None if pd.isna(f[f"{n}_{w}d"]) else round(float(f[f"{n}_{w}d"]), 3) for n in EXAMPLE_FEATURES}
                         for w in (1, 7, 30)},
            "ranks": {k: {str(int(d)): round(float(v)) for d, v in zip(g.snapshot, g["rank"])} for k, g in r.groupby("model")},
            "alerts": {k: sorted(int(d) for d in a.snapshot[a.model.eq(k)]) for k in RUNS}}


def build(key: str) -> None:
    """Write replay.json of one dataset."""
    cfg = load_config("daily.yaml")
    paths = load_paths().with_dataset(DATASETS[key])
    # 1. Ground truth, transfers with their illicit flag, and the saved runs
    gt = pd.read_parquet(paths.dataset_processed / "ground_truth.parquet")
    mules, members = mule_table(gt), pd.Index(gt.acct_id.unique())
    bad = amlsim.load_alert_transactions(paths.dataset_dir, amlsim.read_base_date(paths.amlsim_conf))
    tx = load_inputs(paths)["tx"].reset_index(drop=True)
    tx["illicit"] = tx.seq.isin(bad.tran_id).astype(int)
    det, alerts, ranks = load_runs(key, cfg["headline_k"], cfg["alert_cooldown_days"], gt)

    # 2. The cases
    if key == "main":
        table = pd.read_csv(repo_root() / "reports" / "figures" / "case_study" / "cases.csv")
        cases = [(MAIN_NAMES[c], int(a), int(d)) for c, a, d in zip(table["case"], table.acct_id, table.deciding_day)]
    else:
        raw = pd.read_csv(paths.dataset_dir / "alert_transactions.csv", usecols=["alert_id", "alert_type", "orig_acct", "bene_acct"])
        middles = pass_through_middles(raw)
        cases = pick_by_rule(det, alerts, middles)

    # 3. Per case: milestones, ranks and alert days per model, transfers around the account
    out = []
    agreed = alerts.groupby(["model", "acct_id", "snapshot"]).size()
    agreed = agreed[agreed.ge(2)].reset_index()
    if key == "main":
        doc = method_example(tx, mules, ranks, agreed, paths.processed / "kaggle" / DATASETS[key])
        (OUT / key / "method.json").write_text(json.dumps(doc, separators=(",", ":"), allow_nan=False))
        print("method example", doc, flush=True)
    for name, acct, day in cases:
        first, last = max(day - BEFORE, 0), min(day + AFTER, int(tx.day.max()))
        r = ranks[ranks.acct_id.eq(acct) & ranks.snapshot.between(first, last)]
        a = agreed[agreed.acct_id.eq(acct) & agreed.snapshot.between(first, last)]
        m = mules.loc[acct] if acct in mules.index else None
        case_ids = gt.alert_id[gt.acct_id.eq(acct)].unique()
        doc = {"name": name, "acct": acct, "day": day, "first": first, "last": last,
               "role": None if m is not None or acct not in members else str(gt.role[gt.acct_id.eq(acct)].iloc[0]),
               "mule": None if m is None else {"onset": int(m.onset_day), "first_outflow": int(m.first_illicit_outflow_day),
                                               "completion": int(m.completion_day), "typology": m.typology},
               "ranks": {k: {str(int(d)): round(float(v)) for d, v in zip(g.snapshot, g["rank"])} for k, g in r.groupby("model")},
               "alerts": {k: sorted(int(d) for d in a.snapshot[a.model.eq(k)]) for k in RUNS},
               "transfers": neighbourhood(tx, acct, first, last, set(bad.tran_id[bad.alert_id.isin(case_ids)]))}
        out.append(doc)
        print(key, name, acct, day, doc["mule"], doc["role"], doc["alerts"], len(doc["transfers"]), "transfers", flush=True)
    (OUT / key / "replay.json").write_text(json.dumps(out, separators=(",", ":"), allow_nan=False))


def main() -> None:
    """Build the chosen datasets one after another."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    for key in parser.parse_args().datasets:
        build(key)


if __name__ == "__main__":
    main()
