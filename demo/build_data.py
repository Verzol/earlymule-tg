"""Precompute the JSON the demo site reads: result summary, daily alerts and account timelines per dataset.

Inputs: experiments/experiments.csv, imported run folders (experiments/runs/<run>/<commit>/seed<N>/scores_test.parquet)
and the AMLSim output of each dataset (earlymule.models.tabular.load_inputs).
Outputs: demo/public/data/summary.json and demo/public/data/<dataset>/<model>.json.
Run (from the repository root, env earlymule): python demo/build_data.py [--datasets main moderate hard] [--seed 0]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from earlymule.config import load_paths
from earlymule.data import amlsim
from earlymule.evaluation.early_detection import daily_alerts
from earlymule.experiment_log import read_log, run_folder
from earlymule.models.tabular import load_config, load_inputs

OUT = Path(__file__).parent / "public" / "data"
DATASETS = {"main": "80K-earlymule-mule", "moderate": "80K-harder-moderate", "hard": "80K-harder-hard"}
# Demo models per dataset key: (label on the site, run name in experiments.csv, commit)
MODELS = {
    "main": [("LightGBM + counterparty", "lgbm_abl_full_cp", "6894b10"), ("LightGBM", "lgbm_abl_full", "956b8a1")],
    "moderate": [("LightGBM + counterparty", "lgbm_abl_full_cp_80K-harder-moderate", "6894b10"),
                 ("LightGBM", "lgbm_abl_full_80K-harder-moderate", "50e9a58")],
    "hard": [("LightGBM + counterparty", "lgbm_abl_full_cp_80K-harder-hard", "6894b10"),
             ("LightGBM", "lgbm_abl_full_80K-harder-hard", "50e9a58")],
}
# Result table rows: (label, {dataset key: run name}); empty runs are left out
SUMMARY = [
    ("LightGBM", {"main": "lgbm_abl_full", "moderate": "lgbm_abl_full_80K-harder-moderate",
                  "hard": "lgbm_abl_full_80K-harder-hard"}),
    ("LightGBM + counterparty", {"main": "lgbm_abl_full_cp", "moderate": "lgbm_abl_full_cp_80K-harder-moderate",
                                 "hard": "lgbm_abl_full_cp_80K-harder-hard"}),
    ("TGN with features", {"main": "tgn_features", "moderate": "tgn_features_80K-harder-moderate",
                           "hard": "tgn_features_80K-harder-hard"}),
    ("TGN with features + counterparty", {"main": "tgn_features_cp",
                                          "moderate": "tgn_features_cp_80K-harder-moderate"}),
    ("Role-transition step", {"main": "tgn_transition", "moderate": "tgn_transition_80K-harder-moderate",
                              "hard": "tgn_transition_80K-harder-hard"}),
    ("GraphSAGE", {"moderate": "graphsage_80K-harder-moderate", "hard": "graphsage_80K-harder-hard"}),
    ("STA-GT-inspired", {"main": "stagt", "moderate": "stagt_80K-harder-moderate", "hard": "stagt_80K-harder-hard"}),
    ("DyGFormer", {"main": "dygformer", "moderate": "dygformer_80K-harder-moderate",
                   "hard": "dygformer_80K-harder-hard"}),
]
TIMELINE_DAYS = 30


def headline(metrics: dict | str, k: int) -> dict:
    """Detection before forwarding and by completion at K alerts per day from one experiments.csv metrics cell."""
    metrics = json.loads(metrics) if isinstance(metrics, str) else metrics
    e = next(x for x in metrics["test"]["early_detection"] if x["k_per_day"] == k)
    return {"before_forwarding": e["detected_before_forwarding"], "by_completion": e["detected_by_completion"]}


def summary(log: pd.DataFrame, k: int) -> list[dict]:
    """Mean and range over seeds per model and dataset; the latest commit of each run name is used."""
    rows = []
    for label, runs in SUMMARY:
        row = {"model": label}
        for key, run in runs.items():
            s = log[log.run_name.eq(run)]
            if s.empty:
                continue
            # Several commits of one run name exist after reruns; the newest is the one the protocol reports
            s = s[s.commit.eq(s.commit.iloc[-1])].drop_duplicates("seed", keep="last")
            h = pd.DataFrame([headline(m, k) for m in s.metrics])
            row[key] = {"before_forwarding": round(h.before_forwarding.mean(), 3),
                        "range": [round(h.before_forwarding.min(), 3), round(h.before_forwarding.max(), 3)],
                        "by_completion": round(h.by_completion.mean(), 3), "seeds": len(s)}
        rows.append(row)
    return rows


def outcome(day: int, acct: int, mules: pd.DataFrame, others: pd.Index) -> str:
    """What an alert on `day` caught: early / late / finished / pre-onset mule, other case member, or normal."""
    if acct in mules.index:
        m = mules.loc[acct]
        if day < m.onset_day:
            return "mule_before_onset"
        if day > m.completion_day:
            return "mule_finished"
        return "mule_early" if day < m.first_illicit_outflow_day else "mule_late"
    return "case_member" if acct in others else "normal"


def timelines(tx: pd.DataFrame, illicit: set[int], alerts: pd.DataFrame) -> dict[str, list]:
    """Transfers of each alerted account in the TIMELINE_DAYS days up to its alert day (day, peer, amount, out, illicit)."""
    out = {}
    first = alerts.groupby("acct_id").snapshot.min()
    for acct, day in first.items():
        # 1. Both sides of the account's transfers inside the window ending on the alert day
        w = tx[(tx.day > day - TIMELINE_DAYS) & (tx.day <= day + 3)
               & (tx.orig_acct.eq(acct) | tx.bene_acct.eq(acct))]
        is_out = w.orig_acct.eq(acct)
        # 2. Three days after the alert are kept so the site can show what the alert prevented
        out[str(acct)] = [[int(d), int(p), round(float(a), 2), bool(o), int(s) in illicit]
                          for d, p, a, o, s in zip(w.day, np.where(is_out, w.bene_acct, w.orig_acct), w.base_amt,
                                                   is_out, w.seq)]
    return out


def build_dataset(key: str, log: pd.DataFrame, seed: int, k: int, cooldown: int) -> None:
    """Write <dataset>/<model>.json: alerts per test day with outcomes, mule facts and account timelines."""
    # 1. Ground truth and transfers of the dataset
    paths = load_paths().with_dataset(DATASETS[key])
    inputs = load_inputs(paths)
    mules, others, tx = inputs["mules"], inputs["other_members"], inputs["tx"]
    base = amlsim.read_base_date(paths.amlsim_conf)
    illicit = set(amlsim.load_alert_transactions(paths.dataset_dir, base).tran_id.astype(int))
    folder = OUT / key
    folder.mkdir(parents=True, exist_ok=True)
    for label, run, commit in MODELS[key]:
        # 2. The run's test scores and its daily alerts, as the evaluation computes them
        scores = pd.read_parquet(run_folder(run, commit, seed) / "scores_test.parquet")
        alerts = daily_alerts(scores[["acct_id", "snapshot", "score"]], k, cooldown)
        alerts = alerts.assign(rank=alerts.groupby("snapshot").cumcount() + 1)
        days = {}
        for day, g in alerts.groupby("snapshot"):
            days[str(int(day))] = [{"acct": int(a), "rank": int(r), "score": round(float(s), 4),
                                    "outcome": outcome(int(day), int(a), mules, others)}
                                   for a, r, s in zip(g.acct_id, g["rank"], g.score)]
        # 3. Facts of the mules among the alerted accounts (onset, first outflow, completion, typology)
        hit = mules.loc[mules.index.intersection(alerts.acct_id.unique())]
        facts = {str(a): {"onset": int(m.onset_day), "first_outflow": None if pd.isna(m.first_illicit_outflow_day)
                          else int(m.first_illicit_outflow_day), "completion": int(m.completion_day),
                          "typology": m.typology} for a, m in hit.iterrows()}
        doc = {"dataset": DATASETS[key], "model": label, "run": run, "commit": commit, "seed": seed, "k": k,
               "cooldown_days": cooldown, "days": days, "mules": facts,
               "timelines": timelines(tx, illicit, alerts)}
        name = "lgbm_cp" if "_cp" in run else "lgbm"
        (folder / f"{name}.json").write_text(json.dumps(doc, separators=(",", ":")))
        print(key, label, len(days), "days", len(doc["timelines"]), "accounts")


def main() -> None:
    """Write summary.json and the alert files of the chosen datasets."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    cfg = load_config("daily.yaml")
    k, cooldown = cfg["headline_k"], cfg["alert_cooldown_days"]
    OUT.mkdir(parents=True, exist_ok=True)
    log = read_log()
    (OUT / "summary.json").write_text(json.dumps({"k": k, "rows": summary(log, k)}, indent=1))
    for key in args.datasets:
        build_dataset(key, log, args.seed, k, cooldown)


if __name__ == "__main__":
    main()
