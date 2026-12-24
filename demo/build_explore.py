"""Precompute the JSON of the Data and Exploratory analysis pages: example cases, milestones and feature behaviour.

Inputs per dataset: ground truth, alert_transactions.csv, the exported rows and features (data/processed/kaggle/<run>)
and the decision-day ranks of reports/figures/harder_signals/<run>_{univariate,outranked}.csv.
Outputs: demo/public/data/<dataset>/cases.json and demo/public/data/<dataset>/eda.json.
Run (from the repository root, env earlymule): python demo/build_explore.py [--datasets main moderate hard]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from earlymule.analysis.harder_signals import decision_rows, pass_through_middles
from earlymule.config import load_paths, repo_root
from earlymule.data import amlsim
from earlymule.data.ground_truth import mule_table

OUT = Path(__file__).parent / "public" / "data"
DATASETS = {"main": "80K-earlymule-mule", "moderate": "80K-harder-moderate", "hard": "80K-harder-hard"}
CASES_PER_TYPOLOGY = 4
MAX_GAP = 10  # last bar of the milestone histogram holds MAX_GAP days or more
OFFSETS = range(-14, 8)  # days around the first illicit inflow
SHARE = [-np.inf, 0, 0.25, 0.5, 0.75, np.inf]
SHARE_LABELS = ["0", "0–25%", "25–50%", "50–75%", "75–100%"]
COUNT = [-np.inf, 0, 1, 2, 3, 5, 10, np.inf]
COUNT_LABELS = ["0", "1", "2", "3", "4–5", "6–10", "11+"]
# Feature -> (bin edges, right-closed; bin labels)
FEATURES = {
    "new_share_in_7d": (SHARE, SHARE_LABELS), "new_share_in_30d": (SHARE, SHARE_LABELS),
    "new_peers_in_7d": (COUNT, COUNT_LABELS), "n_in_7d": (COUNT, COUNT_LABELS), "n_in_30d": (COUNT, COUNT_LABELS),
    "days_since_last_in": ([-np.inf, 0, 1, 3, 7, 14, 30, np.inf], ["0", "1", "2–3", "4–7", "8–14", "15–30", "31+"]),
    "n_in_7d_over_30d": (SHARE, SHARE_LABELS), "fwd_3d_30d": (SHARE, SHARE_LABELS),
}


def r4(x: float) -> float | None:
    """Rounded float for JSON; NaN becomes null."""
    return None if pd.isna(x) else round(float(x), 4)


def shares(x: pd.Series, edges: list[float], labels: list[str]) -> dict:
    """Share of accounts per bin, the share with no value, and the number of accounts."""
    n = len(x)
    counts = pd.cut(x, edges, labels=labels).value_counts().reindex(labels, fill_value=0)
    return {"bins": [r4(c / n) for c in counts], "missing": r4(x.isna().mean()), "n": n}


def example_cases(gt: pd.DataFrame, raw: pd.DataFrame, base: pd.Timestamp) -> list[dict]:
    """CASES_PER_TYPOLOGY cases per typology whose size is closest to the typology's median, ties to the lowest id."""
    raw = raw.assign(day=amlsim.to_day(raw.tran_timestamp, base))
    out = []
    # 1. Laundering cases: members with their role and milestones, transfers in day order
    for typ, g in gt.groupby("typology"):
        size = g.groupby("alert_id").acct_id.nunique()
        order = (size - size.median()).abs().sort_values(kind="stable").index[:CASES_PER_TYPOLOGY]
        for alert in sorted(order):
            t = raw[raw.alert_id.eq(alert)].sort_values(["day", "tran_id"])
            members = [{"acct": int(m.acct_id), "role": m.role, "mule": bool(m.is_mule_candidate)}
                       for m in g[g.alert_id.eq(alert)].itertuples()]
            out.append({"typology": typ, "alert": int(alert), "members": members,
                        "transfers": [[int(a), int(b), int(d), round(float(x), 2)]
                                      for a, b, d, x in zip(t.orig_acct, t.bene_acct, t.day, t.base_amt)]})
    # 2. Legitimate pass-through groups (harder levels): the first episode only, since the group repeats for two years
    pt = raw[raw.alert_type.eq("pass_through")]
    for alert in sorted(pt.alert_id.unique())[:CASES_PER_TYPOLOGY]:
        t = pt[pt.alert_id.eq(alert)].sort_values(["day", "tran_id"])
        t = t[t.day <= t.day.min() + 5]
        both = set(t.orig_acct) & set(t.bene_acct)
        members = [{"acct": int(a), "role": "pass_through" if a in both else "source" if a in set(t.orig_acct)
                    else "destination", "mule": False} for a in pd.unique(t[["orig_acct", "bene_acct"]].to_numpy().ravel())]
        out.append({"typology": "pass_through", "alert": int(alert), "members": members,
                    "transfers": [[int(a), int(b), int(d), round(float(x), 2)]
                                  for a, b, d, x in zip(t.orig_acct, t.bene_acct, t.day, t.base_amt)]})
    return out


def dataset_facts(gt: pd.DataFrame, mules: pd.DataFrame, raw: pd.DataFrame, export: Path) -> dict:
    """Size of the dataset: accounts, transfers, illicit transfers, laundering cases, mules per typology."""
    return {"accounts": len(pd.read_parquet(export / "nodes.parquet", columns=["acct_id"])),
            "transfers": len(pd.read_parquet(export / "events.parquet", columns=["day"])),
            "illicit": int((~raw.alert_type.isin(amlsim.LEGIT_TYPOLOGIES)).sum()), "cases": int(gt.alert_id.nunique()),
            "mules": len(mules), "by_typology": {t: int(n) for t, n in mules.typology.value_counts().items()}}


def milestones(mules: pd.DataFrame) -> dict:
    """Per typology (and all): days from first illicit inflow to first illicit outflow, as counts 0..MAX_GAP+."""
    gap = (mules.first_illicit_outflow_day - mules.onset_day).astype("float").dropna()
    out = {}
    for typ, g in [("all", gap), *gap.groupby(mules.typology.reindex(gap.index))]:
        out[typ] = {"counts": np.bincount(g.clip(upper=MAX_GAP).astype(int), minlength=MAX_GAP + 1).tolist(),
                    "median": float(g.median()), "same_day": r4(g.eq(0).mean())}
    return out


def read_features(sel: pd.DataFrame, export: Path) -> pd.DataFrame:
    """The page's features for the chosen (acct_id, snapshot) rows; one split in memory at a time."""
    parts = [pd.read_parquet(export / f"features_{s}.parquet", columns=["acct_id", "snapshot", *FEATURES])
             .merge(sel, on=["acct_id", "snapshot"]) for s in ("train", "val", "test")]
    return pd.concat(parts, ignore_index=True)


def trajectories(rows: pd.DataFrame) -> dict:
    """Per typology (and all) and feature: [q25, median, q75] per day offset, and the number of scored mules."""
    out = {}
    for typ, g in [("all", rows), *rows.groupby("typology")]:
        by = g.groupby("offset")
        q = by[list(FEATURES)].quantile([0.25, 0.5, 0.75]).unstack().reindex(OFFSETS)
        out[typ] = {"n": by.size().reindex(OFFSETS, fill_value=0).tolist(),
                    **{f: [[r4(v) for v in row] for row in q[f].to_numpy()] for f in FEATURES}}
    return out


def decision_ranks(path: Path) -> dict:
    """Where test mules rank on their decision day, and the median number of accounts above the missed ones."""
    r = pd.read_csv(path)
    labels = ["1–10", "11–50", "51–200", "201–1,000", "1,001+"]
    bins = pd.cut(r["rank"], [0, 10, 50, 200, 1000, np.inf], labels=labels).value_counts().reindex(labels)
    missed = r[r["rank"] > 10]
    groups = ["pass_through_middle", "pass_through_other", "active_mule", "other_member", "other"]
    return {"labels": labels, "bins": [r4(b / len(r)) for b in bins], "median": float(r["rank"].median()),
            "n": len(r), "above": {g: float(missed[g].median()) for g in groups}}


def build(key: str) -> None:
    """Write cases.json and eda.json of one dataset."""
    run = DATASETS[key]
    paths = load_paths().with_dataset(run)
    export = paths.processed / "kaggle" / run
    figures = repo_root() / "reports" / "figures" / "harder_signals"
    # 1. Ground truth, mules (first case) and example cases
    gt = pd.read_parquet(paths.dataset_processed / "ground_truth.parquet")
    mules, members = mule_table(gt), pd.Index(gt.acct_id.unique())
    raw = pd.read_csv(paths.dataset_dir / "alert_transactions.csv")
    cases = example_cases(gt, raw, amlsim.read_base_date(paths.amlsim_conf))
    folder = OUT / key
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "cases.json").write_text(
        json.dumps({"facts": dataset_facts(gt, mules, raw, export), "cases": cases}, separators=(",", ":")))

    # 2. Decision-day rows, the same draw as earlymule.analysis.harder_signals (20 controls per mule, seed 0)
    rows = pd.concat([pd.read_parquet(export / f"rows_{s}.parquet", columns=["acct_id", "snapshot"])
                      for s in ("train", "val", "test")], ignore_index=True)
    has_pt = raw.alert_type.eq("pass_through").any()
    middles = pass_through_middles(raw) if has_pt else pd.Index([])
    dec = decision_rows(rows, mules, members, middles, 20, 0)
    # 3. Rows of every mule around its first illicit inflow; days when it is not in the scored population are absent
    onset = mules.onset_day.astype(int)
    around = pd.concat([pd.DataFrame({"acct_id": onset.index, "snapshot": onset.to_numpy() + o, "offset": o,
                                      "typology": mules.typology.to_numpy()}) for o in OFFSETS], ignore_index=True)
    want = pd.concat([dec[["acct_id", "snapshot"]], around[["acct_id", "snapshot"]]]).drop_duplicates()
    feats = read_features(want, export)
    dec = dec.merge(feats, on=["acct_id", "snapshot"])
    dec["typology"] = dec.acct_id.map(mules.typology)
    traj = around.merge(feats, on=["acct_id", "snapshot"])

    # 4. Distributions per group; mules also per typology
    groups = {g: d for g, d in dec.groupby("group")}
    dist = {f: {"labels": lab, **{g: shares(d[f], edges, lab) for g, d in groups.items()},
                "by_typology": {t: shares(d[f], edges, lab) for t, d in groups["mule"].groupby("typology")}}
            for f, (edges, lab) in FEATURES.items()}
    uni = pd.read_csv(figures / f"{run}_univariate.csv").head(12)
    band = groups["control"][list(FEATURES)].quantile([0.25, 0.5, 0.75])
    doc = {"dataset": run, "mules": len(mules), "gaps": milestones(mules), "offsets": list(OFFSETS),
           "trajectories": trajectories(traj), "control_band": {f: [r4(v) for v in band[f]] for f in FEATURES},
           "distributions": dist, "ranks": decision_ranks(figures / f"{run}_outranked.csv"),
           "separation": [{"feature": u.feature, "auc": r4(max(u.roc_auc, 1 - u.roc_auc)), "lower": bool(u.roc_auc < 0.5),
                           "median_mule": r4(u.median_mule), "median_other": r4(u.median_other)} for u in uni.itertuples()]}
    (folder / "eda.json").write_text(json.dumps(doc, separators=(",", ":"), allow_nan=False))
    print(key, len(cases), "cases;", {g: len(d) for g, d in groups.items()}, "gap median", doc["gaps"]["all"],
          "rank median", doc["ranks"]["median"], flush=True)


def main() -> None:
    """Build the chosen datasets one after another."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    for key in parser.parse_args().datasets:
        build(key)


if __name__ == "__main__":
    main()
