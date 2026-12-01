"""Measured values of the harder-data targets (data spec section 12) on one AMLSim run, before any model is trained.

Changes 1 to 4b of the spec table: new partners of regular accounts, legitimate pass-through accounts, forwarded
share of mules, illicit against normal amounts, mules paid by an upstream member before onset, reused mules.
Input: transactions.csv and alert_transactions.csv of the run, and its ground truth (python -m earlymule.data.ground_truth).
Output: reports/figures/harder_targets/<dataset>.json, also printed.
Run: python -m earlymule.analysis.harder_targets [--dataset <AMLSim run>]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from earlymule.config import load_paths
from earlymule.data import amlsim

OUT = Path("reports/figures/harder_targets")
QUANTILES = [0.05, 0.5, 0.95]


def new_partner_share(tx: pd.DataFrame, days: range, min_tx: int = 20) -> float:
    """Share of regular account-days (at least min_tx transfers up to the day) with a never-seen partner in the 7 days.

    Args:
        tx: orig_acct, bene_acct, day of every transfer.
        days: scoring days to sample (end-of-day cutoff).
    """
    # 1. Both sides of each transfer; a pair is new on the first day it appears in either direction
    s = pd.concat([pd.DataFrame({"a": tx.orig_acct, "b": tx.bene_acct, "day": tx.day}),
                   pd.DataFrame({"a": tx.bene_acct, "b": tx.orig_acct, "day": tx.day})])
    new_days = s.groupby(["a", "b"]).day.min().reset_index().groupby("a").day.apply(np.sort)
    all_days = s.groupby("a").day.apply(np.sort)
    # 2. Regular account-days and whether a new pair appeared in (t - 7, t]
    hit = tot = 0
    for a, d in all_days.items():
        nd = new_days.get(a, np.array([]))
        for t in days:
            if np.searchsorted(d, t, side="right") >= min_tx:
                tot += 1
                hit += bool(((nd > t - 7) & (nd <= t)).any())
    return hit / tot


def forwarding(alert_tx: pd.DataFrame) -> pd.DataFrame:
    """Per (alert, account) that receives and sends in the alert: forwarded share and days from last inflow to first outflow."""
    i = alert_tx.groupby(["alert_id", "bene_acct"]).agg(inflow=("base_amt", "sum"), last_in=("day", "max"))
    o = alert_tx.groupby(["alert_id", "orig_acct"]).agg(outflow=("base_amt", "sum"), first_out=("day", "min"))
    i.index.names = o.index.names = ["alert_id", "acct_id"]
    m = i.join(o, how="inner")
    return m.assign(share=m.outflow / m.inflow, wait=m.first_out - m.last_in)


def known_upstream_share(mules: pd.DataFrame, tx: pd.DataFrame) -> float:
    """Share of mule-cases whose case has an upstream member that paid the mule before its onset in that case."""
    up = mules[["alert_id", "acct_id", "onset_day", "upstream_accounts"]].explode("upstream_accounts").dropna()
    hit = up.merge(tx[["orig_acct", "bene_acct", "day"]], left_on=["upstream_accounts", "acct_id"],
                   right_on=["orig_acct", "bene_acct"])
    known = hit[hit.day < hit.onset_day.astype(float)][["alert_id", "acct_id"]].drop_duplicates()
    return len(known) / len(mules)


def q(series: pd.Series) -> list[float]:
    """5th, 50th and 95th percentiles, rounded."""
    return series.quantile(QUANTILES).round(3).tolist()


def main() -> None:
    """Measure every target of the spec table on one run and write them as JSON."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", help="AMLSim run folder; default from configs/paths.yaml")
    args = parser.parse_args()
    paths = load_paths()
    paths = paths.with_dataset(args.dataset) if args.dataset else paths

    # 1. Transfers, all alert transfers (legitimate typologies included, read raw) and the ground truth
    base = amlsim.read_base_date(paths.amlsim_conf)
    tx = pd.read_csv(paths.dataset_dir / "transactions.csv", usecols=["orig_acct", "bene_acct", "base_amt", "alert_id",
                                                                    "tran_timestamp"])
    tx["day"] = amlsim.to_day(tx.pop("tran_timestamp"), base)
    raw = pd.read_csv(paths.dataset_dir / "alert_transactions.csv")
    raw["day"] = amlsim.to_day(raw.pop("tran_timestamp"), base)
    gt = pd.read_parquet(paths.dataset_processed / "ground_truth.parquet")
    mules = gt[gt.is_mule_candidate & gt.typology.str.startswith("mule_")]

    # 2. Targets in the order of the spec table
    pt = forwarding(raw[raw.alert_type.eq("pass_through")])
    fm = forwarding(raw[raw.alert_type.str.startswith("mule_")])
    illicit = raw[~raw.alert_type.isin(amlsim.LEGIT_TYPOLOGIES)]
    per_mule = mules.groupby("acct_id").alert_id.nunique()
    out = {"dataset": paths.dataset, "transfers": len(tx),
           "1_new_partner_share": round(new_partner_share(tx, range(60, int(tx.day.max()) + 1, 15)), 3),
           "2_pass_through_accounts": int(pt.index.get_level_values("acct_id").nunique()),
           "2_pass_through_episodes": len(pt), "2_pass_through_forwarded_q": q(pt.share) if len(pt) else None,
           "2_pass_through_wait_days_q": q(pt.wait) if len(pt) else None,
           "3a_mule_forwarded_q": q(fm.share),
           "3b_median_amount_illicit": round(float(illicit.base_amt.median()), 1),
           "3b_median_amount_normal": round(float(tx.base_amt[tx.alert_id.lt(0)].median()), 1),
           "4a_known_upstream_share": round(known_upstream_share(mules, tx), 3),
           "4b_reused_mule_share": round(float(per_mule.gt(1).mean()), 3),
           "layered_mules": len(per_mule), "layered_mule_cases": len(mules)}

    # 3. Write and print
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{paths.dataset}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
