"""Counterparty and partner-history features for daily account scoring (harder data, reports/harder_signals.md).

At day t only transfers on or before t are read (end-of-day cut-off). For each account that received money in the
last `window` days:
- what its senders did in the same window: how many receivers each sender paid for the first time ever (a case
  source pays several fresh accounts at once, a pass-through sender pays the same middle on a schedule), and the
  share of each sender's receivers that were fresh;
- how established its inflow partners are: the share of its window senders that paid it on at least `recur_days`
  distinct days over the last `long_window` days, and the share first seen within `long_window` days.
Input: an export's events.parquet (src, dst, day; node ids equal acct_id).
Run: python -m earlymule.features.counterparty --data <export folder> [--window 7] [--long-window 90]
Writes features_cp_{train,val,test}.parquet (acct_id, snapshot, features) in the export folder, rows of rows_<split>.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = ["cp_src_fresh_max", "cp_src_fresh_mean", "cp_src_fresh_share_mean", "cp_in_recurring_share",
            "cp_in_new_long_share"]


def pair_first_day(events: pd.DataFrame) -> pd.Series:
    """First day each directed pair transferred, indexed by (src, dst); looked up only for pairs seen by day t."""
    return events.groupby(["src", "dst"]).day.min()


def day_features(events: pd.DataFrame, t: int, first: pd.Series, window: int, long_window: int,
                 recur_days: int) -> pd.DataFrame:
    """Counterparty features of every account with an inflow in (t - window, t], indexed by acct_id.

    Args:
        events: transfers sorted by day.
        first: pair_first_day(events); safe over all days because only pairs active by t are looked up.
    """
    days = events.day.to_numpy()
    lo, hi = np.searchsorted(days, t - window, side="right"), np.searchsorted(days, t, side="right")
    win = events.iloc[lo:hi][["src", "dst"]].drop_duplicates()
    if win.empty:
        return pd.DataFrame(columns=FEATURES, dtype="float32")
    # 1. Fresh pairs: first transfer ever inside the window
    fd = first.reindex(pd.MultiIndex.from_frame(win)).to_numpy()
    win = win.assign(fresh=fd > t - window, new_long=fd > t - long_window)
    # 2. Per sender: receivers paid for the first time in the window, and their share of all its receivers
    g = win.groupby("src")
    sender = pd.DataFrame({"fresh_src": g.fresh.sum(), "share": g.fresh.mean()})
    s = win.join(sender, on="src")
    # 3. Recurring partners: distinct transfer days of each pair over the long window
    lo_long = np.searchsorted(days, t - long_window, side="right")
    long = events.iloc[lo_long:hi]
    pair_days = long.groupby(["src", "dst"]).day.nunique().rename("pair_days")
    s = s.join(pair_days, on=["src", "dst"]).assign(recurring=lambda f: f.pair_days >= recur_days)
    # 4. Per receiver: summaries over its window senders
    r = s.groupby("dst")
    out = pd.DataFrame({"cp_src_fresh_max": r.fresh_src.max(), "cp_src_fresh_mean": r.fresh_src.mean(),
                        "cp_src_fresh_share_mean": r.share.mean(), "cp_in_recurring_share": r.recurring.mean(),
                        "cp_in_new_long_share": r.new_long.mean()})
    out.index.name = "acct_id"
    return out.astype("float32")


def features_for_days(events: pd.DataFrame, days, window: int = 7, long_window: int = 90,
                      recur_days: int = 3) -> pd.DataFrame:
    """day_features for each day in `days`, stacked: acct_id, snapshot, features (accounts with an inflow only)."""
    events = events.sort_values("day", kind="stable").reset_index(drop=True)
    first = pair_first_day(events)
    parts = [day_features(events, int(t), first, window, long_window, recur_days).reset_index().assign(snapshot=int(t))
             for t in sorted(set(days))]
    return pd.concat(parts, ignore_index=True)[["acct_id", "snapshot", *FEATURES]]


def main() -> None:
    """Write the counterparty features of every export row, one file per split; accounts without inflow get NaN."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="export folder (events.parquet, rows_<split>.parquet)")
    parser.add_argument("--window", type=int, default=7)
    parser.add_argument("--long-window", type=int, default=90)
    parser.add_argument("--recur-days", type=int, default=3)
    args = parser.parse_args()
    data = Path(args.data)
    events = pd.read_parquet(data / "events.parquet", columns=["src", "dst", "day"])
    # 1. One pass over every scored day, then split by the export's rows
    rows = {s: pd.read_parquet(data / f"rows_{s}.parquet", columns=["acct_id", "snapshot"]) for s in ("train", "val", "test")}
    days = pd.concat([r.snapshot for r in rows.values()]).unique()
    feats = features_for_days(events, days, args.window, args.long_window, args.recur_days)
    for split, r in rows.items():
        r.merge(feats, on=["acct_id", "snapshot"], how="left").to_parquet(data / f"features_cp_{split}.parquet", index=False)
    meta = {"window": args.window, "long_window": args.long_window, "recur_days": args.recur_days, "features": FEATURES}
    (data / "features_cp.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
