"""Partner-history features for daily account scoring (harder data): age, schedule and money share of partners.

At day t only transfers on or before t are read (end-of-day cut-off). For each account that sent or received money
in the last `window` days, over its partners of that window:
- how old each relation is (days since the pair's first transfer ever) and whether it is fresh (started in the window);
- whether it is recurring (transfers on at least `recur_days` distinct days over the last `long_window` days) and how
  regular its schedule is (coefficient of variation of the gaps between those days);
- the share of the money, not only of the partners, that moves over fresh or recurring relations.
Input: an export's events.parquet (src, dst, day, log_amount; node ids equal acct_id).
Run: python -m earlymule.features.partner_history --data <export folder> [--out DIR] [--window 7] [--long-window 90]
Writes features_ph_{train,val,test}.parquet (acct_id, snapshot, features) and features_ph.json in --out.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = ["ph_out_recurring_share", "ph_out_fresh_share", "ph_out_amt_fresh_share", "ph_out_partner_age_med",
            "ph_in_amt_recurring_share", "ph_in_amt_fresh_share", "ph_in_gap_cv_min", "ph_in_partner_age_med"]


def pair_days(events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily totals per directed pair and the pair table.

    Returns:
        daily: one row per (pair, day) sorted by day, with amount and prev (the pair's previous transfer day, NaN at
            its first); prev only looks back, so a row holds nothing later than its own day.
        pairs: src, dst and first (first transfer day), indexed by pair id.
    """
    daily = events.groupby(["src", "dst", "day"], as_index=False).amount.sum()
    daily["pair"] = daily.groupby(["src", "dst"], sort=False).ngroup()
    daily["prev"] = daily.groupby("pair").day.shift()
    pairs = daily.groupby("pair").agg(src=("src", "first"), dst=("dst", "first"), first=("day", "min"))
    return daily.sort_values("day", kind="stable").reset_index(drop=True), pairs


def day_features(daily: pd.DataFrame, pairs: pd.DataFrame, t: int, window: int, long_window: int,
                 recur_days: int) -> pd.DataFrame:
    """Partner-history features of every account with a transfer in (t - window, t], indexed by acct_id."""
    days, n = daily.day.to_numpy(), len(pairs)
    lo_long, lo, hi = (np.searchsorted(days, d, side="right") for d in (t - long_window, t - window, t))
    # 1. Pairs active in the window: money moved, relation age, fresh or not
    win = daily.iloc[lo:hi]
    w = win.groupby("pair").amount.sum().to_frame("amt").join(pairs)
    w["age"] = t - w["first"]
    w["fresh"] = w["first"] > t - window
    # 2. Distinct transfer days and gaps between them over the long window
    pair, prev = daily.pair.to_numpy()[lo_long:hi], daily.prev.to_numpy()[lo_long:hi]
    inside = prev > t - long_window  # both ends of the gap lie in the long window
    gap, gap_pair = (days[lo_long:hi] - prev)[inside], pair[inside]
    k = np.bincount(gap_pair, minlength=n)[w.index]
    s1 = np.bincount(gap_pair, weights=gap, minlength=n)[w.index]
    s2 = np.bincount(gap_pair, weights=gap**2, minlength=n)[w.index]
    w["recurring"] = k + 1 >= recur_days
    with np.errstate(invalid="ignore", divide="ignore"):
        w["gap_cv"] = np.where(w.recurring & (k > 0), np.sqrt(np.maximum(k * s2 - s1**2, 0)) / s1, np.nan)
    w["amt_fresh"], w["amt_recurring"] = w.amt * w.fresh, w.amt * w.recurring
    # 3. Outflow side (account = sender) and inflow side (account = receiver)
    o, i = w.groupby("src"), w.groupby("dst")
    out = pd.DataFrame({"ph_out_recurring_share": o.recurring.mean(), "ph_out_fresh_share": o.fresh.mean(),
                        "ph_out_amt_fresh_share": o.amt_fresh.sum() / o.amt.sum(),
                        "ph_out_partner_age_med": o.age.median()})
    inn = pd.DataFrame({"ph_in_amt_recurring_share": i.amt_recurring.sum() / i.amt.sum(),
                        "ph_in_amt_fresh_share": i.amt_fresh.sum() / i.amt.sum(),
                        "ph_in_gap_cv_min": i.gap_cv.min(), "ph_in_partner_age_med": i.age.median()})
    res = out.join(inn, how="outer")
    res.index.name = "acct_id"
    return res[FEATURES].astype("float32")


def features_for_days(events: pd.DataFrame, days, window: int = 7, long_window: int = 90,
                      recur_days: int = 3) -> pd.DataFrame:
    """day_features for each day in `days`, stacked: acct_id, snapshot, features (accounts with a transfer only)."""
    daily, pairs = pair_days(events)
    parts = [day_features(daily, pairs, int(t), window, long_window, recur_days).reset_index().assign(snapshot=int(t))
             for t in sorted(set(days))]
    return pd.concat(parts, ignore_index=True)[["acct_id", "snapshot", *FEATURES]]


def main() -> None:
    """Write the partner-history features of every export row, one file per split; accounts without a transfer get NaN."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="export folder (events.parquet, rows_<split>.parquet)")
    parser.add_argument("--out", help="output folder; default the export folder")
    parser.add_argument("--window", type=int, default=7)
    parser.add_argument("--long-window", type=int, default=90)
    parser.add_argument("--recur-days", type=int, default=3)
    args = parser.parse_args()
    data, out = Path(args.data), Path(args.out or args.data)
    events = pd.read_parquet(data / "events.parquet", columns=["src", "dst", "day", "log_amount"])
    events["amount"] = np.expm1(events.pop("log_amount").astype("float64"))
    # 1. One pass over every scored day, then split by the export's rows
    rows = {s: pd.read_parquet(data / f"rows_{s}.parquet", columns=["acct_id", "snapshot"]) for s in ("train", "val", "test")}
    days = pd.concat([r.snapshot for r in rows.values()]).unique()
    feats = features_for_days(events, days, args.window, args.long_window, args.recur_days)
    out.mkdir(parents=True, exist_ok=True)
    for split, r in rows.items():
        r.merge(feats, on=["acct_id", "snapshot"], how="left").to_parquet(out / f"features_ph_{split}.parquet", index=False)
    meta = {"window": args.window, "long_window": args.long_window, "recur_days": args.recur_days, "features": FEATURES}
    (out / "features_ph.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
