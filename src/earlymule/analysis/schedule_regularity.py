"""How regular normal payments are, and how visible that makes the payment a mule receives (data spec section 13).

On a fixed schedule an account sends the same number of payments every week, so one extra payment stands out in the
sender's own counts, including the payment to the mule itself. Three groups of numbers, on the training days only:
1. Regularity of the senders with at least 20 payments: share of weeks with the account's usual number of payments,
   variation of the weekly count, variation of the gaps between payments (standard deviation / mean; 1 = Poisson).
2. Visibility: for each payment, the sender's payments of the last 7 days minus 7/30 of those of the last 30 days, at the
   end of the day; ROC-AUC of the payments to mules before their first illicit outflow against payments between accounts
   outside every case, with the payment itself counted and not counted.
3. Example: weekly number of payments of a few accounts, for the figure.
Input: transactions.csv, alert_transactions.csv and ground truth of each run.
Output: reports/figures/schedule_regularity/<dataset>.json and, with several datasets, comparison.png.
Run: python -m earlymule.analysis.schedule_regularity --datasets <run> [<run> ...]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from earlymule.config import load_paths
from earlymule.data import amlsim
from earlymule.data.ground_truth import mule_table

OUT = Path("reports/figures/schedule_regularity")
LAST_DAY = 432  # first validation day; later days are not read
MIN_PAYMENTS = 20


def weekly_counts(tx: pd.DataFrame) -> pd.DataFrame:
    """Payments sent per week (columns) by each account with at least MIN_PAYMENTS; whole weeks only."""
    weeks = tx[tx.day < LAST_DAY // 7 * 7]
    table = weeks.assign(week=weeks.day // 7).groupby(["orig_acct", "week"]).size().unstack(fill_value=0)
    return table[table.sum(axis=1) >= MIN_PAYMENTS]


def regularity(tx: pd.DataFrame) -> dict:
    """Group 1 of the module header; medians over accounts."""
    w = weekly_counts(tx)
    days = tx[tx.orig_acct.isin(w.index)].sort_values("day").groupby("orig_acct").day
    gaps = days.agg(lambda d: np.diff(d.to_numpy()).std() / np.diff(d.to_numpy()).mean())
    return {"senders": len(w), "payments_a_week": round(float(w.mean(axis=1).median()), 2),
            "weeks_with_usual_count": round(float(w.eq(w.mode(axis=1)[0], axis=0).mean(axis=1).mean()), 3),
            "weekly_count_variation": round(float((w.std(axis=1) / w.mean(axis=1)).median()), 3),
            "gap_variation": round(float(gaps.median()), 3)}


def off_schedule(tx: pd.DataFrame, payments: pd.DataFrame, leave_out: bool) -> np.ndarray:
    """Sender's 7-day count minus 7/30 of its 30-day count at the end of each payment's day.

    Args:
        payments: orig_acct, bene_acct, day.
        leave_out: do not count the sender's payments to the same receiver.
    """
    def count(keys: list[str], w: int) -> np.ndarray:
        # Cumulative number of payments per key, read at day t and at day t - w
        c = tx.groupby([*keys, "day"]).size().groupby(level=keys).cumsum().rename("n").reset_index().sort_values("day")
        q = payments[[*keys, "day"]].reset_index(drop=True).rename_axis("row").reset_index()
        at = [pd.merge_asof(q.assign(day=q.day - s).sort_values("day"), c, on="day", by=keys).set_index("row").n.reindex(q.row).fillna(0)
              for s in (0, w)]
        return (at[0] - at[1]).to_numpy()

    short, long = count(["orig_acct"], 7), count(["orig_acct"], 30)
    if leave_out:
        pair = ["orig_acct", "bene_acct"]
        short, long = short - count(pair, 7), long - count(pair, 30)
    return short - long * 7 / 30


def visibility(tx: pd.DataFrame, illicit: pd.DataFrame, gt: pd.DataFrame, seed: int = 0) -> dict:
    """Group 2 of the module header."""
    # 1. Payments to mules from onset to the day before the first illicit outflow
    m = mule_table(gt)[["onset_day", "first_illicit_outflow_day"]].astype(float)
    p = illicit.join(m, on="bene_acct")
    early = p[(p.day >= p.onset_day) & (p.day < p.first_illicit_outflow_day) & p.day.between(30, LAST_DAY - 1)]
    # 2. Payments between accounts outside every case, 20,000 at random
    case = set(gt.acct_id)
    normal = tx[~tx.orig_acct.isin(case) & ~tx.bene_acct.isin(case) & tx.day.between(30, LAST_DAY - 1)]
    normal = normal.sample(min(20_000, len(normal)), random_state=seed)
    out = {"payments_to_mules": len(early), "normal_payments": len(normal)}
    for name, leave in (("auc_with_own_payment", False), ("auc_without_own_payment", True)):
        a, b = off_schedule(tx, early, leave), off_schedule(tx, normal, leave)
        out[name] = round(float(roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b])), 3)
    return out


def figure(tables: dict[str, pd.DataFrame], path: Path, seed: int = 0) -> None:
    """Weekly number of payments of six ordinary accounts in each run, one panel per run."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(tables), figsize=(4.6 * len(tables), 3.2), sharey=True, squeeze=False)
    for ax, (name, w) in zip(axes[0], tables.items()):
        usual = w[w.mean(axis=1).between(0.9, 3.1)]
        for _, row in usual.sample(6, random_state=seed).iloc[:, :40].iterrows():
            ax.plot(row.index, row.to_numpy(), lw=1, alpha=0.8)
        ax.set(title=name, xlabel="Week")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("Payments sent")
    fig.tight_layout()
    fig.savefig(path, dpi=200)


def main() -> None:
    """Measure every run, write one JSON each and the comparison figure."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", required=True, help="AMLSim run folders")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tables = {}
    for name in args.datasets:
        paths = load_paths().with_dataset(name)
        base = amlsim.read_base_date(paths.amlsim_conf)
        tx = pd.read_csv(paths.dataset_dir / "transactions.csv", usecols=["orig_acct", "bene_acct", "tran_timestamp"])
        tx["day"] = amlsim.to_day(tx.pop("tran_timestamp"), base)
        tx = tx[tx.day < LAST_DAY]
        gt = pd.read_parquet(paths.dataset_processed / "ground_truth.parquet")
        # The loader drops the legitimate typologies, so only laundering transfers are left
        illicit = amlsim.load_alert_transactions(paths.dataset_dir, base)[["orig_acct", "bene_acct", "day"]]
        result = {"dataset": name, **regularity(tx), **visibility(tx, illicit, gt)}
        (OUT / f"{name}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(json.dumps(result))
        tables[name] = weekly_counts(tx)
    if len(tables) > 1:
        figure(tables, OUT / "comparison.png")


if __name__ == "__main__":
    main()
