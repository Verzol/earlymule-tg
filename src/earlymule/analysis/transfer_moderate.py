"""Payment scoring against end-of-day alerts on the moderate harder level (protocol section 13, descriptive).

Holds of H = 10 new accounts a day (transfer_lgbm, threshold from validation) against the K = 10 end-of-day alerts of
the daily LightGBM of the same seed, on the mules both tables cover that leave a day before their first outflow; then
the mules that LightGBM first alerted on the day of their first outflow, where the end-of-day share is 0 by definition.
Input: folder with transfer_lgbm_<variant>/seed<N>/{holds_test_h10.parquet,metrics.json}, the logged daily runs.
Output: reports/figures/transfer/moderate_{variants,comparisons}.csv.
Run: python -m earlymule.analysis.transfer_moderate --runs <folder> [--n 10000]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from earlymule.config import repo_root
from earlymule.evaluation.compare import load_tables
from earlymule.evaluation.transfer_holds import share_ci
from earlymule.evaluation.uncertainty import paired_bootstrap_difference

DAILY = "lgbm_abl_full_80K-harder-moderate"
VARIANTS = ["sender", "full", "no_shortcuts_strict"]


def align(hold: pd.DataFrame, day: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Both tables on the counted mules they share, in the same order."""
    h = hold[hold.can_precede_forwarding].set_index("acct_id")
    d = day[day.can_precede_forwarding].set_index("acct_id")
    both = h.index.intersection(d.index).sort_values()
    return h.loc[both].reset_index(), d.loc[both].reset_index()


def main() -> None:
    """Write the variant metrics and the comparisons with the end-of-day alerts."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", required=True)
    parser.add_argument("--n", type=int, default=10000)
    args = parser.parse_args()
    runs, out = Path(args.runs), repo_root() / "reports" / "figures" / "transfer"
    _, daily = load_tables(DAILY, None)
    variants, comparisons = [], []
    for v in VARIANTS:
        for s in range(3):
            folder = runs / f"transfer_lgbm_{v}" / f"seed{s}"
            m = json.loads((folder / "metrics.json").read_text())
            t = m["h10"]["test"]
            variants.append({"variant": v, "seed": s, "test_pr_auc": m["test_pr_auc"], "holds_per_day": t["holds_per_day"],
                             "legit_held_per_1000": t["false_holds_per_1000_legit"], "caught_can_precede": t["caught_can_precede"]["share"],
                             "caught_all": t["caught_all"]["share"], "caught_same_day": t["caught_same_day"]["share"]})
            # 1. Paired with the end-of-day alerts of the same seed
            hold, day = align(pd.read_parquet(folder / "holds_test_h10.parquet"), daily[s][daily[s].k.eq(10)])
            d = paired_bootstrap_difference(hold, day, args.n, s)
            # 2. Mules the end-of-day alerts reached one day too late
            late = hold[day.detect_day.eq(day.first_illicit_outflow_day).to_numpy()]
            r = share_ci(late, "before_forwarding", None, args.n, s)
            comparisons.append({"variant": v, "seed": s, "mules": len(hold), "holds": hold.before_forwarding.mean(),
                                "end_of_day": day.before_forwarding.mean(), "difference": d["difference"],
                                "ci_low": d["difference_ci95"][0], "ci_high": d["difference_ci95"][1],
                                "late_mules": r["mules"], "late_mules_held_in_time": r["share"],
                                "late_ci_low": r["ci95"][0], "late_ci_high": r["ci95"][1]})
    variants, comparisons = pd.DataFrame(variants), pd.DataFrame(comparisons)
    variants.round(4).to_csv(out / "moderate_variants.csv", index=False)
    comparisons.round(4).to_csv(out / "moderate_comparisons.csv", index=False)
    print(variants.groupby("variant").mean(numeric_only=True).drop(columns="seed").round(3).to_string())
    print(comparisons.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
