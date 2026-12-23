"""Confirmatory families of protocol section 12: round 1 on the draws G1-G3, round 2 on G4-G8.

Per draw, each counted mule's detection before forwarding at K is averaged over the three seeds of each model and
the two models are differenced per mule. A hierarchical case bootstrap resamples laundering cases within each
draw and pools the draws weighted by their counted mules; two-sided bootstrap p-values get Holm's correction
across the family. Better: Holm p < 0.05, positive pooled difference, positive in at least two of the three draws
(round 1) or four of the five (round 2); round 2 also calls the mirror case worse.
The per-seed rule of section 6 is reported per draw alongside. Comparisons 1 and 4 are repeated against the
local LightGBM run as a sensitivity row (outside the family, no correction). Round 2 adds each comparison pooled over
all eight draws, descriptive.
Input: logged runs <run>_<draw> with detection_test.parquet (import_scores), ground truth and export of each draw.
Output: experiments/runs/comparisons/confirmatory[_round2]_k<K>.csv and _by_draw.csv.
Run: python -m earlymule.evaluation.confirmatory [--round 2] [--k 10] [--n 10000] [--seed 0]
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from earlymule.analysis.error_analysis import known_upstream
from earlymule.config import load_paths
from earlymule.evaluation.compare import compare_tables, load_tables

DRAWS = ["80K-earlymule-mule-g1", "80K-earlymule-mule-g2", "80K-earlymule-mule-g3"]
SEEDS = {0, 1, 2}
# (name, model A, model B, mule subset); A - B, positive means A catches more mules before forwarding
FAMILY = [("1 TGN with features vs LightGBM", "tgn_features", "lgbm_abl_full", None),
          ("2 role-transition vs TGN with features", "tgn_transition", "tgn_features", None),
          ("3 role-transition vs LightGBM, 5% of cases", "tgn_transition_lf0.05", "lgbm_abl_full_lf0.05", None),
          ("4 role-transition vs LightGBM, known upstream", "tgn_transition", "lgbm_abl_full", "known_upstream")]
SENSITIVITY = [("1s TGN with features vs local LightGBM", "tgn_features", "lightgbm_daily", None),
               ("4s role-transition vs local LightGBM, known upstream", "tgn_transition", "lightgbm_daily", "known_upstream")]

# Round 2 (pre-registered 2026-12-23): five draws no graph model had run on, three two-sided comparisons
DRAWS_2 = [f"80K-earlymule-mule-g{g}" for g in range(4, 9)]
FAMILY_2 = [("1 TGN with features vs GraphSAGE", "tgn_features", "graphsage", None), FAMILY[1], FAMILY[2]]


def seed_tables(run: str, draw: str, k: int) -> dict[int, pd.DataFrame]:
    """Seed -> per-mule detection table at K of run on draw, counted mules only; all three seeds required."""
    _, tables = load_tables(f"{run}_{draw}", None)
    if set(tables) != SEEDS:
        raise ValueError(f"{run}_{draw} has seeds {sorted(tables)}, not {sorted(SEEDS)}")
    # Counted mules: illicit inflow before the first illicit outflow, as in the primary metric
    return {s: t[t.k.eq(k) & t.can_precede_forwarding].set_index("acct_id") for s, t in tables.items()}


def mule_means(tables: dict[int, pd.DataFrame]) -> pd.DataFrame:
    """alert_id and the share of seeds that caught each mule before forwarding."""
    hits = pd.concat({s: t.before_forwarding.astype(float) for s, t in tables.items()}, axis=1)
    return pd.DataFrame({"alert_id": tables[min(tables)].alert_id, "hit": hits.mean(axis=1)})


def mule_differences(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Per mule: alert_id and seed-averaged A minus B; both sides must count the same mules."""
    if set(a.index) != set(b.index):
        raise ValueError("the two models count different mules")
    return pd.DataFrame({"alert_id": a.alert_id, "diff": a.hit - b.hit.reindex(a.index)})


def hierarchical_bootstrap(diffs: dict[str, pd.DataFrame], n: int, seed: int) -> tuple[float, np.ndarray]:
    """Pooled mean difference and its bootstrap draws.

    Cases are resampled within each draw; the pooled value of a resample is its summed difference over its
    counted mules, so each draw weighs by the mules it counts.
    """
    rng = np.random.default_rng(seed)
    total_s, total_n = np.zeros(n), np.zeros(n)
    for draw in sorted(diffs):
        # 1. Per case: summed difference and counted mules, so a resample is a sum over cases
        c = diffs[draw].groupby("alert_id")["diff"].agg(["sum", "size"])
        idx = rng.integers(0, len(c), (n, len(c)))
        total_s += c["sum"].to_numpy()[idx].sum(1)
        total_n += c["size"].to_numpy()[idx].sum(1)
    point = sum(d["diff"].sum() for d in diffs.values()) / sum(len(d) for d in diffs.values())
    return float(point), total_s / total_n


def two_sided_p(boot: np.ndarray) -> float:
    """Twice the smaller tail share of the bootstrap distribution around 0, at most 1."""
    return float(min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean())))


def holm(p: list[float], m: int | None = None) -> list[float]:
    """Holm step-down adjusted p-values; m > len(p) gives the bound when untested members may join the family."""
    m = m or len(p)
    order = np.argsort(p)
    adj, running = np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


def run_comparison(name: str, a: str, b: str, subset: str | None, k: int, n: int, seed: int,
                   subsets: dict[str, pd.Index], draws: list[str] = DRAWS) -> tuple[dict, list[dict]]:
    """Pooled result of one comparison and its per-draw rows (seed-averaged difference, per-seed rule)."""
    diffs, rows = {}, []
    for draw in draws:
        # 1. Seed tables of both models, optionally on a subset of mules
        ta, tb = seed_tables(a, draw, k), seed_tables(b, draw, k)
        if subset:
            keep = subsets[draw]
            ta = {s: t[t.index.isin(keep)] for s, t in ta.items()}
            tb = {s: t[t.index.isin(keep)] for s, t in tb.items()}
        diffs[draw] = mule_differences(mule_means(ta), mule_means(tb))
        # 2. Per-seed rule of section 6 on the same mules; compare_tables expects acct_id as a column and k
        per_seed = compare_tables({s: t.reset_index().assign(k=k) for s, t in ta.items()},
                                  {s: t.reset_index().assign(k=k) for s, t in tb.items()}, k, 1000)
        rows.append({"comparison": name, "draw": draw, "mules": len(diffs[draw]),
                     "cases": diffs[draw].alert_id.nunique(), "share_a": round(float(mule_means(ta).hit.mean()), 4),
                     "share_b": round(float(mule_means(tb).hit.mean()), 4),
                     "difference": round(float(diffs[draw]["diff"].mean()), 4),
                     "seeds_a_better": int(per_seed.a_better.sum())})
    # 3. Pooled difference, interval and p-value
    point, boot = hierarchical_bootstrap(diffs, n, seed)
    pooled = {"comparison": name, "a": a, "b": b, "subset": subset or "all", "mules": sum(len(d) for d in diffs.values()),
              "difference": round(point, 4), "ci_low": round(float(np.percentile(boot, 2.5)), 4),
              "ci_high": round(float(np.percentile(boot, 97.5)), 4), "p": two_sided_p(boot),
              "draws_positive": sum(r["difference"] > 0 for r in rows)}
    return pooled, rows


def verdict(row: pd.Series, n_draws: int) -> str:
    """Round 2 rule: Holm p < 0.05 and the pooled sign in all draws but one at most."""
    if not row.p_holm < 0.05:
        return "not shown"
    if row.difference > 0:
        return "better" if row.draws_positive >= n_draws - 1 else "not shown"
    return "worse" if row.draws_negative >= n_draws - 1 else "not shown"


def second_round(k: int, n: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Verdict table of round 2 with the pooled eight-draw rows below it, and the per-draw table."""
    pooled, by_draw = [], []
    for draws, name_suffix in [(DRAWS_2, ""), (DRAWS + DRAWS_2, " (G1-G8, descriptive)")]:
        for name, a, b, subset in FAMILY_2:
            row, rows = run_comparison(name + name_suffix, a, b, subset, k, n, seed, {}, draws)
            row["draws_negative"] = sum(r["difference"] < 0 for r in rows)
            pooled.append(row | {"family": draws is DRAWS_2})
            by_draw += rows if draws is DRAWS_2 else []
    table = pd.DataFrame(pooled)
    table.loc[table.family, "p_holm"] = holm(table.p[table.family].tolist())
    table["verdict"] = [verdict(r, len(DRAWS_2)) if r.family else "" for r in table.itertuples()]
    return table, pd.DataFrame(by_draw)


def main() -> None:
    """Run the family and the sensitivity rows, apply Holm and the verdict rule, write and print the tables."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--n", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--round", type=int, default=1, choices=[1, 2])
    args = parser.parse_args()
    if args.round == 2:
        table, by_draw = second_round(args.k, args.n, args.seed)
        out = load_paths().experiments / "runs" / "comparisons"
        table.to_csv(out / f"confirmatory_round2_k{args.k}.csv", index=False)
        by_draw.to_csv(out / f"confirmatory_round2_k{args.k}_by_draw.csv", index=False)
        with pd.option_context("display.width", 200):
            print(table.drop(columns=["a", "b", "subset"]).to_string(index=False), by_draw.to_string(index=False), sep="\n")
        return

    # 1. Mules paid by a partner they knew before onset, per draw (comparison 4)
    paths = load_paths()
    subsets = {}
    for draw in DRAWS:
        p = paths.with_dataset(draw)
        gt = pd.read_parquet(p.dataset_processed / "ground_truth.parquet")
        known = known_upstream(gt, p.processed / "kaggle" / draw)
        subsets[draw] = known.index[known]

    # 2. Every comparison, family first
    pooled, by_draw = [], []
    for name, a, b, subset in FAMILY + SENSITIVITY:
        row, rows = run_comparison(name, a, b, subset, args.k, args.n, args.seed, subsets)
        pooled.append(row | {"family": name[1] != "s"})
        by_draw += rows
    table = pd.DataFrame(pooled)

    # 3. Holm over the family; IBM (comparison 5) may still join, so the bound for a family of 5 is reported too
    fam = table.family
    table.loc[fam, "p_holm"] = holm(table.p[fam].tolist())
    table.loc[fam, "p_holm_if_5"] = holm(table.p[fam].tolist(), m=5)
    table["better"] = fam & table.p_holm.lt(0.05) & table.difference.gt(0) & table.draws_positive.ge(2)

    # 4. Save and print
    out = paths.experiments / "runs" / "comparisons"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / f"confirmatory_k{args.k}.csv", index=False)
    pd.DataFrame(by_draw).to_csv(out / f"confirmatory_k{args.k}_by_draw.csv", index=False)
    with pd.option_context("display.width", 200):
        print(table.drop(columns=["a", "b"]).to_string(index=False))
        print(pd.DataFrame(by_draw).to_string(index=False))


if __name__ == "__main__":
    main()
