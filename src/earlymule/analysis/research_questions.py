"""Evidence for the research questions beyond the confirmatory family, on the confirmation draws G1-G3.

Descriptive (protocol section 12, item 7): intervals without correction, no verdict. For LightGBM, GraphSAGE, the TGN
with features and the role-transition step, three seeds per draw:
- ranking: PR-AUC, and the share of active mule-days in the top K of their day (Recall@K, no cooldown), with paired
  differences from a hierarchical case bootstrap (cases resampled within each draw, negatives fixed);
- typology: detection before forwarding per typology, with the same pairs;
- budget: detection before forwarding at 5, 10, 20 and 50 alerts per day;
- timing: days from onset to the first alert, and the days gained before the first illicit outflow (0 if missed).
Input: scores_test.parquet and detection_test.parquet of the logged runs, ground truth of each draw.
Output: reports/figures/research_questions/*.csv and *.png; --thesis also writes the figures with Vietnamese labels.
Run: python -m earlymule.analysis.research_questions [--n 10000] [--thesis thesis/images]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from earlymule.analysis.figure_style import comma, thesis_style
from earlymule.config import load_paths, repo_root
from earlymule.data.ground_truth import mule_table
from earlymule.evaluation.compare import load_tables
from earlymule.evaluation.confirmatory import DRAWS, hierarchical_bootstrap
from earlymule.evaluation.metrics import rank_by_score
from earlymule.experiment_log import run_folder

MODELS = {"lgbm_abl_full": "LightGBM", "graphsage": "GraphSAGE", "tgn_features": "TGN + features",
          "tgn_transition": "Role transition"}
VIETNAMESE = {"TGN + features": "TGN kết hợp đặc trưng", "Role transition": "EarlyMule-TG", "Recall": "Recall",
              "Precision": "Precision", "Accounts reviewed per day (K)": "Số tài khoản xem mỗi ngày (K)",
              "Recall@K": "Recall@K", "Alerts per day": "Số cảnh báo mỗi ngày",
              "Detected before the first outflow": "Phát hiện trước lần chuyển đầu"}
STYLE = {"lgbm_abl_full": ("#2a78d6", "-"), "graphsage": ("#7a5cd6", ":"), "tgn_features": ("#1baf7a", "--"),
         "tgn_transition": ("#e07b00", "-")}
PAIRS = [("tgn_features", "graphsage"), ("tgn_features", "lgbm_abl_full"), ("tgn_transition", "tgn_features"),
         ("tgn_transition", "lgbm_abl_full")]
REVIEW_K = [10, 20, 50, 100, 200]
RECALL_GRID = np.linspace(0.01, 1, 100)


def positive_rows(scores: pd.DataFrame, case: pd.Series) -> pd.DataFrame:
    """The labelled mule-days of one run, best score first: all that PR-AUC and Recall@K need when negatives are fixed.

    Args:
        scores: acct_id, snapshot, label (NaN after completion), score.
        case: alert_id indexed by acct_id.
    Returns:
        alert_id, score, negatives (labelled negatives scored at least as high, over all days) and day_rank (1 = top;
        unlabelled rows take ranks too).
    """
    ranked = rank_by_score(scores)
    day_rank = ranked.groupby("snapshot").cumcount() + 1
    pos = ranked[ranked.label.eq(1)]
    neg = np.sort(scores.score[scores.label.eq(0)].to_numpy())
    return pd.DataFrame({"alert_id": pos.acct_id.map(case).to_numpy(), "score": pos.score.to_numpy(),
                         "negatives": len(neg) - np.searchsorted(neg, pos.score.to_numpy(), side="left"),
                         "day_rank": day_rank[pos.index].to_numpy()})


def average_precision(p: pd.DataFrame, weight: np.ndarray) -> np.ndarray:
    """Average precision under row weights [resamples, rows of p]; tied positives share their precision."""
    last_tie = np.searchsorted(-p.score.to_numpy(), -p.score.to_numpy(), side="right") - 1
    tp = np.cumsum(weight, axis=1)[:, last_tie]
    return (weight * tp / np.maximum(tp + p.negatives.to_numpy(), 1e-12)).sum(1) / weight.sum(1)


def recall_at(p: pd.DataFrame, weight: np.ndarray, k: int) -> np.ndarray:
    """Weighted share of mule-days in the top k of their day."""
    return (weight * p.day_rank.le(k).to_numpy()).sum(1) / weight.sum(1)


def precision_curve(p: pd.DataFrame) -> np.ndarray:
    """Highest precision reached at or beyond each recall of RECALL_GRID."""
    tp = np.arange(1, len(p) + 1)
    best = np.maximum.accumulate((tp / (tp + p.negatives.to_numpy()))[::-1])[::-1]
    return best[np.minimum(np.ceil(RECALL_GRID * len(p)).astype(int), len(p)) - 1]


def ranking_draws(rows: dict, n: int, seed: int) -> dict:
    """(model, metric) -> values over resamples, first the observed one; mean over seeds, then over draws.

    Args:
        rows: (model, draw, seed) -> positive_rows. All models of a draw share its resampled cases.
    """
    rng, out = np.random.default_rng(seed), {}
    for draw in DRAWS:
        # 1. Case weights: row 0 is the observed data, the others count how often each case was drawn
        cases = np.unique(np.concatenate([p.alert_id for (_, d, _), p in rows.items() if d == draw]))
        drawn = rng.multinomial(len(cases), np.full(len(cases), 1 / len(cases)), size=n)
        weights = np.vstack([np.ones(len(cases)), drawn])
        # 2. Metrics of every run on the same resamples
        for (model, d, _), p in rows.items():
            if d != draw:
                continue
            w = weights[:, np.searchsorted(cases, p.alert_id)]
            values = {"pr_auc": average_precision(p, w)} | {f"recall_at_{k}": recall_at(p, w, k) for k in REVIEW_K}
            share = 1 / sum(m == model and x == draw for m, x, _ in rows) / len(DRAWS)
            for metric, v in values.items():
                out[model, metric] = out.get((model, metric), 0) + share * v
    return out


def interval(values: np.ndarray) -> dict:
    """Observed value (row 0) with the 95% percentile interval of the resamples."""
    return {"value": values[0], "ci_low": np.percentile(values[1:], 2.5), "ci_high": np.percentile(values[1:], 97.5)}


def per_mule(tables: dict, value) -> pd.DataFrame:
    """alert_id, typology and value(table) averaged over the seeds of one run, counted mules only."""
    t = {s: x[x.can_precede_forwarding].set_index("acct_id") for s, x in tables.items()}
    first = t[min(t)]
    return first[["alert_id", "typology"]].assign(hit=pd.concat([value(x) for x in t.values()], axis=1).mean(axis=1))


def paired(a: dict, b: dict, n: int, keep=lambda f: f.index == f.index) -> dict:
    """Pooled per-mule difference a - b (draw -> per_mule table) with its interval, on the mules `keep` selects."""
    d = {draw: pd.DataFrame({"alert_id": f.alert_id, "diff": f.hit - b[draw].hit.reindex(f.index)})[keep(f)]
         for draw, f in a.items()}
    point, boot = hierarchical_bootstrap(d, n, 0)
    return {"difference": point, "ci_low": np.percentile(boot, 2.5), "ci_high": np.percentile(boot, 97.5)}


def days_gained(t: pd.DataFrame) -> pd.Series:
    """Days between the first alert and the first illicit outflow; 0 when the mule was not caught in time."""
    return (t.first_illicit_outflow_day - t.detect_day).where(t.before_forwarding, 0.0)


def figure(path: Path, lines: dict, x, xlabel: str, ylabel: str, tr=lambda s: s, ticks: bool = False,
           size=(6.4, 4.0)) -> None:
    """One line per model on shared axes, percent on y."""
    fig, ax = plt.subplots(figsize=size)
    for model, y in lines.items():
        colour, dash = STYLE[model]
        ax.plot(range(len(x)) if ticks else x, 100 * np.asarray(y), dash, color=colour, lw=2.2,
                marker="o" if ticks else None, ms=6, label=tr(MODELS[model]))
    if ticks:
        ax.set_xticks(range(len(x)), x)
    ax.set(xlabel=tr(xlabel), ylabel=tr(ylabel) + " (%)", ylim=(0, 102))
    if not ticks:
        if tr("Alerts per day") != "Alerts per day":  # Vietnamese copy
            comma(ax.xaxis)
    ax.grid(color="#e2e8f0", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    """Compute the tables and figures from the saved runs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=10000)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--thesis", help="folder for the figures with Vietnamese labels")
    args = parser.parse_args()
    out = repo_root() / "reports" / "figures" / "research_questions"
    out.mkdir(parents=True, exist_ok=True)

    # 1. Saved outputs of every run: per-mule tables, and the mule-days of the test scores
    paths, tables, rows = load_paths(), {}, {}
    for draw in DRAWS:
        case = mule_table(pd.read_parquet(paths.with_dataset(draw).dataset_processed / "ground_truth.parquet")).alert_id
        for model in MODELS:
            commit, tables[model, draw] = load_tables(f"{model}_{draw}", None)
            for s in tables[model, draw]:
                f = run_folder(f"{model}_{draw}", commit, s) / "scores_test.parquet"
                rows[model, draw, s] = positive_rows(
                    pd.read_parquet(f, columns=["acct_id", "snapshot", "label", "score"]), case)
        print(draw, "read", flush=True)

    # 2. Ranking metrics and their paired differences
    values = ranking_draws(rows, args.n, 0)
    metrics = ["pr_auc", *[f"recall_at_{k}" for k in REVIEW_K]]
    result = [{"metric": m, "model": MODELS[x], **interval(values[x, m])} for m in metrics for x in MODELS]
    result += [{"metric": m, "model": f"{MODELS[a]} - {MODELS[b]}", **interval(values[a, m] - values[b, m])}
               for m in metrics for a, b in PAIRS]
    ranking = pd.DataFrame(result).round(4)
    ranking.to_csv(out / "ranking.csv", index=False)

    # 3. Detection before forwarding per typology and per alert budget
    def at(model: str, k: int, value=lambda t: t.before_forwarding.astype(float)) -> dict:
        return {d: per_mule({s: t[t.k.eq(k)] for s, t in tables[model, d].items()}, value) for d in DRAWS}

    main_k = {m: at(m, args.k) for m in MODELS}
    pooled = {m: pd.concat(f.values()) for m, f in main_k.items()}
    typ = []
    for name, g in pooled["lgbm_abl_full"].groupby("typology"):
        row = {"typology": name, "mules": len(g)} | {MODELS[m]: f.hit[f.typology.eq(name)].mean() for m, f in pooled.items()}
        for a, b in PAIRS:
            r = paired(main_k[a], main_k[b], args.n, lambda f: f.typology.eq(name))
            row |= {f"{MODELS[a]} - {MODELS[b]} {c}": v for c, v in r.items()}
        typ.append(row)
    pd.DataFrame(typ).round(4).to_csv(out / "typology.csv", index=False)
    budgets, budget = [5, 10, 20, 50], []
    for k in budgets:
        f = {m: at(m, k) for m in MODELS}
        budget.append({"k": k} | {MODELS[m]: pd.concat(x.values()).hit.mean() for m, x in f.items()}
                      | {f"{MODELS[a]} - {MODELS[b]} {c}": v for a, b in PAIRS for c, v in paired(f[a], f[b], args.n).items()})
    budget = pd.DataFrame(budget).round(4)
    budget.to_csv(out / "budget.csv", index=False)

    # 4. Timing: day of the first alert, and days gained before the first outflow
    timing, gained = [], {m: at(m, args.k, days_gained) for m in MODELS}
    for m in MODELS:
        t = pd.concat([x[x.k.eq(args.k)] for d in DRAWS for x in tables[m, d].values()])
        ttd = (t.detect_day - t.onset_day)[t.by_completion]
        early = t[t.can_precede_forwarding]
        timing.append({"model": MODELS[m], "alerted_on_onset_day": ttd.eq(0).mean(), "one_day_later": ttd.eq(1).mean(),
                       "two_or_more_days_later": ttd.ge(2).mean(), "median_ttd": ttd.median(), "mean_ttd": ttd.mean(),
                       "median_lead_to_completion": (t.completion_day - t.detect_day)[t.by_completion].median(),
                       "mean_days_gained": days_gained(early).mean()})
    timing += [{"model": f"{MODELS[a]} - {MODELS[b]}", "mean_days_gained": r["difference"], "ci_low": r["ci_low"],
                "ci_high": r["ci_high"]} for a, b in PAIRS for r in [paired(gained[a], gained[b], args.n)]]
    pd.DataFrame(timing).round(4).to_csv(out / "timing.csv", index=False)

    # 5. Figures, in English for the repository and in Vietnamese for the thesis
    curves = {m: np.mean([precision_curve(p) for (x, _, _), p in rows.items() if x == m], axis=0) for m in MODELS}
    recall = {m: [values[m, f"recall_at_{k}"][0] for k in REVIEW_K] for m in MODELS}
    shares = {m: budget[MODELS[m]].tolist() for m in MODELS}
    def draw(folder: Path, tr, half=(6.4, 4.0), wide=(6.4, 4.0)) -> None:
        figure(folder / "pr_curve.png", curves, RECALL_GRID, "Recall", "Precision", tr, size=half)
        figure(folder / "recall_at_k.png", recall, REVIEW_K, "Accounts reviewed per day (K)", "Recall@K", tr, True, half)
        figure(folder / "alert_budget.png", shares, budgets, "Alerts per day", "Detected before the first outflow", tr, True, wide)

    draw(out, lambda s: s)
    if args.thesis:
        with thesis_style():
            draw(Path(args.thesis), lambda s: VIETNAMESE.get(s, s), (3.1, 2.5), (4.2, 2.7))
    with pd.option_context("display.width", 220, "display.max_columns", 30, "display.max_rows", 100):
        for name in ("ranking", "typology", "budget", "timing"):
            print(name, pd.read_csv(out / f"{name}.csv").T.to_string() if name in ("typology", "budget")
                  else pd.read_csv(out / f"{name}.csv").to_string(index=False), sep="\n", flush=True)


if __name__ == "__main__":
    main()
