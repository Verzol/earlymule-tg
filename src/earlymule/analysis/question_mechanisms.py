"""Why the research questions get their answers: who the gains come from, and when each mule is alerted.

Descriptive, computed after the pooled results were known (protocol section 12, item 7). K = 10, mules that leave a day
before their first illicit outflow, mean over three seeds, hierarchical case bootstrap.
1. Groups (G1-G3): detection before forwarding of the TGN with features against GraphSAGE and of the role transition
   against the TGN, split at the decision point (end of day first outflow - 1) by what the explanations predict:
   history the 30-day graph cannot see, recent activity, a known upstream partner, days to the outflow, typology.
2. Timing (G1-G3 and both harder levels): share alerted before the first outflow, on that day, later, or never.
3. Label scarcity (main dataset): detection before forwarding against the share of labelled cases, mean and range.
Input: saved runs, ground truth, and events.parquet of each export.
Output: reports/figures/research_questions/{groups,group_contrasts,alert_timing,label_scarcity}.csv,
alert_timing.png and label_scarcity.png (--thesis: Vietnamese copies).
Run: python -m earlymule.analysis.question_mechanisms [--n 10000] [--thesis thesis/images]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from earlymule.analysis.error_analysis import known_upstream
from earlymule.analysis.figure_style import thesis_style
from earlymule.analysis.research_questions import MODELS, paired, per_mule
from earlymule.config import load_paths, repo_root
from earlymule.evaluation.compare import load_tables
from earlymule.evaluation.confirmatory import DRAWS

LEVELS = {"G1-G3": DRAWS, "Moderate": ["80K-harder-moderate"], "Hard": ["80K-harder-hard"]}
# Label-scarcity runs of protocol section 11: run name -> commit per share of labelled cases; colour, line style
SCARCITY = {
    "lgbm_abl_full": ({0.01: "4b362f3", 0.05: "4b362f3", 0.1: "4b362f3", 0.25: "4b362f3", 1: "956b8a1"}, "#2a78d6", "-"),
    "tgn_transition": ({0.01: "cf346a3", 0.05: "cf346a3", 0.1: "cf346a3", 0.25: "cf346a3", 1: "7bfcfb4"}, "#e07b00", "-"),
    "tgn_features": ({0.01: "cf346a3", 0.05: "cf346a3", 0.1: "cf346a3", 0.25: "f4cb465", 1: "9d2d4d0"}, "#1baf7a", "--"),
    "stagt": ({0.01: "cf346a3", 0.05: "cf346a3", 0.1: "cf346a3", 0.25: "f4cb465", 1: "9d2d4d0"}, "#7a5cd6", ":")}
OUTCOMES = ["before the first outflow", "on the day of the first outflow", "later, during the case", "never during the case"]
VIETNAMESE = dict(zip(OUTCOMES, ["Trước lần chuyển đầu", "Đúng ngày chuyển đầu", "Muộn hơn, trong vụ", "Không phát hiện trong vụ"])) | {
    "G1-G3": "Ba bộ xác nhận", "Moderate": "Mức vừa", "Hard": "Mức khó", "TGN + features": "TGN kết hợp đặc trưng",
    "Role transition": "EarlyMule-TG", "Share of mules": "Tỷ lệ tài khoản trung gian", "STA-GT-inspired": "STA-GT (điều chỉnh)",
    "Share of training cases with labels": "Tỷ lệ số vụ có nhãn khi huấn luyện",
    "Detected before the first outflow": "Phát hiện trước lần chuyển đầu"}
COLOURS = ["#114a7e", "#6ea3d0", "#c9dcec", "#e5e7eb"]


def transfer_counts(events: pd.DataFrame, mules: pd.DataFrame, window: int = 30) -> pd.DataFrame:
    """Per mule at the end of its decision day t: transfers in (t - window, t] and transfers up to t - window.

    Args:
        events: src, dst, day (node ids equal acct_id).
        mules: indexed by acct_id, with decision_day.
    """
    side = pd.concat([events[["src", "day"]].set_axis(["acct_id", "day"], axis=1),
                      events[["dst", "day"]].set_axis(["acct_id", "day"], axis=1)])
    side = side[side.acct_id.isin(mules.index)]
    t = side.acct_id.map(mules.decision_day)
    recent, old = side.day.le(t) & side.day.gt(t - window), side.day.le(t - window)
    count = lambda keep: side[keep].groupby("acct_id").size().reindex(mules.index, fill_value=0)  # noqa: E731
    return pd.DataFrame({"recent": count(recent), "old": count(old)})


def group_contrast(a: dict, b: dict, inside: pd.Series, n: int) -> dict:
    """Gain a - b inside a group minus the gain outside it: a gain that is the same everywhere gives 0.

    Each mule's difference is weighted by its group's overall share, so the pooled mean is the contrast.
    """
    p = float(inside.mean())
    signed = {d: inside[d].reindex(f.index).map({True: 1 / p, False: -1 / (1 - p)}) for d, f in a.items()}
    return paired({d: f.assign(hit=f.hit * signed[d]) for d, f in a.items()},
                  {d: f.assign(hit=f.hit * signed[d]) for d, f in b.items()}, n)


def quantile_group(values: pd.Series, q: int, names: list[str]) -> pd.Series:
    """Equal-sized groups by rank (ties broken by order)."""
    return pd.qcut(values.rank(method="first"), q, labels=names).astype(str)


def outcome(t: pd.DataFrame) -> pd.Series:
    """One of OUTCOMES for every counted mule."""
    return pd.Series(np.select([t.before_forwarding, t.detect_day.eq(t.first_illicit_outflow_day), t.by_completion],
                               OUTCOMES[:3], OUTCOMES[3]), index=t.index)


def timing_figure(path: Path, timing: pd.DataFrame, tr=lambda s: s, size=(10.5, 3.3), ncol: int = 4) -> None:
    """Stacked shares per model, one panel per dataset group."""
    fig, axes = plt.subplots(1, 3, figsize=size, sharey=True)
    for ax, (level, g) in zip(axes, timing.groupby("level", sort=False)):
        left = np.zeros(len(g))
        for name, colour in zip(OUTCOMES, COLOURS):
            v = 100 * g[name].to_numpy()
            ax.barh([tr(m) for m in g.model], v, left=left, color=colour, edgecolor="white", lw=2, height=0.62, label=tr(name))
            for y, (x, w) in enumerate(zip(left, v)):
                if w >= 7:
                    ax.text(x + w / 2, y, f"{w:.0f}", ha="center", va="center", color="white" if colour == COLOURS[0] else "#0f172a",
                            fontsize="x-small" if w < 15 else None)
            left += v
        ax.set(title=tr(level), xlim=(0, 100))
        ax.set_xticks([0, 50, 100])
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(left=False)
    axes[1].set_xlabel(tr("Share of mules") + " (%)")
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=ncol, frameon=False)
    fig.tight_layout(rect=(0, 0.1 if ncol == 4 else 0.17, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def scarcity_table(k: int) -> pd.DataFrame:
    """Share detected before forwarding per model, share of labelled cases and seed (0-2) on the main dataset."""
    rows = []
    for run, (commits, _, _) in SCARCITY.items():
        for share, commit in commits.items():
            _, t = load_tables(run + ("" if share == 1 else f"_lf{share:g}"), commit)
            rows += [{"model": MODELS.get(run, "STA-GT-inspired"), "run": run, "labelled_cases": share, "seed": s,
                      "detected": x.before_forwarding[x.k.eq(k) & x.can_precede_forwarding].mean()}
                     for s, x in t.items() if s < 3]
    return pd.DataFrame(rows)


def scarcity_figure(path: Path, table: pd.DataFrame, tr=lambda s: s, size=(7.2, 4.2)) -> None:
    """Mean per model with the range over seeds, slightly shifted sideways so the ranges stay readable."""
    fig, ax = plt.subplots(figsize=size)
    for i, (run, (_, colour, dash)) in enumerate(SCARCITY.items()):
        g = 100 * table[table.run.eq(run)].groupby("labelled_cases").detected.agg(["mean", "min", "max"])
        x = np.arange(len(g)) + 0.06 * (i - 1.5)
        ax.errorbar(x, g["mean"], yerr=[g["mean"] - g["min"], g["max"] - g["mean"]], color=colour, ls=dash, marker="o", ms=6,
                    lw=2.2, elinewidth=1.2, capsize=3, label=tr(MODELS.get(run, "STA-GT-inspired")))
    ax.set_xticks(range(len(g)), [f"{100 * v:g}%" for v in g.index])
    ax.set(xlabel=tr("Share of training cases with labels"), ylabel=tr("Detected before the first outflow") + " (%)", ylim=(0, 100))
    ax.grid(axis="y", color="#e2e8f0", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    """Write both tables and the timing figure."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=10000)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--thesis", help="folder for the figure with Vietnamese labels")
    args = parser.parse_args()
    out, paths = repo_root() / "reports" / "figures" / "research_questions", load_paths()
    names = ["lgbm_abl_full", "graphsage", "tgn_features", "tgn_transition"]
    tables = {(m, d): {s: t[t.k.eq(args.k)] for s, t in load_tables(f"{m}_{d}", None)[1].items()}
              for m in names for d in sum(LEVELS.values(), [])}

    # 1. Groups of the counted mules of each draw, cut within the draw
    groups = {}
    for draw in DRAWS:
        t = tables["tgn_features", draw][0]
        t = t[t.can_precede_forwarding].set_index("acct_id")
        g = pd.DataFrame({"typology": t.typology, "decision_day": t.first_illicit_outflow_day - 1})
        g["days to the outflow"] = (t.first_illicit_outflow_day - t.onset_day).clip(upper=3).map({1: "1", 2: "2", 3: "3 or more"})
        export = paths.processed / "kaggle" / draw
        c = transfer_counts(pd.read_parquet(export / "events.parquet", columns=["src", "dst", "day"]), g)
        g["transfers older than 30 days"] = quantile_group(c.old, 3, ["1 fewest", "2", "3 most"])
        g["transfers in the last 30 days"] = quantile_group(c.recent, 4, ["1 fewest", "2", "3", "4 most"])
        gt = pd.read_parquet(paths.with_dataset(draw).dataset_processed / "ground_truth.parquet")
        g["upstream partner"] = known_upstream(gt, export).reindex(g.index).map({True: "known before", False: "new"})
        groups[draw] = g
    hit = {m: {d: per_mule(tables[m, d], lambda t: t.before_forwarding.astype(float)) for d in DRAWS} for m in names}
    rows = []
    for col in [c for c in groups[DRAWS[0]].columns if c != "decision_day"]:
        for value in sorted(set().union(*(g[col] for g in groups.values()))):
            inside = pd.concat([g[col].eq(value) for g in groups.values()], keys=DRAWS)
            row = {"group": col, "value": value, "mules": int(inside.sum())}
            row |= {MODELS[m]: pd.concat([hit[m][d].hit[inside[d]] for d in DRAWS]).mean() for m in names}
            for a, b in [("tgn_features", "graphsage"), ("tgn_transition", "tgn_features")]:
                sub = lambda m: {d: hit[m][d][inside[d].reindex(hit[m][d].index)] for d in DRAWS}  # noqa: E731
                row |= {f"{MODELS[a]} - {MODELS[b]} {k}": v for k, v in paired(sub(a), sub(b), args.n).items()}
            rows.append(row)
    result = pd.DataFrame(rows).round(4)
    result.to_csv(out / "groups.csv", index=False)
    # Is the TGN's gain over the static graph larger where long history or activity is high, as the memory predicts?
    contrasts = []
    for col, value in [("transfers older than 30 days", "3 most"), ("transfers in the last 30 days", "4 most"),
                       ("upstream partner", "known before")]:
        inside = pd.concat([g[col].eq(value) for g in groups.values()], keys=DRAWS)
        contrasts.append({"group": col, "value": value} | group_contrast(hit["tgn_features"], hit["graphsage"], inside, args.n))
    pd.DataFrame(contrasts).round(4).to_csv(out / "group_contrasts.csv", index=False)
    print(pd.DataFrame(contrasts).to_string(index=False), flush=True)

    # 2. When the first alert falls, per dataset group and model
    timing = []
    for level, draws in LEVELS.items():
        for m in names:
            t = pd.concat([x[x.can_precede_forwarding] for d in draws for x in tables[m, d].values()])
            timing.append({"level": level, "model": MODELS[m], "mules": len(t) // 3}
                          | outcome(t).value_counts(normalize=True).reindex(OUTCOMES, fill_value=0).to_dict())
    timing = pd.DataFrame(timing)
    timing.round(4).to_csv(out / "alert_timing.csv", index=False)
    timing_figure(out / "alert_timing.png", timing)
    if args.thesis:
        with thesis_style():
            timing_figure(Path(args.thesis) / "alert_timing.png", timing, lambda s: VIETNAMESE.get(s, s), (6.3, 2.6), 2)

    scarcity = scarcity_table(args.k)
    scarcity.drop(columns="run").round(4).to_csv(out / "label_scarcity.csv", index=False)
    scarcity_figure(out / "label_scarcity.png", scarcity)
    if args.thesis:
        with thesis_style():
            scarcity_figure(Path(args.thesis) / "label_scarcity.png", scarcity, lambda s: VIETNAMESE.get(s, s), (4.8, 3.0))
    print(scarcity.groupby(["model", "labelled_cases"]).detected.mean().unstack().round(3).to_string(), flush=True)

    # 3. Role transition against the TGN on each harder level: is there a gain where alerts come late?
    for level in ("Moderate", "Hard"):
        f = {m: {d: per_mule(tables[m, d], lambda t: t.before_forwarding.astype(float)) for d in LEVELS[level]} for m in names}
        print(level, "role transition - TGN", paired(f["tgn_transition"], f["tgn_features"], args.n), flush=True)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(result.to_string(index=False), timing.round(3).to_string(index=False), sep="\n")


if __name__ == "__main__":
    main()
