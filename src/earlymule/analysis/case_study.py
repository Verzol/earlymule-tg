"""Case study (research plan section 35): two mules caught in time, two missed, two false alarms on the main dataset.

The cases follow rules, not taste; ties go to the smallest acct_id:
- typical catch: a layered mule caught before forwarding by every run of four models;
- role-transition catch: largest lead of the role transition over the TGN and LightGBM together (here the others
  alert a few days before the case starts, and the cooldown then blocks the alert that would count);
- missed, known partner: never caught, with an upstream member that had paid it before its onset;
- missed, new partner: never caught, no earlier upstream partner;
- false alarm, ordinary account: outside every case, alerted most often by LightGBM and the role transition together;
- false alarm, case member: a destination alerted during its case by every run of both models.
Shown per case: transfers in and out per day, the median daily rank of both models over three seeds, the milestones,
and the point-in-time features on the day that decides (end of day first outflow - 1, or the alert day). The role
vectors are not saved by the runs, so the features stand in for the role trajectory.
Output: reports/figures/case_study/cases.csv and {caught,missed,false_alarms,subgraphs}.png (--thesis: Vietnamese copies).
Run: python -m earlymule.analysis.case_study [--thesis thesis/images]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from earlymule.analysis.error_analysis import alert_kind, known_upstream
from earlymule.analysis.figure_style import thesis_style
from earlymule.config import load_paths, repo_root
from earlymule.data import amlsim
from earlymule.evaluation.early_detection import daily_alerts
from earlymule.evaluation.metrics import rank_by_score
from earlymule.experiment_log import run_folder

RUNS = {"Role transition": ("tgn_transition", "7bfcfb4"), "LightGBM": ("lgbm_abl_full", "956b8a1"),
        "TGN + features": ("tgn_features", "9d2d4d0"), "GraphSAGE": ("graphsage", "cf346a3")}
SHOWN = {"Role transition": "#e07b00", "LightGBM": "#2a78d6"}
FEATURES = ["new_share_in_7d", "new_peers_in_7d", "n_in_30d", "n_out_30d", "amt_in_7d", "out_in_ratio_7d"]
BEFORE, AFTER = 30, 6
VIETNAMESE = {
    "Typical catch": "Bắt đúng điển hình", "Timely with the role transition only": "EarlyMule-TG đúng lúc, LightGBM quá sớm",
    "Missed, known partner": "Bỏ sót, người gửi đã quen", "Missed, new partner": "Bỏ sót, người gửi mới",
    "False alarm, ordinary account": "Báo nhầm tài khoản thường", "False alarm, destination of a case": "Báo nhầm tài khoản đích của vụ",
    "Role transition": "EarlyMule-TG", "legitimate": "giao dịch thường", "illicit": "tiền bẩn", "Amount in / out": "Tiền vào / ra",
    "Daily rank": "Thứ hạng trong ngày", "Day": "Ngày", "case starts": "bắt đầu", "first outflow": "chuyển đi", "alert": "cảnh báo", "alerted by at least 2 of 3 runs": "cảnh báo ở ít nhất 2/3 lần chạy",
    "account": "tài khoản", "day": "ngày"}


def pick_cases(hits: pd.DataFrame, alerts: pd.DataFrame) -> dict[str, tuple[int, int]]:
    """Case name -> (acct_id, day the case turns on), by the rules in the module header.

    Args:
        hits: per counted mule, runs that caught it in time per model (columns of RUNS, 0-3), typology, known (upstream
            partner known), onset_day, first_illicit_outflow_day; indexed by acct_id.
        alerts: acct_id, snapshot, kind, run of the two shown models over all seeds.
    """
    hits = hits.sort_index()
    total = hits[list(RUNS)].sum(axis=1)
    last_day = hits.first_illicit_outflow_day.astype(int) - 1
    lead = 2 * hits["Role transition"] - hits["TGN + features"] - hits["LightGBM"]
    first = lambda keep: int(hits.index[keep][0])  # noqa: E731
    mules = {"Typical catch": first(total.eq(3 * len(RUNS)) & hits.typology.ne("cycle")),
             "Timely with the role transition only": int(lead.idxmax()),
             "Missed, known partner": first(total.eq(0) & hits.known),
             "Missed, new partner": first(total.eq(0) & ~hits.known)}
    cases = {name: (a, int(last_day[a])) for name, a in mules.items()}
    # False alarms: every run of both models alerts the account on the same day
    n_runs = alerts[["run", "seed"]].drop_duplicates().shape[0]
    same_day = alerts.groupby(["kind", "acct_id", "snapshot"]).size()
    same_day = same_day[same_day.eq(n_runs)].reset_index().sort_values(["acct_id", "snapshot"])
    often = alerts[alerts.kind.eq("ordinary account")].acct_id.value_counts()
    o = same_day[same_day.kind.eq("ordinary account")]
    o = o[o.acct_id.map(often).eq(o.acct_id.map(often).max())].iloc[0]
    d = same_day[same_day.kind.eq("member destination, during case")].iloc[0]
    cases["False alarm, ordinary account"] = (int(o.acct_id), int(o.snapshot))
    cases["False alarm, destination of a case"] = (int(d.acct_id), int(d.snapshot))
    return cases


def draw_case(axes, name: str, acct: int, day: int, tx: pd.DataFrame, ranks: dict, alerted: pd.DataFrame,
              marks: dict, tr) -> None:
    """Transfers per day (in up, out down) above the daily rank of both models."""
    top, bottom = axes
    w = tx[tx.day.between(day - BEFORE, day + AFTER) & (tx.src.eq(acct) | tx.dst.eq(acct))]
    for illicit, colour in [(False, "#94a3b8"), (True, "#c2410c")]:
        g = w[w.illicit.eq(illicit)]
        for sign, side in [(1, g[g.dst.eq(acct)]), (-1, g[g.src.eq(acct)])]:
            s = side.groupby("day").amount.sum()
            top.bar(s.index, sign * s, color=colour, width=0.8, zorder=3 if illicit else 2)
    top.axhline(0, color="#334155", lw=0.8)
    top.set_title(f"{tr(name)}\n({tr('account')} {acct})", pad=16)
    top.set_ylabel(tr("Amount in / out"))
    for model, colour in SHOWN.items():
        r = ranks[model]
        r = r[r.acct_id.eq(acct) & r.snapshot.between(day - BEFORE, day + AFTER)]
        bottom.plot(r.snapshot, r.day_rank, color=colour, marker="o", ms=3.5, lw=1.6)
        hit = r[r.snapshot.isin(alerted.snapshot[alerted.acct_id.eq(acct) & alerted.run.eq(model)])]
        bottom.scatter(hit.snapshot, hit.day_rank, marker="*", s=170, color=colour, edgecolor="#0f172a", lw=0.7, zorder=5)
    bottom.axhline(10, color="#64748b", lw=1, ls="--")
    bottom.set(yscale="log", ylim=(30000, 0.7), xlim=(day - BEFORE - 1, day + AFTER + 1), xlabel=tr("Day"))
    bottom.set_ylabel(tr("Daily rank"))
    for label, x in marks.items():
        for ax in axes:
            ax.axvline(x, color="#0f172a", lw=0.9, ls=":")
        # Labels lean away from each other, since milestones can be a day apart
        left = label in ("case starts", "alert")
        top.annotate(tr(label), (x, 1), xycoords=("data", "axes fraction"), xytext=(-1 if left else 1, 2),
                     textcoords="offset points", ha="right" if left else "left", va="bottom", fontsize="small")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)


def draw_subgraph(ax, edges: pd.DataFrame, focus: int, title: str, tr) -> None:
    """Illicit transfers of one case: a ring if every account both sends and receives, else sources to exits."""
    nodes = pd.unique(edges[["src", "dst"]].to_numpy().ravel())
    if set(edges.src) == set(edges.dst):
        order = edges.sort_values("day").src.drop_duplicates().tolist()
        a = np.pi / 2 - 2 * np.pi * np.arange(len(order)) / len(order)
        pos = {n: (np.cos(x), np.sin(x)) for n, x in zip(order, a)}
    else:
        # Layer = longest path from a source; the cases have no cycles here, so len(nodes) passes settle it
        layer = dict.fromkeys(nodes, 0)
        for _ in nodes:
            for r in edges.itertuples():
                layer[r.dst] = max(layer[r.dst], layer[r.src] + 1)
        depth = max(layer.values())
        pos = {n: (2 * x / depth - 1, y) for x in range(depth + 1) for g in [[n for n in nodes if layer[n] == x]]
               for n, y in zip(g, np.linspace(0.6, -0.6, len(g)) if len(g) > 1 else [0.0])}
    for r in edges.itertuples():
        p, q = np.array(pos[r.src]), np.array(pos[r.dst])
        ax.annotate("", q, p, arrowprops={"arrowstyle": "-|>", "color": "#c2410c", "lw": 1.5, "shrinkA": 13, "shrinkB": 13})
        # Beside the arrow, a third of the way along, so labels of crossing arrows stay apart
        side = np.array([-(q - p)[1], (q - p)[0]]) / np.hypot(*(q - p))
        above = not (p[1] <= 0 and q[1] < p[1])  # arrows leaving the middle downwards are labelled below
        side = side if (side[1] >= 0) == above else -side
        at = 0.24 if abs((q - p)[1]) > 0.9 else 0.42
        ax.text(*(p + at * (q - p) + 0.2 * side), f"{tr('day')} {r.day}\n{r.amount:.0f}", fontsize="small", ha="center", va="center")
    for n, (x, y) in pos.items():
        ax.scatter(x, y, s=620, color="#114a7e" if n == focus else "#e2e8f0", edgecolor="#334155", zorder=3)
        ax.text(x, y, str(n), ha="center", va="center", fontsize="x-small", color="white" if n == focus else "#0f172a", zorder=4)
    ax.set(xlim=(-1.25, 1.25), ylim=(-1.0, 1.0))
    ax.set_title(title)
    ax.axis("off")


def main() -> None:
    """Pick the cases, write their table and draw them."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--thesis", help="folder for the figures with Vietnamese labels")
    args = parser.parse_args()
    paths = load_paths()
    out = repo_root() / "reports" / "figures" / "case_study"
    out.mkdir(parents=True, exist_ok=True)
    gt = pd.read_parquet(paths.dataset_processed / "ground_truth.parquet")
    export = paths.processed / "kaggle" / paths.dataset

    # 1. Runs that caught each mule in time, the alerts and the median daily rank of the two shown models
    caught, alerts, ranks = {}, [], {}
    for model, (run, commit) in RUNS.items():
        per_seed = []
        for s in range(3):
            folder = run_folder(run, commit, s)
            t = pd.read_parquet(folder / "detection_test.parquet")
            t = t[t.k.eq(args.k) & t.can_precede_forwarding].set_index("acct_id")
            caught[model] = caught.get(model, 0) + t.before_forwarding.astype(int)
            if model in SHOWN:
                scores = pd.read_parquet(folder / "scores_test.parquet", columns=["acct_id", "snapshot", "score"])
                a = daily_alerts(scores, args.k, 30)
                alerts.append(a.assign(kind=alert_kind(a, gt).to_numpy(), run=model, seed=s))
                r = rank_by_score(scores)
                per_seed.append(r.assign(day_rank=r.groupby("snapshot").cumcount() + 1).drop(columns="score"))
        if model in SHOWN:
            ranks[model] = pd.concat(per_seed).groupby(["acct_id", "snapshot"], as_index=False).day_rank.median()
    hits = t[["alert_id", "typology", "onset_day", "first_illicit_outflow_day", "completion_day"]].join(pd.DataFrame(caught))
    hits["known"] = known_upstream(gt, export).reindex(hits.index).astype(bool)
    alerts = pd.concat(alerts)
    cases = pick_cases(hits, alerts)
    alerted = alerts.groupby(["run", "acct_id", "snapshot"]).size().loc[lambda x: x.ge(2)].reset_index()

    # 2. Transfers with the illicit flag (evaluation only), and the features of each deciding day
    base = amlsim.read_base_date(paths.amlsim_conf)
    bad = amlsim.load_alert_transactions(paths.dataset_dir, base)
    bad = bad[bad.is_sar] if "is_sar" in bad else bad
    bad = pd.DataFrame({"src": bad.orig_acct, "dst": bad.bene_acct, "day": bad.day, "amount": bad.base_amt, "alert_id": bad.alert_id})
    ev = pd.read_parquet(export / "events.parquet", columns=["src", "dst", "day", "log_amount"])
    ev["amount"] = np.expm1(ev.pop("log_amount").astype("float64")).round(2)
    key = lambda f: pd.MultiIndex.from_arrays([f.src, f.dst, f.day, f.amount.round(0)])  # noqa: E731
    ev["illicit"] = key(ev).isin(key(bad))
    feats = pd.read_parquet(export / "features_test.parquet", columns=["acct_id", "snapshot", *FEATURES]).set_index(["acct_id", "snapshot"])
    table, marks = [], {}
    for name, (acct, day) in cases.items():
        m = hits.loc[acct] if acct in hits.index else None
        marks[name] = {"case starts": m.onset_day, "first outflow": m.first_illicit_outflow_day} if m is not None else {"alert": day}
        table.append({"case": name, "acct_id": acct, "deciding_day": day}
                     | ({c: m[c] for c in ["alert_id", "typology", "onset_day", "first_illicit_outflow_day", "completion_day", "known", *RUNS]}
                        if m is not None else {"alerts_over_runs": int(alerts.acct_id.eq(acct).sum())})
                     | {f"rank {k}": float(r[r.acct_id.eq(acct) & r.snapshot.eq(day)].day_rank.iloc[0]) for k, r in ranks.items()}
                     | {f"best rank before outflow {k}": float(r[r.acct_id.eq(acct) & r.snapshot.between(m.onset_day, day)].day_rank.min())
                        for k, r in ranks.items() if m is not None}
                     | feats.loc[(acct, day)].to_dict())
    table = pd.DataFrame(table)
    table.round(3).to_csv(out / "cases.csv", index=False)
    print(table.T.to_string(), flush=True)

    # 3. Three figures of two cases each, and the illicit subgraphs of a layered and a ring case
    names = list(cases)
    def draw(folder: Path, prefix: str, tr, cases_size, graph_size, ncol: int) -> None:
        for i, stem in enumerate(["caught", "missed", "false_alarms"]):
            fig, axes = plt.subplots(2, 2, figsize=cases_size, sharex="col")
            for j, name in enumerate(names[2 * i:2 * i + 2]):
                draw_case(axes[:, j], name, *cases[name], ev, ranks, alerted, marks[name], tr)
            for ax in axes[:, 1]:
                ax.set_ylabel("")
            fig.align_ylabels(axes[:, 0])
            handles = [Patch(color="#94a3b8", label=tr("legitimate")), Patch(color="#c2410c", label=tr("illicit"))]
            handles += [Line2D([], [], color=c, marker="o", ms=4, label=tr(m)) for m, c in SHOWN.items()]
            handles += [Line2D([], [], ls="", marker="*", ms=11, color="white", markeredgecolor="#0f172a",
                               label=tr("alerted by at least 2 of 3 runs"))]
            fig.legend(handles=handles, loc="lower center", ncol=ncol, frameon=False)
            fig.tight_layout(rect=(0, 0.06 if ncol == 5 else 0.11, 1, 1))
            fig.savefig(folder / f"{prefix}{stem}.png", dpi=300)
            plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=graph_size)
        for ax, name in zip(axes, ["Typical catch", "Missed, new partner"]):
            acct = cases[name][0]
            title = tr(name) + chr(10) + f"({tr('account')} {acct})"
            draw_subgraph(ax, bad[bad.alert_id.eq(hits.alert_id[acct])], acct, title, tr)
        fig.tight_layout()
        fig.savefig(folder / f"{prefix}subgraphs.png", dpi=300)
        plt.close(fig)

    draw(out, "", lambda s: s, (10, 5.2), (10, 4.0), 5)
    if args.thesis:
        with thesis_style():
            draw(Path(args.thesis), "case_", lambda s: VIETNAMESE.get(s, s), (6.3, 4.3), (6.3, 2.7), 3)


if __name__ == "__main__":
    main()
