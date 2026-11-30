"""IBM AML HI-Small feasibility check (replan section 3.3): time span, laundering labels, patterns, mule milestones.

Answers, before any model runs on the data: how many days it covers (for feature windows, cooldown and split),
whether every late transaction is laundering (known trap), how the Patterns file matches the transaction file,
and whether account-level mules with an observable gap between first illicit inflow and first illicit outflow exist.
Input: HI-Small_Trans.csv and HI-Small_Patterns.txt of the Kaggle dataset ealtman2019/ibm-transactions-for-anti-money-laundering-aml.
Output: summary.json and mules.csv in the working folder; the notebook prints the summary.
Run (Kaggle CPU script kernel, inputs found under /kaggle/input): kaggle kernels push -p notebooks/kaggle/ibm_spike
     locally: python spike.py --data <folder with the two files> --out <folder>
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

COLS = ["ts", "from_bank", "from_acct", "to_bank", "to_acct", "amt_recv", "cur_recv", "amt_paid", "cur_paid",
        "fmt", "laundering"]


def acct_id(bank: pd.Series, acct: pd.Series) -> pd.Series:
    """Bank and account number as one id; leading zeros of the bank code are dropped, as the two files may differ."""
    return bank.str.lstrip("0") + "_" + acct


def read_trans(path: Path) -> pd.DataFrame:
    """Transfers with minute timestamps and account ids made unique by bank (the same number recurs across banks)."""
    t = pd.read_csv(path, header=0, names=COLS, dtype={"from_bank": str, "to_bank": str, "from_acct": str, "to_acct": str})
    t["ts"] = pd.to_datetime(t.ts, format="%Y/%m/%d %H:%M")
    t["src"], t["dst"] = acct_id(t.from_bank, t.from_acct), acct_id(t.to_bank, t.to_acct)
    return t


def read_patterns(path: Path) -> pd.DataFrame:
    """One row per transfer listed in a laundering attempt, with the attempt id and its typology."""
    rows, pid, typ = [], -1, None
    for line in path.read_text().splitlines():
        if line.startswith("BEGIN LAUNDERING ATTEMPT"):
            pid += 1
            # e.g. "BEGIN LAUNDERING ATTEMPT - CYCLE:  Max 12 hops" -> CYCLE
            typ = re.sub(r"^BEGIN LAUNDERING ATTEMPT - ", "", line).split(":")[0].strip()
        elif line.startswith("END LAUNDERING ATTEMPT") or not line.strip():
            continue
        else:
            rows.append([pid, typ] + line.split(","))
    p = pd.DataFrame(rows, columns=["pattern", "typology"] + COLS)
    p["ts"] = pd.to_datetime(p.ts, format="%Y/%m/%d %H:%M")
    p["src"], p["dst"] = acct_id(p.from_bank, p.from_acct), acct_id(p.to_bank, p.to_acct)
    return p


def mule_milestones(p: pd.DataFrame) -> pd.DataFrame:
    """Accounts that receive and then send money inside one attempt: first illicit inflow, outflow, last event.

    Same definition as on AMLSim: a mule is an intermediate account of a case (it receives illicit money and
    passes some on). An account in several attempts keeps its earliest one.
    """
    # 1. Inflow and outflow sides per (attempt, account)
    inflow = p.groupby(["pattern", "dst"]).ts.min().rename("first_in").rename_axis(["pattern", "acct"])
    outflow = p.groupby(["pattern", "src"]).ts.min().rename("first_out").rename_axis(["pattern", "acct"])
    last = pd.concat([p.groupby(["pattern", "dst"]).ts.max().rename_axis(["pattern", "acct"]),
                      p.groupby(["pattern", "src"]).ts.max().rename_axis(["pattern", "acct"])]).groupby(level=[0, 1]).max()
    m = pd.concat([inflow, outflow], axis=1).dropna().join(last.rename("last_event"))
    m = m.join(p.groupby("pattern").typology.first(), on="pattern").reset_index()
    # 2. Earliest attempt per account
    return m.sort_values("first_in").drop_duplicates("acct")


def main() -> None:
    """Compute the feasibility summary and write it with the per-mule table."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", help="folder with HI-Small_Trans.csv; default: found under /kaggle/input")
    parser.add_argument("--out", default="/kaggle/working")
    args = parser.parse_args()
    data = Path(args.data) if args.data else next(Path("/kaggle/input").rglob("HI-Small_Trans.csv")).parent
    out = Path(args.out)
    t, p = read_trans(data / "HI-Small_Trans.csv"), read_patterns(data / "HI-Small_Patterns.txt")
    s = {}

    # 1. Span and size; transfers per day show where the main period ends
    day = t.ts.dt.normalize()
    per_day = t.groupby(day).agg(tx=("laundering", "size"), laundering=("laundering", "sum"))
    s["transactions"], s["accounts"] = len(t), int(pd.concat([t.src, t.dst]).nunique())
    s["first_ts"], s["last_ts"] = str(t.ts.min()), str(t.ts.max())
    s["per_day"] = {str(d.date()): [int(r.tx), int(r.laundering)] for d, r in per_day.iterrows()}
    s["laundering_tx"], s["self_transfers"] = int(t.laundering.sum()), int((t.src == t.dst).sum())

    # 2. Patterns against the transaction file: how many listed transfers are found there, and laundering rows not in any pattern
    key = ["ts", "src", "dst", "amt_paid"]
    p_key = p.assign(amt_paid=p.amt_paid.astype(float))[key].drop_duplicates()
    hit = t[key].merge(p_key, on=key, how="inner").drop_duplicates()
    s["pattern_attempts"], s["pattern_tx"] = int(p.pattern.nunique()), len(p)
    s["pattern_tx_found_in_trans"] = len(hit)
    lt = t[t.laundering == 1][key].merge(p_key, on=key, how="left", indicator=True)
    s["laundering_tx_outside_patterns"] = int((lt._merge == "left_only").sum())
    s["typologies"] = p.groupby("typology").pattern.nunique().to_dict()
    span = p.groupby("pattern").ts.agg(["min", "max"])
    s["attempt_days_quantiles"] = ((span["max"] - span["min"]).dt.total_seconds() / 86400).quantile([.1, .5, .9, 1]).round(2).to_dict()

    # 3. Mules and their milestones; prior history counts every transfer of the account before its first illicit inflow
    m = mule_milestones(p)
    gap = (m.first_out - m.first_in).dt.total_seconds() / 3600
    s["mules"] = len(m)
    s["mules_by_typology"] = m.typology.value_counts().to_dict()
    s["gap_in_to_out_hours_quantiles"] = gap.quantile([.1, .25, .5, .75, .9]).round(1).to_dict()
    s["mules_out_after_in_day"] = int((m.first_out.dt.normalize() > m.first_in.dt.normalize()).sum())
    s["mules_out_after_in_hour"] = int((m.first_out.dt.floor("h") > m.first_in.dt.floor("h")).sum())
    events = pd.concat([t[["src", "ts"]].rename(columns={"src": "acct"}), t[["dst", "ts"]].rename(columns={"dst": "acct"})])
    first_in = m.set_index("acct").first_in
    ev = events[events.acct.isin(first_in.index)]
    prior = ev[ev.ts < ev.acct.map(first_in)].groupby("acct").size().reindex(first_in.index, fill_value=0)
    m["prior_tx"] = m.acct.map(prior).fillna(0).astype(int)
    s["mule_prior_tx_quantiles"] = m.prior_tx.quantile([.1, .25, .5, .75, .9]).to_dict()
    s["mules_prior_tx_ge_20"] = int(m.prior_tx.ge(20).sum())
    s["mule_onset_day_counts"] = m.first_in.dt.date.astype(str).value_counts().sort_index().to_dict()

    # 4. Write
    out.mkdir(parents=True, exist_ok=True)
    m.to_csv(out / "mules.csv", index=False)
    (out / "summary.json").write_text(json.dumps(s, indent=1, default=str))
    print(json.dumps({k: v for k, v in s.items() if k != "per_day"}, indent=1, default=str))
    print(per_day.to_string())


if __name__ == "__main__":
    main()
