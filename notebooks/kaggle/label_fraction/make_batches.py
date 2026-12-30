"""Generate one Kaggle CPU notebook folder per batch of the LightGBM label-scarcity runs.

Jobs are (label fraction, unlabeled mode, seed); all seeds of one setting stay in one batch. Each folder gets the
template notebook with its own parameter cell and a kernel-metadata.json (id verzol/earlymule-lgbm-lf-<k>, CPU,
the 80K export and the case map as inputs). Fraction 1 means full labels. With --dataset <draw>, the kernels are
verzol/earlymule-lgbm-<draw suffix>-<k>, read that draw's export (which carries its case map) and go to
batches/<draw>-<k>/; the confirmation runs of protocol section 12 use --fractions 1 0.05 --modes negative.
Writes notebooks/kaggle/label_fraction/batches/<k>/ (git-ignored).
Run: python notebooks/kaggle/label_fraction/make_batches.py --commit <sha> [--dataset <draw>]
     [--fractions 0.01 0.05 0.1 0.25] [--modes negative drop] [--seeds 0 1 2] [--per-batch 6] [--first-id 1]
Push: kaggle kernels push -p notebooks/kaggle/label_fraction/batches/<k>
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAIN = "80K-earlymule-mule"


def main() -> None:
    """Write the notebook folder of every batch."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--commit", required=True, help="commit the notebooks check out (pushed to GitHub)")
    parser.add_argument("--dataset", default=MAIN, help="AMLSim run whose export the notebooks read")
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.01, 0.05, 0.1, 0.25])
    parser.add_argument("--modes", nargs="+", default=["negative", "drop"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--per-batch", type=int, default=6)
    parser.add_argument("--first-id", type=int, default=1)
    parser.add_argument("--counterparty", action="store_true",
                        help="add the counterparty family (dataset verzol/earlymule-cp-features); kernels end -cp")
    parser.add_argument("--partner-history", action="store_true",
                        help="also add the partner-history family (same Kaggle dataset); kernels end -cpph")
    args = parser.parse_args()
    if args.partner_history and not args.counterparty:
        parser.error("--partner-history needs --counterparty")

    # 1. Jobs, main mode first; template notebook and its parameter cell
    jobs = [(f, m, s) for m in args.modes for f in args.fractions for s in args.seeds]
    template = json.loads((HERE / "lgbm_label_fraction.ipynb").read_text(encoding="utf-8"))
    param_cell = next(i for i, c in enumerate(template["cells"]) if c.get("id") == "cell-params")
    header = template["cells"][param_cell]["source"][0]

    # 2. Kernel names and inputs: the main dataset has its case map in a Kaggle dataset of its own
    export = f"verzol/earlymule-{args.dataset.lower()}"
    if args.dataset == MAIN:
        name, kernel, sources = "{k}", "earlymule-lgbm-lf-{k}", [export, "verzol/earlymule-80k-label-cases"]
    else:
        draw = args.dataset.rsplit("-", 1)[-1]  # e.g. g1
        name, kernel, sources = args.dataset + "-{k}", f"earlymule-lgbm-{draw}-" + "{k}", [export]

    if args.counterparty:
        end = "-cpph" if args.partner_history else "-cp"
        # The harder draws of the third round (protocol section 14) carry these features in their own export
        own = re.fullmatch(r"80K-harder-\w+-g\d+", args.dataset)
        sources, kernel, name = sources if own else [*sources, "verzol/earlymule-cp-features"], kernel + end, name + end
    # 3. One folder per batch: notebook with its dataset and jobs, and CPU kernel metadata
    for k, start in enumerate(range(0, len(jobs), args.per_batch), start=args.first_id):
        batch = jobs[start:start + args.per_batch]
        folder = HERE / "batches" / name.format(k=k)
        folder.mkdir(parents=True, exist_ok=True)
        nb = json.loads(json.dumps(template))
        nb["cells"][param_cell]["source"] = [header, f"DATASET = {args.dataset!r}\n", f"JOBS = {batch!r}\n",
                                             f"COMMIT = {args.commit!r}"]
        if args.counterparty:
            nb["cells"][param_cell]["source"] += ["\nCOUNTERPARTY = True"]
        if args.partner_history:
            nb["cells"][param_cell]["source"] += ["\nPARTNER_HISTORY = True"]
        (folder / "lgbm_label_fraction.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
        kid = kernel.format(k=k)
        meta = {"id": f"verzol/{kid}", "title": kid.replace("earlymule-", "EarlyMule ").replace("-", " "),  # slugs to id
                "code_file": "lgbm_label_fraction.ipynb", "language": "python", "kernel_type": "notebook",
                "is_private": "true", "enable_gpu": "false", "enable_tpu": "false", "enable_internet": "true",
                "dataset_sources": sources,
                "competition_sources": [], "kernel_sources": [], "model_sources": []}
        (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        print(k, batch)


if __name__ == "__main__":
    main()
