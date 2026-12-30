"""Generate the Kaggle GPU notebook folders of the label-scarcity runs of the graph models.

Each batch is a list of stages (module, config, label fraction or None for full labels, optional seeds or None, optional
extra CLI args such as --unlabeled drop or --leave-out-typology T); the stages of one batch run
one after another, the seeds of a stage in parallel on the two T4 GPUs. Batches are sized to stay well under the
12-hour session limit. Each folder gets the GPU template with its own parameter cell and a kernel-metadata.json
(id verzol/earlymule-tgn-lf-<k>, T4, the 80K export and the case map as inputs).
Writes notebooks/kaggle/label_fraction/batches_gpu/<k>/ (git-ignored).
With --dataset <draw or harder level>, writes the two confirmation batches of that dataset instead (protocol section 12): full labels
for every graph model of the core set and 5% of cases for the role-transition step (a: role-transition step,
GraphSAGE, STA-GT; b: TGN with features), kernels
verzol/earlymule-conf-<draw suffix>-<a|b>, folders batches_gpu/<draw>-<a|b>/; the draw's export carries its case map.
80K-harder-moderate also gets part c (role-transition step at 25% of cases).
With --second-round, a confirmation draw gets only the models of the second confirmation round (no STA-GT).
With --senders, writes the batches of the sender-role step instead (kernels verzol/earlymule-sender-<main or draw
suffix>[-raw|-edge|-nopair|-nograph|-nograph-parts|-nograph-role|-nograph-lf5]: the model,
its control without roles, and the control's ablations).
With --third-round, a harder draw gets the models of the third confirmation round (protocol section 14), kernels
verzol/earlymule-conf-<draw suffix>-s (the model that reads the senders, with and without roles, and with 5% of cases;
CPU) and -t (the previous model; T4).
With --dygformer, writes one DyGFormer batch for the dataset (kernel verzol/earlymule-dyg-<main or draw suffix>).
Run: python notebooks/kaggle/label_fraction/make_gpu_batches.py --commit <sha> [--dataset <draw>] [--dygformer]
Push: kaggle kernels push -p notebooks/kaggle/label_fraction/batches_gpu/<k>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TGN, STAGT, SAGE = "earlymule.models.tgn", "earlymule.models.stagt", "earlymule.models.graphsage"
DYG = "earlymule.models.dygformer"

# Hours per stage on Kaggle T4 at full labels (slowest seed): transition 3.4, TGN with features 2.8, STA-GT 0.5,
# GraphSAGE 0.1. GraphSAGE runs once with full labels and the 72-feature export (it last ran on the 43-feature one).
BATCHES = [
    [(TGN, "tgn_transition.yaml", 0.01), (TGN, "tgn_transition.yaml", 0.05)],
    [(TGN, "tgn_features.yaml", 0.01), (TGN, "tgn_features.yaml", 0.05), (STAGT, "stagt.yaml", 0.01)],
    [(TGN, "tgn_transition.yaml", 0.1), (STAGT, "stagt.yaml", 0.05), (SAGE, "graphsage.yaml", None)],
    [(TGN, "tgn_features.yaml", 0.1), (STAGT, "stagt.yaml", 0.1)],
    # Batches 2 and 3 ran two STA-GT seeds on one GPU and seed 0 ran out of memory; 0.1 seed 0 in case batch 4 does too
    [(STAGT, "stagt.yaml", 0.01, [0]), (STAGT, "stagt.yaml", 0.05, [0]), (STAGT, "stagt.yaml", 0.1, [0])],
    # 25% of cases for the role-transition step alone (~3.4 h), to fit the quota left after the confirmation draws
    [(TGN, "tgn_transition.yaml", 0.25)],
    # Week of 2026-12-07. Unseen typologies for the role-transition step: collector to a single exit and cycle,
    # every training row of their mules removed (protocol section 12, ~6.8 h)
    [(TGN, "tgn_transition.yaml", None, None, ["--leave-out-typology", "mule_collect_exit"]),
     (TGN, "tgn_transition.yaml", None, None, ["--leave-out-typology", "cycle"])],
    # Rest of the 25% level, and the role-transition step with unlabelled mules left out of the loss (~7.2 h)
    [(TGN, "tgn_features.yaml", 0.25), (STAGT, "stagt.yaml", 0.25),
     (TGN, "tgn_transition.yaml", 0.05, None, ["--unlabeled", "drop"])],
    # Batches 7 and 8 lost three seeds to host RAM (exit -9 with three runs at once); rerun them one per stage (~8 h)
    [(TGN, "tgn_transition.yaml", 0.25, None, ["--unlabeled", "drop"]),
     (TGN, "tgn_transition.yaml", None, [0], ["--leave-out-typology", "cycle"]),
     (TGN, "tgn_transition.yaml", None, [2], ["--leave-out-typology", "cycle"]),
     (TGN, "tgn_features.yaml", 0.25, [0])],
]
# Confirmation draws: about 6.2 and 3 session hours (measured on batches 1-5); b is short so it fits a nearly
# spent weekly quota
CONFIRMATION = {"a": [(TGN, "tgn_transition.yaml", None), (TGN, "tgn_transition.yaml", 0.05),
                      (SAGE, "graphsage.yaml", None), (STAGT, "stagt.yaml", None)],
                "b": [(TGN, "tgn_features.yaml", None)]}
# Harder data (data spec section 12): both levels take the confirmation batches; the moderate level adds 25% of
# cases for the role-transition step (~3.4 h), the fraction where it still trailed its full-label run, and reruns
# 5% seed 2, lost to host RAM in part a (exit -9, three runs at once; ~1.5 h alone)
# DyGFormer with the 72 features (protocol section 12 core set), full labels, three seeds
DYGFORMER = [(DYG, "dygformer.yaml", None)]
# GraphSAGE one seed at a time: three at once also ran out of host RAM on G6 (exit -9, seeds 1 and 2)
SAGE_ALONE = [(SAGE, "graphsage.yaml", None, [seed]) for seed in (0, 1, 2)]
# Runs lost to host RAM in the second round, rerun alone: G4 seed 2 of TGN with features, G6 GraphSAGE seeds 1 and 2,
# G7 role-transition seeds 0 and 1
EXTRA = {"80K-harder-moderate": {"c": [(TGN, "tgn_transition.yaml", 0.25), (TGN, "tgn_transition.yaml", 0.05, [2])]},
         "80K-earlymule-mule-g4": {"c": [(TGN, "tgn_features.yaml", None, [2])]},
         "80K-earlymule-mule-g6": {"c": SAGE_ALONE[1:]},
         "80K-earlymule-mule-g7": {"c": [(TGN, "tgn_transition.yaml", None, [0, 1])]}}
# TGN with features plus the counterparty family, full labels ('cp' is resolved in the notebook)
COUNTERPARTY = [(TGN, "tgn_features.yaml", None, None, ["--counterparty", "cp"])]
# Sender-role step and its control on the plain sender features, full labels, one kernel each
SENDERS = {"": [(TGN, "tgn_sender.yaml", None)], "-raw": [(TGN, "tgn_sender_raw.yaml", None)],
           # Ablations of the control: transfers without the sender, without pair history, without the graph memory
           "-edge": [(TGN, "tgn_sender_edge.yaml", None)], "-nopair": [(TGN, "tgn_sender_nopair.yaml", None)],
           "-nograph": [(TGN, "tgn_sender_nograph.yaml", None)],
           # The same questions on the variant without graph memory (about 1.2 h a stage on Kaggle CPU)
           "-nograph-parts": [(TGN, "tgn_sender_nograph_edge.yaml", None), (TGN, "tgn_sender_nograph_nopair.yaml", None)],
           "-nograph-role": [(TGN, "tgn_sender_nograph_role.yaml", None)],
           # Mule labels of 5% of the training cases (harder levels: the export carries its case map)
           "-nograph-lf5": [(TGN, "tgn_sender_nograph.yaml", 0.05)]}
# Third confirmation round: everything without graph memory runs on CPU sessions, the previous model on T4
THIRD = {"s": [(TGN, "tgn_sender_nograph_role.yaml", None), (TGN, "tgn_sender_nograph.yaml", None),
               (TGN, "tgn_sender_nograph_role.yaml", 0.05)],
         "t": [(TGN, "tgn_transition.yaml", None)]}
MAIN = "80K-earlymule-mule"
# Harder levels: one TGN run per GPU (host RAM ran out with three at once), so part a is split to stay under 12 hours
HARDER = {"a": [(TGN, "tgn_transition.yaml", None)],
          "d": [(TGN, "tgn_transition.yaml", 0.05), (SAGE, "graphsage.yaml", None), (STAGT, "stagt.yaml", None)],
          "b": [(TGN, "tgn_features.yaml", None)]}


def kernel_meta(kernel: str, title: str, sources: list[str], gpu: bool = True) -> dict:
    """Kaggle metadata of a private notebook on T4 (or CPU); the title must slug to the kernel id."""
    meta = {"id": f"verzol/{kernel}", "title": title, "code_file": "tgn_label_fraction.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": "true", "enable_gpu": "true", "enable_tpu": "false",
            "enable_internet": "true", "machine_shape": "NvidiaTeslaT4", "dataset_sources": sources,
            "competition_sources": [], "kernel_sources": [], "model_sources": []}
    if not gpu:
        meta["enable_gpu"] = "false"
        meta.pop("machine_shape")
    return meta


def main() -> None:
    """Write the notebook folder of every batch."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--commit", required=True, help="commit the notebooks check out (pushed to GitHub)")
    parser.add_argument("--dataset", default=MAIN, help="AMLSim run; another draw than the main one gives its "
                                                        "confirmation batches")
    parser.add_argument("--dygformer", action="store_true", help="write the dataset's DyGFormer batch instead")
    parser.add_argument("--counterparty", action="store_true",
                        help="write the dataset's TGN-with-features batch with the counterparty family instead")
    parser.add_argument("--senders", action="store_true", help="write the dataset's sender-role batches instead")
    parser.add_argument("--second-round", action="store_true",
                        help="confirmation batches without STA-GT (protocol section 12, second confirmation round)")
    parser.add_argument("--third-round", action="store_true",
                        help="batches of the third confirmation round for a new harder draw (protocol section 14)")
    args = parser.parse_args()

    # 1. Template notebook and its parameter cell
    template = json.loads((HERE / "tgn_label_fraction.ipynb").read_text(encoding="utf-8"))
    param_cell = next(i for i, c in enumerate(template["cells"]) if c.get("id") == "cell-params")
    header = template["cells"][param_cell]["source"][0]

    # 2. Batches: label scarcity on the main dataset, or the two confirmation batches of a draw
    export = f"verzol/earlymule-{args.dataset.lower()}"
    if args.dygformer:
        # About 10 minutes a run on a T4 (6 s per train epoch, measured 2026-12-11), so one short batch per dataset
        draw = "main" if args.dataset == MAIN else args.dataset.rsplit("-", 1)[-1]
        sources = [export, "verzol/earlymule-80k-label-cases"] if args.dataset == MAIN else [export]
        batches = {f"{args.dataset}-dyg": (DYGFORMER, f"earlymule-dyg-{draw}", f"EarlyMule dyg {draw}", sources)}
    elif args.counterparty:
        draw = "main" if args.dataset == MAIN else args.dataset.rsplit("-", 1)[-1]
        batches = {f"{args.dataset}-cp": (COUNTERPARTY, f"earlymule-tgn-cp-{draw}", f"EarlyMule TGN cp {draw}",
                                          [export, "verzol/earlymule-cp-features"])}
    elif args.senders:
        draw = "main" if args.dataset == MAIN else args.dataset.rsplit("-", 1)[-1]
        batches = {f"{args.dataset}-sender{part}": (stages, f"earlymule-sender-{draw}{part}",
                                                    f"EarlyMule sender {draw}{part.replace('-', ' ')}", [export])
                   for part, stages in SENDERS.items()}
    elif args.third_round:
        draw = args.dataset.rsplit("-", 1)[-1]
        batches = {f"{args.dataset}-{part}": (stages, f"earlymule-conf-{draw}-{part}", f"EarlyMule conf {draw} {part}", [export])
                   for part, stages in THIRD.items()}
    elif args.dataset == MAIN:
        batches = {str(k): (stages, f"earlymule-tgn-lf-{k}", f"EarlyMule TGN lf {k}",
                            [export, "verzol/earlymule-80k-label-cases"])
                   for k, stages in enumerate(BATCHES, start=1)}
    else:
        draw = args.dataset.rsplit("-", 1)[-1]  # e.g. g1
        core = {part: [t for s in stages if s[0] != STAGT for t in (SAGE_ALONE if s[0] == SAGE else [s])]
                for part, stages in CONFIRMATION.items()} \
            if args.second_round else CONFIRMATION
        batches = {f"{args.dataset}-{part}": (stages, f"earlymule-conf-{draw}-{part}",
                                               f"EarlyMule conf {draw} {part}", [export])
                   for part, stages in {**(HARDER if args.dataset.startswith("80K-harder") else core),
                                        **EXTRA.get(args.dataset, {})}.items()}

    # 3. One folder per batch: notebook with its dataset and stages, and GPU kernel metadata
    for name, (stages, kernel, title, sources) in batches.items():
        folder = HERE / "batches_gpu" / name
        folder.mkdir(parents=True, exist_ok=True)
        nb = json.loads(json.dumps(template))
        nb["cells"][param_cell]["source"] = [header, f"DATASET = {args.dataset!r}\n", f"STAGES = {stages!r}\n",
                                             "SEEDS = [0, 1, 2]\n", f"COMMIT = {args.commit!r}"]
        # The moderate level is only 3% larger than the main dataset, so these runs keep two per GPU (staggered starts)
        small = "moderate" in args.dataset and (args.senders or args.third_round)
        if args.dataset.startswith("80K-harder") and not small:
            nb["cells"][param_cell]["source"] += ["\nPER_GPU = 1"]
        (folder / "tgn_label_fraction.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
        meta = kernel_meta(kernel, title, sources, gpu=not (args.third_round and name.endswith("-s")))
        (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        print(name, kernel, stages)


if __name__ == "__main__":
    main()
