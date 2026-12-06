"""Extra experiment - two-stage fine-tuning ("linear probe, then fine-tune").

Stage 1: freeze the pretrained encoder, attach a new head for the Colombian signs, and train only the head.
Stage 2: unfreeze everything and fine-tune exactly as scripts/finetune.py does (same learning rates, same number
         of updates / early stopping, same folds, same k-shot samples, same seeds).
So the only difference from the 05 fine-tuning results is that stage 2 starts from a trained head instead of a
random one. The idea: a random head sends large, noisy gradients into the pretrained encoder at the start of
fine-tuning and can damage its features; a head trained first avoids that (Kumar et al., 2022, "LP-FT").
Stage 1 alone is also reported: that is the linear probe (frozen encoder + trained head).

    python scripts/lpft.py                               # full ASL encoder, LSC-54, k = 1 2 5 10 all (~1 h on a T4)
    python scripts/lpft.py --ks 1 5 all --seeds 0        # quicker (~20 min)
    python scripts/lpft.py --source lse                  # another encoder
    python scripts/lpft.py --report                      # only the tables, from the saved CSV
Writes runs/07_lpft_<dataset>.csv (resumable) and prints probe / LP-FT next to the 05 results, with paired
differences (95% bootstrap intervals) against plain fine-tuning on the same folds and samples.
"""
import argparse
import math
import os
import time

import _common
import numpy as np
import pandas as pd

from slr import config
from slr.config import FEATURES, FEW, FULL, LR, HEAD_MULT, PROBE
from slr.data import ClipDataset, fold_indices, sample_k_shot
from slr.models import load_encoder
from slr.preprocess import load_packed
from slr.stats import mean_std_table, paired
from slr.training import metrics, predict, train


def set_encoder_trainable(model, trainable):
    for name, p in model.named_parameters():
        p.requires_grad = trainable or name.startswith("head.")


def run(name, source, packed, runs, device, ks, seeds, folds=None):
    X, off, meta, labels = load_packed(name, packed)
    y, C = meta.label.to_numpy(), len(labels)
    n_folds = int(meta.fold.max()) + 1
    folds = range(n_folds) if folds is None else folds
    res_path = f"{runs}/07_lpft_{name}.csv"
    rows = pd.read_csv(res_path, dtype={"k": str}).to_dict("records") if os.path.exists(res_path) else []
    done = {(r["source"], r["method"], str(r["k"]), int(r["fold"]), int(r["seed"])) for r in rows}

    def add(method, k, fold, seed, logits, n_train, minutes, steps):
        m = metrics(y[te], logits)
        rows.append({"dataset": name, "source": source, "method": method, "k": str(k), "fold": fold, "seed": seed,
                     **m, "n_train": n_train, "minutes": minutes, "steps_or_epochs": steps})
        pd.DataFrame(rows).to_csv(res_path, index=False)
        print(f"  {method:6s} k={str(k):3s} fold {fold} seed {seed}  acc {m['acc']:.3f}  F1 {m['macro_f1']:.3f}", flush=True)

    for fold in folds:
        tr, va, te = fold_indices(meta, "fold", fold, n_folds)
        te_ds = ClipDataset(X, off, te, y[te], FEATURES)
        va_ds = ClipDataset(X, off, va, y[va], FEATURES)
        for k in ks:
            for seed in ([0] if k == "all" else seeds):
                if (source, "lpft", str(k), fold, seed) in done:
                    continue
                tr_k = tr if k == "all" else sample_k_shot(tr, y, k, seed=1000 * fold + seed)   # same as 05
                tr_ds = ClipDataset(X, off, tr_k, y[tr_k], FEATURES, train=True, seed=seed)
                train_seed = fold if k == "all" else seed                                        # same as 05
                model, _ = load_encoder(f"{runs}/04_pretrain/{source}.pt", C, device)
                bs = min(FEW["bs"], len(tr_k))
                steps_per_epoch = max(1, len(tr_k) // bs)

                # stage 1: frozen encoder, train the new head only (linear probe)
                t0 = time.time()
                set_encoder_trainable(model, False)
                if k == "all":
                    model, h1 = train(model, tr_ds, va_ds, device, epochs=PROBE["epochs_all"], patience=PROBE["patience_all"],
                                      bs=FULL["bs"], lr=PROBE["lr"], seed=train_seed, verbose=False)
                else:
                    model, h1 = train(model, tr_ds, None, device, epochs=math.ceil(PROBE["steps"] / steps_per_epoch),
                                      bs=bs, lr=PROBE["lr"], seed=train_seed, verbose=False)
                add("probe", k, fold, seed, predict(model, te_ds, device), len(tr_k), (time.time() - t0) / 60, len(h1))

                # stage 2: unfreeze and fine-tune exactly like scripts/finetune.py
                t0 = time.time()
                set_encoder_trainable(model, True)
                if k == "all":
                    model, h2 = train(model, tr_ds, va_ds, device, epochs=FULL["epochs"], patience=FULL["patience"],
                                      bs=FULL["bs"], lr=LR["pretrained"], head_lr_mult=HEAD_MULT["pretrained"],
                                      seed=train_seed, verbose=False)
                else:
                    model, h2 = train(model, tr_ds, None, device, epochs=math.ceil(FEW["steps"] / steps_per_epoch), bs=bs,
                                      lr=LR["pretrained"], head_lr_mult=HEAD_MULT["pretrained"], seed=train_seed, verbose=False)
                add("lpft", k, fold, seed, predict(model, te_ds, device), len(tr_k), (time.time() - t0) / 60, len(h2))
    return pd.DataFrame(rows)


def report(name, source, runs):
    new = pd.read_csv(f"{runs}/07_lpft_{name}.csv", dtype={"k": str})
    new = new[new.source == source]
    parts = [new]
    r05_path = f"{runs}/05_finetune_{name}.csv"
    if os.path.exists(r05_path):
        r05 = pd.read_csv(r05_path, dtype={"k": str})
        parts.append(r05[(r05.source == source) & r05.method.isin(["finetune", "proto"])])
    allr = pd.concat(parts, ignore_index=True)
    ks = [k for k in ["1", "2", "5", "10", "all"] if k in set(new.k)]
    allr = allr[allr.k.isin(ks)]
    order = ["proto", "probe", "finetune", "lpft"]
    names = {"proto": "prototypes (no training)", "probe": "linear probe (frozen encoder)",
             "finetune": "fine-tune (05: random head)", "lpft": "probe, then fine-tune"}
    t = mean_std_table(allr, "method", "k", "acc", order, ks)
    t.index = t.index.map(names)
    print(f"\n{name.upper()} accuracy, encoder = {source}  (mean ± std over folds x samples)\n{t.to_string()}")
    t.to_csv(f"{runs}/07_lpft_table_{name}_{source}.csv")
    # paired: compare methods on the same (fold, seed); stats.paired compares 'source' values within one 'method'
    cmp = allr.assign(source=allr.method, method="x")
    for a, b, title in [("lpft", "finetune", "PROBE, THEN FINE-TUNE vs plain fine-tune"),
                        ("probe", "proto", "LINEAR PROBE vs prototypes")]:
        if {a, b} <= set(cmp.source):
            p = paired(cmp, a, b, ks, method="x")
            if len(p):
                print(f"\n{title}   (A = {a}, B = {b}; points)\n{p.to_string()}")
    print("\nRead: if the 95% interval does not include 0, the difference is consistent across folds/samples.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["lsc54", "lsc50"], default="lsc54")
    ap.add_argument("--source", default="asl_full", choices=["asl_full", "asl_matched", "lse"])
    ap.add_argument("--ks", nargs="+", default=[str(k) for k in config.KS])
    ap.add_argument("--seeds", nargs="+", type=int, default=config.SEEDS)
    ap.add_argument("--folds", nargs="+", type=int)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--packed", default=str(_common.PACKED))
    ap.add_argument("--runs", default=str(_common.RUNS))
    args = ap.parse_args()
    if not args.report:
        ks = [k if k == "all" else int(k) for k in args.ks]
        print(f"device {_common.device()} | encoder {args.source} | stage 1: head only, {PROBE} | stage 2: as finetune.py")
        run(args.dataset, args.source, args.packed, args.runs, _common.device(), ks, args.seeds, args.folds)
    report(args.dataset, args.source, args.runs)


if __name__ == "__main__":
    main()
