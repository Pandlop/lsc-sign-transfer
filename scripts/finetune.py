"""Step 6 - the main experiment: each pretraining source (and from scratch) fine-tuned on Colombian data with
k = 1, 2, 5, 10 or all examples per sign, on unseen signers; plus the prototype classifier on each frozen encoder
(no training). Then the tables, the main figure, the paired comparisons and the demo model.
(Notebook 05 in original_notebooks/.)

    python scripts/finetune.py                                  # LSC-54 (~2-2.5 h on a T4; resumable)
    python scripts/finetune.py --dataset lsc50 --ks 1 2 all --seeds 0 1      # LSC50 (~30 min)
    python scripts/finetune.py --report                         # only rebuild tables/figure from the CSV
    python scripts/finetune.py --demo_model                     # fine-tune the best source on ALL LSC-54 signers
Writes runs/05_finetune_<dataset>.csv, runs/05_preds/, runs/05_main_table_*.csv, runs/05_main_figure.png,
       runs/05_paired_comparisons[_<dataset>].csv, runs/05_demo_model.pt
"""
import argparse
import math
import os
import time

import _common
import numpy as np
import pandas as pd

from slr.config import FEATURES
from slr.data import ClipDataset, fold_indices, sample_k_shot
from slr.models import make_transformer, load_encoder, save_model
from slr.preprocess import load_packed
from slr.stats import mean_std_table, paired
from slr.training import metrics, predict, train, embed, prototype_logits

NAMES = {"scratch": "from scratch", "asl_full": "full ASL", "asl_matched": "size-matched ASL", "lse": "LSE (Spanish)"}
COLORS = {"scratch": "gray", "asl_full": "tab:blue", "asl_matched": "tab:cyan", "lse": "tab:red"}
COMPARISONS = [("asl_full", "scratch", "Pretraining on full ASL vs from scratch"),
               ("asl_matched", "scratch", "Pretraining on size-matched ASL vs from scratch"),
               ("lse", "scratch", "Pretraining on LSE vs from scratch"),
               ("lse", "asl_matched", "LANGUAGE: LSE vs size-matched ASL (same data size)"),
               ("asl_full", "asl_matched", "DATA SIZE: full vs size-matched ASL (same language)")]

FEW = dict(steps=500, bs=32)       # few-shot: fixed number of updates, no validation
FULL = dict(epochs=150, patience=30, bs=64)
LR = {"scratch": 5e-4, "pretrained": 2e-4}
HEAD_MULT = {"scratch": 1.0, "pretrained": 5.0}   # the new head learns 5x faster than a pretrained encoder
EPOCHS_DEMO = 80                   # demo model: all LSC-54 signers, no test set
SOURCES = ["scratch", "asl_full", "asl_matched", "lse"]
KS = [1, 2, 5, 10, "all"]
SEEDS = [0, 1, 2]                  # k-shot samples per fold; sample seed = 1000 * fold + seed
SEEDS_ALL = [0]                    # all data: no sampling, one run per fold


def run_experiment(name, packed, runs, device, ks, sources, seeds, seeds_all, folds=None, proto=True):
    X, off, meta, labels = load_packed(name, packed)
    y, C = meta.label.to_numpy(), len(labels)
    n_folds = int(meta.fold.max()) + 1
    folds = range(n_folds) if folds is None else folds
    pre_dir = f"{runs}/04_pretrain"
    res_path = f"{runs}/05_finetune_{name}.csv"
    rows = pd.read_csv(res_path).to_dict("records") if os.path.exists(res_path) else []

    # scratch + all data on LSC-54 = the pretrain.py --scratch transformer runs (same settings): reuse them
    r04 = f"{runs}/04_scratch_lsc54.csv"
    if name == "lsc54" and os.path.exists(r04) and not any(r["source"] == "scratch" and str(r["k"]) == "all" for r in rows):
        for r in pd.read_csv(r04).query('model == "transformer"').to_dict("records"):
            rows.append({"dataset": name, "source": "scratch", "method": "finetune", "k": "all", "fold": int(r["fold"]),
                         "seed": 0, **{m: r[m] for m in ("acc", "macro_f1", "top5", "bal_acc")}, "n_train": np.nan,
                         "minutes": r["minutes"]})
        print("reused the 04 scratch/all-data runs")
    done = {(r["source"], r["method"], str(r["k"]), int(r["fold"]), int(r["seed"])) for r in rows}

    def add(src, method, k, fold, seed, logits, te_y, n_train, minutes):
        m = metrics(te_y, logits)
        rows.append({"dataset": name, "source": src, "method": method, "k": str(k), "fold": fold, "seed": seed, **m,
                     "n_train": n_train, "minutes": minutes})
        pd.DataFrame(rows).to_csv(res_path, index=False)
        print(f"  {src:11s} {method:8s} k={str(k):3s} fold {fold} seed {seed}  acc {m['acc']:.3f}  F1 {m['macro_f1']:.3f}", flush=True)

    for fold in folds:
        tr, va, te = fold_indices(meta, "fold", fold, n_folds)
        te_ds = ClipDataset(X, off, te, y[te], FEATURES)
        va_ds = ClipDataset(X, off, va, y[va], FEATURES)
        test_emb = {}
        for k in ks:
            for seed in (seeds_all if k == "all" else seeds):
                todo = [(s, m) for s in sources for m in (["finetune"] + (["proto"] if proto and s != "scratch" else []))
                        if (s, m, str(k), fold, seed) not in done]
                if not todo:
                    continue
                tr_k = tr if k == "all" else sample_k_shot(tr, y, k, seed=1000 * fold + seed)
                tr_ds = ClipDataset(X, off, tr_k, y[tr_k], FEATURES, train=True, seed=seed)
                for src, method in todo:
                    t0 = time.time()
                    kind = "scratch" if src == "scratch" else "pretrained"
                    if method == "proto":
                        enc, _ = load_encoder(f"{pre_dir}/{src}.pt", C, device)
                        if src not in test_emb:
                            test_emb[src] = embed(enc, te_ds, device)
                        emb_tr = embed(enc, ClipDataset(X, off, tr_k, y[tr_k], FEATURES), device)
                        add(src, "proto", k, fold, seed, prototype_logits(emb_tr, y[tr_k], test_emb[src], C), y[te],
                            len(tr_k), (time.time() - t0) / 60)
                        continue
                    model = make_transformer(FEATURES, C) if kind == "scratch" else load_encoder(f"{pre_dir}/{src}.pt", C, device)[0]
                    if k == "all":
                        model, _ = train(model, tr_ds, va_ds, device, epochs=FULL["epochs"], patience=FULL["patience"],
                                         bs=FULL["bs"], lr=LR[kind], head_lr_mult=HEAD_MULT[kind], seed=fold, verbose=False)
                    else:
                        bs = min(FEW["bs"], len(tr_k))
                        epochs = math.ceil(FEW["steps"] / max(1, len(tr_k) // bs))
                        model, _ = train(model, tr_ds, None, device, epochs=epochs, bs=bs, lr=LR[kind],
                                         head_lr_mult=HEAD_MULT[kind], seed=seed, verbose=False)
                    logits = predict(model, te_ds, device)
                    if k == "all":
                        np.savez(f"{runs}/05_preds/{name}_{src}_all_fold{fold}.npz", idx=te, y=y[te], logits=logits)
                    add(src, "finetune", k, fold, seed, logits, y[te], len(tr_k), (time.time() - t0) / 60)
    return pd.DataFrame(rows)


def report(name, runs, sources):
    import matplotlib.pyplot as plt
    res = pd.read_csv(f"{runs}/05_finetune_{name}.csv", dtype={"k": str})
    ks = [k for k in ["1", "2", "5", "10", "all"] if k in set(res.k)]
    suffix = "" if name == "lsc54" else f"_{name}"
    for method, metric in [("finetune", "acc"), ("finetune", "macro_f1"), ("proto", "acc")]:
        t = mean_std_table(res[res.method == method], "source", "k", metric, sources, ks)
        print(f"\n{method.upper()} {metric} (mean ± std over folds x seeds)\n{t.to_string()}")
        t.to_csv(f"{runs}/05_main_table_{method}_{metric}{suffix}.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, method, title in [(axes[0], "finetune", f"Fine-tuned on {name.upper()}"),
                              (axes[1], "proto", "Prototype (frozen encoder, no training)")]:
        for src in sources:
            r = res[(res.method == method) & (res.source == src)]
            if r.empty:
                continue
            g = r.groupby("k").acc.agg(["mean", "std"]).reindex([k for k in ks if k in set(r.k)])
            x = [ks.index(k) for k in g.index]
            ax.plot(x, g["mean"], "o-", color=COLORS[src], label=NAMES[src])
            ax.fill_between(x, g["mean"] - g["std"].fillna(0), g["mean"] + g["std"].fillna(0), color=COLORS[src], alpha=0.12)
        ax.set_xticks(range(len(ks)))
        ax.set_xticklabels(ks)
        ax.set_xlabel("Colombian examples per sign")
        ax.set_ylabel("accuracy on unseen signers")
        ax.set_ylim(0, 1)
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend()
    plt.tight_layout()
    plt.savefig(f"{runs}/05_main_figure{suffix}.png", dpi=150)
    out = []
    for method in ("finetune", "proto"):
        for a, b, title in COMPARISONS:
            if method == "proto" and "scratch" in (a, b):
                continue
            t = paired(res, a, b, ks, method=method)
            if len(t):
                print(f"\n[{method}] {title}   (A = {a}, B = {b})\n{t.to_string()}")
                out.append(t.assign(comparison=title, method=method))
    if out:
        pd.concat(out).to_csv(f"{runs}/05_paired_comparisons{suffix}.csv")


def demo_model(packed, runs, device):
    res = pd.read_csv(f"{runs}/05_finetune_lsc54.csv", dtype={"k": str})
    best = res[(res.method == "finetune") & (res.k == "all")].groupby("source").acc.mean().idxmax()
    print("best source with all data:", best)
    X, off, meta, labels = load_packed("lsc54", packed)
    y = meta.label.to_numpy()
    kind = "scratch" if best == "scratch" else "pretrained"
    model = make_transformer(FEATURES, len(labels)) if kind == "scratch" else \
        load_encoder(f"{runs}/04_pretrain/{best}.pt", len(labels), device)[0]
    model, _ = train(model, ClipDataset(X, off, np.arange(len(meta)), y, FEATURES, train=True, seed=0), None, device,
                     epochs=EPOCHS_DEMO, bs=64, lr=LR[kind], head_lr_mult=HEAD_MULT[kind], seed=0, verbose=True)
    save_model(f"{runs}/05_demo_model.pt", model, FEATURES, labels.gloss.tolist(), source=best,
               categories=labels.set_index("gloss").category.to_dict() if "category" in labels else {})
    print("saved", f"{runs}/05_demo_model.pt")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["lsc54", "lsc50"], default="lsc54")
    ap.add_argument("--ks", nargs="+", default=[str(k) for k in KS])
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--sources", nargs="+", default=SOURCES)
    ap.add_argument("--folds", nargs="+", type=int)
    ap.add_argument("--report", action="store_true", help="only rebuild the tables and figure")
    ap.add_argument("--demo_model", action="store_true", help="train and save the demo model (after the LSC-54 runs)")
    ap.add_argument("--packed", default=str(_common.PACKED))
    ap.add_argument("--runs", default=str(_common.RUNS))
    args = ap.parse_args()
    os.makedirs(f"{args.runs}/05_preds", exist_ok=True)
    device = _common.device()
    if args.demo_model:
        demo_model(args.packed, args.runs, device)
        return
    if not args.report:
        ks = [k if k == "all" else int(k) for k in args.ks]
        run_experiment(args.dataset, args.packed, args.runs, device, ks, args.sources, args.seeds, SEEDS_ALL,
                       folds=args.folds)
    report(args.dataset, args.runs, args.sources)


if __name__ == "__main__":
    main()
