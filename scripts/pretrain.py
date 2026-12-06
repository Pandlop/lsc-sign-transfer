"""Step 5 - (a) from-scratch models on LSC-54 with the improved inputs (handedness fix + finger features),
including the ablation; (b) pretraining one encoder per source language. (Notebook 04 in original_notebooks/.)

    python scripts/pretrain.py --scratch      # transformer, BiLSTM, BiLSTM without finger features
    python scripts/pretrain.py --pretrain     # lse, asl_matched, asl_full encoders
Writes runs/04_scratch_lsc54.csv, runs/04_scratch_summary.csv, runs/04_preds/,
       runs/04_pretrain/<source>.pt (encoder without its head), runs/04_pretrain_summary.csv. Resumable.
"""
import argparse
import os
import time

import _common
import numpy as np
import pandas as pd
import torch

from slr.config import FEATURES
from slr.data import ClipDataset, fold_indices
from slr.features import feature_dim
from slr.models import BiLSTM, make_transformer, save_encoder, count_params
from slr.preprocess import load_packed
from slr.training import metrics, predict, train

SCRATCH_RUNS = [  # (name, model, features)
    ("transformer", "transformer", FEATURES),
    ("bilstm", "bilstm", FEATURES),
    ("bilstm_canon_only", "bilstm", dict(FEATURES, hand_feats=False)),
]
SCRATCH = dict(epochs=150, patience=30, lr=5e-4, bs=64)    # BiLSTM uses lr 1e-3
PRE_EPOCHS = {"asl_full": 40, "asl_matched": 80, "lse": 80}   # matched and LSE: same clips x epochs = same steps
PRE = dict(lr=5e-4, bs=64)

def run_scratch(packed, runs, device, folds=range(5)):
    X, off, meta, labels = load_packed("lsc54", packed)
    y, C = meta.label.to_numpy(), len(labels)
    res_path = f"{runs}/04_scratch_lsc54.csv"
    rows = pd.read_csv(res_path).to_dict("records") if os.path.exists(res_path) else []
    done = {(r["model"], r["fold"]) for r in rows}
    for name, kind, feats in SCRATCH_RUNS:
        for k in folds:
            if (name, k) in done:
                continue
            tr, va, te = fold_indices(meta, "fold", k)
            ds = lambda idx, tr_: ClipDataset(X, off, idx, y[idx], feats, train=tr_, seed=k)
            model = make_transformer(feats, C) if kind == "transformer" else BiLSTM(feature_dim(feats), C)
            t0 = time.time()
            model, hist = train(model, ds(tr, True), ds(va, False), device, epochs=SCRATCH["epochs"],
                                patience=SCRATCH["patience"], lr=SCRATCH["lr"] if kind == "transformer" else 1e-3,
                                bs=SCRATCH["bs"], seed=k, verbose=False)
            logits = predict(model, ds(te, False), device)
            np.savez(f"{runs}/04_preds/lsc54_{name}_fold{k}.npz", idx=te, y=y[te], logits=logits)
            m = metrics(y[te], logits)
            rows.append({"model": name, "fold": k, **m, "epochs": len(hist), "minutes": (time.time() - t0) / 60})
            pd.DataFrame(rows).to_csv(res_path, index=False)
            print(f"{name:18s} fold {k}  acc {m['acc']:.3f}  macro-F1 {m['macro_f1']:.3f}  ({len(hist)} epochs)")
    res = pd.DataFrame(rows)

    # ablation table: 03 BiLSTM (raw inputs) -> + handedness fix -> + finger features; and the transformer
    parts = [res[["model", "fold", "acc", "macro_f1", "top5"]]]
    r03_path = f"{runs}/03_baselines_lsc54.csv"
    if os.path.exists(r03_path):
        r03 = pd.read_csv(r03_path)
        parts.insert(0, r03[(r03.split == "signer") & (r03.model == "bilstm")].assign(model="bilstm_raw")[
            ["model", "fold", "acc", "macro_f1", "top5"]])
    allr = pd.concat(parts)
    names = {"bilstm_raw": "BiLSTM, raw inputs", "bilstm_canon_only": "BiLSTM + handedness fix",
             "bilstm": "BiLSTM + handedness + fingers", "transformer": "Transformer + handedness + fingers"}
    s = allr.groupby("model")[["acc", "macro_f1", "top5"]].agg(["mean", "std"]).reindex([n for n in names if n in set(allr.model)])
    tab = pd.DataFrame({c: s[(c, "mean")].map("{:.3f}".format) + " ± " + s[(c, "std")].map("{:.3f}".format)
                        for c in ("acc", "macro_f1", "top5")})
    tab.index = tab.index.map(names)
    tab.to_csv(f"{runs}/04_scratch_summary.csv")
    print(tab.to_string())


def source_split(src, data):
    "Training / test clips of a pretraining source, labels re-indexed to the signs trained on."
    if src.startswith("asl"):
        X, off, meta, _ = data["asl"]
        if src == "asl_full":
            tr = np.flatnonzero(meta.split.isin(["train", "val"]).to_numpy())
            te = np.flatnonzero((meta.split == "test").to_numpy())
        else:
            tr = np.flatnonzero(meta.matched.to_numpy())
            te = np.flatnonzero(((meta.split == "test") & meta.matched_gloss).to_numpy())
    else:
        X, off, meta, _ = data["lse"]
        tr = np.flatnonzero((meta.split == "train").to_numpy())
        te = np.flatnonzero((meta.split == "test").to_numpy())
    glosses = sorted(meta.gloss.iloc[tr].unique())
    lut = {g: i for i, g in enumerate(glosses)}
    te = te[meta.gloss.iloc[te].isin(lut).to_numpy()]
    y = meta.gloss.map(lut).fillna(-1).astype(int).to_numpy()
    return X, off, tr, te, y, glosses


def run_pretrain(packed, runs, device, sources=("lse", "asl_matched", "asl_full"), epochs=None):
    pre_dir = f"{runs}/04_pretrain"
    os.makedirs(pre_dir, exist_ok=True)
    data = {n: load_packed(n, packed) for n in ("asl", "lse")}
    rows = []
    for src in sources:
        path = f"{pre_dir}/{src}.pt"
        if os.path.exists(path):
            ck = torch.load(path, map_location="cpu", weights_only=False)
            rows.append({"source": src, **ck["test_metrics"], "train_clips": ck["train_clips"],
                         "signs": len(ck["glosses"]), "epochs": ck["epochs"], "minutes": ck["minutes"]})
            print(f"{src}: already saved")
            continue
        X, off, tr, te, y, glosses = source_split(src, data)
        n_ep = epochs or PRE_EPOCHS[src]
        print(f"{src}: {len(tr)} training clips, {len(glosses)} signs, {len(te)} test clips, {n_ep} epochs")
        model = make_transformer(FEATURES, len(glosses))
        t0 = time.time()
        model, hist = train(model, ClipDataset(X, off, tr, y[tr], FEATURES, train=True, seed=0), None, device,
                            epochs=n_ep, lr=PRE["lr"], bs=PRE["bs"], seed=0, verbose=True)
        m = metrics(y[te], predict(model, ClipDataset(X, off, te, y[te], FEATURES), device))
        minutes = (time.time() - t0) / 60
        save_encoder(path, model, FEATURES, source=src, glosses=glosses, test_metrics=m, train_clips=len(tr),
                     epochs=n_ep, minutes=minutes, history=hist.to_dict("list"))
        rows.append({"source": src, **m, "train_clips": len(tr), "signs": len(glosses), "epochs": n_ep, "minutes": minutes})
        print(f"  -> test acc {m['acc']:.3f}  macro-F1 {m['macro_f1']:.3f}  ({minutes:.1f} min)  saved {path}")
    pre = pd.DataFrame(rows).set_index("source")
    pre.to_csv(f"{runs}/04_pretrain_summary.csv")
    print(pre.round(3).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scratch", action="store_true")
    ap.add_argument("--pretrain", action="store_true")
    ap.add_argument("--epochs", type=int, help="override the pretraining epochs for every source (quick tests)")
    ap.add_argument("--packed", default=str(_common.PACKED))
    ap.add_argument("--runs", default=str(_common.RUNS))
    args = ap.parse_args()
    if not (args.scratch or args.pretrain):
        ap.error("choose --scratch and/or --pretrain")
    os.makedirs(f"{args.runs}/04_preds", exist_ok=True)
    device = _common.device()
    print("device:", device, "| FEATURES:", FEATURES, "| parameters:", f"{count_params(make_transformer(FEATURES, 54)):,}")
    if args.scratch:
        run_scratch(args.packed, args.runs, device)
    if args.pretrain:
        run_pretrain(args.packed, args.runs, device, epochs=args.epochs)


if __name__ == "__main__":
    main()
