import argparse
import os

import _common
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from slr.config import FEATURES_V1
from slr.data import ClipDataset, fold_indices
from slr.features import stat_features, feature_dim
from slr.models import BiLSTM
from slr.preprocess import load_packed
from slr.training import metrics, predict, train

BASELINE = dict(epochs=80, patience=15) # BiLSTM on raw coordinates
LOGREG = dict(max_iter=3000, C=0.5)

def run(name, splits, packed, runs, device, models=("majority", "logreg", "bilstm"), n_folds=5):
    X, off, meta, labels = load_packed(name, packed)
    y = meta.label.to_numpy()
    C = len(labels)
    print(f"{name}: {len(meta)} clips, {C} signs, {meta.signer.nunique()} signers")

    S = stat_features(X, off, np.arange(len(meta)), FEATURES_V1) if "logreg" in models else None
    res_path = f"{runs}/03_baselines_{name}.csv"
    rows = pd.read_csv(res_path).to_dict("records") if os.path.exists(res_path) else []
    done = {(r["split"], r["fold"], r["model"]) for r in rows}

    def add(split, k, model, m, n_tr, n_te):
        rows.append({"dataset": name, "split": split, "fold": k, "model": model, **m, "n_train": n_tr, "n_test": n_te})
        pd.DataFrame(rows).to_csv(res_path, index=False)
        print(f"  {split:6s} fold {k} {model:8s} acc {m['acc']:.3f}  macro-F1 {m['macro_f1']:.3f}  top5 {m['top5']:.3f}")

    for split, col in splits:
        for k in range(n_folds):
            tr, va, te = fold_indices(meta, col, k, n_folds)
            if "majority" in models and (split, k, "majority") not in done:
                logits = np.full((len(te), C), -1.0)
                logits[:, np.bincount(y[tr], minlength=C).argmax()] = 1.0
                add(split, k, "majority", metrics(y[te], logits), len(tr), len(te))
            if "logreg" in models and (split, k, "logreg") not in done:
                sc = StandardScaler().fit(S[tr])
                clf = LogisticRegression(**LOGREG).fit(sc.transform(S[tr]), y[tr])
                logits = np.full((len(te), C), -1e9)
                logits[:, clf.classes_] = clf.predict_log_proba(sc.transform(S[te]))
                add(split, k, "logreg", metrics(y[te], logits), len(tr), len(te))
            if "bilstm" in models and (split, k, "bilstm") not in done:
                ds = lambda idx, tr_: ClipDataset(X, off, idx, y[idx], FEATURES_V1, train=tr_, seed=k)
                model = BiLSTM(feature_dim(FEATURES_V1), C)
                model, _ = train(model, ds(tr, True), ds(va, False), device, epochs=BASELINE["epochs"],
                                 patience=BASELINE["patience"], seed=k, verbose=False)
                logits = predict(model, ds(te, False), device)
                np.savez(f"{runs}/03_preds/{name}_bilstm_{split}_fold{k}.npz", idx=te, y=y[te], logits=logits)
                add(split, k, "bilstm", metrics(y[te], logits), len(tr), len(te))
    return pd.DataFrame(rows)


def split_gap(res, runs):
    m = res.groupby(["model", "split"])[["acc", "macro_f1"]].mean().unstack("split")
    gap = pd.DataFrame({"acc signer": m[("acc", "signer")], "acc random": m[("acc", "random")],
                        "gap (points)": 100 * (m[("acc", "random")] - m[("acc", "signer")]),
                        "F1 signer": m[("macro_f1", "signer")], "F1 random": m[("macro_f1", "random")]}).round(3)
    gap = gap.loc[[o for o in ["majority", "logreg", "bilstm"] if o in gap.index]]
    gap.to_csv(f"{runs}/03_split_gap_lsc54.csv")
    print(gap.to_string())
    fig, ax = plt.subplots(figsize=(6, 3.2))
    order = list(gap.index)
    for j, (split, c) in enumerate([("signer", "tab:blue"), ("random", "tab:gray")]):
        g = res[res.split == split].groupby("model").acc
        ax.bar(np.arange(len(order)) + (j - 0.5) * 0.38, g.mean()[order], 0.38, yerr=g.std()[order], color=c,
               label=split, capsize=3)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order)
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1)
    ax.set_title("LSC-54: unseen signers vs random split")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{runs}/03_split_gap_lsc54.png", dpi=150)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["lsc54", "lsc50"], default="lsc54")
    ap.add_argument("--packed", default=str(_common.PACKED))
    ap.add_argument("--runs", default=str(_common.RUNS))
    args = ap.parse_args()
    os.makedirs(f"{args.runs}/03_preds", exist_ok=True)
    splits = [("signer", "fold"), ("random", "rfold")] if args.dataset == "lsc54" else [("signer", "fold")]
    res = run(args.dataset, splits, args.packed, args.runs, _common.device())
    if args.dataset == "lsc54":
        split_gap(res, args.runs)


if __name__ == "__main__":
    main()
