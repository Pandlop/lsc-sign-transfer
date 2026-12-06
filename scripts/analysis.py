"""Step 7 - is the encoder learning? Representation analysis on LSC-54. (Notebook 06 in original_notebooks/.)

Compares, for every LSC-54 clip, the embedding from: the raw model input (flattened), the same transformer with
random weights, each frozen pretrained encoder, and the fine-tuned demo model.
    1. nearest-prototype accuracy on the 05 folds and k-shot samples (no training for any representation)
    2. separability across signers: same-sign vs different-sign similarity, cross-signer 1-NN, silhouette
    3. t-SNE maps coloured by sign
    4. same meaning across languages: is an LSC sign closer to its ASL / LSE translation than to other signs?

    python scripts/analysis.py            (~15-25 min, CPU is fine)
Writes runs/06_analysis/: 06_prototype_by_representation.csv/.png, 06_separability.csv, 06_tsne.png,
       06_crosslingual.csv, 06_crosslingual_pairs.csv
"""
import argparse
import os
import re
import unicodedata
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

import _common
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import silhouette_score

from slr.config import FEATURES, KS, SEEDS
from slr.data import fold_indices, sample_k_shot
from slr.features import clip_to_input
from slr.models import make_transformer, load_encoder, load_model
from slr.preprocess import load_packed
from slr.training import metrics, prototype_logits, unit

ENCODERS = ("asl_full", "asl_matched", "lse")
CANDIDATES_EN = {  # LSC sign -> possible ASL Citizen glosses (English translations)
    "uno": ["ONE"], "dos": ["TWO"], "tres": ["THREE"], "cuatro": ["FOUR"], "cinco": ["FIVE"], "seis": ["SIX"],
    "siete": ["SEVEN"], "ocho": ["EIGHT"], "nueve": ["NINE"], "dies": ["TEN"],
    "amarillo": ["YELLOW"], "azul": ["BLUE"], "blanco": ["WHITE"], "cafe": ["BROWN"], "gris": ["GRAY", "GREY"],
    "morado": ["PURPLE"], "naranja": ["ORANGE"], "negro": ["BLACK"], "rojo": ["RED"], "rosado": ["PINK"], "verde": ["GREEN"],
    "hola": ["HELLO", "HI"], "chao": ["BYE", "GOODBYE"], "gracias": ["THANKYOU", "THANKS"], "por favor": ["PLEASE"],
    "perdon": ["SORRY", "EXCUSE"], "lo siento": ["SORRY"], "bien": ["GOOD", "FINE"], "mal": ["BAD"], "si": ["YES"],
    "no": ["NO"], "ayudar": ["HELP"], "esperar": ["WAIT"], "excelente": ["EXCELLENT"], "perfecto": ["PERFECT"],
    "bienvenido": ["WELCOME"], "necesitar": ["NEED"], "invitar": ["INVITE"], "sentarse": ["SIT"],
    "tranquilo": ["CALM", "RELAX"], "bano": ["BATHROOM", "TOILET", "RESTROOM"], "apoyar": ["SUPPORT"],
    "presentar": ["INTRODUCE"], "permiso": ["EXCUSE"], "buenos dias": ["MORNING", "GOODMORNING"],
    "buenas noches": ["GOODNIGHT", "NIGHT"], "buenas tardes": ["AFTERNOON", "GOODAFTERNOON"],
}
EXTRA_ES = {"dies": ["DIEZ"], "bano": ["BANO", "ASEO"], "chao": ["ADIOS"], "denada": ["DENADA"]}


def key(s):
    "Gloss -> comparable key: no accents, upper case, no '(variant)' or trailing digits, letters only."
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().upper()
    s = re.sub(r"\(.*?\)", "", s)
    return re.sub(r"[^A-Z]", "", re.sub(r"\d+$", "", s.strip()))


@torch.no_grad()
def embed_with(model, X, off, idx, device, bs=256):
    model.eval().to(device)
    out = []
    for i in range(0, len(idx), bs):
        xb = np.stack([clip_to_input(X[off[j]:off[j + 1]], FEATURES) for j in idx[i:i + bs]])
        out.append(model.embed(torch.from_numpy(xb).to(device)).float().cpu().numpy())
    return unit(np.concatenate(out))


def representations(X, off, n_clips, n_classes, runs, device):
    ALL = np.arange(n_clips)
    reps = {}
    raw = np.stack([clip_to_input(X[off[j]:off[j + 1]], FEATURES).reshape(-1) for j in ALL])
    reps["raw"] = unit((raw - raw.mean(0)) / (raw.std(0) + 1e-6))
    torch.manual_seed(0)
    reps["random"] = embed_with(make_transformer(FEATURES, n_classes), X, off, ALL, device)
    for src in ENCODERS:
        reps[src] = embed_with(load_encoder(f"{runs}/04_pretrain/{src}.pt", 1, device)[0], X, off, ALL, device)
    if os.path.exists(f"{runs}/05_demo_model.pt"):
        reps["finetuned"] = embed_with(load_model(f"{runs}/05_demo_model.pt", device)[0], X, off, ALL, device)
    return reps


def prototype_test(reps, meta, y, C, out):
    ks = [str(k) for k in KS]
    rows = []
    for name in ("raw", "random") + ENCODERS:
        E = reps[name]
        for fold in range(5):
            tr, _, te = fold_indices(meta, "fold", fold)
            for k in KS:
                for seed in ([0] if k == "all" else SEEDS):
                    tr_k = tr if k == "all" else sample_k_shot(tr, y, k, seed=1000 * fold + seed)   # same as 05
                    rows.append({"rep": name, "k": str(k), "fold": fold, "seed": seed,
                                 **metrics(y[te], prototype_logits(E[tr_k], y[tr_k], E[te], C))})
    proto = pd.DataFrame(rows)
    proto.to_csv(f"{out}/06_prototype_by_representation.csv", index=False)
    print(proto.groupby(["rep", "k"]).acc.mean().unstack("k")[ks].round(3).to_string())
    
    fig, ax = plt.subplots(figsize=(6.5, 4))
    style = {"raw": ("k", "--"), "random": ("gray", ":"), "asl_full": ("tab:blue", "-"),
             "asl_matched": ("tab:cyan", "-"), "lse": ("tab:red", "-")}
    for name, (c, ls) in style.items():
        g = proto[proto.rep == name].groupby("k").acc.mean().reindex(ks)
        ax.plot(range(len(ks)), g.values, marker="o", color=c, ls=ls, label=name)
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels(ks)
    ax.set_ylim(0, 1)
    ax.grid(alpha=.3)
    ax.set_xlabel("Colombian examples per sign")
    ax.set_ylabel("accuracy on unseen signers")
    ax.set_title("Prototype classifier, no training: which representation separates LSC signs?")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{out}/06_prototype_by_representation.png", dpi=150)


def separability(reps, meta, y, out):
    signer = meta.signer.astype(str).to_numpy()
    same_sign = y[:, None] == y[None, :]
    diff_signer = signer[:, None] != signer[None, :]
    rows = []
    for name, E in reps.items():
        S = E @ E.T
        S_nn = np.where(diff_signer, S, -np.inf)            # nearest clip from ANOTHER person
        rows.append({"representation": name, "same sign (cos)": S[same_sign & diff_signer].mean(),
                     "different sign (cos)": S[~same_sign & diff_signer].mean(),
                     "cross-signer 1-NN acc": (y[S_nn.argmax(1)] == y).mean(),
                     "silhouette (cosine)": silhouette_score(E, y, metric="cosine")})
    sep = pd.DataFrame(rows).set_index("representation")
    sep.insert(2, "gap", sep["same sign (cos)"] - sep["different sign (cos)"])
    sep = sep.round(3)
    sep.to_csv(f"{out}/06_separability.csv")
    print(sep.to_string())
    return sep


def tsne(reps, meta, y, C, sep, out):
    show = [r for r in ("raw", "random", "asl_full", "finetuned") if r in reps]
    titles = {"raw": "raw input (no learning)", "random": "random transformer (no learning)",
              "asl_full": "frozen ASL encoder (never saw LSC)", "finetuned": "fine-tuned on LSC-54 (seen all clips)"}
    colors = plt.get_cmap("hsv")(np.linspace(0, 1, C, endpoint=False))[np.random.default_rng(0).permutation(C)][y]
    fig, axes = plt.subplots(1, len(show), figsize=(5 * len(show), 5))
    for ax, name in zip(np.atleast_1d(axes), show):
        E = reps[name]
        E50 = PCA(50, random_state=0).fit_transform(E) if E.shape[1] > 50 else E
        Z = TSNE(2, metric="cosine", init="pca", perplexity=min(30, len(E) // 4), random_state=0).fit_transform(E50)
        ax.scatter(Z[:, 0], Z[:, 1], c=colors, s=3)
        for g in ("uno", "dos", "rojo", "azul", "hola", "gracias"):
            if g in set(meta.gloss):
                c = Z[(meta.gloss == g).to_numpy()].mean(0)
                ax.text(c[0], c[1], g, fontsize=8, weight="bold")
        ax.set_title(f"{titles[name]}\nsilhouette {sep.loc[name, 'silhouette (cosine)']:.2f}", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(f"{out}/06_tsne.png", dpi=150)


def find_pairs(lsc_glosses, other_meta, cands):
    by_key = {}
    for g in other_meta.gloss.unique():
        by_key.setdefault(key(g), []).append(g)
    pairs = []
    for lsc, opts in cands.items():
        if lsc not in lsc_glosses:
            continue
        for o in opts:
            if key(o) in by_key:
                pairs.append((lsc, sorted(by_key[key(o)])[0]))
                break
    return pairs


def crosslingual(X, off, meta, packed, runs, device, out, n_perm=10000):
    lsc_glosses = set(meta.gloss)
    cands_es = {g: [key(g)] for g in lsc_glosses}
    cands_es.update(EXTRA_ES)
    results, per_pair = [], []
    for other, cands in (("asl", CANDIDATES_EN), ("lse", cands_es)):
        if not os.path.exists(f"{packed}/{other}.npz"):
            continue
        Xo, offo, mo, _ = load_packed(other, packed)
        pairs = find_pairs(lsc_glosses, mo, cands)
        print(f"LSC <-> {other.upper()} pairs ({len(pairs)}):", pairs)
        if len(pairs) < 3:
            print(f"  too few pairs to test (the vocabularies barely overlap)")
            continue
        for enc_name in ("asl_full", "lse"):
            enc = load_encoder(f"{runs}/04_pretrain/{enc_name}.pt", 1, device)[0]
            E_l = embed_with(enc, X, off, np.arange(len(meta)), device)
            lsc_p = unit(np.stack([E_l[(meta.gloss == a).to_numpy()].mean(0) for a, _ in pairs]))
            oth_p = unit(np.stack([embed_with(enc, Xo, offo, np.flatnonzero((mo.gloss == b).to_numpy())[:60], device).mean(0)
                                   for _, b in pairs]))
            S = lsc_p @ oth_p.T                      # rows: LSC signs, columns: their partners
            m = len(pairs)
            same = np.diag(S).mean()
            rng = np.random.default_rng(0)
            perm = np.array([np.mean(S[np.arange(m), rng.permutation(m)]) for _ in range(n_perm)])
            results.append({"partner language": other, "encoder": enc_name, "pairs": m, "same-meaning sim": same,
                            "other sim": S[~np.eye(m, dtype=bool)].mean(), "top-1 match": (S.argmax(1) == np.arange(m)).mean(),
                            "chance": 1 / m, "permutation p": (np.sum(perm >= same) + 1) / (n_perm + 1)})
            per_pair.append(pd.DataFrame({"partner language": other, "encoder": enc_name, "LSC": [a for a, _ in pairs],
                                          "partner": [b for _, b in pairs], "sim to partner": np.diag(S).round(3),
                                          "rank of partner": (S > np.diag(S)[:, None]).sum(1) + 1}))
    if results:
        cl = pd.DataFrame(results).round(3)
        cl.to_csv(f"{out}/06_crosslingual.csv", index=False)
        pd.concat(per_pair).to_csv(f"{out}/06_crosslingual_pairs.csv", index=False)
        print(cl.to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--packed", default=str(_common.PACKED))
    ap.add_argument("--runs", default=str(_common.RUNS))
    args = ap.parse_args()
    out = f"{args.runs}/06_analysis"
    os.makedirs(out, exist_ok=True)
    device = _common.device()
    X, off, meta, labels = load_packed("lsc54", args.packed)
    y, C = meta.label.to_numpy(), len(labels)
    reps = representations(X, off, len(meta), C, args.runs, device)
    print("\n1. prototype accuracy by representation")
    prototype_test(reps, meta, y, C, out)
    print("\n2. separability across signers")
    sep = separability(reps, meta, y, out)
    print("\n3. t-SNE maps")
    tsne(reps, meta, y, C, sep, out)
    print("\n4. same meaning across languages")
    crosslingual(X, off, meta, args.packed, args.runs, device, out)


if __name__ == "__main__":
    main()
