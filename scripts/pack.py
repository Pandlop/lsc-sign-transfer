"""Step 3 - keypoint .npy files -> one packed dataset per language, with splits.

For each dataset: keep 81 points, trim to the frames with hands, normalise to the body (slr/preprocess.py), stack
all clips into <name>.npz + <name>_meta.csv + <name>_labels.csv, and add the splits:
    lse    official signer-disjoint train/val/test (packed first: its training size sets the size-matched ASL)
    asl    official split; pretraining uses train+val. `matched` = a random sample of whole signs with exactly as
           many clips as SWL-LSE's training set (the size-matched control)
    lsc54  `fold` = 5 signer-disjoint folds (StratifiedGroupKFold), `rfold` = 5 random folds (to measure inflation)
    lsc50  `fold` = one fold per volunteer (leave-one-volunteer-out)
Also writes data_card.csv (the dataset table for the report) and points.json.

    python scripts/pack.py --keypoints data/keypoints --out data/packed
    python scripts/pack.py --only lsc54 --keypoints data/keypoints --out data/packed
"""
import argparse
import json
from pathlib import Path

import _common
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from slr.config import SEED, MIN_HAND_FRAMES
from slr.preprocess import pack, add_labels, save_packed, points_json

ORDER = ["lse", "asl", "lsc54", "lsc50"]
TITLES = {"asl": "ASL Citizen (1,000-sign subset)", "lse": "SWL-LSE", "lsc54": "LSC-54", "lsc50": "LSC50"}
LANG = {"asl": "ASL", "lse": "LSE", "lsc54": "LSC", "lsc50": "LSC"}


def read_index(kp_dir):
    t = pd.read_csv(Path(kp_dir) / "index.csv", dtype=str).fillna("")
    return t.rename(columns={"participant": "signer"})


def matched_subset(asl, n_match, seed=SEED):
    "Random signs until their train+val clips reach n_match, then exactly n_match clips from them."
    rng = np.random.default_rng(seed)
    pool = asl[asl.split.isin(["train", "val"])]
    per_gloss = pool.groupby("gloss").size()
    order = rng.permutation(per_gloss.index.to_numpy())
    cum = per_gloss.loc[order].cumsum()
    chosen = set(order[: int(np.searchsorted(cum.to_numpy(), n_match) + 1)])
    cand = pool[pool.gloss.isin(chosen)]
    take = rng.choice(cand.index.to_numpy(), size=min(n_match, len(cand)), replace=False)
    return asl.index.isin(take), asl.gloss.isin(chosen)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keypoints", default=str(_common.DATA / "keypoints"), help="folder with asl/ lse/ lsc54/ lsc50/")
    ap.add_argument("--out", default=str(_common.PACKED))
    ap.add_argument("--only", nargs="*", choices=ORDER, help="pack only these datasets")
    ap.add_argument("--n_match", type=int, help="size of the matched ASL sample (default: SWL-LSE's training clips)")
    ap.add_argument("--lsc50_names", help="optional CSV with columns cls,name (LSC50 sign names)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = [d for d in ORDER if (not args.only or d in args.only) and (Path(args.keypoints) / d / "index.csv").exists()]
    print("packing:", todo)
    card, n_match = [], args.n_match

    for name in todo:
        kp = Path(args.keypoints) / name
        t = read_index(kp)
        X, off, meta, drops = pack(t, lambda f: str(kp / f), MIN_HAND_FRAMES, desc=name)
        labels = add_labels(meta)
        if name == "lse":
            meta["signer"] = ""                       # not released
            n_match = n_match or int((meta.split == "train").sum())
            print(f"SWL-LSE training clips -> size-matched ASL target: {n_match}")
        elif name == "asl":
            if not n_match:
                raise SystemExit("pack lse first, or pass --n_match")
            meta["matched"], meta["matched_gloss"] = matched_subset(meta, n_match)
            print(f"size-matched ASL: {meta.matched.sum()} clips, {meta[meta.matched].gloss.nunique()} signs")
        elif name == "lsc54":
            labels = labels.merge(meta.drop_duplicates("gloss")[["gloss", "category"]], on="gloss")
            meta["fold"] = -1
            for k, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
                                        .split(meta, meta.label, groups=meta.signer)):
                meta.loc[te, "fold"] = k
            meta["rfold"] = -1
            for k, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(meta, meta.label)):
                meta.loc[te, "rfold"] = k
            assert meta.groupby("signer").fold.nunique().max() == 1, "a signer is in two folds"
        elif name == "lsc50":
            if args.lsc50_names:
                nm = pd.read_csv(args.lsc50_names, dtype={"cls": str})
                nm["cls"] = nm["cls"].str.zfill(4)
                meta = meta.merge(nm[["cls", "name"]], left_on="gloss", right_on="cls", how="left").drop(columns="cls")
                labels = labels.merge(meta.drop_duplicates("gloss")[["gloss", "name"]], on="gloss", how="left")
            vols = sorted(meta.signer.unique())
            meta["fold"] = meta.signer.map({v: i for i, v in enumerate(vols)})
        save_packed(out, name, X, off, meta, labels)
        print(f"{name}: {len(meta)} clips, {len(labels)} signs, X {X.shape} | dropped {drops}")
        card.append({"dataset": TITLES[name], "language": LANG[name], "signs": meta.gloss.nunique(), "clips": len(meta),
                     "signers": meta.signer.nunique() if (meta.signer.astype(str) != "").any() else "not released",
                     "frames (median)": int(meta.n_frames.median()),
                     "hand coverage": round(float((meta.hand_frames / meta.n_frames).mean()), 2),
                     "dropped": sum(drops.values()), "drop reasons": json.dumps(drops)})

    if card:
        old = pd.read_csv(out / "data_card.csv") if (out / "data_card.csv").exists() else pd.DataFrame()
        new = pd.DataFrame(card)
        if not old.empty:
            new = pd.concat([old[~old.dataset.isin(new.dataset)], new])
        new.to_csv(out / "data_card.csv", index=False)
        print(new.to_string(index=False))
    (out / "points.json").write_text(points_json())


if __name__ == "__main__":
    main()
