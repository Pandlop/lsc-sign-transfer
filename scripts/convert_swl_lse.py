"""Step 2 (SWL-LSE) - its released MediaPipe pickles -> the same .npy format as extract.py.

Each SWL-LSE .pkl is a list of frames; every frame is a dict whose 'holistic_legacy' entry holds the legacy
MediaPipe Holistic output. We keep exactly that (no re-extraction from video).
Needs the extraction environment: unpickling needs mediapipe==0.10.14 installed.
SWL-LSE releases no signer IDs; its train/val/test split is signer-disjoint.

    mpenv/bin/python scripts/convert_swl_lse.py --swl_root data/raw/SWL-LSE --out data/keypoints/lse
"""
import argparse
import os
import pickle
import time
from multiprocessing import Pool
from pathlib import Path

import _common  # noqa: F401
import numpy as np
import pandas as pd

from slr.keypoints import frame_543, hand_fraction, save_atomic
from slr.layout import N_RAW


def convert_one(job):
    src, dst = job
    try:
        with open(src, "rb") as f:            # files from the dataset authors (Zenodo record 13691887)
            frames = pickle.load(f)
        rows = []
        for fr in frames:
            h = fr.get("holistic_legacy") if isinstance(fr, dict) else None
            rows.append(frame_543(h) if h is not None else np.full((N_RAW, 3), np.nan, dtype=np.float32))
        if not rows:
            return dst, 0, 0.0, "no frames"
        arr = np.stack(rows).astype(np.float16)
        save_atomic(arr, dst)
        return dst, len(arr), hand_fraction(arr), ""
    except Exception as e:                      # keep going; report at the end
        return dst, 0, 0.0, f"{type(e).__name__}: {e}"


def load_labels(root):
    ann = root / "ANNOTATIONS"
    lab = pd.concat([pd.read_csv(ann / f"{s}_labels.csv", header=None, names=["sample", "class_id"]).assign(split=s)
                     for s in ("train", "val", "test")], ignore_index=True)
    names = pd.read_csv(root / "videos_ref_annotations.csv")[["CLASS_ID", "LABEL"]].drop_duplicates("CLASS_ID")
    lab = lab.merge(names, left_on="class_id", right_on="CLASS_ID", how="left").drop(columns="CLASS_ID")
    lab["gloss"] = lab["LABEL"].fillna(lab["class_id"].map(lambda c: f"CLASS_{c}"))
    lab["sample"] = lab["sample"].astype(str)
    lab["file"] = lab["sample"] + ".npy"
    lab["participant"] = ""
    return lab.drop(columns="LABEL")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--swl_root", required=True, help="folder with ANNOTATIONS/, MEDIAPIPE/, videos_ref_annotations.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    root, out = Path(args.swl_root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lab = load_labels(root)
    if args.limit:
        lab = lab.head(args.limit)
    done = {p.name for p in out.glob("*.npy")}
    jobs = [(str(root / "MEDIAPIPE" / f"{s}.pkl"), str(out / f"{s}.npy")) for s in lab["sample"] if f"{s}.npy" not in done]
    print(f"{len(lab)} samples | already converted {len(lab) - len(jobs)} | to do {len(jobs)} | workers {args.workers}")
    stats_path = out / "_stats.csv"
    new = not stats_path.exists()
    t0, n, errors = time.time(), 0, []
    with open(stats_path, "a") as st, Pool(args.workers) as pool:
        if new:
            st.write("file,n_frames,hand_frac\n")
        for dst, nf, hf, err in pool.imap_unordered(convert_one, jobs, chunksize=8):
            n += 1
            if err:
                errors.append((Path(dst).name, err))
            else:
                st.write(f"{Path(dst).name},{nf},{hf:.3f}\n")
            if n % 500 == 0 or n == len(jobs):
                st.flush()
                print(f"  {n}/{len(jobs)}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
    stats = pd.read_csv(stats_path).drop_duplicates("file", keep="last")
    idx = lab[["file", "gloss", "class_id", "participant", "split"]].merge(stats, on="file", how="inner")
    idx.to_csv(out / "index.csv", index=False)
    print(f"index.csv rows: {len(idx)} | errors: {len(errors)}")
    for e in errors[:10]:
        print("  ", e)


if __name__ == "__main__":
    main()
