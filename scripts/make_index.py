"""Step 1 - list the videos of a dataset with their labels: one CSV per dataset.

Output columns: video (path relative to --root), id (output file name without .npy), gloss, participant, split,
plus dataset-specific columns (LSC-54: category, rep; LSC50: rep). scripts/extract.py reads this CSV.

    python scripts/make_index.py asl   --root data/raw/ASL_Citizen --out data/index/asl.csv --max_glosses 1000
    python scripts/make_index.py lsc54 --root data/raw/LSC54       --out data/index/lsc54.csv
    python scripts/make_index.py lsc50 --root data/raw/LSC50       --out data/index/lsc50.csv

Expected layouts (unzipped):
    ASL Citizen  its train.csv / val.csv / test.csv (columns Participant ID, Video file, Gloss) + the videos anywhere below
    LSC-54       .../<signer>/<category>/<sign>/<repetition>.<ext>   e.g. 1/Colores/amarillo/1.avi
    LSC50        files named <class>_<volunteer>_<repetition>.<ext>, anywhere below
SWL-LSE needs no index: scripts/convert_swl_lse.py reads its annotation files directly.
"""

import argparse
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".webm", ".mkv"}


def norm(s):
    "'Baño' -> 'bano', 'Buenos Días' -> 'buenos dias' (labels without accents, lower case)."
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()).strip().lower()


def videos(root):
    return sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in VIDEO_EXTS and not p.name.startswith("."))


def find_col(df, *hints):
    for c in df.columns:
        if any(h in c.lower().replace("_", " ") for h in hints):
            return c
    raise KeyError(f"no column matching {hints} in {list(df.columns)}")


def index_asl(root, max_glosses=None):
    csvs = sorted(p for p in Path(root).rglob("*.csv") if p.stem.lower() in ("train", "val", "test"))
    if not csvs:
        sys.exit(f"no train/val/test CSVs under {root}")
    parts = []
    for p in csvs:
        df = pd.read_csv(p)
        parts.append(pd.DataFrame({"name": df[find_col(df, "video", "file")].map(lambda v: Path(str(v)).name),
                                   "gloss": df[find_col(df, "gloss")].astype(str),
                                   "participant": df[find_col(df, "participant", "signer", "user")].astype(str),
                                   "split": p.stem.lower()}))
    idx = pd.concat(parts, ignore_index=True)

    if max_glosses:   # the glosses with the most videos; ties broken by name (reproducible)
        counts = idx.groupby("gloss").size().reset_index(name="n").sort_values(["n", "gloss"], ascending=[False, True])
        idx = idx[idx.gloss.isin(set(counts.gloss.head(max_glosses)))]
    on_disk = {p.name: p for p in videos(root)}
    idx["video"] = idx["name"].map(lambda n: str(on_disk[n].relative_to(root)) if n in on_disk else None)
    if idx.video.isna().any():
        print(f"WARNING: {idx.video.isna().sum()} listed videos not found on disk (skipped)")
    idx = idx.dropna(subset=["video"])
    idx["id"] = idx["name"].map(lambda n: Path(n).stem)
    return idx.drop(columns="name").drop_duplicates("id")


def index_lsc54(root):
    rows = []
    for p in videos(root):
        signer, category, sign = p.parts[-4], p.parts[-3], p.parts[-2]
        if not signer.isdigit():
            continue
        rows.append({"video": str(p.relative_to(root)), "participant": signer, "category": norm(category),
                     "gloss": norm(sign), "rep": p.stem, "top": p.relative_to(root).parts[0]})
    idx = pd.DataFrame(rows)
    
    # A few recordings exist twice (e.g. number videos also inside the courtesy archive): keep one copy,
    # preferring the one stored under its own category.
    idx["in_own_folder"] = [norm(t)[:3] == c[:3] for t, c in zip(idx.top, idx.category)]
    n0 = len(idx)
    idx = (idx.sort_values(["in_own_folder", "video"], ascending=[False, True])
              .drop_duplicates(["participant", "gloss", "rep"]).sort_values("video").reset_index(drop=True))
    print(f"recordings stored twice: {n0 - len(idx)} (kept one copy)")
    idx["id"] = [f"{c[:3]}_{s}_{re.sub(r'[^a-z0-9]+', '-', g)}_{r}"
                 for c, s, g, r in zip(idx.category, idx.participant, idx.gloss, idx.rep)]
    idx["split"] = ""
    return idx.drop(columns=["top", "in_own_folder"])


def index_lsc50(root):
    rows = []
    for p in videos(root):
        m = re.match(r"^(\d+)_(\d+)_(\d+)$", p.stem)
        if m:
            rows.append({"video": str(p.relative_to(root)), "id": p.stem, "gloss": m.group(1).zfill(4),
                         "participant": m.group(2).zfill(4), "rep": m.group(3).zfill(4), "split": ""})
    return pd.DataFrame(rows).drop_duplicates("id")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=["asl", "lsc54", "lsc50"])
    ap.add_argument("--root", required=True, help="unzipped dataset folder")
    ap.add_argument("--out", required=True, help="CSV to write")
    ap.add_argument("--max_glosses", type=int, help="ASL only: keep the N glosses with the most videos (we used 1000)")
    args = ap.parse_args()
    if args.dataset == "asl":
        idx = index_asl(args.root, args.max_glosses)
    elif args.dataset == "lsc54":
        idx = index_lsc54(args.root)
    else:
        idx = index_lsc50(args.root)
    if idx.empty:
        sys.exit(f"no videos found under {args.root} - check the expected layout in --help")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    idx.to_csv(args.out, index=False)
    print(f"{args.dataset}: {len(idx)} videos | {idx.gloss.nunique()} signs | {idx.participant.nunique()} signers -> {args.out}")


if __name__ == "__main__":
    main()
