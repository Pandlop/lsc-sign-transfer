"""Step 2 - MediaPipe Holistic over every video of an index CSV: one .npy per video.

Each .npy is (frames, 543, 3) float16, NaN where a part was not detected (layout in slr/layout.py).
Resumable: videos that already have an .npy are skipped, so it can be stopped and restarted with the same command.
Writes <out>/index.csv: file, gloss, participant, split, (extra index columns), n_frames, hand_frac.

Needs the extraction environment (Python 3.11, requirements-mediapipe.txt). MediaPipe runs on the CPU:
more --workers = faster, a GPU does not help.

    mpenv/bin/python scripts/extract.py --index data/index/lsc54.csv --root data/raw/LSC54 --out data/keypoints/lsc54
    ... --limit 40                 timing test on the first 40 videos
    ... --shard 0/2  /  --shard 1/2  split the work between two machines (same --out folder, e.g. synced)
"""
import argparse
import os
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")      # silence MediaPipe's per-frame log lines
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import _common  # noqa: E402,F401  (repository root on the import path)
import pandas as pd  # noqa: E402

from slr.keypoints import make_holistic, video_to_array, hand_fraction, save_atomic  # noqa: E402

_holistic = None


def _init_worker():
    global _holistic
    _holistic = make_holistic()        # one tracker per worker, reused across its videos (as in live use)


def extract_one(job):
    src, dst = job
    arr = video_to_array(src, _holistic)
    if arr is None:
        return dst, 0, 0.0, "no frames read"
    save_atomic(arr, dst)
    return dst, len(arr), hand_fraction(arr), ""


def write_index(idx, out, name):
    done = {p.name for p in out.glob("*.npy")}
    meta = idx[idx.file.isin(done)].drop(columns=["video", "id"], errors="ignore")
    stat_files = sorted(out.glob("_stats*.csv"))        # one per shard: two machines never write the same file
    if stat_files:
        stats = pd.concat([pd.read_csv(f) for f in stat_files]).drop_duplicates("file", keep="last")
        meta = meta.merge(stats, on="file", how="left")
    meta.to_csv(out / name, index=False)
    return len(meta)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", required=True, help="CSV from make_index.py")
    ap.add_argument("--root", required=True, help="folder the index's video paths are relative to")
    ap.add_argument("--out", required=True, help="folder for the .npy files")
    ap.add_argument("--limit", type=int, help="only the first N videos (timing test)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    ap.add_argument("--shard", default="0/1", help="i/N: only every N-th video starting at i")
    args = ap.parse_args()
    shard_i, shard_n = (int(x) for x in args.shard.split("/"))
    out, root = Path(args.out), Path(args.root)
    out.mkdir(parents=True, exist_ok=True)

    idx = pd.read_csv(args.index, dtype=str).fillna("")
    idx["file"] = idx["id"] + ".npy"
    idx = idx.sample(frac=1.0, random_state=0).reset_index(drop=True)   # even progress across signs
    if args.limit:
        idx = idx.head(args.limit)
    name = "index.csv" if shard_n == 1 else f"index_{shard_i}of{shard_n}.csv"
    done = {p.name for p in out.glob("*.npy")}                          # one listing: fast even on Google Drive
    jobs = [(str(root / r.video), str(out / r.file)) for i, r in enumerate(idx.itertuples())
            if i % shard_n == shard_i and r.file not in done]
    print(f"{len(idx)} videos | shard {args.shard} | to do {len(jobs)} | workers {args.workers}")
    if jobs:
        stats_path = out / f"_stats_{shard_i}of{shard_n}.csv"
        new = not stats_path.exists()
        t0, n = time.time(), 0
        with open(stats_path, "a") as st, Pool(args.workers, initializer=_init_worker) as pool:
            if new:
                st.write("file,n_frames,hand_frac\n")
            for dst, nf, hf, err in pool.imap_unordered(extract_one, jobs, chunksize=2):
                n += 1
                if err:
                    print(f"  skip {Path(dst).name}: {err}")
                else:
                    st.write(f"{Path(dst).name},{nf},{hf:.3f}\n")
                if n % 20 == 0 or n == len(jobs):
                    st.flush()
                    rate = n / (time.time() - t0) * 3600
                    print(f"  {n}/{len(jobs)} | {rate:.0f} videos/hour | ETA {(len(jobs) - n) / rate:.1f} h", flush=True)
                if n % 200 == 0:
                    write_index(idx, out, name)
    print(f"{name}: {write_index(idx, out, name)} rows")


if __name__ == "__main__":
    main()
