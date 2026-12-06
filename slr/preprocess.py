"""Raw clips (frames, 543, 3) - to packed clips (frames, 81, 3), trimmed and normalised.

Normalisation uses body measurements, so the camera's aspect ratio and the signer's size and position cancel out:
    x: (x - shoulder_mid_x) / shoulder_width
    y: (y - shoulder_mid_y) / (2 * nose_to_shoulder_height)
    z: z / shoulder_width
A packed dataset is <name>.npz (X: all frames stacked, offsets: where each clip starts) + <name>_meta.csv (one row per clip) + <name>_labels.csv (label -> gloss).
"""
import json

import numpy as np
import pandas as pd

from .layout import (SELECT, PARTS, POSE_IDS, LIPS_IDS, BROW_IDS, P_NOSE, P_LSH, P_RSH, P_LWRIST, P_RWRIST)

MIN_HAND_FRAMES = 5      # clips with fewer frames showing a hand are dropped
TRIM_MARGIN = 2          # frames kept before the first / after the last hand frame

def hand_present(sel):
    "Per frame: is at least one hand detected? sel: (T, 81, 3)."
    return ~np.isnan(sel[:, P_LWRIST, 0]) | ~np.isnan(sel[:, P_RWRIST, 0])


def trim(sel, margin=TRIM_MARGIN):
    "Find first and last frame with a hand, keep those +-2 frames. Returns (clip, n_hand_frames)."""
    h = hand_present(sel)
    if not h.any():
        return sel[:0], 0
    idx = np.flatnonzero(h)
    a, b = max(idx[0] - margin, 0), min(idx[-1] + margin + 1, len(sel))
    return sel[a:b], int(h.sum())


def normalise(sel):
    "Centre on the shoulders, scale x by shoulder width and y by nose-to-shoulder height (per clip, median)."
    with np.errstate(all="ignore"):
        lsh, rsh, nose = sel[:, P_LSH, :2], sel[:, P_RSH, :2], sel[:, P_NOSE, :2]
        mid = (lsh + rsh) / 2
        cx, cy = np.nanmedian(mid[:, 0]), np.nanmedian(mid[:, 1])
        sw = np.nanmedian(np.abs(lsh[:, 0] - rsh[:, 0]))
        nh = np.nanmedian(np.abs(mid[:, 1] - nose[:, 1]))
        
    if not np.isfinite([cx, cy, sw]).all() or sw < 1e-3: # no usable shoulders
        return None                                    
    if not np.isfinite(nh) or nh < 1e-3: # fallback: typical body proportion
        nh = sw / 2                                     

    out = sel.copy()
    out[..., 0] = (sel[..., 0] - cx) / sw
    out[..., 1] = (sel[..., 1] - cy) / (2 * nh)
    out[..., 2] = sel[..., 2] / sw
    return out


def process_clip(arr543, min_hand_frames=MIN_HAND_FRAMES, margin=TRIM_MARGIN):
    "(T,543,3) to ((T',81,3) float16, info) or (None, reason). The demo calls exactly this on webcam clips."
    a = np.asarray(arr543, dtype=np.float32)
    if a.ndim != 3 or a.shape[1] != 543:
        return None, f"bad shape {a.shape}"
    sel = a[:, SELECT, :3]
    n_raw = len(sel)
    sel, n_hand = trim(sel, margin)
    if n_hand < min_hand_frames:
        return None, "too few hand frames"
    out = normalise(sel)
    if out is None:
        return None, "no shoulders"
    out = np.clip(out, -20, 20) # against rare detections
    return out.astype(np.float16), {"n_raw": n_raw, "n_frames": len(out), "hand_frames": n_hand}


def pack(meta, path_of, min_hand_frames=MIN_HAND_FRAMES, desc=""):
    """Load every clip in meta (needs a 'file' column), process it, and stack.
    Returns X (sumT,81,3) float16, offsets (N+1,), kept meta with n_raw/n_frames/hand_frames, drop counts."""
    clips, rows, drops = [], [], {}
    for i, r in enumerate(meta.itertuples(index=False)):
        try:
            arr = np.load(path_of(r.file))
        except Exception as e:
            key = f"load error ({type(e).__name__})"
            drops[key] = drops.get(key, 0) + 1
            continue
        clip, info = process_clip(arr, min_hand_frames)
        if clip is None:
            drops[info] = drops.get(info, 0) + 1
            continue
        clips.append(clip)
        rows.append({**r._asdict(), **info})
        if (i + 1) % 5000 == 0:
            print(f"  {desc} {i + 1}/{len(meta)}", flush=True)
    kept = pd.DataFrame(rows).reset_index(drop=True)
    offsets = np.concatenate([[0], np.cumsum([len(c) for c in clips])]).astype(np.int64)
    X = np.concatenate(clips) if clips else np.zeros((0, len(SELECT), 3), np.float16)
    kept["start"], kept["end"] = offsets[:-1], offsets[1:]
    return X, offsets, kept, drops


def add_labels(meta):
    "Integer label per gloss (sorted), written into meta; returns the label table."
    glosses = sorted(meta.gloss.unique())
    lut = {g: i for i, g in enumerate(glosses)}
    meta["label"] = meta.gloss.map(lut).astype(int)
    return pd.DataFrame({"label": range(len(glosses)), "gloss": glosses})


def save_packed(out_dir, name, X, offsets, meta, labels):
    np.savez(f"{out_dir}/{name}.npz", X=X, offsets=offsets)
    meta.to_csv(f"{out_dir}/{name}_meta.csv", index=False)
    labels.to_csv(f"{out_dir}/{name}_labels.csv", index=False)


def load_packed(name, packed_dir):
    "-> X (sumT, 81, 3) float16, offsets (N+1,), meta, labels. Clip i is X[offsets[i]:offsets[i+1]]."
    d = np.load(f"{packed_dir}/{name}.npz")
    meta = pd.read_csv(f"{packed_dir}/{name}_meta.csv", dtype={"signer": str, "gloss": str})
    labels = pd.read_csv(f"{packed_dir}/{name}_labels.csv", dtype={"gloss": str})
    return d["X"], d["offsets"], meta, labels


def points_json():
    return json.dumps({"select_543": SELECT, "parts": PARTS, "pose_ids": POSE_IDS, "lips_ids": LIPS_IDS,
                       "brow_ids": BROW_IDS, "layout_543": "face 0-467 | left hand 468-488 | pose 489-521 | right hand 522-542",
                       "normalisation": "x:(x-shmid_x)/shoulder_w  y:(y-shmid_y)/(2*nose_to_shoulder_h)  z:z/shoulder_w"},
                      indent=1)
