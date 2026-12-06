"""Packed clip (frames, 81, 3) to model input (T, 371).
Per frame: the 81 points (x, y, z; NaN -> 0) + both hands again relative to their wrist and scaled by the hand's
size (finger shape at full resolution) + two flags saying whether each hand was detected:
    81*3 + 42*3 + 2 = 371 numbers, for T = 32 frames (linear resampling in time).
Before that, the handedness fix mirrors a clip whose LEFT hand moves more, so the dominant hand is always on the
same side (fixes mirrored front-camera videos and left-handed signers).

Path:
(n, 81, 3) packed clip
- canonicalise        (n, 81, 3)   dominant hand on the right
- augment (train)     (n', 81, 3)  crop, stretch, rotate, drop a hand
- resample            (32, 81, 3)
- to_features         (32, 371)    coords + finger shape + 2 flags
- model
"""
import math
import numpy as np
from .layout import N_POINTS, LH, RH, MIRROR


def mirror(clip): # (n,81,3)
    "Left-right mirror image of a normalised clip (x is centred on the shoulders, so x -> -x)."
    out = clip[:, MIRROR].copy()
    out[..., 0] = -out[..., 0]
    return out


def hand_motion(clip, h): #LH or RH
    "How much a hand moves: summed std over time of its points' x and y (0 if seen in < 2 frames)."
    ok = np.isfinite(clip[:, h[0], 0])
    if ok.sum() < 2:
        return 0.0
    return float(np.nansum(np.nanstd(clip[ok, h[0]:h[1], :2], axis=0))) #(frames_ok, 21, 2) -> (21, 2) -> sum


def canonicalise(clip):
    "Mirror the clip if its left hand moves more than its right (dominant hand -> right)."
    return mirror(clip) if hand_motion(clip, LH) > hand_motion(clip, RH) else clip


def hand_centred(clip, dims=3):
    "Each hand relative to its wrist, divided by the wrist-to-middle-knuckle length (per frame)."
    out = []
    for h in (LH, RH):
        pts = clip[:, h[0]:h[1], :dims] #(n,21,3)
        wrist = pts[:, :1]
        size = np.linalg.norm(pts[:, 9, :2] - pts[:, 0, :2], axis=-1)[:, None, None]
        with np.errstate(all="ignore"):
            rel = (pts - wrist) / np.where(size > 1e-4, size, np.nan)
        out.append(rel)
    return np.concatenate(out, axis=1) # (T, 42, dims)


def resample(clip, T):
    "(n, P, D) -> (T, P, D) by linear interpolation in time (NaN stays NaN where a neighbour is NaN)."
    n = len(clip)
    if n == 1:
        return np.repeat(clip, T, axis=0)
    pos = np.linspace(0, n - 1, T)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, n - 1)
    w = (pos - lo)[:, None, None]
    return clip[lo] * (1 - w) + clip[hi] * w


def to_features(clip, dims=3, hand_feats=False):
    "(T, 81, 3) with NaN -> (T, F): coordinates (NaN->0) [+ hand-centred hands] + left/right hand present flags."
    c = clip[..., :dims]
    lh = ~np.isnan(c[:, LH[0], 0])
    rh = ~np.isnan(c[:, RH[0], 0])
    parts = [np.nan_to_num(c, nan=0.0).reshape(len(c), -1)]
    if hand_feats:
        hc = np.clip(np.nan_to_num(hand_centred(clip, dims), nan=0.0), -5, 5)
        parts.append(hc.reshape(len(c), -1))
    parts += [lh[:, None], rh[:, None]]
    return np.concatenate(parts, axis=1).astype(np.float32)


def feature_dim(features):
    return N_POINTS * features["dims"] + (42 * features["dims"] if features["hand_feats"] else 0) + 2


def augment(clip, rng):
    "Training-only augmentation on an un-resampled clip (n, 81, 3)."
    n = len(clip)
    # time: random crop keeping 80-100% of the clip (also changes speed after resampling)
    keep = max(2, int(round(n * rng.uniform(0.8, 1.0))))
    start = rng.integers(0, n - keep + 1)
    c = clip[start:start + keep].copy()

    # space: random scale per axis (also covers camera aspect), rotation, shift
    sx, sy = rng.uniform(0.85, 1.15, size=2)
    a = np.deg2rad(rng.uniform(-12, 12))
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], dtype=np.float32)
    xy = c[..., :2] * np.array([sx, sy], dtype=np.float32)
    c[..., :2] = xy @ R.T + rng.uniform(-0.08, 0.08, size=2).astype(np.float32)
    c[..., 2] *= (sx + sy) / 2

    # occasionally hide one hand for a short stretch (detector dropouts)
    if rng.random() < 0.2 and len(c) > 4:
        h = LH if rng.random() < 0.5 else RH
        s = rng.integers(0, len(c) - 2)
        c[s:s + rng.integers(1, max(2, len(c) // 4)), h[0]:h[1]] = np.nan
    return c


def clip_to_input(clip, features, rng=None):
    "Packed clip (n, 81, 3) -> model input (T, F). Training, evaluation and the demo all use this function."
    clip = np.asarray(clip, dtype=np.float32)
    if features.get("canon"):
        clip = canonicalise(clip)
    if rng is not None:
        clip = augment(clip, rng)
    return to_features(resample(clip, features["T"]), features["dims"], features.get("hand_feats", False))


def stat_features(X, offsets, idx, features):
    "For classical models: mean, std, min, max over time of every input number -> one vector per clip."
    out = []
    for i in idx:
        f = clip_to_input(X[offsets[i]:offsets[i + 1]], features)
        out.append(np.concatenate([f.mean(0), f.std(0), f.min(0), f.max(0)]))
    return np.stack(out)

