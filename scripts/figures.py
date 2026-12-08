"""Report figures drawn from the packed data (no videos needed).

    python scripts/figures.py --packed <folder with lsc54.npz> --out figures
    python scripts/figures.py ... --gloss hola            # sign to show in the filmstrip / overlay
    python scripts/figures.py ... --raw <one raw 543-point .npy>   # optional: raw vs normalised

Writes:
  fig_handedness.png    one clip whose LEFT hand moves more: before and after the handedness fix, with the path
                        each wrist follows over the whole clip (red = left-hand slot, blue = right-hand slot)
  fig_filmstrip.png     one sign as 6 skeleton frames over time
  fig_overlay.png       the same sign by 5 different signers, after normalisation, overlaid (same scale and place)
  fig_normalisation.png (only with --raw) one frame in raw image coordinates vs normalised
"""
import argparse
import os

import _common  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np

from slr.features import canonicalise, hand_motion
from slr.layout import LH, RH, SELECT
from slr.preprocess import load_packed, process_clip, trim
from slr.viz import draw_frame


def clip_of(X, off, i):
    return X[off[i]:off[i + 1]].astype(np.float32)


def best_frame(c):
    """A frame where both hands are visible, else one with the right hand, else the middle."""
    both = np.flatnonzero(np.isfinite(c[:, LH[0], 0]) & np.isfinite(c[:, RH[0], 0]))
    right = np.flatnonzero(np.isfinite(c[:, RH[0], 0]))
    left = np.flatnonzero(np.isfinite(c[:, LH[0], 0]))
    for cand in (both, right, left):
        if len(cand):
            return int(cand[len(cand) // 2])
    return len(c) // 2


def wrist_paths(ax, c):
    for h, col in ((LH, "tab:red"), (RH, "tab:blue")):
        w = c[:, h[0], :2]
        ok = np.isfinite(w[:, 0])
        ax.plot(w[ok, 0], w[ok, 1], "-", c=col, lw=2, alpha=0.45)


def fig_handedness(X, off, meta, out):
    """Pick the clearest clip whose left hand moves more (preferably with both hands visible)."""
    best, best_score, fallback, fb_score = None, 0.0, None, 0.0
    for i in range(len(meta)):
        c = clip_of(X, off, i)
        l, r = hand_motion(c, LH), hand_motion(c, RH)
        if l <= r:
            continue
        both = (np.isfinite(c[:, LH[0], 0]) & np.isfinite(c[:, RH[0], 0])).sum()
        score = l / (r + 0.05)
        if both >= 5 and score > best_score:
            best, best_score = i, score
        if score > fb_score:
            fallback, fb_score = i, score
    i = best if best is not None else fallback
    if i is None:
        print("fig_handedness.png: no clip has a left hand moving more than the right; skipped")
        return
    c = clip_of(X, off, i)
    m = canonicalise(c)
    t = best_frame(c)
    fig, axes = plt.subplots(1, 2, figsize=(9, 5), sharex=True, sharey=True)
    for ax, cc, title in ((axes[0], c, "Before: the left-hand slot (red) does the sign"),
                          (axes[1], m, "After the handedness fix: mirrored,\nthe sign is in the right-hand slot (blue)")):
        wrist_paths(ax, cc)
        draw_frame(ax, cc[t], "")
        ax.set_title(f"{title}\nhand motion: left {hand_motion(cc, LH):.2f} | right {hand_motion(cc, RH):.2f}", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"LSC-54 clip '{meta.gloss[i]}' (signer {meta.signer[i]}); lines show each wrist's path over the clip",
                 fontsize=10)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(f"{out}/fig_handedness.png", dpi=200)
    print(f"fig_handedness.png  clip {i}: {meta.gloss[i]}, signer {meta.signer[i]}")


def fig_filmstrip(X, off, meta, gloss, out, n=6):
    cand = np.flatnonzero((meta.gloss == gloss).to_numpy())
    lens = (off[1:] - off[:-1])[cand]
    i = int(cand[np.argsort(lens)[len(lens) // 2]])     # a clip of typical length
    c = canonicalise(clip_of(X, off, i))
    ts = np.linspace(0, len(c) - 1, n).round().astype(int)
    fig, axes = plt.subplots(1, n, figsize=(2.1 * n, 2.8), sharex=True, sharey=True)
    for k, (ax, t) in enumerate(zip(axes, ts)):
        draw_frame(ax, c[t], f"frame {t}")
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"'{gloss}' as the model sees it: 81 normalised points over time (signer {meta.signer[i]})", fontsize=10)
    plt.tight_layout(rect=[0, 0, 1, 0.9])
    plt.savefig(f"{out}/fig_filmstrip.png", dpi=200)
    print(f"fig_filmstrip.png   clip {i}")


def fig_overlay(X, off, meta, gloss, out, n=5):
    rows = meta[meta.gloss == gloss]
    signers = rows.signer.drop_duplicates().head(n)
    colors = plt.get_cmap("tab10")(np.arange(n))
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    for col, s in zip(colors, signers):
        i = int(rows[rows.signer == s].index[0])
        c = canonicalise(clip_of(X, off, i))
        draw_frame(ax, c[best_frame(c)], "", color=col)
        ax.plot([], [], c=col, label=f"signer {s}")
    ax.set_title(f"'{gloss}' by {len(signers)} signers after normalisation\n(shoulders centred, shoulder width = 1)", fontsize=9)
    ax.legend(fontsize=7, loc="lower right")
    plt.tight_layout()
    plt.savefig(f"{out}/fig_overlay.png", dpi=200)
    print("fig_overlay.png")


def fig_normalisation(raw_path, out):
    raw = np.load(raw_path).astype(np.float32)
    clip, info = process_clip(raw)
    if clip is None:
        print(f"--raw: {info}; skipped")
        return
    raw_sel, _ = trim(raw[:, SELECT])
    t = best_frame(clip.astype(np.float32))
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4))
    draw_frame(axes[0], raw_sel[t], "Raw MediaPipe coordinates (0-1 of the image)")
    draw_frame(axes[1], clip[t], "Normalised: shoulders at 0, shoulder width = 1")
    plt.tight_layout()
    plt.savefig(f"{out}/fig_normalisation.png", dpi=200)
    print("fig_normalisation.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--packed", default=str(_common.PACKED))
    ap.add_argument("--out", default="figures")
    ap.add_argument("--gloss", default="hola")
    ap.add_argument("--raw", help="optional: one raw (frames, 543, 3) .npy for the normalisation figure")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    X, off, meta, _ = load_packed("lsc54", args.packed)
    if args.gloss not in set(meta.gloss):
        args.gloss = meta.gloss.value_counts().index[0]
    fig_handedness(X, off, meta, args.out)
    fig_filmstrip(X, off, meta, args.gloss, args.out)
    fig_overlay(X, off, meta, args.gloss, args.out)
    if args.raw:
        fig_normalisation(args.raw, args.out)


if __name__ == "__main__":
    main()
