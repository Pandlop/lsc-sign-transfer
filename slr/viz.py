"""Stick-figure plots of 81-point frames."""
import numpy as np

from .layout import HAND_EDGES, POSE_EDGES, LH, RH

COLORS = ["tab:red"] * 21 + ["tab:blue"] * 21 + ["k"] * 9 + ["tab:orange"] * 30   # left hand, right hand, pose, face


def draw_frame(ax, f, title="", color=None):
    """f: (81, 3) one frame (raw image coordinates or normalised). y grows downward, as in images."""
    f = np.asarray(f, dtype=np.float32)
    for a, b in [(i + o, j + o) for o in (LH[0], RH[0]) for i, j in HAND_EDGES] + POSE_EDGES:
        ax.plot(f[[a, b], 0], f[[a, b], 1], "-", c="k" if color is None else color, lw=1)
    ax.scatter(f[:, 0], f[:, 1], s=6, c=COLORS if color is None else [color])
    if not ax.yaxis_inverted():
        ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=9)
