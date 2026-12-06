"Shared bits for the command-line scripts: puts the repository root on the import path, default folders."
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLBACKEND", "Agg")

DATA = ROOT / "data"
PACKED = DATA / "packed"
RUNS = ROOT / "runs"


def device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"
