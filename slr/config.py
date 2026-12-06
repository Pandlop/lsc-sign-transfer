"""Every setting used for the reported results, in one place."""

SEED = 0

# ---- preprocessing (preprocess.py)
MIN_HAND_FRAMES = 5      # clips with fewer frames showing a hand are dropped
TRIM_MARGIN = 2          # frames kept before the first / after the last hand frame

# ---- model input (features.py); saved inside every checkpoint
FEATURES_V1 = dict(T=32, dims=3, canon=False, hand_feats=False)   # baselines (raw coordinates)
FEATURES = dict(T=32, dims=3, canon=True, hand_feats=True)        # everything after the baselines

# ---- pose transformer (models.py): ~1.2M parameters
MODEL_CFG = dict(d=192, layers=4, heads=4, ff=384, dropout=0.1)

# ---- baselines (scripts/baselines.py)
BASELINE = dict(epochs=80, patience=15)                    # BiLSTM on raw coordinates
LOGREG = dict(max_iter=3000, C=0.5)

# ---- from scratch on LSC-54 (scripts/pretrain.py --scratch)
SCRATCH = dict(epochs=150, patience=30, lr=5e-4, bs=64)    # BiLSTM uses lr 1e-3

# ---- pretraining: fixed budget, no early stopping (same treatment for every source)
PRE_EPOCHS = {"asl_full": 40, "asl_matched": 80, "lse": 80}   # matched and LSE: same clips x epochs = same steps
PRE = dict(lr=5e-4, bs=64)

# ---- fine-tuning / few-shot (scripts/finetune.py)
SOURCES = ["scratch", "asl_full", "asl_matched", "lse"]
KS = [1, 2, 5, 10, "all"]
SEEDS = [0, 1, 2]                  # k-shot samples per fold; sample seed = 1000 * fold + seed
SEEDS_ALL = [0]                    # all data: no sampling, one run per fold
FEW = dict(steps=500, bs=32)       # few-shot: fixed number of updates, no validation
FULL = dict(epochs=150, patience=30, bs=64)
LR = {"scratch": 5e-4, "pretrained": 2e-4}
HEAD_MULT = {"scratch": 1.0, "pretrained": 5.0}   # the new head learns 5x faster than a pretrained encoder
EPOCHS_DEMO = 80                   # demo model: all LSC-54 signers, no test set

# ---- two-stage fine-tuning (scripts/lpft.py): stage 1 trains only the new head on a frozen encoder,
#      stage 2 is exactly the fine-tuning above (FEW / FULL), starting from that head
PROBE = dict(steps=200, lr=1e-3, epochs_all=30, patience_all=10)

# ---- quick mode: SLR_QUICK=1 shrinks every schedule so the whole pipeline runs in minutes (to check it works,
#      not to reproduce the numbers)
import os as _os
if _os.environ.get("SLR_QUICK"):
    BASELINE = dict(epochs=2, patience=2)
    SCRATCH = dict(epochs=2, patience=2, lr=5e-4, bs=64)
    PRE_EPOCHS = {"asl_full": 1, "asl_matched": 1, "lse": 1}
    SEEDS = [0]
    FEW = dict(steps=10, bs=32)
    FULL = dict(epochs=2, patience=2, bs=64)
    EPOCHS_DEMO = 1
    PROBE = dict(steps=5, lr=1e-3, epochs_all=1, patience_all=1)
