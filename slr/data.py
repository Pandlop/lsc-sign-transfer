"""Datasets, splits and k-shot sampling."""
import numpy as np
import torch

from .features import clip_to_input


class ClipDataset(torch.utils.data.Dataset):
    """Clips `idx` of a packed dataset as model inputs. `y` = labels aligned with idx.
    Evaluation sets are computed once and cached; training sets are augmented on the fly."""

    def __init__(self, X, offsets, idx, y, features, train=False, seed=0):
        self.X, self.off, self.idx, self.y = X, offsets, np.asarray(idx), np.asarray(y)
        self.features = dict(features)
        self.train = train
        self.rng = np.random.default_rng(seed)
        self.cache = None if train else [self._feat(i, None) for i in range(len(self.idx))]

    def _feat(self, j, rng):
        "-> model input for clip j (from self.idx) using rng for augmentation (or None for no augmentation)."
        i = self.idx[j]
        return clip_to_input(self.X[self.off[i]:self.off[i + 1]], self.features, rng)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, j):
        "Takes item from cache if eval or computes fresh with augmentation. Returns tensor of shape (T, F) and int label."
        f = self.cache[j] if self.cache is not None else self._feat(j, self.rng)
        return torch.from_numpy(f), int(self.y[j]) #(T, F), int


def fold_indices(meta, col, k, n_folds=5):
    "Test = fold k, validation = fold k+1, train = the rest. Returns index arrays into meta."
    f = meta[col].to_numpy() #meta[col] is fold column (signer-disjoint or random)
    te = np.flatnonzero(f == k)
    va = np.flatnonzero(f == (k + 1) % n_folds)
    tr = np.flatnonzero((f != k) & (f != (k + 1) % n_folds))
    return tr, va, te


def sample_k_shot(idx, y_all, k, seed):
    "k clips per sign from the candidate indices idx (all clips of a sign if it has fewer than k)."
    rng = np.random.default_rng(seed)
    idx = np.asarray(idx)
    out = []
    for c in np.unique(y_all[idx]):
        cand = idx[y_all[idx] == c]
        out.extend(rng.choice(cand, size=min(k, len(cand)), replace=False))
    return np.sort(np.array(out))
