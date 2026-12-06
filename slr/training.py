"""Training, evaluation and the prototype (few-shot) classifier."""
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, f1_score


def metrics(y, logits):
    y = np.asarray(y)
    pred = logits.argmax(1)
    k = min(5, logits.shape[1])
    top5 = (np.argsort(-logits, axis=1)[:, :k] == y[:, None]).any(1).mean()
    return {"acc": float((pred == y).mean()), "top5": float(top5),
            "macro_f1": float(f1_score(y, pred, average="macro", labels=np.unique(y), zero_division=0)),
            "bal_acc": float(balanced_accuracy_score(y, pred))}


@torch.no_grad()
def predict(model, ds, device, bs=256):
    model.eval()
    out = []
    for xb, _ in torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=False):
        out.append(model(xb.to(device)).float().cpu())
    return torch.cat(out).numpy()


def train(model, train_ds, val_ds, device, epochs=60, lr=1e-3, wd=0.05, bs=64, label_smoothing=0.1,
          patience=15, warmup=3, num_workers=2, verbose=True, seed=0, head_lr_mult=1.0):
    """AdamW + linear warmup / cosine decay, label smoothing, gradient clipping.
    With val_ds: keeps the weights with the best validation macro-F1 and stops after `patience` epochs without
    improvement. Without val_ds: trains for exactly `epochs` and keeps the last weights.
    head_lr_mult > 1: the classification head learns faster than the (pretrained) encoder."""

    torch.manual_seed(seed)
    model.to(device)
    if head_lr_mult != 1.0 and hasattr(model, "head"):
        head = [p for n, p in model.named_parameters() if n.startswith("head.")]
        body = [p for n, p in model.named_parameters() if not n.startswith("head.")]
        params = [{"params": body, "lr": lr}, {"params": head, "lr": lr * head_lr_mult}]
    else:
        params = model.parameters()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    dl = torch.utils.data.DataLoader(train_ds, batch_size=bs, shuffle=True, drop_last=len(train_ds) > bs,
                                     num_workers=num_workers, persistent_workers=num_workers > 0)
    steps = epochs * max(1, len(dl))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / (warmup * max(1, len(dl)))) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    
    best, best_state, bad, hist = -1.0, None, 0, []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            loss = F.cross_entropy(model(xb), yb, label_smoothing=label_smoothing)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(xb)
        m = metrics(val_ds.y, predict(model, val_ds, device)) if val_ds is not None and len(val_ds) else {"macro_f1": float(ep)}
        hist.append({"epoch": ep, "loss": tot / len(train_ds), **m})

        if m["macro_f1"] > best:
            best, bad = m["macro_f1"], 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1

        if verbose and (ep % 10 == 0 or ep == epochs - 1):
            val = f" val acc {m['acc']:.3f} f1 {m['macro_f1']:.3f}" if "acc" in m else ""
            print(f"    ep {ep:3d} loss {hist[-1]['loss']:.3f}{val} ({time.time() - t0:.0f}s)", flush=True)
        if bad >= patience:
            break
    model.load_state_dict(best_state)
    return model, pd.DataFrame(hist)


@torch.no_grad()
def embed(model, ds, device, bs=256):
    "Encoder output (before the head) for every clip in ds."
    model.eval()
    out = []
    for xb, _ in torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=False):
        out.append(model.embed(xb.to(device)).float().cpu())
    return torch.cat(out).numpy()


def unit(a):
    return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)


def prototype_logits(emb_train, y_train, emb_test, n_classes):
    "Prototypical classifier: mean embedding per sign, cosine similarity to each mean. No training."
    protos = np.zeros((n_classes, emb_train.shape[1]), dtype=np.float32)
    seen = np.zeros(n_classes, dtype=bool)
    for c in np.unique(y_train):
        protos[c] = emb_train[y_train == c].mean(0)
        seen[c] = True
    sims = unit(emb_test) @ unit(protos).T
    sims[:, ~seen] = -1e9
    return sims
