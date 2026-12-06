"""Models and checkpoints."""
import torch
import torch.nn as nn

from .features import feature_dim

MODEL_CFG = dict(d=192, layers=4, heads=4, ff=384, dropout=0.1)

class BiLSTM(nn.Module):
    "Baseline: per-frame projection, 2-layer bidirectional LSTM, mean+max pooling over time."

    def __init__(self, in_dim, n_classes, hidden=128, proj=192, layers=2, dropout=0.3):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, proj), 
                                  nn.LayerNorm(proj), 
                                  nn.GELU(), 
                                  nn.Dropout(dropout))
        
        self.lstm = nn.LSTM(proj, hidden, num_layers=layers, batch_first=True, bidirectional=True,
                            dropout=dropout if layers > 1 else 0)
        
        self.head = nn.Sequential(nn.Dropout(dropout), 
                                  nn.Linear(4 * hidden, n_classes))

    def embed(self, x):
        h, _ = self.lstm(self.proj(x))
        return torch.cat([h.mean(1), h.max(1).values], dim=1)

    def forward(self, x):
        return self.head(self.embed(x))


class PoseTransformer(nn.Module):
    """ViT-style encoder over time: one token per frame (instead of one per image patch), learned positions,
    a CLS token whose final state is the clip embedding, and a linear head."""

    def __init__(self, in_dim, n_classes, T=32, d=192, layers=4, heads=4, ff=384, dropout=0.1):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_dim, d), 
                                 nn.LayerNorm(d))
        
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.zeros(1, T + 1, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)

        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)

        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, n_classes))

    def embed(self, x):
        "(B, T, F) -> (B, d): the CLS token after the encoder."
        h = self.inp(x)
        h = torch.cat([self.cls.expand(len(h), -1, -1), h], dim=1) + self.pos[:, : h.shape[1] + 1]
        return self.norm(self.enc(h)[:, 0])

    def forward(self, x):
        return self.head(self.embed(x))


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def make_transformer(features, n_classes, cfg=None):
    cfg = dict(MODEL_CFG if cfg is None else cfg)
    return PoseTransformer(feature_dim(features), n_classes, T=features["T"], **cfg)


def save_encoder(path, model, features, cfg=None, **info):
    "Everything except the classification head + the settings needed to rebuild it."
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith("head.")},
                "features": dict(features), "model_cfg": dict(MODEL_CFG if cfg is None else cfg), **info}, path)


def load_encoder(path, n_classes, device="cpu"):
    "Rebuild a transformer from a saved encoder with a NEW head of n_classes (randomly initialised)."
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = make_transformer(ck["features"], n_classes, ck["model_cfg"])
    missing, unexpected = m.load_state_dict(ck["state_dict"], strict=False)
    assert all(k.startswith("head.") for k in missing) and not unexpected, (missing, unexpected)
    return m.to(device), ck


def save_model(path, model, features, glosses, cfg=None, **info):
    "Full model (encoder + head) for the demo."
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "features": dict(features), "model_cfg": dict(MODEL_CFG if cfg is None else cfg),
                "glosses": list(glosses), **info}, path)


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = make_transformer(ck["features"], len(ck["glosses"]), ck["model_cfg"])
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval(), ck
