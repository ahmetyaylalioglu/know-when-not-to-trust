"""Unimodal and concat-fusion baselines (BRIEF §6.2 items 2-4). Small trainable heads on frozen DINOv2 embeddings.
vision: per-frame [scene CLS, wrist CLS] (768) -> Linear 128 -> GRU 128 -> last valid state
kin:    (T, 33) normalised wrist F/T + joint pos/vel/torque -> 2x Conv1d(64, k5) -> GRU 128 -> last valid state
concat: [vision state, kin state] -> MLP.  Each head: MLP 128 -> 1 logit (P(fail))."""
import torch, torch.nn as nn


def last_valid(h, lengths):
    idx = (lengths - 1).clamp(min=0).to(h.device)
    return h[torch.arange(h.shape[0], device=h.device), idx]


class VisionEnc(nn.Module):
    def __init__(self, d_in=768, d=128):
        super().__init__(); self.proj = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d), nn.GELU()); self.gru = nn.GRU(d, d, batch_first=True)
    def forward(self, vis, lengths):            # vis (B, Ti, 2, 384)
        h, _ = self.gru(self.proj(vis.flatten(2))); return last_valid(h, lengths)


class KinEnc(nn.Module):
    def __init__(self, d_in=33, d=128):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(d_in, 64, 5, padding=2), nn.GELU(), nn.Conv1d(64, 64, 5, padding=2), nn.GELU())
        self.gru = nn.GRU(64, d, batch_first=True)
    def forward(self, kin, lengths):            # kin (B, T, 33)
        h, _ = self.gru(self.conv(kin.transpose(1, 2)).transpose(1, 2)); return last_valid(h, lengths)


def head(d):
    return nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 1))


class Baseline(nn.Module):
    def __init__(self, kind):
        super().__init__(); self.kind = kind
        self.v = VisionEnc() if kind in ("vision", "concat") else None
        self.k = KinEnc() if kind in ("kin", "concat") else None
        self.head = head(256 if kind == "concat" else 128)
    def forward(self, b):
        z = []
        if self.v is not None: z.append(self.v(b["vision"], b["len_vis"]))
        if self.k is not None: z.append(self.k(b["kin"], b["len_kin"]))
        return self.head(torch.cat(z, 1)).squeeze(1)
