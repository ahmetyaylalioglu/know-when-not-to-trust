"""Unimodal and concat-fusion baselines (BRIEF §6.2 items 2-4). Small trainable heads on frozen DINOv2 embeddings.
vision: per-frame [scene CLS, wrist CLS] (768) -> Linear 128 -> GRU 128 -> last valid state
kin:    (T, 33) normalised wrist F/T + joint pos/vel/torque -> 2x Conv1d(64, k5) -> GRU 128 -> last valid state
concat: [vision state, kin state] -> MLP.  Each head: MLP 128 -> 1 logit (P(fail)).
use_mask=True appends the per-step availability flag (1 = missing) to each modality's input, so a missing input is
told apart from a zero reading (used by Concat-Robust and the proposed model)."""
import torch, torch.nn as nn


def last_valid(h, lengths):
    idx = (lengths - 1).clamp(min=0).to(h.device)
    return h[torch.arange(h.shape[0], device=h.device), idx]


class VisionEnc(nn.Module):
    def __init__(self, d_in=768, d=128):
        super().__init__(); self.proj = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d), nn.GELU()); self.gru = nn.GRU(d, d, batch_first=True)
    def forward(self, vis, lengths):            # vis (B, Ti, 768[+1]) or (B, Ti, 2, 384)
        h, _ = self.gru(self.proj(vis.flatten(2) if vis.dim() == 4 else vis)); return last_valid(h, lengths)


class KinEnc(nn.Module):
    def __init__(self, d_in=33, d=128):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(d_in, 64, 5, padding=2), nn.GELU(), nn.Conv1d(64, 64, 5, padding=2), nn.GELU())
        self.gru = nn.GRU(64, d, batch_first=True)
    def forward(self, kin, lengths):            # kin (B, T, 33)
        h, _ = self.gru(self.conv(kin.transpose(1, 2)).transpose(1, 2)); return last_valid(h, lengths)


def head(d):
    return nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 1))


def with_mask(b, use_mask):
    """Vision (B, Ti, 768) and kin (B, T, 33) inputs, with the availability flag appended when use_mask."""
    vis, kin = b["vision"].flatten(2), b["kin"]
    if use_mask:
        vis = torch.cat([vis, b["mask_vis"].float().unsqueeze(-1)], -1)
        kin = torch.cat([kin, b["mask_kin"].float().unsqueeze(-1)], -1)
    return vis, kin


class Baseline(nn.Module):
    def __init__(self, kind, use_mask=False):
        super().__init__(); self.kind, self.use_mask = kind, use_mask; e = int(use_mask)
        self.v = VisionEnc(768 + e) if kind in ("vision", "concat") else None
        self.k = KinEnc(33 + e) if kind in ("kin", "concat") else None
        self.head = head(256 if kind == "concat" else 128)
    def forward(self, b):
        vis, kin = with_mask(b, self.use_mask); z = []
        if self.v is not None: z.append(self.v(vis, b["len_vis"]))
        if self.k is not None: z.append(self.k(kin, b["len_kin"]))
        return self.head(torch.cat(z, 1)).squeeze(1)
