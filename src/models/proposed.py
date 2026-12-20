"""Proposed model (BRIEF §6.3): reliability gate + cross-modal consistency + three heads, with abstention.

Per modality group m in (vision, kin): encoder state z_m (128) from the same encoders as the baselines (inputs carry
the availability flag), cheap signal statistics s_m (health_stats), gate g_m = sigmoid(MLP([z_m, s_m])),
fused z = g_v * z_v + g_k * z_k.
Consistency: P_vk(z_v) ~ z_k and P_kv(z_k) ~ z_v (stop-gradient targets, loss on clean items only);
residual c = |P_vk(z_v) - z_k|^2 + |P_kv(z_k) - z_v|^2 (per item, normalised on clean validation items later).
Heads: failure (1 logit) and type (6) on z; corrupted (1 logit) on [s_v, s_k, g_v, g_k, c].
Decision (scripts/decisive.py): unreliability u = max(p_corrupted, percentile of c among clean validation items);
UNRELIABLE if u > tau_u, else OK / FAIL by tau_p; both thresholds on validation."""
import torch, torch.nn as nn
from models.baselines import VisionEnc, KinEnc, head, with_mask

N_STATS = 5


def health_stats(x, lengths, mask):
    """x (B, L, C), lengths (B,), mask (B, L) True = missing -> (B, 5): log variance over time, log frame-difference
    energy, flatline fraction (steps with ~no change), missing fraction, log mean magnitude."""
    B, L, _ = x.shape
    valid = (torch.arange(L, device=x.device)[None] < lengths[:, None].to(x.device)).float()
    n = valid.sum(1).clamp(min=1)
    mean = (x * valid[..., None]).sum(1) / n[:, None]
    var = (((x - mean[:, None]) ** 2) * valid[..., None]).sum(1).mean(1) / n
    d = (x[:, 1:] - x[:, :-1]).pow(2).mean(2); vd = valid[:, 1:] * valid[:, :-1]; nd = vd.sum(1).clamp(min=1)
    energy = (d * vd).sum(1) / nd
    flat = ((d < 1e-6).float() * vd).sum(1) / nd
    miss = (mask.float() * valid).sum(1) / n
    mag = ((x.abs().mean(2)) * valid).sum(1) / n
    return torch.stack([torch.log(var + 1e-6), torch.log(energy + 1e-6), flat, miss, torch.log(mag + 1e-6)], 1)


def mlp(i, o, h=64):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))


class Proposed(nn.Module):
    def __init__(self, n_types=6, d=128, use_gate=True, use_consistency=True):
        super().__init__(); self.use_gate, self.use_consistency = use_gate, use_consistency
        self.v, self.k = VisionEnc(769), KinEnc(34)
        self.gv, self.gk = mlp(d + N_STATS, 1), mlp(d + N_STATS, 1)
        self.pvk, self.pkv = mlp(d, d, 128), mlp(d, d, 128)
        self.fail, self.type_head = head(d), nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Linear(128, n_types))
        self.corr = mlp(2 * N_STATS + 3, 1)

    def forward(self, b):
        vis, kin = with_mask(b, True)
        zv, zk = self.v(vis, b["len_vis"]), self.k(kin, b["len_kin"])
        sv = health_stats(b["vision"].flatten(2), b["len_vis"], b["mask_vis"])
        sk = health_stats(b["kin"], b["len_kin"], b["mask_kin"])
        if self.use_gate:
            g_v, g_k = torch.sigmoid(self.gv(torch.cat([zv, sv], 1))), torch.sigmoid(self.gk(torch.cat([zk, sk], 1)))
        else:
            g_v = g_k = torch.ones(len(zv), 1, device=zv.device)
        z = g_v * zv + g_k * zk
        rvk = (self.pvk(zv) - zk.detach()).pow(2).mean(1); rkv = (self.pkv(zk) - zv.detach()).pow(2).mean(1)
        c = (rvk + rkv) if self.use_consistency else torch.zeros_like(rvk)
        corr_in = torch.cat([sv, sk, g_v, g_k, c.detach()[:, None]], 1)
        return dict(fail=self.fail(z).squeeze(1), type=self.type_head(z), corr=self.corr(corr_in).squeeze(1), c=c,
                    g_v=g_v.squeeze(1), g_k=g_k.squeeze(1))
