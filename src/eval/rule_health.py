"""Rule+Health (BRIEF §6.2 item 1): sensor health checks, then a task check. No learning; every threshold is fitted on
validation only (fit()), then frozen for test.

Inputs per item (non-privileged): raw kinesthetic arrays after realism noise and any corruption (ft, qpos; NaN where
missing), the vision embeddings (cached DINOv2 CLS, scene + wrist), the plan's push start and commanded push length.
A. Health (any fires -> UNRELIABLE):
   kin:    missing (NaN) | F/T flatline (min rolling std over 10 steps) | spikes (max |dF| per step) |
           bias (mean |F| over the first 10 steps, free-space motion before the grasp)
   vision: blackout (max cosine similarity of a frame to the black-frame embedding) | frozen (min frame-difference
           energy of the embeddings while the arm moves) | heavy noise (mean frame-difference energy)
   Thresholds: beyond the most extreme clean validation value by a margin (no false health alarm on clean val).
B. Task: stopped = max |F| >= guard (30 N); stroke ratio = achieved / commanded push (robot's FK on the joint
   readings), relative to the median nominal ratio on val; held = gripper drive torque over the last 5 steps (the
   fingers squeeze a held peg; ~0 when the peg is dropped or slipped out), relative to the lowest nominal value on val.
   Score = max(1 - ratio/ratio_nom, 1 - stopped, 1 - held/held_nom), clipped to [0, 1]; FAIL if score >= tau
   (max F1 on clean val). Without the held check drop and slip are invisible to the rule: the arm still completes
   its stroke and the guard still fires (finding of 20 Dec)."""
import numpy as np
from data.kinematics import tcp_position

GUARD_N = 30.0


def roll_min_std(x, w=10):
    if len(x) < w: return float(np.std(x))
    s = np.lib.stride_tricks.sliding_window_view(x, w, axis=0).std(-1)       # (T-w+1, C)
    return float(s.sum(1).min())


def features(it, raw, vis, black):
    ft = raw["ft"]; q = raw["qpos"]
    f = {}
    f["missing"] = float(np.isnan(ft).any() or np.isnan(q).any())
    F = np.nan_to_num(ft[:, :3]); mag = np.linalg.norm(F, axis=1)
    f["flat"] = roll_min_std(F); f["spike"] = float(np.abs(np.diff(F, axis=0)).max()) if len(F) > 1 else 0.0
    f["bias"] = float(mag[:10].mean())
    v = vis.astype(np.float32)                                              # (Ti, 2, 384)
    vn = v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-6); bn = black / np.linalg.norm(black, axis=-1, keepdims=True)
    f["black"] = float((vn * bn[None]).sum(-1).max())
    d = ((v[1:] - v[:-1]) ** 2).mean(-1) if len(v) > 1 else np.zeros((1, 2))   # (Ti-1, 2)
    moving = d.mean(1) > 0                                                  # all steps: the arm moves during the episode
    f["frozen"] = float(d[moving].min()) if moving.any() else 0.0
    f["vnoise"] = float(d.mean())
    s = it["ps"]; qq = np.nan_to_num(q)
    ach = np.linalg.norm(tcp_position(qq[-1, :7]) - tcp_position(qq[min(s, len(qq) - 1), :7]))
    f["ratio"] = float(ach / max(it["cmd_len"], 1e-6)); f["stopped"] = float(mag.max() >= GUARD_N)
    f["held"] = float(np.abs(np.nan_to_num(raw["tau"][-5:, 7:9])).mean())
    return f


HIGH = ("missing", "spike", "bias", "black", "vnoise")   # health features only (ratio / stopped / held are task)     # unhealthy when high
LOW = ("flat", "frozen")                                   # unhealthy when low


class RuleHealth:
    def fit(self, feats_val_clean, y_val):
        F = {k: np.array([f[k] for f in feats_val_clean]) for k in feats_val_clean[0]}
        self.th = {}
        for k in HIGH:
            hi, sd = F[k].max(), F[k].std() + 1e-9; self.th[k] = hi + 0.5 * sd if k != "missing" else 0.5
        for k in LOW:
            lo, sd = F[k].min(), F[k].std() + 1e-9; self.th[k] = lo - 0.5 * sd
        from eval.metrics import pick_threshold
        nom = np.asarray(y_val) == 0
        self.ratio_nom = float(np.median(F["ratio"][nom])); self.held_nom = float(np.min(F["held"][nom]))
        self.tau = pick_threshold(self.score(feats_val_clean), np.asarray(y_val)); return self

    def score(self, feats):
        s = [max(1 - f["ratio"] / self.ratio_nom, 1 - f["stopped"], 1 - f["held"] / self.held_nom) for f in feats]
        return np.clip(np.array(s), 0, 1)                                   # P(fail)-like, in [0, 1]

    def unhealthy(self, feats):
        return np.array([any(f[k] > self.th[k] for k in HIGH) or any(f[k] < self.th[k] for k in LOW) for f in feats])

    def which(self, f):
        return [k for k in HIGH if f[k] > self.th[k]] + [k for k in LOW if f[k] < self.th[k]]
