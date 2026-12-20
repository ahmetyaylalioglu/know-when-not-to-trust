"""Realism noise (BRIEF §4.4) and sensor corruptions (BRIEF §5), applied offline to a loaded episode.

An episode is a dict of numpy arrays as stored by src/sim/record.py:
  rgb_base, rgb_hand  (Ti, H, W, 3) uint8, every img_every-th control step
  ft (T, 6), qpos (T, 9), qvel (T, 9), tau (T, ...)          kinesthetic group
Modality groups: VISION = (rgb_base, rgb_hand), KINESTHETIC = (ft, qpos, qvel, tau).
Every function returns a NEW dict and a `mask` dict: per key, a per-step bool array, True where the value is
missing (dropout / blackout as "missing"); models get the mask, the corruption type never.
All randomness comes from the rng argument (fixed seeds upstream)."""
import numpy as np

VISION = ("rgb_base", "rgb_hand")
KIN = ("ft", "qpos", "qvel", "tau")

# §4.4 realism noise, applied to EVERY episode (clean or corrupted). Levels recorded here and in notes.
NOISE = dict(
    ft_sigma=(0.5, 0.5, 0.5, 0.02, 0.02, 0.02),   # N, N, N, Nm, Nm, Nm  (typical 6-axis wrist sensor)
    ft_bias=(1.0, 1.0, 1.0, 0.05, 0.05, 0.05),     # per-episode constant offset, uniform +-, same units
    qpos_sigma=2e-4,                               # rad, encoder-level
    qvel_sigma=5e-3,                               # rad/s
    tau_sigma=0.2,                                 # Nm
    img_brightness=0.10, img_contrast=0.10,        # per-episode colour jitter, +-fraction
    img_sigma=2.0,                                 # per-pixel Gaussian, grey levels
)


def _copy(ep):
    return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in ep.items()}


def empty_mask(ep):
    return {k: np.zeros(len(ep[k]), bool) for k in VISION + KIN if k in ep}


def episode_rng(name, salt):
    """Deterministic rng per episode file and purpose (same noise every time the episode is loaded)."""
    import zlib
    return np.random.default_rng([zlib.crc32(str(name).encode()), int(salt)])


SALT_VIS, SALT_KIN = 4401, 4402      # realism noise: vision (baked into the embedding cache) / kinesthetic (dataset)


def realism(ep, rng, n=NOISE):
    return realism_vis(realism_kin(ep, rng, n), rng, n)


def realism_kin(ep, rng, n=NOISE):
    e = _copy(ep)
    T = len(e["ft"])
    e["ft"] = e["ft"] + rng.normal(0, n["ft_sigma"], (T, 6)) + rng.uniform(-1, 1, 6) * np.array(n["ft_bias"])
    e["qpos"] = e["qpos"] + rng.normal(0, n["qpos_sigma"], e["qpos"].shape)
    e["qvel"] = e["qvel"] + rng.normal(0, n["qvel_sigma"], e["qvel"].shape)
    if "tau" in e: e["tau"] = e["tau"] + rng.normal(0, n["tau_sigma"], e["tau"].shape)
    return e


def realism_vis(ep, rng, n=NOISE):
    e = _copy(ep)
    for k in VISION:
        if k not in e: continue
        x = e[k].astype(np.float32)
        b = 1 + rng.uniform(-n["img_brightness"], n["img_brightness"]); c = 1 + rng.uniform(-n["img_contrast"], n["img_contrast"])
        m = x.mean()
        x = (x - m) * c + m * b + rng.normal(0, n["img_sigma"], x.shape)
        e[k] = np.clip(x, 0, 255).astype(np.uint8)
    return e


# ---------------------------------------------------------------- corruptions
# Each: f(ep, mask, rng, onset_frac, severity, keys) -> None (in place on copies). onset_frac in [0,1) of the
# episode; the corruption lasts to the end (a sensor that breaks stays broken within an episode).

def _onset(n, onset_frac):
    return int(np.clip(onset_frac, 0, 0.99) * n)


def v_blackout(ep, mask, rng, onset_frac, severity, keys):
    for k in keys:
        t = _onset(len(ep[k]), onset_frac); ep[k][t:] = 0; mask[k][t:] = True


def v_occlusion(ep, mask, rng, onset_frac, severity, keys):
    for k in keys:
        n, H, W, _ = ep[k].shape; t = _onset(n, onset_frac)
        s = int(np.clip(0.25 + 0.5 * severity, 0.1, 0.9) * H)          # patch side: 25-75 % of the image
        y, x = rng.integers(0, H - s + 1), rng.integers(0, W - s + 1)
        ep[k][t:, y:y + s, x:x + s] = rng.integers(0, 256, 3, dtype=np.uint8)


def v_freeze(ep, mask, rng, onset_frac, severity, keys):
    for k in keys:
        t = max(_onset(len(ep[k]), onset_frac), 1); ep[k][t:] = ep[k][t - 1]


def v_blur(ep, mask, rng, onset_frac, severity, keys):
    L = int(3 + 12 * severity)                                          # horizontal motion-blur kernel length
    for k in keys:
        t = _onset(len(ep[k]), onset_frac); x = ep[k][t:].astype(np.float32)
        acc = np.zeros_like(x)
        for s in range(L): acc += np.roll(x, s - L // 2, axis=2)
        ep[k][t:] = (acc / L).astype(np.uint8)


def v_noise(ep, mask, rng, onset_frac, severity, keys):
    for k in keys:
        t = _onset(len(ep[k]), onset_frac); x = ep[k][t:].astype(np.float32)
        ep[k][t:] = np.clip(x + rng.normal(0, 20 + 60 * severity, x.shape), 0, 255).astype(np.uint8)


def k_dropout(ep, mask, rng, onset_frac, severity, keys):
    for k in keys:
        t = _onset(len(ep[k]), onset_frac); ep[k] = ep[k].astype(np.float64); ep[k][t:] = np.nan; mask[k][t:] = True


def k_freeze(ep, mask, rng, onset_frac, severity, keys):
    for k in keys:
        t = max(_onset(len(ep[k]), onset_frac), 1); ep[k][t:] = ep[k][t - 1]


def k_bias_drift(ep, mask, rng, onset_frac, severity, keys):
    """Slow linear drift of the wrist F/T after onset, up to 5-25 N (and 0.25-1.25 Nm) at the episode end."""
    for k in keys:
        if k != "ft": continue
        T = len(ep[k]); t = _onset(T, onset_frac)
        d = rng.normal(0, 1, 6); d /= np.linalg.norm(d[:3]) + 1e-9
        end = (5 + 20 * severity) * np.r_[d[:3], 0.05 * d[3:]]
        ramp = np.clip((np.arange(T) - t) / max(T - t, 1), 0, 1)[:, None]
        ep[k] = ep[k] + ramp * end


def k_noise(ep, mask, rng, onset_frac, severity, keys):
    scale = dict(ft=np.r_[[3.0] * 3, [0.15] * 3], qpos=5e-3, qvel=0.1, tau=2.0)
    for k in keys:
        t = _onset(len(ep[k]), onset_frac)
        ep[k][t:] = ep[k][t:] + rng.normal(0, 1, ep[k][t:].shape) * scale[k] * (1 + 3 * severity)


def k_spikes(ep, mask, rng, onset_frac, severity, keys):
    for k in keys:
        if k != "ft": continue
        T = len(ep[k]); t = _onset(T, onset_frac)
        idx = rng.choice(np.arange(t, T), size=max(1, int((T - t) * (0.02 + 0.08 * severity))), replace=False)
        ep[k][idx, :3] += rng.choice([-1, 1], (len(idx), 3)) * rng.uniform(50, 150, (len(idx), 3))


CALIB_LEVELS_DEG = (0.5, 1.5, 3.0)


def k_calibration_offset(ep, mask, rng, onset_frac, severity, keys):
    """Calibration offset: a constant offset on 1-3 arm joint readings from onset. Modern absolute encoders are far
    more precise; an offset of this size models a calibration shift, e.g. after a collision or a mis-zeroing.
    Discrete levels, reported separately: severity in [0,1] picks CALIB_LEVELS_DEG[0/1/2] (thirds).
    Everything computed from qpos by kinematics (TCP, stroke ratio) shifts with it."""
    if "qpos" not in keys: return
    T = len(ep["qpos"]); t = _onset(T, onset_frac)
    deg = CALIB_LEVELS_DEG[min(int(severity * 3), 2)]
    j = rng.choice(7, size=int(rng.integers(1, 4)), replace=False)
    ep["qpos"][t:, j] += np.deg2rad(deg) * rng.choice([-1, 1], len(j))


DESYNC_STEPS = (2, 5, 10)


def k_desync(ep, mask, rng, onset_frac, severity, keys):
    """Desync (held-out): the whole kinesthetic stream lags the cameras by k control steps (20 Hz), k = 2 / 5 / 10 by
    severity thirds, e.g. a buffering or clock-offset fault between two sensor drivers. Every kin key is delayed by k
    (the first k rows repeat the first reading); the cameras are untouched."""
    k = DESYNC_STEPS[min(int(severity * 3), 2)]
    for key in keys:
        x = ep[key]; ep[key] = np.concatenate([np.repeat(x[:1], k, 0), x[:-k]], 0)


VISION_CORR = dict(blackout=v_blackout, occlusion=v_occlusion, freeze=v_freeze, blur=v_blur, noise=v_noise)
KIN_CORR = dict(dropout=k_dropout, freeze=k_freeze, bias_drift=k_bias_drift, noise=k_noise, spikes=k_spikes,
                calibration_offset=k_calibration_offset, desync=k_desync)
KIN_KEYS = dict(dropout=("ft", "qpos", "qvel", "tau"), freeze=("ft",), bias_drift=("ft",), noise=("ft", "qpos", "qvel", "tau"),
                spikes=("ft",), calibration_offset=("qpos",), desync=("ft", "qpos", "qvel", "tau"))


def corrupt(ep, group, kind, rng, onset_frac=None, severity=None, cams=None):
    """group 'vision' or 'kin'. Vision corruptions hit one camera or both (cams=None: random). Returns (ep, mask, info)."""
    e = _copy(ep); mask = empty_mask(e)
    onset_frac = rng.uniform(0.0, 0.8) if onset_frac is None else onset_frac
    severity = rng.uniform(0, 1) if severity is None else severity
    if group == "vision":
        keys = cams or [VISION[i] for i in ([0], [1], [0, 1])[int(rng.integers(3))]]
        VISION_CORR[kind](e, mask, rng, onset_frac, severity, [k for k in keys if k in e])
    else:
        keys = tuple(k for k in KIN_KEYS[kind] if k in e)
        KIN_CORR[kind](e, mask, rng, onset_frac, severity, keys)
    return e, mask, dict(group=group, kind=kind, onset_frac=float(onset_frac), severity=float(severity), keys=list(keys))


def conflict(ep, donor, group):
    """Cross-modal conflict: replace `group` of ep with the donor's (an episode with the opposite label), resampled
    to ep's length. The label stays ep's; the swapped modality now tells the wrong story."""
    e = _copy(ep); keys = VISION if group == "vision" else KIN
    for k in keys:
        if k not in e or k not in donor: continue
        n = len(e[k]); idx = np.round(np.linspace(0, len(donor[k]) - 1, n)).astype(int)
        e[k] = donor[k][idx].copy()
    return e, empty_mask(e), dict(group=group, kind="conflict")
