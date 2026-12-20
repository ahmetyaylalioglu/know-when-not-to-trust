"""Episode dataset: HDF5 episodes + cached DINOv2 embeddings, seed split, nominal dedup (BRIEF §4.3, §6.1).

Model inputs (non-privileged only):
  vision      (Ti, 2, D)  cached embeddings of the scene (base) and wrist (hand) cameras at the stored frames
  vis_t       (Ti,)       control step of each stored frame
  kin         (T, 33)     wrist F/T (6) + joint positions (9) + joint velocities (9) + drive torques (9), normalised
  push_start  int         the plan's final-push step (src/data/features.py, from the robot's own plan)
  stroke_ratio float      achieved / commanded push length from the (possibly corrupted) joint readings
  mask_vis (Ti,), mask_kin (T,)  True where the modality is missing (dropout / blackout)
Never given to a model: head_x, peg_box_f, peg_z, phase, success, the simulator's tcp_pose (labels / plots only).
Targets: label_fail (0/1), type_idx (TYPES), and for corrupted samples the corruption info.

Realism noise (§4.4) is on by default: kinesthetic noise here (seeded per episode file), vision noise baked into the
embedding cache (scripts/cache_embeddings.py). realism=False with emb_root=..._clean gives the noise-free view.
Corruptions are requested BY NAME (src/data/corruption_split.py), never as a callable:
  kin_types   e.g. ["dropout", "noise"]  -> applied on the fly to the raw kinesthetic arrays (src/data/corrupt.py)
  vis_types   e.g. ["blackout"]          -> read from the corrupted-variant cache <emb_root>_<kind>
              (scripts/cache_embeddings.py --corrupt <kind>)
Hard check: a held-out type requested for split 'train' or 'val' raises HeldOutLeak, in __init__ and again per
sample (defence in depth)."""
import os, sys
import h5py, numpy as np, pandas as pd, torch
from torch.utils.data import Dataset
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.splits import split_of, dedupe_nominal, check_no_cross_split
from data.features import push_start, stroke_ratio
from data.corrupt import realism_kin, episode_rng, SALT_KIN, corrupt
from data.corruption_split import check_allowed

TYPES = ["nominal", "jam", "obstructed", "drop", "slip", "partial", "mass_induced"]   # mass_induced: test-only (mass study)
KIN_KEYS = ("ft", "qpos", "qvel", "tau")
PRIVILEGED = ("head_x", "peg_box_f", "peg_z", "phase", "success", "tcp_pose")
PLAN_FILE = "data/demos/PegInsertionSide-v1/motionplanning/trajectory.h5"


def load_index(dirs, dedup=True):
    dfs = []
    for d in dirs:
        p = os.path.join(d, "index.csv")
        if os.path.exists(p): dfs.append(pd.read_csv(p).assign(dir=d))
    df = pd.concat(dfs, ignore_index=True)
    if dedup: df = dedupe_nominal(df)
    df["split"] = df["seed"].map(split_of)
    check_no_cross_split(df)
    return df


def class_weights(df):
    """Inverse-frequency weights for label_fail (0, 1), normalised to mean 1 over the samples."""
    n1 = int(df["label_fail"].sum()); n0 = len(df) - n1
    return torch.tensor([len(df) / (2 * n0), len(df) / (2 * n1)], dtype=torch.float32)


class EpisodeDataset(Dataset):
    def __init__(self, dirs, split, emb_root="data/emb/dinov2s", feat="cls", kin_stats=None, kin_types=(),
                 vis_types=(), p_corrupt=0.0, seed=0, df=None, require_emb=True, realism=True):
        self.split = split
        self.kin_types, self.vis_types = tuple(kin_types), tuple(vis_types)
        check_allowed([f"kin:{k}" for k in self.kin_types] + [f"vision:{k}" for k in self.vis_types], split)
        self.realism = realism
        df = load_index(dirs) if df is None else df
        self.df = df[df["split"] == split].reset_index(drop=True) if split else df.reset_index(drop=True)
        self.emb_root, self.feat = emb_root, feat
        if require_emb:
            ok = self.df.apply(lambda r: os.path.exists(self._emb_path(r, emb_root)), axis=1)
            self.missing_emb = int((~ok).sum()); self.df = self.df[ok].reset_index(drop=True)
        self.p_corrupt = p_corrupt
        self.rng = np.random.default_rng(seed)
        self._plan = None
        self.kin_stats = kin_stats

    def _emb_path(self, r, root):
        return os.path.join(root, os.path.basename(os.path.normpath(r["dir"])), r["file"])

    def plan(self, demo_id):
        if self._plan is None: self._plan = h5py.File(PLAN_FILE, "r")     # opened per worker
        return self._plan[f"traj_{int(demo_id)}"]["actions"][:]

    def __len__(self):
        return len(self.df)

    def raw(self, i):
        r = self.df.iloc[i]
        with h5py.File(os.path.join(r["dir"], r["file"]), "r") as f:
            ep = {k: f[k][:].astype(np.float32) for k in KIN_KEYS}
            ep["img_steps"] = f["img_steps"][:]
        return r, ep

    def __getitem__(self, i):
        r, ep = self.raw(i)
        if self.realism: ep = realism_kin(ep, episode_rng(r["file"], SALT_KIN))     # §4.4, same noise every load
        mask_kin = np.zeros(len(ep["ft"]), bool); info = {}
        root = self.emb_root
        choices = [("kin", k) for k in self.kin_types] + [("vision", k) for k in self.vis_types]
        if choices and self.p_corrupt > 0 and self.rng.random() < self.p_corrupt:
            group, kind = choices[int(self.rng.integers(len(choices)))]
            check_allowed([f"{group}:{kind}"], self.split)
            if group == "kin":
                ep, m, info = corrupt(ep, "kin", kind, self.rng)
                mask_kin = np.any([m[k] for k in KIN_KEYS if k in m], axis=0)
            else:
                root = f"{self.emb_root}_{kind}"; info = dict(group="vision", kind=kind)
        with h5py.File(self._emb_path(r, root), "r") as g:
            if self.feat == "cls": vis = np.stack([g["base_cls"][:], g["hand_cls"][:]], 1)
            else: vis = np.stack([np.concatenate([g["base_cls"][:], g["base_mean"][:]], 1),
                                  np.concatenate([g["hand_cls"][:], g["hand_mean"][:]], 1)], 1)
        plan = self.plan(r["demo_id"])
        q = np.nan_to_num(ep["qpos"])
        kin = np.concatenate([ep[k] for k in KIN_KEYS], 1)
        kin = np.nan_to_num(kin)
        if self.kin_stats is not None: kin = (kin - self.kin_stats[0]) / self.kin_stats[1]
        ps = push_start(plan)
        return dict(vision=torch.from_numpy(vis.astype(np.float32)), vis_t=torch.from_numpy(ep["img_steps"]),
                    kin=torch.from_numpy(kin.astype(np.float32)), mask_kin=torch.from_numpy(mask_kin),
                    mask_vis=torch.zeros(len(vis), dtype=torch.bool),
                    push_start=-1 if ps is None else ps, stroke_ratio=float(stroke_ratio(q, plan)),
                    label_fail=int(r["label_fail"]), type_idx=TYPES.index(r["failure_type"]),
                    corrupted=int(bool(info)), file=r["file"])


def kin_stats(ds, n=300, seed=0):
    """Mean / std of the 33 kinesthetic channels over (up to n) train episodes. Call on the TRAIN split only."""
    rng = np.random.default_rng(seed); idx = rng.choice(len(ds), min(n, len(ds)), replace=False)
    x = np.concatenate([np.concatenate([ds.raw(i)[1][k] for k in KIN_KEYS], 1) for i in idx])
    return x.mean(0).astype(np.float32), (x.std(0) + 1e-6).astype(np.float32)


def collate(batch):
    """Pad to the longest episode in the batch; `len_kin` / `len_vis` give the true lengths."""
    out = {}
    for key, tkey in (("vision", "len_vis"), ("kin", "len_kin")):
        L = max(len(b[key]) for b in batch)
        x = torch.zeros((len(batch), L) + batch[0][key].shape[1:])
        for j, b in enumerate(batch): x[j, :len(b[key])] = b[key]
        out[key] = x; out[tkey] = torch.tensor([len(b[key]) for b in batch])
    for key, lk in (("mask_kin", "len_kin"), ("mask_vis", "len_vis"), ("vis_t", "len_vis")):
        L = int(out[lk].max()); x = torch.zeros((len(batch), L), dtype=batch[0][key].dtype)
        for j, b in enumerate(batch): x[j, :len(b[key])] = b[key]
        out[key] = x
    for key in ("push_start", "label_fail", "type_idx", "corrupted"):
        out[key] = torch.tensor([b[key] for b in batch])
    out["stroke_ratio"] = torch.tensor([b["stroke_ratio"] for b in batch], dtype=torch.float32)
    out["file"] = [b["file"] for b in batch]
    return out
