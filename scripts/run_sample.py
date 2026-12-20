"""CPU example on sample_data/ (12 test episodes, 2 per type; frozen seed-3 models; thresholds chosen on validation).
Runs Concat-Robust and the proposed model (decision rules v1 and v2) on: clean inputs, a camera blackout from mid
episode, and a cross-modal conflict (the vision stream of an episode with the opposite label).
    python scripts/run_sample.py"""
import json, os, sys
import numpy as np, torch
from scipy.stats import norm
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from models.baselines import Baseline
from models.proposed import Proposed


def collate(batch):
    """Same padding as src/data/dataset.py: collate (kept here so the example needs only torch, numpy and scipy)."""
    out = {}
    for key, tkey in (("vision", "len_vis"), ("kin", "len_kin")):
        L = max(len(b[key]) for b in batch); x = torch.zeros((len(batch), L) + batch[0][key].shape[1:])
        for j, b in enumerate(batch): x[j, :len(b[key])] = b[key]
        out[key] = x; out[tkey] = torch.tensor([len(b[key]) for b in batch])
    for key, lk in (("mask_kin", "len_kin"), ("mask_vis", "len_vis"), ("vis_t", "len_vis")):
        L = int(out[lk].max()); x = torch.zeros((len(batch), L), dtype=batch[0][key].dtype)
        for j, b in enumerate(batch): x[j, :len(b[key])] = b[key]
        out[key] = x
    for key in ("push_start", "label_fail", "type_idx", "corrupted"): out[key] = torch.tensor([b[key] for b in batch])
    out["stroke_ratio"] = torch.tensor([b["stroke_ratio"] for b in batch], dtype=torch.float32); out["file"] = [b["file"] for b in batch]
    return out
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sample_data")
meta = json.load(open(f"{D}/meta.json")); Z = np.load(f"{D}/episodes.npz"); n = len(meta["episodes"])
def ep(i, vision=None):
    v = Z[f"ep{i}_vision"] if vision is None else vision
    return dict(vision=torch.from_numpy(v), vis_t=torch.from_numpy(Z[f"ep{i}_vis_t"]), kin=torch.from_numpy(Z[f"ep{i}_kin"]),
                mask_kin=torch.zeros(len(Z[f"ep{i}_kin"]), dtype=torch.bool), mask_vis=torch.zeros(len(v), dtype=torch.bool),
                push_start=int(Z[f"ep{i}_push_start"]), stroke_ratio=0.0, label_fail=0, type_idx=0, corrupted=0, file="")
bn = Z["black"] / np.linalg.norm(Z["black"], axis=-1, keepdims=True)
def vis_missing(v): vn = v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-6); return float((vn * bn[None]).sum(-1).max()) > meta["th_black"]
def blackout(i):
    v = Z[f"ep{i}_vision"].copy(); v[len(v) // 2:] = Z["black"]; return v
def resample(v, n): return v[np.round(np.linspace(0, len(v) - 1, n)).astype(int)].copy()   # donor stream to this episode's length
labels = [e["label"] for e in meta["episodes"]]
donor = [next(j for j in range(n) if labels[j] != labels[i] and j != i) for i in range(n)]
CONDS = {"clean": [ep(i) for i in range(n)], "camera blackout": [ep(i, blackout(i)) for i in range(n)],
         "conflict (vision of an opposite-label episode)": [ep(i, resample(Z[f"ep{donor[i]}_vision"], len(Z[f"ep{i}_vision"]))) for i in range(n)]}
cr = Baseline("concat", use_mask=True); cr.load_state_dict(torch.load(f"{D}/concat_robust_s3.pt", map_location="cpu")); cr.eval()
pm = Proposed(); pm.load_state_dict(torch.load(f"{D}/proposed_s3.pt", map_location="cpu")); pm.eval()
P = meta["proposed"]
def show(r): return "FAIL" if r else "ok"
for cname, xs in CONDS.items():
    print(f"\n== {cname} ==")
    print(f"{'episode':34s} {'truth':6s} {'Concat-Robust':14s} {'Proposed v1':14s} {'Proposed v2':14s}")
    with torch.no_grad():
        b = collate(xs); oc = cr(b); pc = torch.sigmoid(oc["fail"] if isinstance(oc, dict) else oc).numpy().ravel(); o = pm(b)
    p = torch.sigmoid(o["fail"]).numpy().ravel(); u = np.maximum(torch.sigmoid(o["corr"]).numpy().ravel(),
                                                              norm.cdf((np.log(o["c"].numpy().ravel() + 1e-9) - P["mu"]) / P["sd"]))
    for i, x in enumerate(xs):
        ab1 = u[i] > P["tau_u"]; mv = vis_missing(x["vision"].numpy()); ab2 = False if mv else ab1
        d1 = "UNRELIABLE" if ab1 else show(p[i] >= P["tau_p"]); d2 = "UNRELIABLE" if ab2 else show(p[i] >= P["tau_p"])
        e = meta["episodes"][i]
        print(f"{e['type'] + ' ' + e['file'][:22]:34s} {show(e['label']):6s} {show(pc[i] >= meta['concat_robust']['tau_p']):14s} {d1:14s} {d2:14s}")
