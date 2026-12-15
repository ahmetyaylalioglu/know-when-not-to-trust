"""Separability check (BRIEF §6.5), train split only, before any training.
For each failure type: nominal vs that type, logistic regression on ONE cue, 5-fold stratified CV AUROC and
balanced accuracy, on the train split; folds are StratifiedGroupKFold with groups = seed, so the
nominal and the failure of one scene never sit on both sides of a fold:
  (a) proprio stroke length: |TCP position at the end - TCP position at the push start| (cm); the push start is
      taken from the robot's own plan (src/data/features.py), NOT from the head_x phase markers (privileged; plots only)
  (a2) plan-based stroke ratio: achieved / commanded push length, both from the robot's kinematics (joint readings
      and the plan's joint targets); removes the peg-length dependence of (a)
  (b) peak wrist |F| (N)
  (c) final wrist-camera frame -> frozen DINOv2-S/14 CLS embedding (384-d), standardised
Usage: python scripts/separability.py data/day2 data/day2_obstructed -> results/separability.csv"""
import csv, os, sys
import h5py, numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from data.splits import split_of, check_no_cross_split
import pandas as pd
from data.features import stroke_cm, stroke_ratio
PLAN = h5py.File("data/demos/PegInsertionSide-v1/motionplanning/trajectory.h5", "r")

dirs = sys.argv[1:] or ["data/day2", "data/day2_obstructed"]
rows = []; seen_nominal = set()
print("split check:", check_no_cross_split(pd.concat([pd.read_csv(os.path.join(d, "index.csv")) for d in dirs if os.path.exists(os.path.join(d, "index.csv"))])))
for d in dirs:
    if not os.path.exists(os.path.join(d, "index.csv")): continue
    for r in csv.DictReader(open(os.path.join(d, "index.csv"))):
        if split_of(int(r["seed"])) != "train": continue
        if r["failure_type"] == "nominal":                 # identical replays of duplicate demos: keep one per seed
            if r["seed"] in seen_nominal: continue
            seen_nominal.add(r["seed"])
        rows.append((d, r))
print("train episodes", len(rows))

from data.kinematics import tcp_positions
from data.corrupt import realism_kin, episode_rng, SALT_KIN
EMB = "data/emb/dinov2s"          # noisy-view cache (realism noise baked in), scripts/cache_embeddings.py
feat = {"stroke_cm": [], "stroke_ratio": [], "peak_F": [], "emb": []}; types = []; seeds = []
for d, r in rows:
    with h5py.File(os.path.join(d, r["file"])) as f:
        ep = {k: f[k][:].astype(np.float32) for k in ("ft", "qpos", "qvel", "tau")}
    ep = realism_kin(ep, episode_rng(r["file"], SALT_KIN))          # same §4.4 noise the models see
    plan = PLAN[f"traj_{int(r['demo_id'])}"]["actions"][:]
    feat["stroke_cm"].append(stroke_cm(tcp_positions(ep["qpos"]), plan)); feat["stroke_ratio"].append(stroke_ratio(ep["qpos"], plan))
    feat["peak_F"].append(float(np.linalg.norm(ep["ft"][:, :3], axis=1).max()))
    with h5py.File(os.path.join(EMB, os.path.basename(os.path.normpath(d)), r["file"])) as g:
        feat["emb"].append(g["hand_cls"][-1].astype(np.float32))
    types.append(r["failure_type"]); seeds.append(int(r["seed"]))
feat["emb"] = [np.stack(feat["emb"])]
X = {"a_stroke": np.array(feat["stroke_cm"])[:, None], "a2_stroke_ratio": np.array(feat["stroke_ratio"])[:, None], "b_peakF": np.array(feat["peak_F"])[:, None], "c_wristcam_dinov2": np.concatenate(feat["emb"])}
types = np.array(types); seeds = np.array(seeds)
out = []
for t in sorted(set(types) - {"nominal"}):
    m = (types == "nominal") | (types == t); y = (types[m] == t).astype(int)
    for name, x in X.items():
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=0)
        p = cross_val_predict(clf, x[m], y, cv=cv, groups=seeds[m], method="predict_proba")[:, 1]
        out.append(dict(failure_type=t, cue=name, n_nominal=int((y == 0).sum()), n_failure=int(y.sum()),
                        cv_auroc=round(roc_auc_score(y, p), 3), cv_bal_acc=round(balanced_accuracy_score(y, p > 0.5), 3)))
        print(out[-1], flush=True)
os.makedirs("results", exist_ok=True)
with open("results/separability.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
print("saved results/separability.csv")
