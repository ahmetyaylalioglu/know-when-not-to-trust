"""Shortcut test (first stored frame, before any motion): can a failure type be told from nominal by the frozen
DINOv2-S/14 CLS embedding of the FIRST stored frame of the scene (base) or wrist (hand) camera? Expected ~0.5 for
every type; clearly above 0.5 means the scene itself gives the label away (e.g. a visible obstruction).
Same one-cue logistic regression as scripts/separability.py, train split only, nominals deduped per seed,
5-fold StratifiedGroupKFold with groups = seed, so the nominal and the failure of one scene never sit on both sides
of a fold (with plain KFold identical first frames with opposite labels pushed AUROC below 0.5).
Reference: 95th percentile of the same CV AUROC over N_PERM label permutations (permuted within the same folds).
Usage: python scripts/shortcut_test.py data/day2 data/day2_obstructed -> results/shortcut_first_frame.csv"""
import csv, os, sys
import h5py, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from data.splits import split_of

EMB = "data/emb/dinov2s"; N_PERM = 20
dirs = sys.argv[1:] or ["data/day2", "data/day2_obstructed"]
types, seeds, X = [], [], {"base": [], "hand": []}; seen_nominal = set()
for d in dirs:
    for r in csv.DictReader(open(os.path.join(d, "index.csv"))):
        if split_of(int(r["seed"])) != "train": continue
        if r["failure_type"] == "nominal":
            if r["seed"] in seen_nominal: continue
            seen_nominal.add(r["seed"])
        with h5py.File(os.path.join(EMB, os.path.basename(os.path.normpath(d)), r["file"])) as g:
            for cam in X: X[cam].append(g[f"{cam}_cls"][0].astype(np.float32))
        types.append(r["failure_type"]); seeds.append(int(r["seed"]))
types, seeds = np.array(types), np.array(seeds)
print("train episodes", len(types))
out = []
for t in sorted(set(types) - {"nominal"}):
    m = (types == "nominal") | (types == t); y = (types[m] == t).astype(int)
    for cam, x in X.items():
        x = np.stack(x)[m]
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
        folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(x, y, seeds[m]))
        cv_auc = lambda yy: roc_auc_score(yy, cross_val_predict(clf, x, yy, cv=folds, method="predict_proba")[:, 1])
        rng = np.random.default_rng(0); null = [cv_auc(rng.permutation(y)) for _ in range(N_PERM)]
        out.append(dict(failure_type=t, camera=cam, n_nominal=int((y == 0).sum()), n_failure=int(y.sum()),
                        first_frame_cv_auroc=round(cv_auc(y), 3), null_p95=round(float(np.percentile(null, 95)), 3)))
        print(out[-1], flush=True)
with open("results/shortcut_first_frame.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
print("saved results/shortcut_first_frame.csv")
