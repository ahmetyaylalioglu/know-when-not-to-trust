"""Decision rule v2 for the proposed model (designed after observing v1's failure mode on blackout, 20 Dec).
v1: UNRELIABLE if u = max(p_corrupted, cdf(z(log c))) > tau_u, whatever the cause.
v2: a modality is "missing" if its availability flag is set on any step or, for vision, a health check finds a
    black frame (cosine similarity of a frame embedding to the black-frame embedding above the largest clean
    validation value + margin). If exactly one modality is missing, the consistency check is skipped and the model
    decides from the remaining modality (its failure head was trained with modality dropout): no abstention.
    If both are missing: UNRELIABLE. If both are present: v1 unchanged (abstain only when present and inconsistent).
Same trained models and thresholds as the frozen decisive run; nothing is retrained or re-tuned on test.
--stage val: design check on VALIDATION items only (blackout, kin dropout: train-seen). --stage test: run once.
Reuses scripts/decisive.py (frozen) by executing its data / model section, unchanged.
Usage: python scripts/decision_v2.py --stage val|test [--run results/decisive_final] [--seeds 3 4 5]"""
import argparse, json, os, sys
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True, choices=["val", "test"])
ap.add_argument("--run", default="results/decisive_final"); ap.add_argument("--seeds", type=int, nargs="+", default=[3, 4, 5])
A = ap.parse_args()
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "decisive.py"), encoding="utf-8").read()
src = src[:src.index("PREV = json.load")]
sys.argv = ["decisive.py", "--seeds", *map(str, A.seeds), "--out", A.run, "--reuse"]
g = {"__name__": "decisive_v2", "__file__": os.path.join(os.path.dirname(os.path.abspath(__file__)), "decisive.py")}
exec(compile(src, "decisive.py", "exec"), g)
torch, Proposed, dev, predict, Decider, make, blackout = g["torch"], g["Proposed"], g["dev"], g["predict"], g["Decider"], g["make"], g["blackout"]
BLACK, items, evaluate = g["BLACK"], g["items"], g["evaluate"]
from data.corrupt import corrupt

bn = BLACK / np.linalg.norm(BLACK, axis=-1, keepdims=True)
def black_sim(vis):
    v = vis.numpy() if hasattr(vis, "numpy") else vis
    vn = v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-6); return float((vn * bn[None]).sum(-1).max())
TH_BLACK = max(black_sim(it["vis"]["clean"]) for it in items["val"]) + 0.02          # from clean validation only

def missing(xs):
    mv = np.array([bool(x["mask_vis"].any()) or black_sim(x["vision"]) > TH_BLACK for x in xs])
    mk = np.array([bool(x["mask_kin"].any()) for x in xs]); return mv, mk

def decide_v2(d, pr, xs):
    p, ab1, conf = d.decide(pr); mv, mk = missing(xs)
    ab2 = np.where(mv ^ mk, False, np.where(mv & mk, True, ab1)); return p, ab1, ab2

def sets(stage):
    if stage == "test":
        return g["COND_X"], np.array([it["label"] for it in items["test"]])
    rng = np.random.default_rng(5000); its = items["val"]; out = {}
    out["val_clean"] = [make(it, it["raw"], it["vis"]["clean"], np.zeros(len(it["vis"]["clean"]), bool), False) for it in its]
    xs = []
    for it in its:
        v, m = blackout(it["vis"]["clean"], rng, cams=[0, 1], onset=rng.uniform(0.2, 0.8)); xs.append(make(it, it["raw"], v, m, True))
    out["val_blackout"] = xs; xs = []
    for it in its:
        raw, _, _ = corrupt(it["raw"], "kin", "dropout", rng); xs.append(make(it, raw, it["vis"]["clean"], np.zeros(len(it["vis"]["clean"]), bool), True))
    out["val_kin_dropout"] = xs
    return out, np.array([it["label"] for it in its])

S, y = sets(A.stage); res = {"stage": A.stage, "th_black": TH_BLACK, "seeds": {}}
for seed in A.seeds:
    m = Proposed().to(dev); m.load_state_dict(torch.load(f"{A.run}/models/proposed_s{seed}.pt", map_location=dev))
    d = Decider("proposed", m); r = {}
    for c, xs in S.items():
        pr = predict(m, xs); p, ab1, ab2 = decide_v2(d, pr, xs)
        r[c] = {"v1": evaluate(p, y, d.tau_p, ab1), "v2": evaluate(p, y, d.tau_p, ab2)}
    res["seeds"][f"seed_{seed}"] = r
out = f"{A.run}/decision_v2_{A.stage}.json"; json.dump(res, open(out, "w"), indent=1)
print("| Condition | Rule | Silent failure | False alarm | Abstain |\n|---|---|---|---|---|")
for c in S:
    for v in ("v1", "v2"):
        x = np.array([[res["seeds"][s][c][v][k] for k in ("silent_failure_rate", "false_alarm_rate", "abstain_rate")] for s in res["seeds"]])
        print(f"| {c} | {v} | " + " | ".join(f"{a:.3f} ± {b:.3f}" for a, b in zip(x.mean(0), x.std(0))) + " |")
