"""Build sample_data/: a small CPU-runnable example. Takes 2 test episodes per type (first by file name), stores the
model inputs exactly as scripts/decisive.py builds them (DINOv2 CLS of both cameras, normalised kinesthetic group),
the frozen seed-3 weights of Concat-Robust and the proposed model, and their validation-chosen thresholds.
Run once after scripts/decisive.py; then scripts/run_sample.py needs no simulator, no image encoder and no GPU."""
import json, os, sys, shutil
import numpy as np
RUN, SEED = "results/decisive_final", 3
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "decisive.py"), encoding="utf-8").read()
src = src[:src.index("PREV = json.load")]
sys.argv = ["decisive.py", "--seeds", str(SEED), "--out", RUN, "--reuse"]
g = {"__name__": "export", "__file__": os.path.join(os.path.dirname(os.path.abspath(__file__)), "decisive.py")}
exec(compile(src, "decisive.py", "exec"), g)
torch, Proposed, Baseline, dev, Decider, make, BLACK, items = g["torch"], g["Proposed"], g["Baseline"], g["dev"], g["Decider"], g["make"], g["BLACK"], g["items"]
from data.dataset import TYPES
out = "sample_data"; os.makedirs(out, exist_ok=True)
te = sorted(items["test"], key=lambda it: it["file"]); pick = []
for t in TYPES:
    pick += [it for it in te if TYPES[it["type_idx"]] == t][:2]
arr = {}
for i, it in enumerate(pick):
    x = make(it, it["raw"], it["vis"]["clean"], np.zeros(len(it["vis"]["clean"]), bool), False)
    for k in ("vision", "vis_t", "kin"): arr[f"ep{i}_{k}"] = x[k].numpy()
    arr[f"ep{i}_push_start"] = np.array(x["push_start"])
np.savez_compressed(f"{out}/episodes.npz", black=BLACK.astype(np.float32), **arr)
meta = dict(episodes=[dict(file=os.path.basename(it["file"]), type=TYPES[it["type_idx"]], label=int(it["label"])) for it in pick])
bn = BLACK / np.linalg.norm(BLACK, axis=-1, keepdims=True)
def black_sim(v): vn = v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-6); return float((vn * bn[None]).sum(-1).max())
meta["th_black"] = max(black_sim(it["vis"]["clean"]) for it in items["val"]) + 0.02
for kind in ("concat_robust", "proposed"):
    m = (Baseline("concat", use_mask=True) if kind == "concat_robust" else Proposed()).to(dev)
    m.load_state_dict(torch.load(f"{RUN}/models/{kind}_s{SEED}.pt", map_location=dev)); d = Decider(kind, m)
    meta[kind] = dict(tau_p=float(d.tau_p)) | (dict(tau_u=d.tau_u, mu=d.mu, sd=d.sd) if kind == "proposed" else {})
    shutil.copy(f"{RUN}/models/{kind}_s{SEED}.pt", f"{out}/{kind}_s{SEED}.pt")
json.dump(meta, open(f"{out}/meta.json", "w"), indent=1); print(json.dumps(meta, indent=1)[:800])
