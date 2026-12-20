"""Train one baseline (vision | kin | concat) on clean inputs (realism noise on), one seed.
Data are preloaded once (small: frozen embeddings + 33-channel series). Early stopping on val AUROC; threshold
chosen on val (max F1); test metrics overall and per failure type. Writes results/baselines/<kind>_s<seed>.json.
--prefix f (0 < f < 1): early detection. Every episode (train, val, test) is cut at push_start + f x (commanded push
length) (--prefix_mode push, default; BRIEF §6.4), or at its first f of the control steps (--prefix_mode episode, the
first version); kin rows and the camera frames stored before the cut are kept; trained and tested on prefixes only.
Episode length is the plan length, equal for the nominal and failure replays of one demo, so it carries no label.
Usage: python scripts/train_baseline.py --kind concat --seed 0 [--prefix 0.5]"""
import argparse, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from data.dataset import EpisodeDataset, load_index, kin_stats, collate, class_weights
from models.baselines import Baseline
from eval.metrics import pick_threshold, evaluate, per_type

ap = argparse.ArgumentParser()
ap.add_argument("--kind", default="concat"); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--bs", type=int, default=64); ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--prefix", type=float, default=1.0)
ap.add_argument("--prefix_mode", default="push", choices=["push", "episode"],
                help="push: cut at push_start + f x commanded push length (default); episode: first f of the episode")
ap.add_argument("--dirs", nargs="+", default=["data/day2", "data/day2_obstructed"])
a = ap.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
df = load_index(a.dirs)
sets = {s: EpisodeDataset(a.dirs, s, df=df) for s in ("train", "val", "test")}
st = kin_stats(sets["train"]); [setattr(d, "kin_stats", st) for d in sets.values()]
t0 = time.time()
data = {s: [d[i] for i in range(len(d))] for s, d in sets.items()}
def cut(it, f):
    T = len(it["kin"])
    if a.prefix_mode == "push" and it["push_start"] >= 0:      # the plan ends with the push; episode length = plan length
        ps = it["push_start"]; n = min(T, ps + 1 + int(np.ceil(f * (T - 1 - ps))))
    else: n = max(1, int(np.ceil(f * T)))
    keep = it["vis_t"] < n; keep[0] = True
    it = dict(it); it["kin"], it["mask_kin"] = it["kin"][:n], it["mask_kin"][:n]
    for k in ("vision", "vis_t", "mask_vis"): it[k] = it[k][keep]
    return it
if a.prefix < 1: data = {s: [cut(it, a.prefix) for it in v] for s, v in data.items()}
print({s: len(v) for s, v in data.items()}, f"preload {time.time() - t0:.0f} s", flush=True)

def batches(items, shuffle, rng=None):
    idx = rng.permutation(len(items)) if shuffle else np.arange(len(items))
    for i in range(0, len(idx), a.bs):
        b = collate([items[j] for j in idx[i:i + a.bs]])
        yield {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}

@torch.no_grad()
def predict(m, items):
    m.eval(); ps, ys, ts = [], [], []
    for b in batches(items, False):
        ps.append(torch.sigmoid(m(b)).cpu()); ys.append(b["label_fail"].cpu()); ts.append(b["type_idx"].cpu())
    return torch.cat(ps).numpy(), torch.cat(ys).numpy(), torch.cat(ts).numpy()

m = Baseline(a.kind).to(dev)
w = class_weights(df[df.split == "train"]).to(dev)
opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-2)
rng = np.random.default_rng(a.seed); best = (-1, None, 0); t0 = time.time()
from sklearn.metrics import roc_auc_score
for ep in range(a.epochs):
    m.train(); tot = 0
    for b in batches(data["train"], True, rng):
        y = b["label_fail"].float(); logit = m(b)
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(logit, y, reduction="none") * w[b["label_fail"]]).mean()
        opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(y)
    pv, yv, _ = predict(m, data["val"]); auc = roc_auc_score(yv, pv)
    if auc > best[0]: best = (auc, {k: v.clone() for k, v in m.state_dict().items()}, ep)
    print(f"epoch {ep:2d} loss {tot / len(data['train']):.4f} val AUROC {auc:.4f}", flush=True)
    if ep - best[2] >= 8: break
m.load_state_dict(best[1])
pv, yv, _ = predict(m, data["val"]); t = pick_threshold(pv, yv)
pt, yt, tt = predict(m, data["test"])
from data.dataset import TYPES
res = dict(kind=a.kind, seed=a.seed, prefix=a.prefix, best_epoch=best[2], val_auroc=best[0], train_s=round(time.time() - t0, 1),
           params=sum(p.numel() for p in m.parameters() if p.requires_grad),
           test=evaluate(pt, yt, t), test_per_type=per_type(pt, yt, np.array(TYPES)[tt], t))
os.makedirs("results/baselines", exist_ok=True)
res["prefix_mode"] = a.prefix_mode
tag = (f"_p{round(a.prefix * 100)}" + ("_push" if a.prefix_mode == "push" else "")) if a.prefix < 1 else ""
json.dump(res, open(f"results/baselines/{a.kind}_s{a.seed}{tag}.json", "w"), indent=1)
print(json.dumps(res, indent=1))
