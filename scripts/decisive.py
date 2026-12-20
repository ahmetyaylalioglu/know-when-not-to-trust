"""Decisive experiment (handoff 16 Dec, order C4): Proposed vs Concat-Robust vs Rule+Health under
(a) kinesthetic calibration offset 0.5 / 1.5 / 3 deg (onset before the push, or during the push),
(b) cross-modal conflict (vision or kinesthetic group swapped from a test episode with the opposite label),
(c) camera blackout (both cameras, from a random onset), plus the clean test split. Seeds 0, 1, 2.

Training (Concat-Robust and Proposed, identical augmentation): per epoch every train item is redrawn with
modality dropout (one group missing, p = 0.3 in total) and a train-seen corruption (p = 0.3; corruption_split.TRAIN_SEEN:
kin dropout / noise / spikes, vision blackout / noise / blur from the corrupted-variant caches when present).
Held-out kinds (calibration offset, conflict) are applied to the test split only (check_allowed).
Thresholds on validation only: Concat-Robust tau_p (max F1, val mixture); Proposed tau_u at 90 % coverage on CLEAN
validation items (u = max(p_corrupted, normal cdf of the z-scored log residual)), then tau_p on the val-mixture items
it keeps. (First version: tau_u at 90 % coverage of the val mixture with a percentile residual; the percentile
saturates at 1 and half the mixture is corrupted, so tau_u reached 1.0 and two of three seeds never abstained.); Rule+Health on clean val (src/eval/rule_health.py).
Writes results/decisive/results.json and summary.md.
Usage: python scripts/decisive.py [--seeds 0 1 2] [--epochs 40] [--models concat_robust proposed rule]"""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn.functional as Fn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from data.dataset import EpisodeDataset, load_index, kin_stats, collate, class_weights, TYPES, KIN_KEYS
from data.corrupt import realism_kin, episode_rng, SALT_KIN, corrupt, CALIB_LEVELS_DEG
from data.corruption_split import TRAIN_SEEN, check_allowed
from data.features import push_start
from data.kinematics import tcp_position
from models.baselines import Baseline
from models.proposed import Proposed
from eval.metrics import pick_threshold, evaluate, aurc
from eval.rule_health import RuleHealth, features as rule_features

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2]); ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--bs", type=int, default=64); ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--models", nargs="+", default=["concat_robust", "proposed", "rule"])
ap.add_argument("--dirs", nargs="+", default=["data/day2", "data/day2_obstructed"])
ap.add_argument("--emb", default="data/emb/dinov2s"); ap.add_argument("--out", default="results/decisive")
ap.add_argument("--coverage", type=float, default=0.9); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--reuse", action="store_true", help="load saved models from <out>/models instead of training")
ap.add_argument("--train_types", nargs="+", default=None, help="failure types kept for training (all by default)")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(a.out, exist_ok=True)
P_DROP, P_CORR, LAM = 0.3, 0.3, (0.3, 0.3, 0.1)

# ------------------------------------------------------------------ data
df = load_index(a.dirs)
sets = {s: EpisodeDataset(a.dirs, s, df=df, emb_root=a.emb) for s in ("train", "val", "test")}
ST = kin_stats(sets["train"])
_fk = {}
def plan_info(ds, demo_id):
    if demo_id not in _fk:
        plan = ds.plan(demo_id); ps = push_start(plan); ps = 0 if ps is None else ps
        _fk[demo_id] = (ps, float(np.linalg.norm(tcp_position(plan[-1, :7]) - tcp_position(plan[ps, :7]))), len(plan))
    return _fk[demo_id]

VIS_KINDS = [k for k in ("noise", "blur") if os.path.isdir(f"{a.emb}_{k}")]
def load_emb(root, r):
    import h5py
    p = os.path.join(root, os.path.basename(os.path.normpath(r["dir"])), r["file"])
    if not os.path.exists(p): return None
    with h5py.File(p, "r") as g: return np.stack([g["base_cls"][:], g["hand_cls"][:]], 1).astype(np.float32)

def load_items(split):
    ds = sets[split]; out = []
    n = len(ds) if not a.limit else min(a.limit, len(ds))
    for i in range(n):
        r, ep = ds.raw(i)
        ep = realism_kin(ep, episode_rng(r["file"], SALT_KIN))
        ps, cmd, Tp = plan_info(ds, r["demo_id"])
        vis = {"clean": load_emb(a.emb, r)}
        for k in VIS_KINDS:
            v = load_emb(f"{a.emb}_{k}", r)
            if v is not None: vis[k] = v
        out.append(dict(raw={k: ep[k] for k in KIN_KEYS}, img_steps=ep["img_steps"], vis=vis, ps=ps, cmd_len=cmd, T_plan=Tp,
                        label=int(r["label_fail"]), type_idx=TYPES.index(r["failure_type"]), file=r["file"]))
    return out

t0 = time.time()
items = {s: load_items(s) for s in ("train", "val", "test")}
for k in list(VIS_KINDS):                     # use a vision variant only if its cache covers (almost) every train item
    cov = np.mean([k in it["vis"] for it in items["train"]])
    if cov < 0.99: VIS_KINDS.remove(k); print(f"vision variant {k}: cache covers {cov:.0%} of train, not used", flush=True)
for s in items:
    for it in items[s]: it["vis"] = {k: v for k, v in it["vis"].items() if k == "clean" or k in VIS_KINDS}
if a.train_types:
    keep = set(a.train_types) | {"nominal"}
    items["train"] = [it for it in items["train"] if TYPES[it["type_idx"]] in keep]
print({s: len(v) for s, v in items.items()}, "vision variants:", VIS_KINDS, f"load {time.time() - t0:.0f} s", flush=True)

def black_embedding():
    from cache_embeddings import load_encoder, embed
    enc = load_encoder(dev); c, _ = embed(enc, np.zeros((1, 128, 128, 3), np.uint8), dev, 1)
    del enc; torch.cuda.empty_cache(); return np.repeat(c.astype(np.float32), 2, 0)        # (2, 384): same for both cams
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
BLACK = black_embedding()

def make(it, raw, vis, mask_vis, corrupted):
    kin = np.concatenate([raw[k] for k in KIN_KEYS], 1).astype(np.float32)
    mask_kin = np.isnan(kin).any(1)
    kin = (np.nan_to_num(kin) - ST[0]) / ST[1]
    return dict(vision=torch.from_numpy(vis.astype(np.float32)), vis_t=torch.from_numpy(it["img_steps"]),
                kin=torch.from_numpy(kin.astype(np.float32)), mask_kin=torch.from_numpy(mask_kin),
                mask_vis=torch.from_numpy(mask_vis), push_start=it["ps"], stroke_ratio=0.0,
                label_fail=it["label"], type_idx=it["type_idx"], corrupted=int(corrupted), file=it["file"])

SEEN = sorted(n for n in TRAIN_SEEN if not n.startswith("vision:") or n.split(":")[1] in VIS_KINDS + ["blackout"])
def blackout(vis, rng, cams=None, onset=None):
    v = vis.copy(); n = len(v); t = int((rng.uniform(0.0, 0.8) if onset is None else onset) * n)
    cams = cams if cams is not None else [[0], [1], [0, 1]][int(rng.integers(3))]
    for c in cams: v[t:, c] = BLACK[c]
    m = np.zeros(n, bool); m[t:] = len(cams) == 2
    return v, m

def augment(it, rng):
    raw, vis = it["raw"], it["vis"]["clean"]; mv = np.zeros(len(vis), bool); corrupted = False
    if rng.random() < P_CORR:
        name = SEEN[int(rng.integers(len(SEEN)))]; check_allowed([name], "train"); g, kind = name.split(":")
        if g == "kin": raw, _, _ = corrupt(raw, "kin", kind, rng)
        elif kind == "blackout" or kind not in it["vis"]: vis, mv = blackout(vis, rng)    # variant not cached: blackout
        else: vis = it["vis"][kind]
        corrupted = True
    u = rng.random()
    if u < P_DROP / 2: vis = np.zeros_like(vis); mv = np.ones(len(vis), bool); corrupted = True
    elif u < P_DROP: raw = {k: np.full_like(v, np.nan) for k, v in raw.items()}; corrupted = True
    return make(it, raw, vis, mv, corrupted), raw, vis

def batches(xs, shuffle=False, rng=None):
    idx = rng.permutation(len(xs)) if shuffle else np.arange(len(xs))
    for i in range(0, len(idx), a.bs):
        b = collate([xs[j] for j in idx[i:i + a.bs]])
        yield {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}

@torch.no_grad()
def predict(m, xs):
    m.eval(); out = {k: [] for k in ("p", "corr", "c", "g_v", "g_k")}
    for b in batches(xs):
        o = m(b)
        if isinstance(o, dict):
            out["p"].append(torch.sigmoid(o["fail"]).cpu()); out["corr"].append(torch.sigmoid(o["corr"]).cpu())
            out["c"].append(o["c"].cpu()); out["g_v"].append(o["g_v"].cpu()); out["g_k"].append(o["g_k"].cpu())
        else: out["p"].append(torch.sigmoid(o).cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items() if v}

# fixed validation mixture (same augmentation distribution as training, fixed rng): early stopping and thresholds
rv = np.random.default_rng(123)
VAL_MIX = [augment(it, rv)[0] for it in items["val"]]
VAL_CLEAN = [make(it, it["raw"], it["vis"]["clean"], np.zeros(len(it["vis"]["clean"]), bool), False) for it in items["val"]]
y_val = np.array([x["label_fail"] for x in VAL_MIX])

def train(kind, seed):
    torch.manual_seed(seed); np.random.seed(seed); rng = np.random.default_rng(seed)
    m = (Baseline("concat", use_mask=True) if kind == "concat_robust" else Proposed()).to(dev)
    w = class_weights(df[df.split == "train"]).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-2)
    from sklearn.metrics import roc_auc_score
    best = (-1, None, 0); t0 = time.time()
    for ep in range(a.epochs):
        m.train(); xs = [augment(it, rng)[0] for it in items["train"]]; tot = 0
        for b in batches(xs, True, rng):
            y = b["label_fail"].float(); o = m(b)
            if isinstance(o, dict):
                lf = (Fn.binary_cross_entropy_with_logits(o["fail"], y, reduction="none") * w[b["label_fail"]]).mean()
                lt = Fn.cross_entropy(o["type"], b["type_idx"])
                lc = Fn.binary_cross_entropy_with_logits(o["corr"], b["corrupted"].float())
                clean = b["corrupted"] == 0
                lk = o["c"][clean].mean() if clean.any() else o["c"].sum() * 0
                loss = lf + LAM[0] * lt + LAM[1] * lc + LAM[2] * lk
            else:
                loss = (Fn.binary_cross_entropy_with_logits(o, y, reduction="none") * w[b["label_fail"]]).mean()
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(y)
        auc = roc_auc_score(y_val, predict(m, VAL_MIX)["p"])
        if auc > best[0]: best = (auc, {k: v.clone() for k, v in m.state_dict().items()}, ep)
        if ep - best[2] >= 8: break
    m.load_state_dict(best[1])
    print(f"  {kind} seed {seed}: best epoch {best[2]}, val-mix AUROC {best[0]:.4f}, {time.time() - t0:.0f} s", flush=True)
    return m, dict(best_epoch=best[2], val_auroc=best[0], train_s=round(time.time() - t0, 1),
                   params=sum(p.numel() for p in m.parameters() if p.requires_grad))

class Decider:
    """Thresholds from validation; decide(pred) -> p, abstain mask, confidence for AURC."""
    def __init__(self, kind, m):
        self.kind = kind; pv = predict(m, VAL_MIX)
        if kind == "proposed":
            pc = predict(m, VAL_CLEAN); self.c_ref = np.sort(pc["c"])
            lc = np.log(pc["c"] + 1e-9); self.mu, self.sd = float(lc.mean()), float(lc.std() + 1e-9)
            self.tau_u = float(np.quantile(self.u(pc), a.coverage))       # coverage target on CLEAN validation items
            keep = self.u(pv) <= self.tau_u
            self.tau_p = pick_threshold(pv["p"][keep], y_val[keep])
        else:
            self.tau_p = pick_threshold(pv["p"], y_val)
    def u(self, pr):
        from scipy.stats import norm                                     # z-score of log c on clean val: no saturation
        return np.maximum(pr["corr"], norm.cdf((np.log(pr["c"] + 1e-9) - self.mu) / self.sd))
    def decide(self, pr):
        if self.kind == "proposed":
            u = self.u(pr); return pr["p"], u > self.tau_u, 1 - u
        return pr["p"], np.zeros(len(pr["p"]), bool), None

# ------------------------------------------------------------------ test conditions (fixed rng per condition)
def conditions():
    te = items["test"]; out = {"clean": [(it, it["raw"], it["vis"]["clean"], np.zeros(len(it["vis"]["clean"]), bool)) for it in te]}
    check_allowed(["kin:calibration_offset", "conflict:vision", "conflict:kin"], "test")
    for li, deg in enumerate(CALIB_LEVELS_DEG):
        sev = (li + 0.5) / 3
        for regime in ("prepush", "push"):
            rng = np.random.default_rng(2000 + 10 * li + (regime == "push")); xs = []
            for it in te:
                T = len(it["raw"]["qpos"])
                if regime == "prepush": on = rng.uniform(0.1, 0.95) * it["ps"] / T
                else: on = (it["ps"] + rng.uniform(0.1, 0.5) * max(it["T_plan"] - 1 - it["ps"], 1)) / T
                raw, _, _ = corrupt(it["raw"], "kin", "calibration_offset", rng, onset_frac=min(on, 0.98), severity=sev)
                xs.append((it, raw, it["vis"]["clean"], np.zeros(len(it["vis"]["clean"]), bool)))
            out[f"calib_{deg:g}deg_{regime}"] = xs
    for g in ("vision", "kin"):
        rng = np.random.default_rng(3000 + (g == "kin")); xs = []
        for it in te:
            pool = [d for d in te if d["label"] != it["label"]]; d = pool[int(rng.integers(len(pool)))]
            if g == "vision":
                n = len(it["vis"]["clean"]); idx = np.round(np.linspace(0, len(d["vis"]["clean"]) - 1, n)).astype(int)
                xs.append((it, it["raw"], d["vis"]["clean"][idx].copy(), np.zeros(n, bool)))
            else:
                T = len(it["raw"]["qpos"]); idx = np.round(np.linspace(0, len(d["raw"]["qpos"]) - 1, T)).astype(int)
                xs.append((it, {k: v[idx].copy() for k, v in d["raw"].items()}, it["vis"]["clean"], np.zeros(len(it["vis"]["clean"]), bool)))
        out[f"conflict_{g}"] = xs
    rng = np.random.default_rng(4000); xs = []
    for it in te:
        v, mv = blackout(it["vis"]["clean"], rng, cams=[0, 1], onset=rng.uniform(0.2, 0.8)); xs.append((it, it["raw"], v, mv))
    out["blackout"] = xs
    return out

COND = conditions()
COND_X = {c: [make(it, raw, vis, mv, c != "clean") for it, raw, vis, mv in xs] for c, xs in COND.items()}
types_test = np.array([TYPES[it["type_idx"]] for it in items["test"]])
y_test = np.array([it["label"] for it in items["test"]])

def metrics(p, ab, t, conf, extra=None):
    r = evaluate(p, y_test, t, ab)
    if conf is not None: r["aurc"] = aurc(p, y_test, t, conf=conf)
    pred = p >= t; r["silent_per_type"] = {k: float((pred[types_test == k] == 0)[~ab[types_test == k]].sum() / max((types_test == k).sum(), 1))
                                           for k in TYPES if k != "nominal"}
    r["unreliable_rate_nominal"] = float(ab[y_test == 0].mean()); r["unreliable_rate_fail"] = float(ab[y_test == 1].mean())
    if extra: r.update(extra)
    return r

PREV = json.load(open(f"{a.out}/results.json")) if a.reuse and os.path.exists(f"{a.out}/results.json") else {}
results = {"config": dict(seeds=a.seeds, coverage=a.coverage, p_drop=P_DROP, p_corr=P_CORR, lambdas=LAM, train_seen_used=SEEN,
                          n=({s: len(v) for s, v in items.items()}))}
if "rule" in a.models:
    rh = RuleHealth().fit([rule_features(it, it["raw"], it["vis"]["clean"], BLACK) for it in items["val"]], [it["label"] for it in items["val"]])
    res = {}
    for c, xs in COND.items():
        F = [rule_features(it, raw, vis, BLACK) for it, raw, vis, mv in xs]
        ab = rh.unhealthy(F); p = rh.score(F)
        from collections import Counter
        why = Counter(k for f, u in zip(F, ab) if u for k in rh.which(f))
        res[c] = metrics(p, ab, rh.tau, None, dict(health_reasons=dict(why)))
    results["rule"] = {"thresholds": {k: float(v) for k, v in rh.th.items()} | {"tau": rh.tau, "ratio_nom": rh.ratio_nom, "held_nom": rh.held_nom}, "seed_all": res}
    print("rule done", flush=True)
for kind in [k for k in a.models if k != "rule"]:
    results[kind] = {}
    for seed in a.seeds:
        mp = f"{a.out}/models/{kind}_s{seed}.pt"
        if a.reuse and os.path.exists(mp):
            m = (Baseline("concat", use_mask=True) if kind == "concat_robust" else Proposed()).to(dev)
            m.load_state_dict(torch.load(mp, map_location=dev))
            info = PREV[kind][f"seed_{seed}"]["info"]; print(f"  {kind} seed {seed}: reused {mp}", flush=True)
        else: m, info = train(kind, seed)
        d = Decider(kind, m); res = {}
        for c, xs in COND_X.items():
            pr = predict(m, xs); p, ab, conf = d.decide(pr)
            extra = {k: float(pr[k].mean()) for k in ("c", "g_v", "g_k", "corr") if k in pr}
            if "c" in pr: extra["c_pct_mean"] = float((np.searchsorted(d.c_ref, pr["c"]) / len(d.c_ref)).mean())
            res[c] = metrics(p, ab, d.tau_p, conf, extra)
        results[kind][f"seed_{seed}"] = dict(info=info, tau_p=d.tau_p, tau_u=getattr(d, "tau_u", None), conditions=res)
        if kind == "proposed":                      # risk-coverage at several coverage targets (analysis)
            pc = predict(m, VAL_CLEAN); uc = d.u(pc); rc = {}
            for cov in (0.8, 0.9, 0.95, 0.99):
                tu = float(np.quantile(uc, cov)); rc[str(cov)] = {}
                for c, xs in COND_X.items():
                    pr = predict(m, xs); ab = d.u(pr) > tu; p = pr["p"]
                    rc[str(cov)][c] = dict(abstain=float(ab.mean()), silent=float(((p < d.tau_p) & (y_test == 1) & ~ab).sum() / max((y_test == 1).sum(), 1)),
                                           false_alarm=float(((p >= d.tau_p) & (y_test == 0) & ~ab).sum() / max((y_test == 0).sum(), 1)))
            results[kind][f"seed_{seed}"]["coverage_sweep"] = rc
        os.makedirs(f"{a.out}/models", exist_ok=True); torch.save(m.state_dict(), f"{a.out}/models/{kind}_s{seed}.pt")
        json.dump(results, open(f"{a.out}/results.json", "w"), indent=1)
json.dump(results, open(f"{a.out}/results.json", "w"), indent=1)

# ------------------------------------------------------------------ summary table
KEYS = ("auroc", "silent_failure_rate", "false_alarm_rate", "abstain_rate", "aurc")
lines = ["| Condition | Model | " + " | ".join(KEYS) + " |", "|---|---|" + "---|" * len(KEYS)]
for c in COND:
    for kind in [k for k in ("rule", "concat_robust", "proposed") if k in results]:
        runs = [results[kind]["seed_all"][c]] if kind == "rule" else [v["conditions"][c] for v in results[kind].values()]
        cells = []
        for k in KEYS:
            x = np.array([r[k] for r in runs]); cells.append(f"{x.mean():.3f}" + (f" ± {x.std():.3f}" if len(x) > 1 else ""))
        lines.append(f"| {c} | {kind} | " + " | ".join(cells) + " |")
open(f"{a.out}/summary.md", "w", encoding="utf-8").write("\n".join(lines) + "\n"); print("\n".join(lines))
