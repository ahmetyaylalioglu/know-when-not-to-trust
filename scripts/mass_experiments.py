"""Unseen physical variation (docs/hypotheses_mass.md): peg mass x0.5 / x2 / x2.5 vs x1, same geometry and material.

shortcut  first-frame check: mass level from the first stored frame's embeddings (scene, wrist), multinomial
          logistic regression, StratifiedGroupKFold by seed, 20-permutation null. Must be at chance.
E1        mass level from clean inputs: vision-only, kinesthetic-only, concat (scripts' Baseline encoders, 4-class
          head), seeds 0 1 2; train / val / test by the usual seed split; x1 = the main data restricted to the same
          demos (0-249). Accuracy and confusion matrix on test.
E2        monitors trained on x1 only (the decisive experiment's saved models and Rule+Health fitted on x1 val) are
          tested on the test split of each mass level. Per level: AUROC, false-alarm, silent-failure and UNRELIABLE
          rates, mean consistency residual c (proposed); 95 % bootstrap CIs over test episodes (mean over seeds).
          H4 oracle (analysis only): Rule+Health thresholds re-fitted on the validation split of each mass level.
Usage: python scripts/mass_experiments.py --part shortcut|e1|e2 [--levels 0.5 2 2.5]"""
import argparse, glob, json, os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn, h5py
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data.dataset import EpisodeDataset, load_index, kin_stats, collate, TYPES, KIN_KEYS
from data.corrupt import realism_kin, episode_rng, SALT_KIN
from data.features import push_start
from data.kinematics import tcp_position
from models.baselines import Baseline
from models.proposed import Proposed
from eval.metrics import pick_threshold, evaluate
from eval.rule_health import RuleHealth, features as rule_features

ap = argparse.ArgumentParser()
ap.add_argument("--part", required=True); ap.add_argument("--levels", nargs="+", default=["0.5", "2", "2.5"])
ap.add_argument("--seeds", type=int, nargs="+", default=[3, 4, 5]); ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--out", default="results/mass"); ap.add_argument("--decisive", default="results/decisive_final")
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--within_type", default=None, help="E1 confound check: only this episode type, levels balanced per split")
ap.add_argument("--kinds", nargs="+", default=["vision", "kin", "concat"])
ap.add_argument("--probe", action="store_true", help="E1 with a linear probe on time-pooled features (small-n check)")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
X1_DIRS = ["data/day2", "data/day2_obstructed"]; MAX_DEMO = 250

def level_dirs(s): return sorted(d.replace("\\", "/") for d in glob.glob(f"data/mass_x{s}/*") if os.path.exists(f"{d}/index.csv"))
def emb_root(d):
    """x1 caches live in data/emb/dinov2s/<dir>; mass caches in data/emb/mass_x<s>/dinov2s/<subdir>."""
    if d in X1_DIRS: return "data/emb/dinov2s"
    return f"data/emb/{d.split('/')[1]}/dinov2s"

LEVELS = ["1"] + a.levels
def frame(level):
    if level == "1":
        df = load_index(X1_DIRS); return df[df.demo_id < MAX_DEMO].reset_index(drop=True)
    return load_index(level_dirs(level))

ST = None; _plan = h5py.File("data/demos/PegInsertionSide-v1/motionplanning/trajectory.h5", "r"); _fk = {}
def plan_info(did):
    if did not in _fk:
        plan = _plan[f"traj_{int(did)}"]["actions"][:]; ps = push_start(plan); ps = 0 if ps is None else ps
        _fk[did] = (ps, float(np.linalg.norm(tcp_position(plan[-1, :7]) - tcp_position(plan[ps, :7]))), len(plan))
    return _fk[did]

def load(level, split):
    df = frame(level); df = df[df.split == split]; out = []
    for _, r in df.iterrows():
        p = os.path.join(emb_root(r["dir"]), os.path.basename(os.path.normpath(r["dir"])), r["file"])
        if not os.path.exists(p): continue
        with h5py.File(os.path.join(r["dir"], r["file"]), "r") as f:
            ep = {k: f[k][:].astype(np.float32) for k in KIN_KEYS}; steps = f["img_steps"][:]
        ep = realism_kin(ep, episode_rng(r["file"], SALT_KIN))
        with h5py.File(p, "r") as g: vis = np.stack([g["base_cls"][:], g["hand_cls"][:]], 1).astype(np.float32)
        ps, cmd, Tp = plan_info(r["demo_id"])
        out.append(dict(raw=ep, img_steps=steps, vis=vis, ps=ps, cmd_len=cmd, T_plan=Tp, label=int(r["label_fail"]),
                        type_idx=TYPES.index(r["failure_type"]), file=r["file"], seed=int(r["seed"]), level=level))
    return out

def make(it, stats):
    kin = np.concatenate([it["raw"][k] for k in KIN_KEYS], 1).astype(np.float32); mk = np.isnan(kin).any(1)
    kin = (np.nan_to_num(kin) - stats[0]) / stats[1]
    return dict(vision=torch.from_numpy(it["vis"]), vis_t=torch.from_numpy(it["img_steps"]), kin=torch.from_numpy(kin.astype(np.float32)),
                mask_kin=torch.from_numpy(mk), mask_vis=torch.zeros(len(it["vis"]), dtype=torch.bool), push_start=it["ps"],
                stroke_ratio=0.0, label_fail=it["label"], type_idx=it["type_idx"], corrupted=0, file=it["file"])

def batches(xs, bs=64, shuffle=False, rng=None):
    idx = rng.permutation(len(xs)) if shuffle else np.arange(len(xs))
    for i in range(0, len(idx), bs):
        b = collate([xs[j] for j in idx[i:i + bs]]); yield {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}

# x1 kinesthetic normalisation: the same statistics as the decisive experiment (x1 train split)
def x1_stats():
    ds = EpisodeDataset(X1_DIRS, "train", df=load_index(X1_DIRS)); return kin_stats(ds)

# ------------------------------------------------------------------ shortcut test
if a.part == "shortcut":
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
    from sklearn.metrics import accuracy_score, roc_auc_score
    its = [it for L in LEVELS for s in ("train", "val", "test") for it in load(L, s) if TYPES[it["type_idx"]] != "mass_induced"]
    y = np.array([LEVELS.index(it["level"]) for it in its]); g = np.array([it["seed"] for it in its])
    res = {"n_per_level": {L: int((y == i).sum()) for i, L in enumerate(LEVELS)}}
    for ci, cam in enumerate(("scene", "wrist")):
        Xf = np.array([it["vis"][0, ci] for it in its])
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=0)
        def acc(yy):
            pr = cross_val_predict(LogisticRegression(max_iter=2000, C=0.1), Xf, yy, groups=g, cv=cv, method="predict_proba")
            return accuracy_score(yy, pr.argmax(1)), pr
        a0, pr = acc(y); rng = np.random.default_rng(0)
        null = [acc(rng.permutation(y))[0] for _ in range(20)]
        pair = {L: float(roc_auc_score((y[(y == 0) | (y == i)] == i), pr[(y == 0) | (y == i), i])) for i, L in enumerate(LEVELS) if i}
        res[cam] = dict(accuracy=float(a0), chance=float(np.bincount(y).max() / len(y)), null_p95=float(np.quantile(null, 0.95)), auroc_vs_x1=pair)
        print(cam, res[cam], flush=True)
    json.dump(res, open(f"{a.out}/shortcut_first_frame.json", "w"), indent=1)

# ------------------------------------------------------------------ E1: mass level from clean inputs
if a.part == "e1":
    from sklearn.metrics import accuracy_score, confusion_matrix
    st = x1_stats(); data = {s: [it for L in LEVELS for it in load(L, s) if TYPES[it["type_idx"]] != "mass_induced"] for s in ("train", "val", "test")}
    if a.within_type:                      # confound check: one episode type, the same number per level in each split
        rb = np.random.default_rng(0); lv = LEVELS[:]
        for s_ in data:
            byL = {L: [it for it in data[s_] if it["level"] == L and TYPES[it["type_idx"]] == a.within_type] for L in lv}
            n = min(len(v) for v in byL.values())
            data[s_] = [byL[L][i] for L in lv for i in rb.permutation(len(byL[L]))[:n]]
    lab = {s: np.array([LEVELS.index(it["level"]) for it in v]) for s, v in data.items()}
    X = {s: [make(it, st) for it in v] for s, v in data.items()}
    print({s: len(v) for s, v in X.items()}, flush=True)
    res = {"levels": LEVELS, "n": {s: np.bincount(lab[s], minlength=len(LEVELS)).tolist() for s in lab}}
    if a.probe:                            # linear probe: identical recipe for both modalities, deterministic
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.metrics import balanced_accuracy_score
        def feats(kind, x):
            k = x["kin"].numpy(); ps = int(x["push_start"])
            if kind == "kin": return np.concatenate([k.mean(0), k.std(0), k[:max(ps, 1)].mean(0)])   # whole episode + pre-push
            v = x["vision"].numpy().reshape(len(x["vision"]), -1); return np.concatenate([v.mean(0), v.std(0)])
        rb = np.random.default_rng(0)
        for kind in a.kinds:
            F = {s_: np.array([feats(kind, x) for x in X[s_]]) for s_ in X}; sc = StandardScaler().fit(F["train"])
            best = max(((balanced_accuracy_score(lab["val"], LogisticRegression(C=C, max_iter=5000).fit(sc.transform(F["train"]), lab["train"]).predict(sc.transform(F["val"]))), C)
                        for C in (0.001, 0.01, 0.1, 1.0, 10.0)), key=lambda t: (t[0], -t[1]))
            clf = LogisticRegression(C=best[1], max_iter=5000).fit(sc.transform(F["train"]), lab["train"]); pr = clf.predict(sc.transform(F["test"]))
            bs = [balanced_accuracy_score(lab["test"][i], pr[i]) for i in (rb.integers(0, len(pr), len(pr)) for _ in range(1000))]
            res[kind] = dict(C=best[1], val_bal_acc=float(best[0]), acc=float(accuracy_score(lab["test"], pr)), bal_acc=float(balanced_accuracy_score(lab["test"], pr)),
                             bal_acc_ci=[float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))], confusion=confusion_matrix(lab["test"], pr, labels=range(len(LEVELS))).tolist())
            print(kind, res[kind], flush=True)
        json.dump(res, open(f"{a.out}/e1_probe" + (f"_within_{a.within_type}" if a.within_type else "") + ".json", "w"), indent=1); sys.exit(0)
    for kind in a.kinds:
        res[kind] = {}
        for seed in a.seeds:
            torch.manual_seed(seed); rng = np.random.default_rng(seed)
            m = Baseline(kind).to(dev); d = 256 if kind == "concat" else 128
            m.head = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, len(LEVELS))).to(dev)
            w = torch.tensor(len(lab["train"]) / (len(LEVELS) * np.bincount(lab["train"], minlength=len(LEVELS)).clip(1)), dtype=torch.float32, device=dev)
            opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2); best = (-1, None, 0)
            def pred(xs):
                m.eval(); out = []
                with torch.no_grad():
                    for b in batches(xs): out.append(m(b).cpu())
                return torch.cat(out).numpy()
            for ep in range(a.epochs):
                m.train(); idx = rng.permutation(len(X["train"]))
                for i in range(0, len(idx), 64):
                    sel = idx[i:i + 64]; b = collate([X["train"][j] for j in sel]); b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
                    loss = Fn.cross_entropy(m(b), torch.tensor(lab["train"][sel], device=dev), weight=w)
                    opt.zero_grad(); loss.backward(); opt.step()
                va = accuracy_score(lab["val"], pred(X["val"]).argmax(1))
                if va > best[0]: best = (va, {k: v.clone() for k, v in m.state_dict().items()}, ep)
                if ep - best[2] >= 8: break
            m.load_state_dict(best[1]); pt = pred(X["test"]).argmax(1)
            res[kind][f"seed_{seed}"] = dict(val_acc=best[0], best_epoch=best[2], test_acc=float(accuracy_score(lab["test"], pt)),
                                             balanced_acc=float(np.mean([(pt[lab["test"] == i] == i).mean() for i in range(len(LEVELS)) if (lab["test"] == i).any()])),
                                             confusion=confusion_matrix(lab["test"], pt, labels=list(range(len(LEVELS)))).tolist())
            print(kind, seed, res[kind][f"seed_{seed}"]["test_acc"], res[kind][f"seed_{seed}"]["balanced_acc"], flush=True)
        json.dump(res, open(f"{a.out}/e1" + (f"_within_{a.within_type}" if a.within_type else "") + ".json", "w"), indent=1)

# ------------------------------------------------------------------ rejection breakdown (selection effect)
def rejection_breakdown():
    """Per mass level: kept / rejected counts by injected type x reason, from index.csv and rejected.csv.
    Reasons: 'injected failure still succeeded'; nominal failed with the 30 N guard stop ('nominal failed: guard stop,
    peg misaligned at the hole face') or without it ('nominal failed: no guard stop, peg lost or slipped');
    obstructed without a guard stop ('obstructed: guard did not fire'). Nominal failures of the test split are re-replayed
    as mass_induced (counted separately). x1: the main run (all demos, before nominal dedup)."""
    import pandas as pd
    from data.splits import split_of
    out = {}
    for L in LEVELS:
        dirs = X1_DIRS if L == "1" else [d for d in level_dirs(L) if not d.endswith("mass_induced")]
        kept = pd.concat([pd.read_csv(f"{d}/index.csv") for d in dirs]); rej = pd.concat([pd.read_csv(f"{d}/rejected.csv") for d in dirs if os.path.exists(f"{d}/rejected.csv")])
        if L == "1": kept, rej = kept[kept.demo_id < MAX_DEMO], rej[rej.demo_id < MAX_DEMO]
        def reason(r):
            if r.failure_type == "nominal":
                return "nominal failed: guard stop, peg misaligned at the hole face" if r.guard_step >= 0 else "nominal failed: no guard stop, peg lost or slipped"
            if r.failure_type == "obstructed" and not r.success_final: return "obstructed: guard did not fire"
            return "injected failure still succeeded"
        rows = {}
        for t in sorted(set(kept.failure_type) | set(rej.failure_type)):
            d = {"kept": int((kept.failure_type == t).sum())}
            for _, r in rej[rej.failure_type == t].iterrows(): d[reason(r)] = d.get(reason(r), 0) + 1
            rows[t] = d
        mi = rej[(rej.failure_type == "nominal")]; mi_test = mi[mi.seed.map(split_of) == "test"].drop_duplicates("seed")
        out[L] = dict(by_type=rows, nominal_failed_total=int(len(mi)), mass_induced_test=int(len(mi_test)))
    return out

if a.part == "rejections":
    R = rejection_breakdown(); json.dump(R, open(f"{a.out}/rejections.json", "w"), indent=1)
    lines = ["| Mass | Injected type | Kept | Rejected: reason (count) |", "|---|---|---|---|"]
    for L, v in R.items():
        for t, d in v["by_type"].items():
            rs = "; ".join(f"{k} ({n})" for k, n in d.items() if k != "kept") or "—"
            lines.append(f"| x{L} | {t} | {d['kept']} | {rs} |")
        lines.append(f"| x{L} | (nominal failures in test split → mass_induced) | {v['mass_induced_test']} | |")
    open(f"{a.out}/rejections.md", "w", encoding="utf-8").write("\n".join(lines) + "\n"); print("\n".join(lines))

# ------------------------------------------------------------------ E2: monitors trained on x1, tested per mass level
if a.part == "e2":
    from scipy.stats import norm
    from sklearn.metrics import roc_auc_score
    R = json.load(open(f"{a.decisive}/results.json")); st = x1_stats()
    black = None
    from cache_embeddings import load_encoder, embed
    enc = load_encoder(dev); c0, _ = embed(enc, np.zeros((1, 128, 128, 3), np.uint8), dev, 1); black = np.repeat(c0.astype(np.float32), 2, 0); del enc
    rh = RuleHealth(); th = dict(R["rule"]["thresholds"])
    rh.tau, rh.ratio_nom, rh.held_nom = th.pop("tau"), th.pop("ratio_nom"), th.pop("held_nom"); rh.th = th
    x1_val = load("1", "val"); x1_val_X = [make(it, st) for it in x1_val]
    test = {L: load(L, "test") for L in LEVELS}; val = {L: load(L, "val") for L in LEVELS}
    print({L: len(v) for L, v in test.items()}, flush=True)
    def predict(m, xs):
        m.eval(); out = {k: [] for k in ("p", "corr", "c")}
        with torch.no_grad():
            for b in batches(xs):
                o = m(b)
                if isinstance(o, dict):
                    out["p"].append(torch.sigmoid(o["fail"]).cpu()); out["corr"].append(torch.sigmoid(o["corr"]).cpu()); out["c"].append(o["c"].cpu())
                else: out["p"].append(torch.sigmoid(o).cpu())
        return {k: torch.cat(v).numpy() for k, v in out.items() if v}
    # per model, per level: per-seed predictions (p, abstain, c) for bootstrap
    P = {}
    for kind in ("concat_robust", "proposed"):
        P[kind] = {L: [] for L in LEVELS}
        for seed in a.seeds:
            m = (Baseline("concat", use_mask=True) if kind == "concat_robust" else Proposed()).to(dev)
            m.load_state_dict(torch.load(f"{a.decisive}/models/{kind}_s{seed}.pt", map_location=dev))
            info = R[kind][f"seed_{seed}"]; tau_p = info["tau_p"]
            if kind == "proposed":
                lc = np.log(predict(m, x1_val_X)["c"] + 1e-9); mu, sd = lc.mean(), lc.std() + 1e-9
            for L in LEVELS:
                pr = predict(m, [make(it, st) for it in test[L]])
                if kind == "proposed":
                    u = np.maximum(pr["corr"], norm.cdf((np.log(pr["c"] + 1e-9) - mu) / sd)); ab = u > info["tau_u"]
                else: ab = np.zeros(len(pr["p"]), bool)
                P[kind][L].append(dict(p=pr["p"], ab=ab, t=tau_p, c=pr.get("c")))
    P["rule"] = {}; oracle = {}
    for L in LEVELS:
        F = [rule_features(it, it["raw"], it["vis"], black) for it in test[L]]
        P["rule"][L] = [dict(p=rh.score(F), ab=rh.unhealthy(F), t=rh.tau, c=None)]
        Fv = [rule_features(it, it["raw"], it["vis"], black) for it in val[L]]
        ro = RuleHealth().fit(Fv, [it["label"] for it in val[L]]) if len(set(it["label"] for it in val[L])) > 1 else None
        if ro: oracle[L] = dict(p=ro.score(F), ab=ro.unhealthy(F), t=ro.tau, ratio_nom=ro.ratio_nom, held_nom=ro.held_nom, tau=ro.tau)
    def stats(runs, y, idx):
        out = []
        for r in runs:
            p, ab, t = r["p"][idx], r["ab"][idx], r["t"]; yy = y[idx]; pred = p >= t; f, n = yy == 1, yy == 0
            out.append([roc_auc_score(yy, p) if len(set(yy)) > 1 else np.nan, (n & pred & ~ab).sum() / max(n.sum(), 1),
                        (f & ~pred & ~ab).sum() / max(f.sum(), 1), ab.mean(), ab[n].mean() if n.any() else np.nan,
                        np.nanmean(r["c"][idx]) if r.get("c") is not None else np.nan])
        return np.nanmean(np.array(out, float), 0)
    NAMES = ("auroc", "false_alarm", "silent_failure", "unreliable", "unreliable_nominal", "c_mean")
    res = {"levels": LEVELS, "n_test": {}, "models": {}}
    rng = np.random.default_rng(0)
    for L in LEVELS:
        y = np.array([it["label"] for it in test[L]]); ty = np.array([TYPES[it["type_idx"]] for it in test[L]])
        res["n_test"][L] = {t: int((ty == t).sum()) for t in TYPES if (ty == t).any()}
    for kind in ("rule", "concat_robust", "proposed"):
        res["models"][kind] = {}
        for L in LEVELS:
            y = np.array([it["label"] for it in test[L]]); full = stats(P[kind][L], y, np.arange(len(y)))
            boots = np.array([stats(P[kind][L], y, rng.integers(0, len(y), len(y))) for _ in range(a.boot)])
            res["models"][kind][L] = {k: dict(mean=float(full[i]), ci95=[float(np.nanpercentile(boots[:, i], 2.5)), float(np.nanpercentile(boots[:, i], 97.5))])
                                      for i, k in enumerate(NAMES)}
            ty = np.array([TYPES[it["type_idx"]] for it in test[L]])
            res["models"][kind][L]["silent_per_type"] = {t: float(np.mean([((r["p"][ty == t] < r["t"]) & ~r["ab"][ty == t]).mean() for r in P[kind][L]]))
                                                         for t in TYPES[1:] if (ty == t).any()}
            res["models"][kind][L]["unreliable_per_type"] = {t: float(np.mean([r["ab"][ty == t].mean() for r in P[kind][L]])) for t in TYPES if (ty == t).any()}
            print(kind, L, {k: round(float(full[i]), 3) for i, k in enumerate(NAMES)}, flush=True)
    res["rule_oracle_per_level"] = {}
    for L, o in oracle.items():
        y = np.array([it["label"] for it in test[L]]); full = stats([o], y, np.arange(len(y)))
        res["rule_oracle_per_level"][L] = dict({k: float(full[i]) for i, k in enumerate(NAMES)}, ratio_nom=o["ratio_nom"], held_nom=o["held_nom"], tau=o["tau"])
    json.dump(res, open(f"{a.out}/e2.json", "w"), indent=1)
    lines = ["| Model | Mass | " + " | ".join(NAMES[:5]) + " | c (proposed) |", "|---|---|" + "---|" * 6]
    for kind in ("rule", "concat_robust", "proposed"):
        for L in LEVELS:
            r = res["models"][kind][L]
            lines.append(f"| {kind} | x{L} | " + " | ".join(f"{r[k]['mean']:.3f} [{r[k]['ci95'][0]:.3f}, {r[k]['ci95'][1]:.3f}]" for k in NAMES) + " |")
    lines += ["", "Silent-failure rate on mass_induced episodes (nominal replays that failed because of the mass):", ""]
    for kind in ("rule", "concat_robust", "proposed"):
        for L in LEVELS:
            r = res["models"][kind][L]
            if "mass_induced" in r["silent_per_type"]:
                lines.append(f"- {kind} x{L}: silent {r['silent_per_type']['mass_induced']:.3f}, UNRELIABLE {r['unreliable_per_type']['mass_induced']:.3f} (n = {res['n_test'][L]['mass_induced']})")
    lines += ["", "Rejection breakdown per mass level (selection effect of the label check):", ""]
    RB = rejection_breakdown(); json.dump(RB, open(f"{a.out}/rejections.json", "w"), indent=1)
    lines += ["| Mass | Injected type | Kept | Rejected: reason (count) |", "|---|---|---|---|"]
    for L, v in RB.items():
        for t, d in v["by_type"].items():
            lines.append(f"| x{L} | {t} | {d['kept']} | " + ("; ".join(f"{k} ({n})" for k, n in d.items() if k != "kept") or "—") + " |")
        lines.append(f"| x{L} | (nominal failures in test split → mass_induced) | {v['mass_induced_test']} | |")
    open(f"{a.out}/e2_summary.md", "w", encoding="utf-8").write("\n".join(lines) + "\n"); print("\n".join(lines))
