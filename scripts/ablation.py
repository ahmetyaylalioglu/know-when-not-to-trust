"""Component ablation of the proposed model under the frozen decisive protocol (seeds 3, 4, 5; same data, epochs,
augmentation, early stopping and validation-only thresholds as scripts/decisive.py; each test condition run once).

Variants (the full models are the frozen ones in results/decisive_final/models, reloaded, not retrained):
  A  no gates         Proposed(use_gate=False): g_v = g_k = 1, z = z_v + z_k; everything else unchanged. Trained.
                      Decision rule v1 / v2 as for the full model (u = max(p_corrupted, cdf(z(log c)))).
  B  no consistency   Proposed(use_consistency=False): the residual c is 0, so the predictors get no gradient and the
                      consistency loss is 0 (the predictor weights stay unused). Trained. Abstains on the corrupted head
                      only: u = p_corrupted, tau_u = 90 % quantile of u on clean validation, tau_p (max F1) on the
                      validation-mixture items it keeps; rule v2 as for the full model.
  C  no abstention    the frozen full model, failure head only; tau_p = max F1 on the whole validation mixture (as for
                      Concat-Robust). Not retrained.
  D  unimodal         vision-only and kin-only, full episode, clean only: scripts/train_baseline.py --seed 3/4/5
                      (results/baselines/{vision,kin}_s{3,4,5}.json), read here for the table.
References recomputed with the frozen models: Proposed (full) v1 / v2 and Concat-Robust (checked against
results/decisive_final/results.json and results/sweep/results.json).
Conditions: clean, conflict_vision, conflict_kin, blackout, calib_3deg_push (decisive.py) and vision freeze 0.9,
vision noise 0.9, kin bias_drift 0.9 (built exactly as in scripts/sweep.py).
Writes results/ablation/results.json, results/ablation/summary.md, results/tables/ablation.{csv,tex};
trained variant weights in results/ablation/models/ (not tracked).
Usage: python scripts/ablation.py [--table_only]"""
import json, os, sys, time, csv
import numpy as np
T0 = time.time()
HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = [3, 4, 5]; RUN = "results/decisive_final"; OUT = "results/ablation"
TABLE_ONLY = "--table_only" in sys.argv
KEYS = ("auroc", "silent_failure_rate", "false_alarm_rate", "abstain_rate", "aurc")
CONDS = ["clean", "conflict_vision", "conflict_kin", "blackout", "calib_3deg_push",
         "vision:freeze@0.9", "vision:noise@0.9", "kin:bias_drift@0.9"]


def write_table(R):
    rows = [("Condition", "Model", "Seeds") + KEYS]
    for c in CONDS:
        for mname, per in R.items():
            runs = [v[c] for v in per.values() if c in v]
            if not runs: continue
            cells = []
            for k in KEYS:
                x = np.array([r[k] for r in runs], float)
                cells.append(f"{np.nanmean(x):.3f} ± {np.nanstd(x):.3f}")
            rows.append((c, mname, str(len(runs))) + tuple(cells))
    os.makedirs("results/tables", exist_ok=True)
    with open("results/tables/ablation.csv", "w", newline="", encoding="utf-8") as f: csv.writer(f).writerows(rows)
    esc = lambda x: x.replace("_", "\\_").replace("±", "$\\pm$").replace("@", " @ ")
    tex = ["\\begin{tabular}{llr" + "r" * len(KEYS) + "}", "\\toprule", " & ".join(esc(h) for h in rows[0]) + " \\\\", "\\midrule"]
    tex += [" & ".join(esc(x) for x in r) + " \\\\" for r in rows[1:]] + ["\\bottomrule", "\\end{tabular}"]
    open("results/tables/ablation.tex", "w", encoding="utf-8").write("\n".join(tex) + "\n")
    md = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])] + ["| " + " | ".join(r) + " |" for r in rows[1:]]
    open(f"{OUT}/summary.md", "w", encoding="utf-8").write("\n".join(md) + "\n")
    return md


def unimodal():
    R = {}
    for kind, name in (("vision", "D: vision-only"), ("kin", "D: kin-only")):
        for s in SEEDS:
            p = f"results/baselines/{kind}_s{s}.json"
            if not os.path.exists(p): print("missing", p, flush=True); continue
            t = json.load(open(p))["test"]
            R.setdefault(name, {})[f"seed_{s}"] = {"clean": {k: t[k] for k in KEYS}}
    return R


if TABLE_ONLY:
    R = json.load(open(f"{OUT}/results.json", encoding="utf-8"))["results"]
    R.update(unimodal()); print("\n".join(write_table(R))); sys.exit(0)

# ------------------------------------------------------------------ frozen decisive data / model section
src = open(os.path.join(HERE, "decisive.py"), encoding="utf-8").read()
src = src[:src.index("PREV = json.load")]
sys.argv = ["decisive.py", "--seeds", *map(str, SEEDS), "--out", RUN, "--reuse"]
g = {"__name__": "ablation", "__file__": os.path.join(HERE, "decisive.py")}
exec(compile(src, "decisive.py", "exec"), g)
torch, ProposedCls, Baseline, dev, predict, Decider, make = g["torch"], g["Proposed"], g["Baseline"], g["dev"], g["predict"], g["Decider"], g["make"]
items, BLACK, VAL_MIX, VAL_CLEAN, y_val, metrics, a = g["items"], g["BLACK"], g["VAL_MIX"], g["VAL_CLEAN"], g["y_val"], g["metrics"], g["a"]
from data.corrupt import corrupt, episode_rng
from data.corruption_split import check_allowed
from eval.metrics import pick_threshold
import h5py

FROZEN = json.load(open(f"{RUN}/results.json"))
assert g["VIS_KINDS"] == [] and g["SEEN"] == FROZEN["config"]["train_seen_used"], (g["VIS_KINDS"], g["SEEN"])
assert (a.epochs, a.bs, a.lr, a.coverage, g["P_DROP"], g["P_CORR"], list(g["LAM"])) == (40, 64, 1e-3, 0.9, FROZEN["config"]["p_drop"], FROZEN["config"]["p_corr"], FROZEN["config"]["lambdas"])

# ------------------------------------------------------------------ conditions
te = items["test"]
X = {c: g["COND_X"][c] for c in CONDS[:5]}
check_allowed(["vision:freeze", "kin:bias_drift"], "test")
s = 0.9; on = 0.8 - 0.6 * s                           # as scripts/sweep.py
xs = []
for it in te:
    v = it["vis"]["clean"].copy(); t = max(1, int(on * len(v))); v[t:] = v[t - 1]; xs.append(make(it, it["raw"], v, np.zeros(len(v), bool), True))
X["vision:freeze@0.9"] = xs
xs = []
for it in te:
    d = "day2_obstructed" if "obstructed" in it["file"] else "day2"
    with h5py.File(f"data/emb/sweep/dinov2s_noise_s0.9/{d}/{it['file']}", "r") as f:
        v = np.stack([f["base_cls"][:], f["hand_cls"][:]], 1).astype(np.float32)
    xs.append(make(it, it["raw"], v, np.zeros(len(v), bool), True))
X["vision:noise@0.9"] = xs
xs = []
for it in te:
    rng = episode_rng(it["file"], 9100 + int(s * 10)); o = float(episode_rng(it["file"], 9200).uniform(0.2, 0.8))
    raw, _, _ = corrupt(it["raw"], "kin", "bias_drift", rng, onset_frac=o, severity=s)
    xs.append(make(it, raw, it["vis"]["clean"], np.zeros(len(it["vis"]["clean"]), bool), True))
X["kin:bias_drift@0.9"] = xs

# rule v2 missing-modality check, as scripts/decision_v2.py
bn = BLACK / np.linalg.norm(BLACK, axis=-1, keepdims=True)
def black_sim(vis):
    v = vis.numpy() if hasattr(vis, "numpy") else vis
    vn = v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-6); return float((vn * bn[None]).sum(-1).max())
TH_BLACK = max(black_sim(it["vis"]["clean"]) for it in items["val"]) + 0.02
MISS = {c: (np.array([bool(x["mask_vis"].any()) or black_sim(x["vision"]) > TH_BLACK for x in xs]),
            np.array([bool(x["mask_kin"].any()) for x in xs])) for c, xs in X.items()}
def v2(ab1, c):
    mv, mk = MISS[c]; return np.where(mv ^ mk, False, np.where(mv & mk, True, ab1))


class DeciderNoCons:
    """Variant B: abstain on the corrupted head only; thresholds chosen as for the full model."""
    def __init__(self, m):
        pv, pc = predict(m, VAL_MIX), predict(m, VAL_CLEAN)
        self.tau_u = float(np.quantile(pc["corr"], a.coverage)); keep = pv["corr"] <= self.tau_u
        self.tau_p = pick_threshold(pv["p"][keep], y_val[keep])
    def decide(self, pr):
        u = pr["corr"]; return pr["p"], u > self.tau_u, 1 - u


R, INFO = {}, {}
def put(name, seed, c, r): R.setdefault(name, {}).setdefault(f"seed_{seed}", {})[c] = {k: r[k] for k in KEYS}

def run_proposed_family(name, m, d, seed, with_v2=True):
    for c, xs in X.items():
        pr = predict(m, xs); p, ab, conf = d.decide(pr)
        put(f"{name} (rule v1)", seed, c, metrics(p, ab, d.tau_p, conf))
        if with_v2: put(f"{name} (rule v2)", seed, c, metrics(p, v2(ab, c), d.tau_p, conf))

for seed in SEEDS:
    m = ProposedCls().to(dev); m.load_state_dict(torch.load(f"{RUN}/models/proposed_s{seed}.pt", map_location=dev))
    d = Decider("proposed", m); run_proposed_family("Proposed (full)", m, d, seed)
    tau_c = pick_threshold(predict(m, VAL_MIX)["p"], y_val); INFO[f"C_seed_{seed}"] = dict(tau_p=tau_c)
    for c, xs in X.items():
        p = predict(m, xs)["p"]; put("C: no abstention", seed, c, metrics(p, np.zeros(len(p), bool), tau_c, None))
    mc = Baseline("concat", use_mask=True).to(dev); mc.load_state_dict(torch.load(f"{RUN}/models/concat_robust_s{seed}.pt", map_location=dev))
    dc = Decider("concat_robust", mc)
    for c, xs in X.items():
        p, ab, conf = dc.decide(predict(mc, xs)); put("Concat-Robust", seed, c, metrics(p, ab, dc.tau_p, conf))
print(f"frozen models done, {time.time() - T0:.0f} s", flush=True)

# reproduction check against the frozen runs
SW = json.load(open("results/sweep/results.json"))
dev_max = 0.0
for seed in SEEDS:
    for c in CONDS[:5]:
        for name, key in (("Proposed (full) (rule v1)", "proposed"), ("Concat-Robust", "concat_robust")):
            ref = FROZEN[key][f"seed_{seed}"]["conditions"][c]
            dev_max = max(dev_max, max(abs(R[name][f"seed_{seed}"][c][k] - ref[k]) for k in KEYS))
    for c in CONDS[5:]:
        for name, key in (("Proposed (full) (rule v1)", "Proposed (rule v1)"), ("Proposed (full) (rule v2)", "Proposed (rule v2)"), ("Concat-Robust", "Concat-Robust")):
            ref = SW[key][c][str(seed)]
            dev_max = max(dev_max, max(abs(R[name][f"seed_{seed}"][c][k] - ref[k]) for k in KEYS))
print(f"max |difference| to the frozen results: {dev_max:.2e}", flush=True)
assert dev_max < 1e-9, "reference models do not reproduce the frozen results"

# ------------------------------------------------------------------ trained variants
os.makedirs(f"{OUT}/models", exist_ok=True)
for tag, name, kw in (("no_gate", "A: no gates", dict(use_gate=False)), ("no_consistency", "B: no consistency", dict(use_consistency=False))):
    for seed in SEEDS:
        g["Proposed"] = lambda: ProposedCls(**kw)        # decisive.train builds Proposed() from its globals
        m, info = g["train"]("proposed", seed); g["Proposed"] = ProposedCls
        if not kw.get("use_consistency", True):
            info["params_used"] = info["params"] - sum(p.numel() for mod in (m.pvk, m.pkv) for p in mod.parameters())
        torch.save(m.state_dict(), f"{OUT}/models/{tag}_s{seed}.pt")
        d = Decider("proposed", m) if kw.get("use_consistency", True) else DeciderNoCons(m)
        info.update(tau_p=d.tau_p, tau_u=d.tau_u); INFO[f"{tag}_seed_{seed}"] = info
        run_proposed_family(name, m, d, seed)
        json.dump(dict(results=R, info=INFO), open(f"{OUT}/results.json", "w"), indent=1)
        print(f"{name} seed {seed} done, {time.time() - T0:.0f} s", flush=True)

# rule v2 rows are kept only where v2 differs from v1 for some seed (always for blackout)
for name in [n for n in R if n.endswith("(rule v2)")]:
    v1 = name.replace("(rule v2)", "(rule v1)")
    drop = [c for c in CONDS if c != "blackout" and all(R[name][s_][c] == R[v1][s_][c] for s_ in R[name])]
    for sd in R[name]:
        for c in drop: R[name][sd].pop(c)
INFO["runtime_s"] = round(time.time() - T0, 1)
json.dump(dict(results=R, info=INFO, conditions=CONDS, th_black=TH_BLACK), open(f"{OUT}/results.json", "w"), indent=1)
R.update(unimodal())
print("\n".join(write_table(R)))
print(f"total {time.time() - T0:.0f} s", flush=True)
