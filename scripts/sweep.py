"""Held-out corruption sweep with severity levels (frozen models, seeds 3-5; Rule+Health fitted on clean validation).
Conditions (test split only; the corruption hits every test episode at a fixed severity; onset per episode from a
fixed rng, uniform in [0.2, 0.8) of the episode unless stated):
  vision freeze      embeddings frozen at the last good frame from onset 0.74 / 0.50 / 0.26 (severity 0.1 / 0.5 / 0.9;
                     exact in embedding space: a frozen frame has a frozen embedding)
  vision occlusion / noise / blur   pixel-level, both cameras, cached per severity (data/emb/sweep/dinov2s_<kind>_s<sev>)
  kin freeze         wrist F/T stuck from onset 0.74 / 0.50 / 0.26
  kin bias_drift / noise            severities 0.1 / 0.5 / 0.9
  kin desync         kinesthetic stream lags the cameras by k = 2 / 5 / 10 steps
Train-seen status: kin noise is the training generator (not held out); vision noise / blur are listed train-seen but
were never used in training (caches not ready), so effectively held out; the rest are held out. --from_results rebuilds
the tables and figures from results/sweep/results.json without evaluating.
Metrics per model and condition: AUROC, silent-failure, false-alarm and abstention rates, AURC, and ECE (15 bins) of
P(fail) after temperature scaling fitted on the validation mixture (learned models). Proposed: rule v1 and rule v2.
Reuses scripts/decisive.py (frozen) and scripts/decision_v2.py's missing-modality logic.
Writes results/sweep/results.json, results/tables/sweep.{csv,tex}, results/figures/degradation_*.png."""
import json, os, sys, csv
import numpy as np
SEEDS = [3, 4, 5]; RUN = "results/decisive_final"; SEV = (0.1, 0.5, 0.9)
# Train-seen status of each sweep corruption (src/data/corruption_split.py and the train_seen_used list recorded in
# results/decisive_final/results.json): kin noise uses the same generator as training (severity uniform in [0, 1]
# there), so it is not held out; vision noise / blur are listed train-seen but were never used in training (their
# corrupted-variant caches were not ready), so they are effectively held out for these models.
STATUS = {"vision:freeze": "held-out", "vision:occlusion": "held-out", "vision:noise": "effectively held-out (listed train-seen, never used)",
          "vision:blur": "effectively held-out (listed train-seen, never used)", "kin:freeze": "held-out", "kin:bias_drift": "held-out",
          "kin:desync": "held-out", "kin:noise": "train-seen", "clean": "-"}


def write_outputs(R, conds):
    """Tables and degradation figures from the results dict R; conds = list of (kind, severity) in table order."""
    KEYS = ("auroc", "silent_failure_rate", "false_alarm_rate", "abstain_rate", "aurc", "ece")
    rows = [("Corruption", "Status", "Severity", "Model") + KEYS]
    for c in conds:
        for mname in R:
            runs = list(R[mname][f"{c[0]}@{c[1]:g}"].values())
            rows.append((c[0], STATUS.get(c[0], "?"), f"{c[1]:g}", mname) + tuple(f"{np.nanmean([r[k] for r in runs]):.3f}" for k in KEYS))
    os.makedirs("results/tables", exist_ok=True)
    with open("results/tables/sweep.csv", "w", newline="", encoding="utf-8") as f: csv.writer(f).writerows(rows)
    tex = ["\\begin{tabular}{llll" + "r" * len(KEYS) + "}", "\\toprule", " & ".join(h.replace("_", "\\_") for h in rows[0]) + " \\\\", "\\midrule"]
    tex += [" & ".join(x.replace("_", "\\_") for x in r) + " \\\\" for r in rows[1:]] + ["\\bottomrule", "\\end{tabular}"]
    open("results/tables/sweep.tex", "w", encoding="utf-8").write("\n".join(tex) + "\n")

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    os.makedirs("results/figures", exist_ok=True)
    kinds = sorted({c[0] for c in conds if c[0] != "clean"})
    for metric, lab in (("silent_failure_rate", "Silent-failure rate"), ("false_alarm_rate", "False-alarm rate"), ("abstain_rate", "Abstention rate")):
        fig, axs = plt.subplots(2, 4, figsize=(16, 7), sharey=True)
        for ax, k in zip(axs.flat, kinds):
            for mname in R:
                xs_, ys_, es_ = [0.0], [], []
                base = [r[metric] for r in R[mname]["clean@0"].values()]; ys_.append(np.mean(base)); es_.append(np.std(base))
                for s in SEV:
                    key = f"{k}@{s:g}"
                    if key in R[mname]:
                        v = [r[metric] for r in R[mname][key].values()]; xs_.append(s); ys_.append(np.mean(v)); es_.append(np.std(v))
                ax.errorbar(xs_, ys_, yerr=es_, marker="o", capsize=3, label=mname)
            ax.set_title(k + (" (train-seen)" if STATUS.get(k) == "train-seen" else "")); ax.set_xlabel("severity (0 = clean)"); ax.set_xticks([0] + list(SEV)); ax.grid(alpha=0.3)
        for ax in axs[:, 0]: ax.set_ylabel(lab)
        for ax in axs.flat[len(kinds):]: ax.axis("off")
        axs.flat[0].legend(fontsize=8); fig.suptitle(f"{lab} under the sweep corruptions (test split, mean ± sd over seeds 3–5; kin:noise is train-seen)"); fig.tight_layout()
        fig.savefig(f"results/figures/degradation_{metric}.png", dpi=150); plt.close(fig)
    return rows


if "--from_results" in sys.argv:      # rebuild tables and figures from results/sweep/results.json, no evaluation
    R = json.load(open("results/sweep/results.json", encoding="utf-8"))
    conds = [(k.rsplit("@", 1)[0], float(k.rsplit("@", 1)[1])) for k in next(iter(R.values()))]
    write_outputs(R, conds); sys.exit(0)
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "decisive.py"), encoding="utf-8").read()
src = src[:src.index("PREV = json.load")]
sys.argv = ["decisive.py", "--seeds", *map(str, SEEDS), "--out", RUN, "--reuse"]
g = {"__name__": "sweep", "__file__": os.path.join(os.path.dirname(os.path.abspath(__file__)), "decisive.py")}
exec(compile(src, "decisive.py", "exec"), g)
torch, Proposed, Baseline, dev, predict, Decider, make = g["torch"], g["Proposed"], g["Baseline"], g["dev"], g["predict"], g["Decider"], g["make"]
items, evaluate, aurc, BLACK, VAL_MIX, y_val = g["items"], g["evaluate"], g["aurc"], g["BLACK"], g["VAL_MIX"], g["y_val"]
from data.corrupt import corrupt, episode_rng
from data.corruption_split import check_allowed
from eval.rule_health import RuleHealth, features as rule_features
import h5py

te = items["test"]; y = np.array([it["label"] for it in te])
check_allowed(["vision:freeze", "vision:occlusion", "kin:freeze", "kin:bias_drift", "kin:desync"], "test")

def onset_of(it, salt):
    return float(episode_rng(it["file"], salt).uniform(0.2, 0.8))

def vis_variant(it, kind, s):
    r = os.path.join(f"data/emb/sweep/dinov2s_{kind}_s{s:g}")
    for d in ("day2", "day2_obstructed"):
        p = os.path.join(r, d, it["file"])
        if os.path.exists(p) and (("obstructed" in it["file"]) == (d == "day2_obstructed")):
            with h5py.File(p, "r") as f: return np.stack([f["base_cls"][:], f["hand_cls"][:]], 1).astype(np.float32)
    return None

def build():
    C = {}
    for s in SEV:
        on = 0.8 - 0.6 * s
        xs = []
        for it in te:
            v = it["vis"]["clean"].copy(); t = max(1, int(on * len(v))); v[t:] = v[t - 1]
            xs.append((it, it["raw"], v, np.zeros(len(v), bool)))
        C[("vision:freeze", s)] = xs
        for kind in ("occlusion", "noise", "blur"):
            xs = []
            for it in te:
                v = vis_variant(it, kind, s)
                if v is None: break
                xs.append((it, it["raw"], v, np.zeros(len(v), bool)))
            if len(xs) == len(te): C[(f"vision:{kind}", s)] = xs
            else: print(f"vision {kind} s{s}: cache incomplete, skipped", flush=True)
        for kind in ("freeze", "bias_drift", "noise", "desync"):
            xs = []
            for it in te:
                rng = episode_rng(it["file"], 9100 + int(s * 10))
                o = on if kind == "freeze" else onset_of(it, 9200)
                raw, _, _ = corrupt(it["raw"], "kin", kind, rng, onset_frac=o, severity=s)
                xs.append((it, raw, it["vis"]["clean"], np.zeros(len(it["vis"]["clean"]), bool)))
            C[(f"kin:{kind}", s)] = xs
    C[("clean", 0.0)] = [(it, it["raw"], it["vis"]["clean"], np.zeros(len(it["vis"]["clean"]), bool)) for it in te]
    return C

C = build(); X = {c: [make(it, raw, v, m, c[0] != "clean") for it, raw, v, m in xs] for c, xs in C.items()}
print(len(C), "conditions", flush=True)

def ece(p, yy, bins=15):
    e = 0.0; conf = np.maximum(p, 1 - p); pred = (p >= 0.5).astype(int)
    for lo in np.linspace(0.5, 1, bins, endpoint=False):
        m = (conf >= lo) & (conf < lo + 0.5 / bins + (1e-9 if lo + 0.5 / bins >= 1 else 0))
        if m.any(): e += m.mean() * abs((pred[m] == yy[m]).mean() - conf[m].mean())
    return float(e)

def fit_T(p, yy):
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
    Ts = np.exp(np.linspace(np.log(0.05), np.log(20), 200))
    nll = [-np.mean(yy * np.log(1 / (1 + np.exp(-z / T)) + 1e-9) + (1 - yy) * np.log(1 - 1 / (1 + np.exp(-z / T)) + 1e-9)) for T in Ts]
    return float(Ts[int(np.argmin(nll))])

def scale(p, T):
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1)); return 1 / (1 + np.exp(-z / T))

bn = BLACK / np.linalg.norm(BLACK, axis=-1, keepdims=True)
def black_sim(v):
    v = v.numpy(); vn = v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-6); return float((vn * bn[None]).sum(-1).max())
TH_BLACK = max(black_sim(torch.from_numpy(it["vis"]["clean"])) for it in items["val"]) + 0.02
def missing(xs):
    mv = np.array([bool(x["mask_vis"].any()) or black_sim(x["vision"]) > TH_BLACK for x in xs]); mk = np.array([bool(x["mask_kin"].any()) for x in xs]); return mv, mk

R = {}
def add(model, c, seed, p, ab, t, conf, T=None):
    r = evaluate(p, y, t, ab)
    r["aurc"] = aurc(p, y, t, conf=conf)                    # conf None: max(p, 1 - p), as in decisive.py
    r["ece"] = ece(scale(p, T), y) if T else float("nan"); r["temperature"] = T   # Rule+Health gives a score, not a probability
    R.setdefault(model, {}).setdefault(f"{c[0]}@{c[1]:g}", {})[seed] = r

rh = RuleHealth().fit([rule_features(it, it["raw"], it["vis"]["clean"], BLACK) for it in items["val"]], [it["label"] for it in items["val"]])
for c, xs in C.items():
    F = [rule_features(it, raw, v, BLACK) for it, raw, v, m in xs]; add("Rule+Health", c, "all", rh.score(F), rh.unhealthy(F), rh.tau, None)
print("rule done", flush=True)
for kind in ("concat_robust", "proposed"):
    for seed in SEEDS:
        m = (Baseline("concat", use_mask=True) if kind == "concat_robust" else Proposed()).to(dev)
        m.load_state_dict(torch.load(f"{RUN}/models/{kind}_s{seed}.pt", map_location=dev)); d = Decider(kind, m)
        T = fit_T(predict(m, VAL_MIX)["p"], y_val)
        for c, xs in X.items():
            pr = predict(m, xs); p, ab, conf = d.decide(pr)
            if kind == "proposed":
                add("Proposed (rule v1)", c, seed, p, ab, d.tau_p, conf, T)
                mv, mk = missing(xs); ab2 = np.where(mv ^ mk, False, np.where(mv & mk, True, ab))
                add("Proposed (rule v2)", c, seed, p, ab2, d.tau_p, conf, T)
            else: add("Concat-Robust", c, seed, p, ab, d.tau_p, None, T)
        print(kind, seed, "done", flush=True)
os.makedirs("results/sweep", exist_ok=True); json.dump(R, open("results/sweep/results.json", "w"), indent=1)

rows = write_outputs(R, list(C))
print("\n".join(",".join(r) for r in rows[:40]))
