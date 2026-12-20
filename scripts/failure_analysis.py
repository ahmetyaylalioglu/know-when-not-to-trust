"""Failure analysis of the remaining errors (frozen models seeds 3-5, test split, conditions of scripts/decisive.py):
lists every error of every model per condition (silent failure, false alarm, UNRELIABLE on clean inputs) with the
episode, its type and how many seeds made it, and draws one figure per selected error: scene and wrist frames at
four times (128x128 as stored) above the wrist force |F|, the commanded-vs-actual stroke (head x) and the gripper
drive torque, with the 30 N guard and the push start marked. Conflict errors are by construction and only counted.
Writes results/failure_analysis/errors.csv, summary.md and fig_*.png."""
import csv, json, os, sys
import numpy as np
SEEDS = [3, 4, 5]; RUN = "results/decisive_final"; OUT = "results/failure_analysis"
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "decisive.py"), encoding="utf-8").read()
src = src[:src.index("PREV = json.load")]
sys.argv = ["decisive.py", "--seeds", *map(str, SEEDS), "--out", RUN, "--reuse"]
g = {"__name__": "fa", "__file__": os.path.join(os.path.dirname(os.path.abspath(__file__)), "decisive.py")}
exec(compile(src, "decisive.py", "exec"), g)
torch, Proposed, Baseline, dev, predict, Decider, COND, COND_X, items, BLACK = (g[k] for k in ("torch", "Proposed", "Baseline", "dev", "predict", "Decider", "COND", "COND_X", "items", "BLACK"))
from eval.rule_health import RuleHealth, features as rule_features
from data.dataset import TYPES
import h5py
os.makedirs(OUT, exist_ok=True)
te = items["test"]; y = np.array([it["label"] for it in te]); ty = [TYPES[it["type_idx"]] for it in te]
bn = BLACK / np.linalg.norm(BLACK, axis=-1, keepdims=True)
def black_sim(v): vn = v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-6); return float((vn * bn[None]).sum(-1).max())
TH_BLACK = max(black_sim(it["vis"]["clean"]) for it in items["val"]) + 0.02
CONDS = ["clean", "calib_3deg_push", "blackout"]
ERR = {}   # (model, cond, i) -> list of (seed, kind, p)
def note(model, c, seed, p, ab, tau):
    for i in range(len(y)):
        if ab[i]: k = "UNRELIABLE"
        elif y[i] == 1 and p[i] < tau: k = "silent failure"
        elif y[i] == 0 and p[i] >= tau: k = "false alarm"
        else: k = None
        if k: ERR.setdefault((model, c, i), []).append((seed, k, float(p[i])))
rh = RuleHealth().fit([rule_features(it, it["raw"], it["vis"]["clean"], BLACK) for it in items["val"]], [it["label"] for it in items["val"]])
for c in CONDS[:2]:                       # blackout: Rule+Health abstains on every episode (health check), nothing to analyse
    F = [rule_features(it, raw, v, BLACK) for it, raw, v, m in COND[c]]; note("Rule+Health", c, "-", rh.score(F), rh.unhealthy(F), rh.tau)
for kind in ("concat_robust", "proposed"):
    for s in SEEDS:
        m = (Baseline("concat", use_mask=True) if kind == "concat_robust" else Proposed()).to(dev)
        m.load_state_dict(torch.load(f"{RUN}/models/{kind}_s{s}.pt", map_location=dev)); d = Decider(kind, m)
        for c in CONDS:
            xs = COND_X[c]; pr = predict(m, xs); p, ab, _ = d.decide(pr)
            if kind == "proposed":
                mv = np.array([bool(x["mask_vis"].any()) or black_sim(x["vision"].numpy()) > TH_BLACK for x in xs]); mk = np.array([bool(x["mask_kin"].any()) for x in xs])
                note("Proposed v2", c, s, p, np.where(mv ^ mk, False, np.where(mv & mk, True, ab)), d.tau_p)
            else: note("Concat-Robust", c, s, p, ab, d.tau_p)
rows = [("model", "condition", "episode", "type", "error", "seeds", "p_fail")]
for (model, c, i), v in sorted(ERR.items(), key=lambda kv: (kv[0][0], kv[0][1], -len(kv[1]))):
    rows.append((model, c, os.path.basename(te[i]["file"]), ty[i], v[0][1], len(v), f"{np.mean([x[2] for x in v]):.3f}"))
with open(f"{OUT}/errors.csv", "w", newline="", encoding="utf-8") as f: csv.writer(f).writerows(rows)

# summary: counts per model x condition x error kind x type
from collections import Counter
S = ["# Remaining errors (test split, frozen models seeds 3-5; Rule+Health fitted on validation)", "",
     "Counts are episodes with the error in at least one seed (seeds in brackets: in all three). Conflict errors are by construction and not listed.", "",
     "| Model | Condition | Error | Episodes | By type |", "|---|---|---|---|---|"]
for model in ("Rule+Health", "Concat-Robust", "Proposed v2"):
    for c in CONDS:
        for kind in ("silent failure", "false alarm", "UNRELIABLE"):
            e = [(i, v) for (mm, cc, i), v in ERR.items() if mm == model and cc == c and v[0][1] == kind]
            if not e: continue
            allseeds = sum(len(v) == (1 if model == "Rule+Health" else 3) for _, v in e)
            S.append(f"| {model} | {c} | {kind} | {len(e)} ({allseeds}) | {dict(Counter(ty[i] for i, _ in e))} |")
open(f"{OUT}/summary.md", "w", encoding="utf-8").write("\n".join(S) + "\n"); print("\n".join(S))

# figures for the most persistent error of each (model, condition, kind)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from data.dataset import load_index
def h5_of(it):
    for d in ("data/day2", "data/day2_obstructed"):
        p = os.path.join(d, os.path.basename(it["file"]))
        if os.path.exists(p) and (("obstructed" in it["file"]) == d.endswith("obstructed")): return p
def figure(model, c, i, kind, seeds, tag):
    it = te[i]; p = h5_of(it)
    with h5py.File(p, "r") as f: base, hand, ft, hx, tau, steps, ph = f["rgb_base"][:], f["rgb_hand"][:], f["ft"][:], f["head_x"][:], f["tau"][:], f["img_steps"][:], f["phase"][:]
    if c == "blackout":
        v = COND[c][i][2]; blk = [black_sim(v[k:k + 1]) > TH_BLACK for k in range(len(v))]
        base = base.copy(); hand = hand.copy(); base[np.array(blk)] = 0; hand[np.array(blk)] = 0
    T = len(ft); ps = it["ps"]; pick = np.unique(np.round(np.linspace(0, len(steps) - 1, 4)).astype(int))
    fig = plt.figure(figsize=(16, 9), dpi=120); gs = fig.add_gridspec(3, len(pick), height_ratios=[1, 1, 1.4])
    for j, k in enumerate(pick):
        for r, (im, nm) in enumerate(((base, "scene"), (hand, "wrist"))):
            ax = fig.add_subplot(gs[r, j]); ax.imshow(im[k], interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{nm}, step {steps[k]}", fontsize=9)
    ax = fig.add_subplot(gs[2, :]); t = np.arange(T); F = np.linalg.norm(ft[:, :3], axis=1)
    ax.plot(t, F, label="wrist |F| (N)"); ax.axhline(30, ls="--", c="r", lw=0.8, label="30 N guard")
    ax.plot(t, np.abs(tau[:, 7:9]).mean(1), label="gripper drive torque |τ|"); ax.axvline(ps, c="k", lw=0.8, ls=":", label="push start")
    ax2 = ax.twinx(); ax2.plot(t, hx * 100, c="g", alpha=0.6, label="peg head x (cm)"); ax2.set_ylabel("head x (cm)")
    ax.set_xlabel("control step (20 Hz)"); ax.legend(loc="upper left", fontsize=8); ax2.legend(loc="upper right", fontsize=8)
    fig.suptitle(f"{model} — {c} — {kind}: {os.path.basename(it['file'])} (type {ty[i]}, label {'fail' if y[i] else 'success'}; seeds {seeds})")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_{tag}.png"); plt.close(fig)
done = set()
for (model, c, i), v in sorted(ERR.items(), key=lambda kv: -len(kv[1])):
    key = (model, c, v[0][1])
    if key in done: continue
    done.add(key); tag = f"{model}_{c}_{v[0][1]}".replace(" ", "_").replace("+", "").lower()
    figure(model, c, i, v[0][1], [x[0] for x in v], tag); print("fig", tag)
