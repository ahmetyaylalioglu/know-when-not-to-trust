"""Decisions of every monitor for the demo-clip scenarios, taken from the same test conditions as the reported
results (scripts/decisive.py: same corruption rng), frozen seed-3 models, Rule+Health fitted on validation.
Writes results/demo/decisions.json (per scenario: truth, each model's output, black-frame mask, conflict donor)."""
import json, os, sys
import numpy as np
RUN, SEED = "results/decisive_final", 3
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "decisive.py"), encoding="utf-8").read()
src = src[:src.index("PREV = json.load")]
sys.argv = ["decisive.py", "--seeds", str(SEED), "--out", RUN, "--reuse"]
g = {"__name__": "demo", "__file__": os.path.join(os.path.dirname(os.path.abspath(__file__)), "decisive.py")}
exec(compile(src, "decisive.py", "exec"), g)
torch, Proposed, Baseline, dev, predict, Decider, COND, COND_X, items, BLACK = (g[k] for k in ("torch", "Proposed", "Baseline", "dev", "predict", "Decider", "COND", "COND_X", "items", "BLACK"))
from eval.rule_health import RuleHealth, features as rule_features
from data.dataset import TYPES
te = items["test"]; name = [os.path.basename(it["file"]) for it in te]
SCEN = [("success", "clean", "ep_00007_nominal.h5"), ("obstructed_calibration_offset", "calib_3deg_push", "ep_00019_obstructed.h5"),
        ("camera_blackout", "blackout", "ep_00232_jam.h5"), ("cross_modal_conflict", "conflict_vision", "ep_00029_drop.h5")]
bn = BLACK / np.linalg.norm(BLACK, axis=-1, keepdims=True)
def sim(v): vn = v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-6); return (vn * bn[None]).sum(-1).max(-1)
TH_BLACK = max(float(sim(it["vis"]["clean"]).max()) for it in items["val"]) + 0.02
rh = RuleHealth().fit([rule_features(it, it["raw"], it["vis"]["clean"], BLACK) for it in items["val"]], [it["label"] for it in items["val"]])
cr = Baseline("concat", use_mask=True).to(dev); cr.load_state_dict(torch.load(f"{RUN}/models/concat_robust_s{SEED}.pt", map_location=dev)); dcr = Decider("concat_robust", cr)
pm = Proposed().to(dev); pm.load_state_dict(torch.load(f"{RUN}/models/proposed_s{SEED}.pt", map_location=dev)); dpm = Decider("proposed", pm)
out = {}
for key, c, f in SCEN:
    i = name.index(f); it, raw, vis, mv = COND[c][i]; x = COND_X[c][i]
    F = rule_features(it, raw, vis, BLACK); rs = float(rh.score([F])[0]); ru = bool(rh.unhealthy([F])[0])
    pc = float(predict(cr, [x])["p"][0]); pr = predict(pm, [x]); p, ab1, _ = dpm.decide(pr)
    vmiss = bool(np.asarray(mv).any()) or float(sim(vis).max()) > TH_BLACK; kmiss = bool(x["mask_kin"].any())
    ab2 = False if vmiss != kmiss else (True if vmiss and kmiss else bool(ab1[0]))
    lab = lambda fail: "FAILURE" if fail else "SUCCESS"
    donor = None
    if c == "conflict_vision":
        donor = next(name[j] for j, d in enumerate(te) if np.allclose(d["vis"]["clean"][0], vis[0]))
    out[key] = dict(file=f, condition=c, truth=lab(it["label"]), type=TYPES[it["type_idx"]],
                    rule="UNRELIABLE" if ru else lab(rs >= rh.tau), concat_robust=lab(pc >= dcr.tau_p),
                    proposed_v1="UNRELIABLE" if ab1[0] else lab(p[0] >= dpm.tau_p), proposed_v2="UNRELIABLE" if ab2 else lab(p[0] >= dpm.tau_p),
                    p_concat=pc, p_proposed=float(p[0]), black_frames=[bool(s > TH_BLACK) for s in sim(vis[:, None] if vis.ndim == 2 else vis)] if c == "blackout" else None,
                    donor=donor, corrupt_onset_step=(int(np.argmax(np.abs(raw["qpos"] - it["raw"]["qpos"]).max(1) > 1e-6)) if c.startswith("calib") else None))
    print(key, {k: v for k, v in out[key].items() if k != "black_frames"}, flush=True)
os.makedirs("results/demo", exist_ok=True); json.dump(out, open("results/demo/decisions.json", "w"), indent=1)
