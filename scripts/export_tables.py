"""Export every result table as CSV and LaTeX (booktabs) into results/tables/. Reads only result files written by
the experiment scripts; no numbers are typed by hand. sweep.py and resources.py write their own tables.
    python scripts/export_tables.py"""
import csv, glob, json, os
import numpy as np
OUT = "results/tables"; os.makedirs(OUT, exist_ok=True)
MET = [("auroc", "AUROC"), ("silent_failure_rate", "Silent failure"), ("false_alarm_rate", "False alarm"), ("abstain_rate", "Abstain"), ("aurc", "AURC")]
NAMES = {"rule": "Rule+Health", "concat_robust": "Concat-Robust", "proposed": "Proposed"}

def tex_escape(s): return str(s).replace("_", "\\_").replace("%", "\\%").replace("±", "$\\pm$").replace("×", "$\\times$").replace("—", "--")
def write(name, rows, caption):
    with open(f"{OUT}/{name}.csv", "w", newline="", encoding="utf-8") as f: csv.writer(f).writerows(rows)
    al = "l" * sum(not any(ch.isdigit() for ch in str(rows[1][i])) for i in range(len(rows[0])))
    al = al + "r" * (len(rows[0]) - len(al))
    t = [f"% {caption}", f"\\begin{{tabular}}{{{al}}}", "\\toprule", " & ".join(tex_escape(h) for h in rows[0]) + " \\\\", "\\midrule"]
    t += [" & ".join(tex_escape(c) for c in r) + " \\\\" for r in rows[1:]] + ["\\bottomrule", "\\end{tabular}"]
    open(f"{OUT}/{name}.tex", "w", encoding="utf-8").write("\n".join(t) + "\n"); print(name, len(rows) - 1, "rows")
def ms(v, d=3): v = [x for x in v if x is not None and not (isinstance(x, float) and np.isnan(x))]; return "—" if not v else (f"{np.mean(v):.{d}f}" if len(v) == 1 else f"{np.mean(v):.{d}f} ± {np.std(v):.{d}f}")

def decisive(path, name, caption):
    d = json.load(open(path)); rows = [("Condition", "Model") + tuple(h for _, h in MET)]
    conds = list(d["proposed"][next(iter(d["proposed"]))]["conditions"])
    for c in conds:
        for m in ("rule", "concat_robust", "proposed"):
            runs = [d[m]["seed_all"][c]] if m == "rule" else [d[m][s]["conditions"][c] for s in d[m] if s.startswith("seed_")]
            rows.append((c, NAMES[m]) + tuple(ms([r.get(k) for r in runs]) for k, _ in MET))
    write(name, rows, caption)
decisive("results/decisive_final/results.json", "decisive_main", "Decisive experiment, frozen models seeds 3-5, rule v1 (main results)")
if os.path.exists("results/decisive/results.json"):
    decisive("results/decisive/results.json", "decisive_appendix_seeds0-2", "Appendix: first run, seeds 0-2")

v = json.load(open("results/decisive_final/decision_v2_test.json")); rows = [("Condition", "Rule", "Silent failure", "False alarm", "Abstain")]
for c in v["seeds"]["seed_3"]:
    for rule in ("v1", "v2"):
        rs = [v["seeds"][s][c][rule] for s in v["seeds"]]
        rows.append((c, rule, ms([r["silent_failure_rate"] for r in rs]), ms([r["false_alarm_rate"] for r in rs]), ms([r["abstain_rate"] for r in rs])))
write("decision_rule_v1_v2", rows, "Proposed model, decision rule v1 vs v2 (v2 designed after observing v1's failure mode), test, seeds 3-5")

rows = [("Model", "Window (% of push)", "AUROC", "Silent failure", "False alarm")]
for k, kn in (("vision", "vision-only"), ("kin", "kinesthetic-only"), ("concat", "concat")):
    for p in (25, 50, 75):
        rs = [json.load(open(f))["test"] for f in sorted(glob.glob(f"results/baselines/{k}_s[345]_p{p}_push.json"))]
        rows.append((kn, str(p), ms([r["auroc"] for r in rs]), ms([r["silent_failure_rate"] for r in rs]), ms([r["false_alarm_rate"] for r in rs])))
write("prefix_push", rows, "Push-stroke prefix windows, clean inputs, seeds 3-5")

e1 = json.load(open("results/mass/e1.json")); rows = [("Input", "Accuracy", "Balanced accuracy")]
for k in ("vision", "kin", "concat"):
    rs = [e1[k][s] for s in e1[k] if s.startswith("seed_")]; rows.append((k, ms([r["test_acc"] for r in rs]), ms([r["balanced_acc"] for r in rs])))
write("mass_e1", rows, "E1: mass level (x1, x0.5, x2, x2.5) from clean inputs, test, seeds 3-5")
rows = [("Episodes", "Chance", "Vision bal. acc.", "Vision 95% CI", "Kinesthetic bal. acc.", "Kinesthetic 95% CI")]
for f, lab in [("results/mass/e1_probe.json", "all types")] + [(f"results/mass/e1_probe_within_{t}.json", f"{t} only") for t in ("drop", "slip", "partial", "obstructed", "nominal")]:
    if not os.path.exists(f): continue
    r = json.load(open(f)); ch = 1 / len(r["levels"])
    rows.append((lab, f"{ch:.2f}", f"{r['vision']['bal_acc']:.2f}", "[{:.2f}, {:.2f}]".format(*r["vision"]["bal_acc_ci"]), f"{r['kin']['bal_acc']:.2f}", "[{:.2f}, {:.2f}]".format(*r["kin"]["bal_acc_ci"])))
write("mass_e1_within_type", rows, "E1 confound check: linear probe within single episode types, levels balanced")

e2 = json.load(open("results/mass/e2.json")); rows = [("Model", "Mass", "n test", "AUROC", "False alarm", "Silent failure", "UNRELIABLE", "c (proposed)")]
def ci(x): return f"{x['mean']:.3f} [{x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}]"
for m in e2["models"]:
    for L in e2["levels"]:
        r = e2["models"][m][L]; n = sum(e2["n_test"][L].values())
        rows.append((NAMES.get(m, m), f"×{L}", str(n), ci(r["auroc"]), ci(r["false_alarm"]), ci(r["silent_failure"]), ci(r["unreliable"]), ci(r["c_mean"]) if m == "proposed" else "—"))
write("mass_e2", rows, "E2: monitors trained on x1, tested per mass level (mean over seeds 3-5, 95% bootstrap CI)")

rj = json.load(open("results/mass/rejections.json")); reasons = sorted({k for L in rj for t in rj[L]["by_type"] for k in rj[L]["by_type"][t] if k != "kept"})
rows = [("Mass", "Injected type", "Kept") + tuple(reasons)]
for L in rj:
    for t, r in rj[L]["by_type"].items(): rows.append((f"×{L}", t, str(r.get("kept", 0))) + tuple(str(r.get(k, 0)) for k in reasons))
write("mass_rejections", rows, "Label-check rejections per mass level: injected type x rejection reason")
