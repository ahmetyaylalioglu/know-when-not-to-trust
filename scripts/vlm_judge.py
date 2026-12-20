"""Zero-shot VLM judge baseline (vision only, no training): Qwen2.5-VL-3B-Instruct, fp16, run locally (no image leaves
the machine). Protocol fixed before the run:
- Episodes: stratified sample of the test split, 100 episodes (seed 0): every type in proportion, nominal included;
  40 validation episodes the same way, used only to pick the decision threshold (max F1), as for the other models.
- Input: the stored 128x128 frames the other models see, scene and wrist camera, at 4 times (25 / 50 / 75 / 100 % of
  the episode), upscaled to 256x256 (nearest), one image grid per camera, plus a fixed text prompt.
- Score: P(FAILURE) = softmax over the first-token logits of "SUCCESS" and "FAILURE" (no sampling).
- Conditions: clean, and camera blackout from mid episode (frames after the onset are black), as in the decisive
  experiment. Metrics: AUROC, silent-failure and false-alarm rates at the validation threshold, per-type detection.
Writes results/vlm/results.json and results/tables/vlm_judge.{csv,tex}."""
import csv, json, os, sys, time
import numpy as np, torch, h5py
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from data.dataset import load_index
from eval.metrics import evaluate, pick_threshold
from sklearn.metrics import roc_auc_score
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
PROMPT = ("These images show a robot arm inserting a peg into a hole in a box. The first image is a fixed scene camera, "
          "the second is a camera on the robot's wrist; each shows four moments of the same attempt, left to right in time. "
          "Success means the peg ends inside the hole, fully inserted, still held by the gripper. "
          "Did this insertion attempt succeed? Answer with one word: SUCCESS or FAILURE.")
dirs = ["data/day2", "data/day2_obstructed"]; df = load_index(dirs)
def sample(split, n, seed=0):
    d = df[df.split == split]; rng = np.random.default_rng(seed); out = []
    for t, g in d.groupby("failure_type"):
        k = max(1, round(n * len(g) / len(d))); out += [g.iloc[i] for i in rng.permutation(len(g))[:k]]
    return out[:n] if len(out) > n else out
def grid(frames, idx, black_from=None):
    ims = []
    for i in idx:
        f = frames[i] if black_from is None or i < black_from else np.zeros_like(frames[i])
        ims.append(Image.fromarray(f).resize((256, 256), Image.NEAREST))
    g = Image.new("RGB", (256 * len(ims), 256))
    for j, im in enumerate(ims): g.paste(im, (256 * j, 0))
    return g
proc = AutoProcessor.from_pretrained(MODEL); model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL, dtype=torch.float16, device_map="cuda").eval()
tok = proc.tokenizer; ids = [tok.encode(w, add_special_tokens=False)[0] for w in ("SUCCESS", "FAILURE")]
def score(r, blackout):
    with h5py.File(os.path.join(r["dir"], r["file"]), "r") as f: b, h = f["rgb_base"][:], f["rgb_hand"][:]
    n = len(b); idx = [max(0, int(round(q * n)) - 1) for q in (0.25, 0.5, 0.75, 1.0)]; bf = n // 2 if blackout else None
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": PROMPT}]}]
    text = proc.apply_chat_template(msgs, add_generation_prompt=True)
    inp = proc(text=[text], images=[grid(b, idx, bf), grid(h, idx, bf)], return_tensors="pt").to("cuda")
    with torch.no_grad(): lg = model(**inp).logits[0, -1, ids].float()
    return float(torch.softmax(lg, 0)[1])
res = {"model": MODEL, "prompt": PROMPT}
val = sample("val", 40); te = sample("test", 100)
t0 = time.time(); pv = np.array([score(r, False) for r in val]); yv = np.array([int(r["label_fail"]) for r in val])
tau = pick_threshold(pv, yv); res["val"] = dict(n=len(val), auroc=float(roc_auc_score(yv, pv)) if len(set(yv)) > 1 else None, tau=float(tau))
print("val", res["val"], f"{time.time() - t0:.0f} s", flush=True)
y = np.array([int(r["label_fail"]) for r in te]); ty = [r["failure_type"] for r in te]
for cond in ("clean", "blackout"):
    p = np.array([score(r, cond == "blackout") for r in te]); r_ = evaluate(p, y, tau)
    r_["detected_per_type"] = {t: float(np.mean([p[i] >= tau for i in range(len(te)) if ty[i] == t])) for t in sorted(set(ty))}
    r_["p_mean_per_type"] = {t: float(np.mean([p[i] for i in range(len(te)) if ty[i] == t])) for t in sorted(set(ty))}
    res[cond] = r_; print(cond, {k: v for k, v in r_.items() if not isinstance(v, dict)}, r_["detected_per_type"], flush=True)
res["n_test"] = {t: ty.count(t) for t in sorted(set(ty))}; res["sec"] = time.time() - t0
os.makedirs("results/vlm", exist_ok=True); json.dump(res, open("results/vlm/results.json", "w"), indent=1)
rows = [("Condition", "n", "AUROC", "Silent failure", "False alarm")] + [(c, str(len(te)), f"{res[c]['auroc']:.3f}", f"{res[c]['silent_failure_rate']:.3f}", f"{res[c]['false_alarm_rate']:.3f}") for c in ("clean", "blackout")]
os.makedirs("results/tables", exist_ok=True)
with open("results/tables/vlm_judge.csv", "w", newline="", encoding="utf-8") as f: csv.writer(f).writerows(rows)
open("results/tables/vlm_judge.tex", "w", encoding="utf-8").write("% Zero-shot VLM judge (Qwen2.5-VL-3B), test sample\n\\begin{tabular}{lrrrr}\n\\toprule\n"
    + " \\\\\n".join(" & ".join(r) for r in rows[:1]) + " \\\\\n\\midrule\n" + " \\\\\n".join(" & ".join(r) for r in rows[1:]) + " \\\\\n\\bottomrule\n\\end{tabular}\n")
