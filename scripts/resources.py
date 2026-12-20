"""Resource measurements (course table 'quality & resource'): per-decision latency on CPU and GPU, trainable
parameters and peak memory for every model, plus the per-frame cost of the frozen DINOv2-S/14 encoder (cached
offline in this project, but paid online on a robot). One decision = one full test episode (batch 1); latency is the
median of 50 runs after 10 warm-up runs. Weights do not change the cost, so freshly built models are timed.
Peak memory: torch.cuda.max_memory_allocated on GPU; tracemalloc peak of Python allocations plus the parameter size
on CPU. Writes results/resources.json and results/tables/resources.{csv,tex}."""
import json, os, sys, time, tracemalloc
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data.dataset import EpisodeDataset, load_index, kin_stats, collate
from models.baselines import Baseline
from models.proposed import Proposed
from eval.rule_health import features as rule_features
from data.corrupt import realism_kin, episode_rng, SALT_KIN
from data.features import push_start
from data.kinematics import tcp_position

dirs = ["data/day2", "data/day2_obstructed"]; df = load_index(dirs)
ds = EpisodeDataset(dirs, "test", df=df); ds.kin_stats = kin_stats(EpisodeDataset(dirs, "train", df=df))
item = ds[0]; T, Ti = len(item["kin"]), len(item["vision"])
for k in ("mask_kin", "mask_vis"): item[k] = item[k]
def bench(fn, n=50, warm=10):
    for _ in range(warm): fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts) * 1000)

MODELS = {"vision-only": lambda: Baseline("vision"), "kinesthetic-only": lambda: Baseline("kin"), "concat": lambda: Baseline("concat"),
          "Concat-Robust": lambda: Baseline("concat", use_mask=True), "Proposed": lambda: Proposed()}
res = {"episode": dict(control_steps=T, frames=Ti, cameras=2)}
for name, mk in MODELS.items():
    r = {}
    for dev in ("cpu", "cuda"):
        if dev == "cuda" and not torch.cuda.is_available(): continue
        m = mk().to(dev).eval(); b = collate([item]); b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
        def run():
            with torch.no_grad(): m(b)
            if dev == "cuda": torch.cuda.synchronize()
        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats(); ms = bench(run); peak = torch.cuda.max_memory_allocated() / 2**20
        else:
            ms = bench(run); tracemalloc.start(); run(); peak = tracemalloc.get_traced_memory()[1] / 2**20; tracemalloc.stop()
            peak += sum(p.numel() * p.element_size() for p in m.parameters()) / 2**20
        r[dev] = dict(ms_per_decision=round(ms, 3), peak_mem_mb=round(peak, 2))
    r["params"] = int(sum(p.numel() for p in mk().parameters() if p.requires_grad)); res[name] = r; print(name, r, flush=True)

# Rule+Health (CPU only): health features + FK stroke ratio on one episode
r0, ep = ds.raw(0); ep = realism_kin(ep, episode_rng(r0["file"], SALT_KIN)); plan = ds.plan(r0["demo_id"]); ps = push_start(plan)
it = dict(ps=ps, cmd_len=float(np.linalg.norm(tcp_position(plan[-1, :7]) - tcp_position(plan[ps, :7]))))
vis = item["vision"].numpy(); black = vis[0]
ms = bench(lambda: rule_features(it, ep, vis, black)); tracemalloc.start(); rule_features(it, ep, vis, black); pk = tracemalloc.get_traced_memory()[1] / 2**20; tracemalloc.stop()
res["Rule+Health"] = dict(cpu=dict(ms_per_decision=round(ms, 3), peak_mem_mb=round(pk, 2)), params=0); print("Rule+Health", res["Rule+Health"])

# Frozen encoder cost per frame (both cameras = 2 images per stored frame)
from cache_embeddings import load_encoder, embed
enc_res = {}
for dev in ("cpu", "cuda"):
    if dev == "cuda" and not torch.cuda.is_available(): continue
    enc = load_encoder(dev) if dev == "cuda" else load_encoder("cpu").float()
    x = np.random.default_rng(0).integers(0, 255, (2, 128, 128, 3), dtype=np.uint8)
    if dev == "cpu":
        import torch.nn.functional as Fn
        from cache_embeddings import MEAN, STD
        def run():
            with torch.no_grad():
                t = torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255; t = Fn.interpolate(t, size=(224, 224), mode="bicubic", align_corners=False)
                enc(pixel_values=(t - MEAN) / STD)
        ms = bench(run, n=20, warm=3)
    else:
        torch.cuda.reset_peak_memory_stats()
        def run(): embed(enc, x, dev, 2); torch.cuda.synchronize()
        ms = bench(run, n=30, warm=5)
    enc_res[dev] = dict(ms_per_frame_pair=round(ms, 2), peak_mem_mb=round(torch.cuda.max_memory_allocated() / 2**20, 1) if dev == "cuda" else None)
    del enc
res["DINOv2-S/14 encoder (frozen)"] = enc_res; print("encoder", enc_res)
os.makedirs("results/tables", exist_ok=True); json.dump(res, open("results/resources.json", "w"), indent=1)
rows = [("Model", "Trainable params", "CPU ms / decision", "GPU ms / decision", "GPU peak MB", "CPU peak MB")]
for n in list(MODELS) + ["Rule+Health"]:
    r = res[n]; rows.append((n, f"{r['params']:,}", f"{r['cpu']['ms_per_decision']:.2f}", f"{r['cuda']['ms_per_decision']:.2f}" if "cuda" in r else "—",
                             f"{r['cuda']['peak_mem_mb']:.1f}" if "cuda" in r else "—", f"{r['cpu']['peak_mem_mb']:.1f}"))
e = res["DINOv2-S/14 encoder (frozen)"]
rows.append(("DINOv2-S/14, per stored frame (2 cameras)", "0 (frozen)", f"{e['cpu']['ms_per_frame_pair']:.1f}", f"{e['cuda']['ms_per_frame_pair']:.1f}" if "cuda" in e else "—",
             f"{e['cuda']['peak_mem_mb']:.0f}" if "cuda" in e else "—", "—"))
import csv
with open("results/tables/resources.csv", "w", newline="", encoding="utf-8") as f: csv.writer(f).writerows(rows)
tex = ["\\begin{tabular}{lrrrrr}", "\\toprule", " & ".join(rows[0]) + " \\\\", "\\midrule"] + [" & ".join(r).replace("—", "--").replace("_", "\\_") + " \\\\" for r in rows[1:]] + ["\\bottomrule", "\\end{tabular}"]
open("results/tables/resources.tex", "w", encoding="utf-8").write("\n".join(tex) + "\n")
print(f"episode: {T} control steps, {Ti} stored frames")
