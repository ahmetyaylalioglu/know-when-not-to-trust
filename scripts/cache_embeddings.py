"""DINOv2-S/14 embedding cache (BRIEF §6.1): frozen encoder, both cameras, every stored frame, fp16.

Reads only episodes already listed in <dir>/index.csv (a row is appended after its HDF5 file is closed, so a file
being written by the running generator is never opened). Incremental: an episode whose cache file exists is skipped;
each cache file is written to a temp name and renamed, so an interrupted run leaves no half file.

Per episode -> data/emb/dinov2s/<dir name>/<episode>.h5 with, for cam in (base, hand):
  <cam>_cls   (Ti, 384) fp16   CLS token
  <cam>_mean  (Ti, 384) fp16   mean of the patch tokens
Realism noise (BRIEF §4.4, src/data/corrupt.py realism_vis: per-episode colour jitter + pixel noise) is applied to
the frames BEFORE embedding, seeded per episode file (episode_rng(file, SALT_VIS)), so the cache holds the noisy
sensor view; --clean disables it (cache goes to <out>_clean).
Preprocessing: 128x128 uint8 -> bicubic resize to 224x224 on the GPU -> ImageNet mean/std (DINOv2's own
normalisation; no centre crop, so the full 128x128 view is kept).

Vision corruptions change pixels, so corrupted variants need their own embeddings: --corrupt <kind> caches a fixed
set of corrupted variants (src/data/corrupt.py, seeded per episode) under data/emb/dinov2s_<kind>/ (for Day 3).

Usage: python scripts/cache_embeddings.py data/day2 data/day2_obstructed [--batch 512] [--limit N]"""
import argparse, csv, os, sys, time
import h5py, numpy as np, torch, torch.nn.functional as Fn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_encoder(dev):
    from transformers import AutoModel
    m = AutoModel.from_pretrained("facebook/dinov2-small", torch_dtype=torch.float16).to(dev).eval()
    return m


@torch.no_grad()
def embed(enc, frames, dev, batch):
    """frames (N, H, W, 3) uint8 -> cls (N, 384), mean (N, 384) fp16 numpy."""
    cls, mean = [], []
    for i in range(0, len(frames), batch):
        x = torch.from_numpy(frames[i:i + batch]).to(dev).permute(0, 3, 1, 2).float() / 255
        x = Fn.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False).clamp(0, 1)
        x = ((x - MEAN.to(dev)) / STD.to(dev)).half()
        h = enc(pixel_values=x).last_hidden_state
        cls.append(h[:, 0].cpu()); mean.append(h[:, 1:].mean(1).cpu())
    return torch.cat(cls).numpy().astype(np.float16), torch.cat(mean).numpy().astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+"); ap.add_argument("--out", default="data/emb/dinov2s")
    ap.add_argument("--batch", type=int, default=512); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--corrupt", default=None, help="vision corruption kind for a corrupted-variant cache")
    ap.add_argument("--clean", action="store_true", help="no realism noise")
    ap.add_argument("--severity", type=float, default=None, help="fixed corruption severity in [0, 1] (sweep); default random")
    ap.add_argument("--onset", type=float, default=None, help="fixed corruption onset fraction; default random in [0, 0.8)")
    ap.add_argument("--split", default=None, help="only episodes of this seed split (e.g. test, for the held-out sweep)")
    ap.add_argument("--cams", default=None, help="'both' to corrupt both cameras; default one or both at random")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    enc = load_encoder(dev)
    out_root = a.out + ("_clean" if a.clean else "") + ("_" + a.corrupt if a.corrupt else "") + (f"_s{a.severity:g}" if a.severity is not None else "")
    from data.splits import split_of
    from data.corrupt import realism_vis, corrupt, episode_rng, SALT_VIS
    todo = []
    for d in a.dirs:
        idx = os.path.join(d, "index.csv")
        if not os.path.exists(idx): continue
        od = os.path.join(out_root, os.path.basename(os.path.normpath(d))); os.makedirs(od, exist_ok=True)
        for r in csv.DictReader(open(idx)):
            dst = os.path.join(od, r["file"])
            if a.split and split_of(int(r["seed"])) != a.split: continue
            if not os.path.exists(dst): todo.append((os.path.join(d, r["file"]), dst, int(r["seed"])))
    if a.limit: todo = todo[:a.limit]
    print(f"{len(todo)} episodes to embed on {dev}", flush=True)
    n_frames = 0; t0 = time.time(); t_io = 0.0
    for k, (src, dst, seed) in enumerate(todo):
        ti = time.time()
        with h5py.File(src, "r") as f: ep = {c: f[c][:] for c in ("rgb_base", "rgb_hand")}
        t_io += time.time() - ti
        name = os.path.basename(src)
        if not a.clean: ep = realism_vis(ep, episode_rng(name, SALT_VIS))
        if a.corrupt:
            ep, _, _ = corrupt(ep | {"ft": np.zeros((1, 6))}, "vision", a.corrupt, episode_rng(name, 7700), onset_frac=a.onset,
                               severity=a.severity, cams=["rgb_base", "rgb_hand"] if a.cams == "both" else None)
        both = np.concatenate([ep["rgb_base"], ep["rgb_hand"]]); n = len(ep["rgb_base"])
        cls, mean = embed(enc, both, dev, a.batch)
        tmp = dst + ".tmp"
        with h5py.File(tmp, "w") as g:
            g["base_cls"], g["hand_cls"] = cls[:n], cls[n:]
            g["base_mean"], g["hand_mean"] = mean[:n], mean[n:]
            g.attrs["encoder"] = "facebook/dinov2-small"; g.attrs["source"] = src
            g.attrs["realism"] = not a.clean; g.attrs["corrupt"] = a.corrupt or ""
        os.replace(tmp, dst)
        n_frames += len(both)
        if (k + 1) % 100 == 0 or k + 1 == len(todo):
            dt = time.time() - t0
            print(f"{k + 1}/{len(todo)} episodes, {n_frames} frames, {n_frames / dt:.0f} frames/s "
                  f"({(k + 1) / dt:.1f} ep/s, HDF5 read {100 * t_io / dt:.0f} % of time)", flush=True)


if __name__ == "__main__":
    main()
