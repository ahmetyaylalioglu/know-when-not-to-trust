"""End-of-insertion frames, nominal vs jam of the same demo seed (Day 2 item 4).
For each demo id that has both episodes: the last stored frame of each camera (128x128, as the models see it),
saved as PNG, plus one grid, plus the mean absolute pixel difference nominal-vs-jam.
Usage: python scripts/compare_frames.py data/day2 notes/day2/frames"""
import csv, os, sys
import h5py, numpy as np
from PIL import Image, ImageDraw

src, dst = sys.argv[1], sys.argv[2]; os.makedirs(dst, exist_ok=True)
rows = list(csv.DictReader(open(os.path.join(src, "index.csv"))))
have = {(r["demo_id"], r["failure_type"]): r for r in rows}
pairs = [d for (d, t) in have if t == "jam" and (d, "nominal") in have][:6]
tiles, stats = [], []
for d in pairs:
    imgs = {}
    for kind in ("nominal", "jam"):
        with h5py.File(os.path.join(src, have[(d, kind)]["file"])) as f:
            for cam in ("base", "hand"):
                im = f[f"rgb_{cam}"][-1]; imgs[(kind, cam)] = im
                Image.fromarray(im).save(os.path.join(dst, f"demo{int(d):05d}_{kind}_{cam}.png"))
    info = have[(d, "jam")]["inject_info"]
    for cam in ("base", "hand"):
        diff = np.abs(imgs[("nominal", cam)].astype(int) - imgs[("jam", cam)].astype(int))
        stats.append(dict(demo=d, cam=cam, mean_abs_diff=float(diff.mean()), changed_px=float((diff.max(2) > 30).mean() * 100),
                          jam=info, head_x_nom=have[(d, "nominal")]["final_head_x_cm"], head_x_jam=have[(d, "jam")]["final_head_x_cm"]))
    tiles.append((d, imgs, info))
S = 128 * 3; W, H = 4 * S, len(tiles) * (S + 16)
grid = Image.new("RGB", (W, H), "white"); dr = ImageDraw.Draw(grid)
for i, (d, imgs, info) in enumerate(tiles):
    for j, key in enumerate([("nominal", "base"), ("jam", "base"), ("nominal", "hand"), ("jam", "hand")]):
        grid.paste(Image.fromarray(imgs[key]).resize((S, S), Image.NEAREST), (j * S, i * (S + 16) + 16))
        dr.text((j * S + 4, i * (S + 16) + 2), f"demo {d} {key[0]} {key[1]}  " + (info[:60] if key[0] == "jam" else ""), fill="black")
grid.save(os.path.join(dst, "nominal_vs_jam_grid.png"))
with open(os.path.join(dst, "diff_stats.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(stats[0])); w.writeheader(); w.writerows(stats)
for s in stats: print(s)
