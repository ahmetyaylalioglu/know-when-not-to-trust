"""Internal preview video (not for the report): stored 128x128 sensor frames of several episodes side by side,
with the wrist |F| trace under each and a moving cursor. Frames are the model's real inputs, upscaled with nearest
neighbour (no new detail). 1920x1080, 10 fps = real time (frames stored every 2nd control step at 20 Hz).
Usage: python scripts/preview_video.py --out notes/preview/types_preview.mp4"""
import argparse, os, sys
import h5py, numpy as np, imageio.v2 as imageio
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="notes/preview/types_preview.mp4")
ap.add_argument("--eps", nargs="+", default=["data/day2/ep_00000_nominal.h5", "data/day2/ep_00000_jam.h5",
                "data/day2_obstructed/ep_00000_obstructed.h5", "data/day2/ep_00003_partial.h5",
                "data/day2/ep_00001_drop.h5", "data/day2/ep_00002_slip.h5"])
a = ap.parse_args(); os.makedirs(os.path.dirname(a.out), exist_ok=True)
PW, IMG, PH_PLOT, PH_TITLE = 640, 320, 148, 56
COLORS = dict(nominal="#2E7D32", jam="#C62828", obstructed="#6A1B9A", partial="#EF6C00", drop="#1565C0", slip="#00838F")
try: FONT = ImageFont.truetype("arial.ttf", 22); FONT_S = ImageFont.truetype("arial.ttf", 17)
except OSError: FONT = FONT_S = ImageFont.load_default()

panels = []
for p in a.eps:
    with h5py.File(p) as f:
        e = dict(base=f["rgb_base"][:], hand=f["rgb_hand"][:], steps=f["img_steps"][:], F=np.linalg.norm(f["ft"][:, :3], axis=1),
                 hx=float(f["head_x"][-1]) * 100, ok=bool(f["success"][-1]), guard=int(f["guard_step"][()]),
                 kind=f.attrs["failure_type"], demo=int(f.attrs["demo_id"]))
    fig = plt.figure(figsize=(PW / 100, PH_PLOT / 100), dpi=100); ax = fig.add_axes([0.08, 0.22, 0.9, 0.7])
    ax.plot(e["F"], color=COLORS.get(e["kind"], "k"), lw=1.6); ax.axhline(30, color="grey", ls="--", lw=1)
    ax.text(2, 31.5, "30 N guard", fontsize=8, color="grey"); ax.set_xlim(0, 260); ax.set_ylim(0, 75)
    ax.set_ylabel("|F| wrist (N)", fontsize=8); ax.set_xlabel("control step (20 Hz)", fontsize=8); ax.tick_params(labelsize=7)
    fig.canvas.draw(); e["plot"] = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy(); plt.close(fig)
    e["ax_x0"], e["ax_w"] = 0.08 * PW, 0.9 * PW
    panels.append(e)

n_frames = max(len(e["steps"]) for e in panels)
cols, rows = 3, 2
W, H = 1920, 1080
writer = imageio.get_writer(a.out, fps=10, codec="libx264", quality=8, macro_block_size=1)
for k in range(n_frames):
    canvas = Image.new("RGB", (W, H), (245, 245, 245)); d = ImageDraw.Draw(canvas)
    for i, e in enumerate(panels):
        x0, y0 = (i % cols) * PW, (i // cols) * (PH_TITLE + IMG + PH_PLOT)
        j = min(k, len(e["steps"]) - 1); step = int(e["steps"][j])
        verdict = "success" if e["ok"] else "FAIL"
        d.rectangle([x0, y0, x0 + PW, y0 + PH_TITLE], fill=COLORS.get(e["kind"], "#333"))
        d.text((x0 + 10, y0 + 4), f"{e['kind']}  (demo {e['demo']})  sim label: {verdict}", fill="white", font=FONT)
        d.text((x0 + 10, y0 + 31), f"final peg depth {e['hx']:+.1f} cm vs seated | guard step {e['guard']}", fill="white", font=FONT_S)
        canvas.paste(Image.fromarray(e["base"][j]).resize((IMG, IMG), Image.NEAREST), (x0, y0 + PH_TITLE))
        canvas.paste(Image.fromarray(e["hand"][j]).resize((IMG, IMG), Image.NEAREST), (x0 + IMG, y0 + PH_TITLE))
        d.text((x0 + 6, y0 + PH_TITLE + 4), "scene cam 128x128", fill="white", font=FONT_S)
        d.text((x0 + IMG + 6, y0 + PH_TITLE + 4), "wrist cam 128x128", fill="white", font=FONT_S)
        canvas.paste(Image.fromarray(e["plot"]), (x0, y0 + PH_TITLE + IMG))
        cx = x0 + e["ax_x0"] + e["ax_w"] * min(step, 260) / 260
        py = y0 + PH_TITLE + IMG
        d.line([cx, py + 0.08 * PH_PLOT, cx, py + 0.78 * PH_PLOT], fill="black", width=2)
    d.text((10, H - 26), f"Internal preview: stored 128x128 sensor frames (nearest-neighbour upscale), 10 fps = real time. step {2 * k}",
           fill="#444", font=FONT_S)
    writer.append_data(np.asarray(canvas))
for _ in range(20): writer.append_data(np.asarray(canvas))     # hold the last frame 2 s
writer.close(); print("saved", a.out, n_frames, "frames")
