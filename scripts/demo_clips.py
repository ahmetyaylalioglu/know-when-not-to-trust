"""Demo clips, 1920x1080, real time (20 fps = control rate). Each stored test episode is re-run in the simulator to get
a high-resolution view (replay checked against the stored trace), and overlaid with: the scenario, the 128x128
frames the models actually receive (with the scenario's corruption applied), the wrist force trace with a cursor,
and at the end the decision of every monitor (results/demo/decisions.json: frozen seed-3 models, same corrupted
inputs as the reported test conditions).
    python scripts/demo_decisions.py && python scripts/demo_clips.py      -> results/demo/*.mp4"""
import json, os, sys
import h5py, numpy as np, imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay_hires import replay
W, H, FPS, HOLD = 1920, 1080, 20, 4.0
try: F_T, F_M, F_S = (ImageFont.truetype("arialbd.ttf", 38), ImageFont.truetype("arial.ttf", 26), ImageFont.truetype("arial.ttf", 21))
except OSError: F_T = F_M = F_S = ImageFont.load_default()
TEXT = {
 "success": ("Typical success", ["Clean sensors. Every monitor reports SUCCESS."]),
 "obstructed_calibration_offset": ("Obstructed hole under a calibration offset",
   ["A hidden block stops the peg halfway (failure).", "Joint encoder offset of 3° appears during the push:",
    "the force/kinematics rule reads a complete stroke and misses it;", "the learned vision + force monitors catch it."]),
 "camera_blackout": ("Camera blackout", ["Both cameras go black mid-episode (jammed peg, failure).",
   "Rule v1 of the proposed model abstains; rule v2 sees the vision", "stream flagged missing and decides from force."]),
 "cross_modal_conflict": ("Cross-modal conflict", ["Force: the peg is dropped (failure). Vision: frames of a",
   "successful episode. Concat-Robust trusts vision and reports success;", "the proposed model flags the episode UNRELIABLE."]),
}
COL = dict(correct=(46, 125, 50), wrong=(198, 40, 40), UNRELIABLE=(239, 140, 0), truth=(84, 110, 122))   # colour = correctness

def panel(draw, xy, wh, alpha_img, fill=(0, 0, 0, 170)):
    ov = Image.new("RGBA", wh, fill); alpha_img.alpha_composite(ov, xy)

def stored(path):
    with h5py.File(path, "r") as f: return f["rgb_base"][:], f["rgb_hand"][:], f["img_steps"][:], np.linalg.norm(f["ft"][:, :3], axis=1)

def find(fname):
    for d in ("data/day2", "data/day2_obstructed"):
        p = os.path.join(d, fname)
        if os.path.exists(p) and (("obstructed" in fname) == d.endswith("obstructed")): return p

def clip(key, dec, out):
    path = find(dec["file"]); frames, rec, dev = replay(path, W, H); assert dev < 1e-3, f"replay deviates: {dev} m"   # float32 physics: micrometre noise
    base, hand, steps, Fm = stored(path); T = len(frames)
    if dec["donor"]:                                    # conflict: vision stream of another episode, resampled as in the experiment
        db, dh, _, _ = stored(find(dec["donor"])); idx = np.round(np.linspace(0, len(db) - 1, len(base))).astype(int); base, hand = db[idx], dh[idx]
    black = dec["black_frames"]
    title, lines = TEXT[key]; wr = imageio.get_writer(out, fps=FPS, codec="libx264", quality=8, macro_block_size=8)
    def compose(t, final=False):
        im = Image.fromarray(frames[min(t, T - 1)]).convert("RGBA"); d = ImageDraw.Draw(im)
        panel(d, (30, 30), (900, 70 + 36 * len(lines)), im); d = ImageDraw.Draw(im)
        d.text((50, 42), title, font=F_T, fill="white")
        for j, l in enumerate(lines): d.text((50, 95 + 36 * j), l, font=F_M, fill=(230, 230, 230))
        k = min(int(np.searchsorted(steps, t, side="right")) - 1, len(base) - 1); k = max(k, 0)
        b, h = base[k], hand[k]
        if black and black[k]: b = h = np.zeros_like(b)
        panel(d, (W - 330, 30), (300, 700), im); d = ImageDraw.Draw(im)
        d.text((W - 310, 40), "model input (128×128)", font=F_S, fill="white")
        if dec["donor"]: d.text((W - 310, 64), "vision from another episode", font=F_S, fill=(255, 190, 80))
        for j, (img, nm) in enumerate(((b, "scene camera"), (h, "wrist camera"))):
            y0 = 95 + j * 290; im.paste(Image.fromarray(img).resize((256, 256), Image.NEAREST), (W - 308, y0)); d.text((W - 308, y0 + 258), nm, font=F_S, fill="white")
        if dec["corrupt_onset_step"] is not None and t >= dec["corrupt_onset_step"]:
            d.text((W - 310, 695), "encoder offset 3° active", font=F_S, fill=(255, 190, 80))
        # force strip
        x0, y0, w, hgt = 30, H - 200, W - 60, 170; panel(d, (x0, y0), (w, hgt), im); d = ImageDraw.Draw(im)
        fmax = 60.0; X = lambda s: x0 + 20 + (w - 40) * s / max(T - 1, 1); Y = lambda v: y0 + hgt - 20 - (hgt - 50) * min(v, fmax) / fmax
        d.line([(X(0), Y(30)), (X(T - 1), Y(30))], fill=(200, 200, 200), width=1); d.text((X(0) + 4, Y(30) - 24), "30 N guard", font=F_S, fill=(200, 200, 200))
        pts = [(X(s), Y(Fm[s])) for s in range(min(t + 1, len(Fm)))]
        if len(pts) > 1: d.line(pts, fill=(100, 180, 255), width=3)
        d.line([(X(min(t, T - 1)), y0 + 10), (X(min(t, T - 1)), y0 + hgt - 10)], fill="white", width=1)
        d.text((x0 + 20, y0 + 8), f"wrist force |F|   step {min(t, T - 1)} / {T - 1}   ({min(t, T - 1) / 20:.1f} s)", font=F_S, fill="white")
        if final:
            rows = [("Ground truth", dec["truth"]), ("Rule+Health", dec["rule"]), ("Concat-Robust", dec["concat_robust"]),
                    ("Proposed, rule v1", dec["proposed_v1"]), ("Proposed, rule v2", dec["proposed_v2"])]
            px, py = W // 2 - 380, H // 2 - 190; panel(d, (px, py), (760, 70 + 56 * len(rows)), im, (10, 10, 10, 215)); d = ImageDraw.Draw(im)
            d.text((px + 24, py + 16), "Monitor decisions (green correct, red wrong, amber abstain)", font=F_M, fill="white")
            for j, (n, v) in enumerate(rows):
                yy = py + 64 + 56 * j; d.text((px + 24, yy + 8), n, font=F_M, fill="white")
                c = COL["truth"] if j == 0 else COL["UNRELIABLE"] if v == "UNRELIABLE" else COL["correct" if v == dec["truth"] else "wrong"]
                d.rounded_rectangle((px + 470, yy, px + 730, yy + 44), 8, fill=c); d.text((px + 485, yy + 8), v, font=F_M, fill="white")
        return np.asarray(im.convert("RGB"))
    for t in range(T): wr.append_data(compose(t))
    last = compose(T - 1, final=True)
    for _ in range(int(HOLD * FPS)): wr.append_data(last)
    wr.close(); Image.fromarray(last).save(out.replace(".mp4", "_final.png")); print(key, "->", out, T, "steps", flush=True)

if __name__ == "__main__":
    D = json.load(open("results/demo/decisions.json")); os.makedirs("results/demo", exist_ok=True)
    for i, (k, dec) in enumerate(D.items()):
        out = f"results/demo/{i + 1}_{k}.mp4"
        if not os.path.exists(out.replace(".mp4", "_final.png")): clip(k, dec, out)
