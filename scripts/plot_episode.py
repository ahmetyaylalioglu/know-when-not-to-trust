"""Plot the virtual F/T and joint-torque traces of one recorded episode, with the phases shaded.
Usage: python scripts/plot_episode.py data/nominal_day1/ep_00000.h5 notes/day1/ep_00000_signals.png"""
import sys
import h5py, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PH = ["approach", "grasp", "align", "insert"]; PC = ["#f2f2f2", "#fde9c9", "#dbe9f6", "#d9f0d3"]
src, dst = sys.argv[1], sys.argv[2]
with h5py.File(src) as f:
    d = {k: f[k][:] for k in f}; attrs = dict(f.attrs)
t = np.arange(len(d["ft"])) / 20.0
fig, ax = plt.subplots(5, 1, figsize=(11, 13), sharex=True)
def shade(a):
    for p in range(4):
        idx = np.flatnonzero(d["phase"] == p)
        if len(idx): a.axvspan(t[idx[0]], t[idx[-1]] + 0.05, color=PC[p], lw=0, label=PH[p])
for a in ax: shade(a)
for i, n in enumerate("xyz"): ax[0].plot(t, d["ft"][:, i], label=f"F{n}")
ax[0].plot(t, np.linalg.norm(d["ft"][:, :3], axis=1), "k", lw=1, label="|F|"); ax[0].set_ylabel("wrist force\nhand frame (N)")
for i, n in enumerate("xyz"): ax[1].plot(t, d["ft"][:, 3 + i], label=f"T{n}")
ax[1].set_ylabel("wrist torque\n(N m)")
ax[2].plot(t, np.linalg.norm(d["peg_box_f"], axis=1), "C3", label="|F peg-box| (privileged)"); ax[2].set_ylabel("peg-box\ncontact (N)")
for i in range(7): ax[3].plot(t, d["tau"][:, i], lw=1, label=f"j{i + 1}")
ax[3].set_ylabel("drive torque\nbeyond gravity (N m)")
ax[4].plot(t, d["gripper_width"] * 100, "C0", label="gripper width (cm)")
ax[4].plot(t, d["head_x"] * 100, "C2", label="peg head x in hole frame (cm)"); ax[4].axhline(0, color="k", lw=0.5)
ax[4].set_ylabel("cm"); ax[4].set_xlabel("time (s), control 20 Hz")
for a in ax: a.legend(loc="upper left", fontsize=7, ncol=6); a.grid(alpha=0.3)
fig.suptitle(f"{src.split('/')[-1]}  seed {attrs['seed']}  {attrs['failure_type']}  success {attrs['success']}")
fig.tight_layout(); fig.savefig(dst, dpi=130); print("saved", dst)
