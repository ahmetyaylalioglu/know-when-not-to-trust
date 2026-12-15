# YZM5110 Practical — Reliability-aware vision–force failure monitoring for peg insertion

Course project (YZM5110 Multimodal Learning). Plan and rules: [BRIEF.md](BRIEF.md); daily notes in [notes/](notes/).

## Hardware and software

- **One machine:** a Windows 11 laptop with i9-12950HX, 64 GB RAM and an NVIDIA RTX 3080 Ti Laptop GPU (16 GB, driver 596.71). Simulation, training, evaluation and the demo all run here; no server is used.
- **Simulator:** ManiSkill 3.0.1 with SAPIEN 3.0.3. Physics runs on the CPU, rendering through SAPIEN's Vulkan renderer with `render_backend="sapien_cpu"`. The `"gpu"` render backend crashes on this laptop, which has two GPUs (Intel and NVIDIA).
- **Python and libraries:** Python 3.10.4 in a venv; PyTorch 2.14.1 with CUDA 12.6. Versions are pinned in `requirements.txt`; how to recreate the venv is in `environment.yml` and BRIEF §3.

## Data

- **Source:** the official `PegInsertionSide-v1` motion-planning demos (1,000, all successful), replayed open loop from their seeds. mplib does not build on Windows, so the demos are replayed instead of planned.
- **Guarded insertion in every episode:** the joint target is held once the wrist force exceeds 30 N.
- **Injected failures:**
  - `jam`: the box with the hole is moved 3–8 mm and/or turned 1.5–4°, and the actions are left unchanged;
  - `drop`: the gripper opens during transport;
  - `slip`: the grip is weakened;
  - `partial`: the insertion stroke stops at 30–70 % of its depth;
  - `obstructed`: a burr / foreign object (small kinematic block) sits in the hole at 30–70 % of the stroke
    (`src/sim/obstruct.py`, 500 episodes, generated separately).
- **Recorded signals:**
  - RGB at 10 Hz from the scene camera and the wrist camera, 128×128;
  - the wrist force/torque, read as the joint wrench between the flange and the hand;
  - joint positions, velocities and drive torques, and the gripper width;
  - the task phase.
- **Labels** come from the simulator's success check. A nominal that fails or a failure that succeeds is rejected
  (`rejected.csv`); nominal rejects (~1.3 %) are mostly the 30 N guard stopping before the peg is seated.
- **Duplicate demos:** in the 1,000 official demos, 312 seeds appear twice with identical actions (688 unique demos),
  so their nominal replays are identical. Nominals are deduplicated by seed (`src/data/splits.py: dedupe_nominal`);
  failures replayed from a duplicate demo differ (other failure type and parameters) and are kept. Splits are by
  seed, so duplicates never cross splits (`check_no_cross_split`).
- **Class balance:** after dedup, failures outnumber nominals by about 2–3 : 1. Failure prevalence is deliberately
  far higher than on a real line; training uses class weights and evaluation reports AUROC / AUPRC / silent-failure
  rate, not accuracy.

```bat
.venv\Scripts\python src\sim\generate.py --start 0 --n 1000 --out data\day2
.venv\Scripts\python scripts\plot_episode.py data\day2\ep_00000_nominal.h5 notes\day1\ep_00000_signals.png
```

## Reproducibility limits

- The CPU simulation is deterministic per seed on this machine. Other machines or library versions may differ slightly.
- Every number in the report comes from a script in this repository.
