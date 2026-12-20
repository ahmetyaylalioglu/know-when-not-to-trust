# Reliability-aware vision–force failure monitoring for peg insertion

YZM5110 Multimodal Learning, course project. A monitor watches a robot peg-in-hole insertion through two cameras and
the wrist force/torque + joint signals, and reports **SUCCESS**, **FAILURE** or **UNRELIABLE** (abstain) per episode.
The proposed model learns how far to trust each modality (reliability gate) and measures whether vision and force tell
the same story (cross-modal consistency residual); it abstains when they disagree instead of answering confidently.

- Results, numbers and dated findings: [`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md)
- Design decisions with alternatives and rationale: [`docs/DECISIONS.md`](docs/DECISIONS.md)
- Pre-registered hypotheses of the mass experiment: [`docs/hypotheses_mass.md`](docs/hypotheses_mass.md)
- Third-party components and licences: [`docs/REUSED_COMPONENTS.md`](docs/REUSED_COMPONENTS.md)
- Result tables (CSV + LaTeX booktabs): `results/tables/`; figures: `results/figures/`, `results/failure_analysis/`;
  demo clips: `results/demo/`
- AI assistance disclosure: [`AI_USE.md`](AI_USE.md); report source: [`report/`](report/)

## Quick start (CPU, no simulator, about 10 s)

`sample_data/` holds 12 test episodes (2 per type) as model inputs, the frozen seed-3 weights of Concat-Robust and
the proposed model, and their validation-chosen thresholds.

```bat
py -3.10 -m venv .venv
.venv\Scripts\python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install numpy scipy
.venv\Scripts\python scripts\run_sample.py
```

It prints each monitor's decision on clean inputs, on a camera blackout from mid episode, and on a cross-modal
conflict (vision of an episode with the opposite label). Expected: all correct on clean inputs; under blackout rule v1
of the proposed model abstains and rule v2 decides from force; under conflict Concat-Robust answers SUCCESS for every
failure while the proposed model returns UNRELIABLE.

## Hardware and software

- One Windows 11 laptop (i9-12950HX, 64 GB RAM, RTX 3080 Ti Laptop GPU 16 GB) runs simulation, training and evaluation.
  ManiSkill's engine (SAPIEN) and its motion planner publish no aarch64 wheels, so an ARM server was not usable.
- ManiSkill 3.0.1 / SAPIEN 3.0.3, CPU physics, `render_backend="sapien_cpu"` (the GPU render backend crashes on this
  two-GPU laptop). Python 3.10.4, PyTorch 2.14.1 + CUDA 12.6; versions pinned in `requirements.txt`.

```bat
py -3.10 -m venv .venv
.venv\Scripts\python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\python -m pip install -r requirements.txt
```

## Data

- **Source:** the official `PegInsertionSide-v1` motion-planning demonstrations (1,000), replayed open loop from their
  seeds with `pd_joint_pos` (the planner does not build on Windows). Every episode uses a guarded insertion: the joint
  target is held once the wrist force exceeds 30 N.
- **Injected failures:** `jam` (box moved 3–8 mm and/or turned 1.5–4°), `drop` (gripper opens during transport),
  `slip` (weakened grip), `partial` (stroke stopped at 30–70 % of its depth), `obstructed` (collision-only block in
  the hole at 30–70 % depth). Mass study: peg mass ×0.5 / ×2 / ×2.5, and `mass_induced` (nominal replays that fail at
  ×2 / ×2.5; test only).
- **Signals:** scene and wrist RGB at 10 Hz, 128×128; wrist force/torque (joint wrench between flange and hand); joint
  positions, velocities and drive torques at 20 Hz.
- **Labels** come from the simulator's success check; a nominal that fails or a failure that succeeds is rejected
  (`rejected.csv`). Splits are by seed (60/20/20); duplicated demo seeds are deduplicated for nominals.
- **Inputs to the models:** frozen DINOv2-S/14 CLS embeddings of both cameras (cached once) and the 33 kinesthetic
  channels normalised with training statistics.

## Reproducing the results

All commands from the repository root with the venv's Python (`.venv\Scripts\python`, abbreviated `python`). Every
number in the report comes from one of these scripts; thresholds are chosen on validation only and each test
condition is run once.

| Step | Command | Output |
|---|---|---|
| Demonstrations | `python -m mani_skill.utils.download_demo PegInsertionSide-v1 -o data/demos` | `data/demos/` |
| Episodes (main) | `python src\sim\generate.py --start 0 --n 1000 --out data\day2` | `data/day2/` (about 3 h) |
| Episodes (obstructed) | `python src\sim\obstruct.py --start 0 --n 500 --out data\day2_obstructed` | `data/day2_obstructed/` |
| Embeddings | `python scripts\cache_embeddings.py data\day2 data\day2_obstructed` (add `--corrupt blackout` for the blackout variant) | `data/emb/dinov2s*/` |
| Shortcut test | `python scripts\shortcut_test.py` | `results/shortcut_first_frame.csv` |
| Separability | `python scripts\separability.py` | `results/separability.csv` |
| Clean baselines | `python scripts\train_baseline.py --kind {vision,kin,concat} --seed 0` | `results/baselines/` |
| Prefix windows | `python scripts\train_baseline.py --kind {vision,kin,concat} --seed {3,4,5} --prefix {0.25,0.5,0.75}` | `results/baselines/*_push.json` |
| Decisive experiment | `python scripts\decisive.py --seeds 3 4 5 --out results\decisive_final` | `results/decisive_final/` |
| Decision rule v2 | `python scripts\decision_v2.py --stage val` then `--stage test` | `results/decisive_final/decision_v2_*.json` |
| Mass data | `bash scripts/gen_mass.sh` and `python src\sim\replay_mass_induced.py` | `data/mass_x*/` |
| Mass experiments | `python scripts\mass_experiments.py --part {shortcut,rejections,e1,e2}`; confound check `--part e1 --probe --within_type drop` | `results/mass/` |
| Component ablation | `python scripts\train_baseline.py --kind {vision,kin} --seed {3,4,5}`, then `python scripts\ablation.py` | `results/ablation/`, `results/tables/ablation.*` |
| Severity sweep (kin noise train-seen, others held out) | `python scripts\cache_embeddings.py data\day2 data\day2_obstructed --corrupt {occlusion,noise,blur} --severity {0.1,0.5,0.9} --split test --cams both --out data\emb\sweep\dinov2s`, then `python scripts\sweep.py` | `results/sweep/`, `results/figures/degradation_*.png` |
| VLM judge (zero-shot Qwen2.5-VL-3B, local) | `python scripts\vlm_judge.py` (model weights in the local Hugging Face cache) | `results/vlm/results.json`, `results/tables/vlm_judge.*` |
| Resources | `python scripts\resources.py` | `results/resources.json`, `results/tables/resources.*` |
| Failure analysis | `python scripts\failure_analysis.py` | `results/failure_analysis/` |
| Demo clips | `python scripts\demo_decisions.py` then `python scripts\demo_clips.py` | `results/demo/*.mp4` |
| Tables | `python scripts\export_tables.py` | `results/tables/` |
| Sample data | `python scripts\export_sample.py` | `sample_data/` |

Set `HF_HUB_OFFLINE=1` once the DINOv2 weights are in the local Hugging Face cache.

Frozen weights of the main results (seeds 3-5) are in `results/decisive_final/models/`; scripts that evaluate these
models reload them instead of retraining.

## Seeds

- **Main results:** training seeds 3, 4, 5 (`results/decisive_final/`); tables report mean ± sd over them.
- **Appendix:** seeds 0, 1, 2 (`results/decisive/`), run before the abstention threshold rule was replaced; kept for
  the record.
- **Data split:** 60 / 20 / 20 by a hash of the demo seed (`src/data/splits.py`); every episode of one demo seed is in
  the same split.
- **Augmentation and validation mixture:** each training run draws its modality dropout and corruptions from
  `np.random.default_rng(seed)`; the validation mixture used for early stopping and thresholds is fixed with
  `np.random.default_rng(123)`.
- **Realism noise:** deterministic per episode (rng seeded from the episode file name), so an episode gets the same
  noise every time it is loaded. Test corruptions use fixed rngs per condition.

## Models

- **Rule+Health:** health checks per stream (missing, F/T flatline, spikes, bias, black frame, frozen and noisy
  embeddings) and a task check (guard stop, stroke ratio from forward kinematics, peg-held check from the gripper drive
  torque); abstains when a stream is unhealthy. Thresholds fitted on validation.
- **Concat-Robust:** GRU encoders per modality, concatenated, trained with modality dropout and train-seen corruptions.
- **Proposed:** the same encoders with a reliability gate per modality, a cross-modal consistency residual, and
  failure / type / corrupted heads. Decision rule v1 abstains when the residual or the corrupted head exceeds a
  validation threshold; rule v2 (designed after observing v1 abstain on every camera blackout) skips the consistency
  check when a stream is flagged missing and decides from the other.

## Reproducibility limits

- The CPU simulation is deterministic per seed on this machine; other machines or library versions may differ slightly
  (float32 physics: replays match to micrometres here).
- Held-out corruptions (calibration offset, cross-modal conflict, desync, freeze, bias drift, occlusion) are blocked
  from training by `src/data/corruption_split.py`.
