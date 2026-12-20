# Experiment log

Dated record of what was run, what was found and the numbers behind it. Design decisions and their rationale are in
`docs/DECISIONS.md`; result files are under `results/`.

## 15 Dec 2026 — environment and data

**Environment.** ManiSkill 3.0.1 / SAPIEN 3.0.3 on a Windows laptop (RTX 3080 Ti Laptop 16 GB), Python 3.10, project
virtual environment. The motion planner has no Windows wheel, so the official PegInsertionSide-v1 motion-planning
demonstrations are replayed open loop with `pd_joint_pos` from each demo's seed (10/10 nominal replays succeed).
CPU rendering (`sapien_cpu`) at 128×128; about 39 control steps/s.

**Signals.** Virtual wrist F/T = wrench of the fixed joint between flange and hand (the contact-report sum misses
friction and read 0 N for a held peg); joint drive torque computed from the PD drive (the simulator's `get_qf()` is 0);
joint positions and velocities; scene and wrist RGB every second step (10 Hz). Peg/box poses and the head position
are kept for labels and plots only. Two bugs fixed on day 1: a stale robot handle read before reset (0 N), and an
insert-phase threshold that missed one episode.

**Guarded insertion.** Every episode holds the joint target once wrist |F| > 30 N. 25 N tripped on a nominal
start-up transient (25.7 N). On 50 nominal episodes: 50/50 still succeed; peak force falls from up to 133 N to a median
of 40 N.

**Failure injection.** jam (box moved 3–8 mm lateral and/or 1.5–4° yaw, robot actions unchanged), drop (gripper opens
3–40 steps after the lift), slip (finger target 0–1 mm inside the peg surface), partial (stroke stopped at 30–70 % of
its depth, predicted from the head speed). A sweep found no mid-depth jams in this task: the peg either succeeds
(up to 3.2 mm lateral) or stops at the hole face (−9 to −12 cm). Hence a new type, obstructed: a block inside the hole
at 30–70 % depth.

**Main run.** 1,000 demos → 1,956 kept episodes, 44 rejected by the label check (jam 30/250 still succeeded, nominal
14/1,000 stopped by the guard), 3.1 h. Kept: nominal 986, jam 220, drop 250, slip 250, partial 250; plus 500
obstructed. The official demos contain 312 duplicate seeds with identical actions (688 unique); nominals are
deduplicated by seed: train 1,327 / val 410 / test 412, split by seed, no seed in two splits.
Jam rejects depend on the offset direction: holes moved downward still succeed in 29–36 % of cases (selection effect;
lateral lower bound raised to 3.5 mm for later generation).

**Separability (train split, one cue, 5-fold CV AUROC).** Stroke ratio separates jam / obstructed / partial (≥0.999) but
not drop / slip (0.48). Peak |F| is informative only for partial (0.995): the 30 N guard caps it elsewhere. The final
wrist-camera embedding separates every type (≥0.997).

**Clean baselines (seed 0, test).** vision-only AUROC 1.000 (false alarm 0.015), kinesthetic-only 0.9998, concat 1.000.
With clean sensors the task is saturated; the contribution has to show under degraded inputs.

## 15–16 Dec 2026 — visual shortcut found and fixed

The first-frame shortcut test (DINOv2 CLS of the first stored frame, before any motion) gave obstructed vs nominal
AUROC 0.703 on the scene camera: the block was visible through the hole (0.1 % of pixels). The block was made
collision-only and the 500 obstructed episodes regenerated (500/500 kept, identical physics). After the fix every type
is at chance on the first frame (scene 0.475–0.529, wrist 0.484–0.563 against a permutation-null p95 of about 0.55).
Shortcut test and separability now use StratifiedGroupKFold by seed, which also removed sub-0.5 artefacts.
Separability and clean baselines were unchanged after the fix.

**Episode-fraction prefix windows (seed 0).** AUROC at 25 / 50 / 75 % of the episode: vision 0.505 / 0.493 / 0.694,
kinesthetic 0.477 / 0.513 / 0.693, concat 0.483 / 0.510 / 0.675. The push starts at a median 82 % of the episode, so
these windows measure when a failure happens; replaced by push-stroke windows.

## 20 Dec 2026 — decisive experiment

Proposed model (reliability gate, cross-modal consistency, failure / type / corrupted heads, abstention) vs
Concat-Robust (same augmentation: modality dropout p = 0.3, train-seen corruptions p = 0.3) vs Rule+Health.
Train-seen corruptions actually used (recorded as `train_seen_used` in `results/decisive_final/results.json`):
kinesthetic dropout, kinesthetic noise, F/T spikes and vision blackout; onset uniform in [0, 0.8) of the episode,
severity uniform in [0, 1]. Vision noise / blur are listed train-seen in `src/data/corruption_split.py` but were not
used: their corrupted-variant caches were not ready (DECISIONS.md, 2026-12-20).

**Rule+Health.** Health checks (missing, F/T flatline, spikes, bias, black frame, frozen and noisy embeddings), then a
task check: guard stop, plan-based stroke ratio, and a peg-held check from the gripper drive torque. Without the
held check the rule scored AUROC 0.56 on a 60-episode smoke test of the test split, because drop and slip still
complete the stroke and trip the guard. The diagnosis and the feature (val medians: nominal ≈ 27, drop / slip ≈ 0.3)
were chosen on validation episodes; thresholds are fitted on validation. With it: clean AUROC 0.946. The check
strengthens the baseline, so any bias from how it came about works against the proposed model.

**Main results (frozen code, seeds 3–5, thresholds on validation, test run once; mean over seeds).**

| Condition | Model | AUROC | Silent failure | False alarm | Abstain |
|---|---|---|---|---|---|
| clean | Rule+Health | 0.946 | 0.000 | 0.060 | 0.000 |
| clean | Concat-Robust | 1.000 | 0.000 | 0.000 | 0.000 |
| clean | Proposed | 1.000 | 0.000 | 0.000 | 0.073 |
| calibration offset 3°, during the push | Rule+Health | 0.922 | 0.036 | 0.180 | 0.000 |
| calibration offset 3°, during the push | Concat-Robust / Proposed | 1.000 | 0.000 | 0.000 | 0.000 / 0.074 |
| conflict, vision swapped | Concat-Robust | 0.293 | 0.882 | 0.366 | 0.000 |
| conflict, vision swapped | Proposed | 0.422 | 0.000 | 0.000 | 1.000 |
| conflict, kinesthetic swapped | Rule+Health | 0.059 | 0.692 | 0.992 | 0.000 |
| conflict, kinesthetic swapped | Concat-Robust | 0.765 | 0.630 | 0.098 | 0.000 |
| conflict, kinesthetic swapped | Proposed | 0.634 | 0.000 | 0.000 | 1.000 |
| camera blackout | Rule+Health | 0.946 | 0.000 | 0.000 | 1.000 |
| camera blackout | Concat-Robust | 1.000 | 0.030 | 0.000 | 0.000 |
| camera blackout | Proposed, rule v1 | 1.000 | 0.000 | 0.000 | 1.000 |
| camera blackout | Proposed, rule v2 | — | 0.002 | 0.000 | 0.000 |

Findings: a calibration offset (0.5 / 1.5 / 3°, before or during the push) does not fool the learned models and barely
affects the rule. Cross-modal conflict separates the models: Concat-Robust gives confident wrong answers, the
proposed model's consistency residual exceeds every clean validation residual and it abstains. Rule v1 abstains on
every blackout; rule v2 (designed on validation after observing this; skip the consistency check when one modality is
flagged missing and decide from the other) removes it at a silent-failure rate of 0.002, other conditions unchanged.
Coverage sweep of rule v1: clean abstention 1.1 % at a 99 % target with conflict abstention still 97–98 %.

**Appendix run (seeds 0–2).** The abstention threshold rule was replaced after the test numbers had been seen
(v1: 90 % coverage of the validation mixture with a percentile residual, which saturated at 1 so two seeds never
abstained; v2: 90 % coverage of clean validation items with a z-scored log residual). Both are kept; the frozen
re-run above replaces them as main results.

## 20 Dec 2026 — push-stroke prefix windows (frozen code, seeds 3–5)

| Model | 25 % of push | 50 % | 75 % |
|---|---|---|---|
| vision | 0.704 | 0.878 | 1.000 |
| kinesthetic | 0.748 | 0.976 | 1.000 |
| concat | 0.754 | 0.977 | 1.000 |

Drop and slip are visible before the push. A jam shows in the F/T in the first quarter of the push (0.99) long before
vision (0.57). Obstructed and partial need half the stroke. Concat adds nothing over kinesthetic. At 25 % the validation-chosen
thresholds flag almost every episode (false alarm 0.99–1.00); at 50 % kinesthetic and concat reach false alarm
0.03–0.04 with silent failure 0.07, vision 0.37 and 0.13.

## 20 Dec 2026 — unseen physical variation (peg mass)

Hypotheses were written and committed before E2 (`docs/hypotheses_mass.md`).

**Data.** Mass ×0.5 / ×2 / ×2.5 (×3: 0/6 nominal replays succeed; top level capped at ×2.5). Nominal replays that
failed: ×0.5 4/252, ×2 207/252, ×2.5 241/252, all stopped by the guard at the hole face (peg sagging in the grasp),
none lost. Failed test-split nominals became the type `mass_induced` (26 at ×2, 28 at ×2.5; 54/54 reproduced
deterministically). Selection effect: test nominals ×1 32, ×0.5 32, ×2 6, ×2.5 4. First-frame shortcut across mass
levels: AUROC 0.50–0.51.

**E1 (mass level, 4 classes, balanced accuracy, chance 0.25).** kinesthetic 0.867, concat 0.803, vision 0.406.
Vision is above chance; class composition differs by level and a heavy peg may sag visibly (checked below).

**E2 (monitors trained on ×1).** No error rate rises with mass for any model; every `mass_induced` failure is caught
(they look like jams); the consistency residual stays 0.17–0.20 and the UNRELIABLE rate about 4 %; per-level oracle
thresholds change nothing for Rule+Health. H1–H4: not supported. Limits: small heavy-level nominal counts.

**E1 confound check (within one type, levels balanced; linear probe on time-pooled features, same recipe for both
modalities; the GRU classifiers collapse to a constant at 35–42 episodes per level).** Balanced accuracy, chance 0.25:
drop vision 0.30 / kinesthetic 0.57, slip 0.48 / 0.66, partial 0.31 / 0.72, obstructed 0.45 / 0.73; nominal
(3 levels, chance 0.33) 0.44 / 0.67; all types pooled 0.41 / 0.71. Most of the vision accuracy came from the class
composition per level; a weak residual cue remains for slip and obstructed (wide intervals).

## 20 Dec 2026 — failure analysis (frozen models, test)
Remaining errors with frames and force traces in `results/failure_analysis/` (counts measured; mechanisms read from
the figures, not quantified). Rule+Health: 8 clean false alarms; at a
3° calibration offset during the push the forward-kinematics stroke estimate is bent (10 obstructed silent, 24 nominal
false alarms). Concat-Robust under blackout: silent failures only on partial strokes (low force, no guard trip, no
visual evidence after the blackout; 24 episodes in one or two seeds). Proposed rule v2 under blackout: 2 slip episodes
in one seed. The proposed model's clean UNRELIABLE flags fall mostly on partial and obstructed episodes, where vision
and force disagree most.

## 20 Dec 2026 — severity sweep and resources
Frozen models, test run once; vision freeze / occlusion / noise / blur and kinesthetic freeze / bias drift / noise /
desync (k = 2 / 5 / 10) at severities 0.1 / 0.5 / 0.9 (`results/tables/sweep.csv`, `results/figures/`). The proposed
model has no false alarms and silent failure ≤ 0.001 everywhere, at the price of coverage: abstention 74–92 % with a
frozen camera, 53–60 % under strong vision noise / blur / occlusion, 91–100 % under strong kinesthetic noise.
Concat-Robust never abstains; its errors are false alarms with a frozen camera (0.29–0.53) and silent failures under
vision noise (≤ 0.053) and strong bias drift (0.026). Rule+Health abstains on every frozen F/T stream and at desync
k = 10, and loses accuracy under bias drift and kinesthetic noise. Not tuned on these results (held out); recognising a
frozen or noisy stream and deciding from the other one is future work.

Train-seen status of the sweep corruptions (column `Status` in `results/tables/sweep.*`): kinesthetic noise is the
same generator as in training (severity uniform in [0, 1] there, 0.1 / 0.5 / 0.9 here), so it is **not held out**; the
high abstention under strong kinesthetic noise is the corrupted head recognising a corruption it was trained on. Vision
noise / blur are defined as train-seen but were never used in training, so for these models they are **effectively
held out**. Vision freeze / occlusion and kinesthetic freeze / bias drift / desync are held out by design
(`HeldOutLeak` blocks them in train and validation). The table numbers are unchanged; only the label was added.

Resources (batch 1, one episode per decision): proposed model 423 k trainable parameters, 14 ms CPU / 12 ms GPU per
decision; Concat-Robust 338 k, 11 / 4.7 ms; Rule+Health 0.5 ms CPU. The frozen DINOv2-S encoder dominates online cost:
13 ms per frame pair on the GPU, 163 ms on the CPU.

## 20 Dec 2026 — zero-shot VLM judge (Qwen2.5-VL-3B-Instruct, fp16, local)
Protocol fixed before the run (`scripts/vlm_judge.py`): 100 stratified test episodes, threshold (max F1) on 40
validation episodes, four stored frames per camera, score from the SUCCESS / FAILURE first-token logits. Validation
AUROC 0.41; test AUROC 0.62 clean and 0.56 under a camera blackout from mid episode. P(fail) is almost the same for
every type (mean 0.33 for nominal and for every failure type), so the validation threshold flags almost everything:
false alarm 0.97, silent failure 0.015. A general-purpose 3B model does not tell success from failure in these
128×128 frames without task training; the trained vision-only baseline reaches AUROC 1.000 on the same frames.
Runtime about 2 s per episode on the laptop GPU (240 episodes in 454 s). Larger VLMs or fine-tuning were not tried.

## 20 Dec 2026 — component ablation (frozen protocol, seeds 3–5)
`scripts/ablation.py` reuses the frozen `scripts/decisive.py` data, augmentation, epochs, early stopping and
validation-only thresholds; each test condition run once. The frozen full models, reloaded, reproduce
`results/decisive_final/` and `results/sweep/` exactly (largest difference 0). Variants: **A** no gates
(g_v = g_k = 1, z = z_v + z_k; retrained); **B** no cross-modal consistency (residual fixed at 0, so no consistency
loss; abstains on the corrupted head only, tau_u = 90 % quantile on clean validation; retrained); **C** the frozen
full model with abstention disabled (failure head, max-F1 threshold on the validation mixture); **D** vision-only and
kin-only (`scripts/train_baseline.py`, full episode, clean only). Mean ± sd in `results/tables/ablation.*`.

- **Consistency is the component that carries the conflict result.** Without it (B) a swapped vision stream gives
  silent failure 0.53 ± 0.07 and false alarm 0.55 ± 0.11 at abstention 0.16; the full model abstains on all of them.
  Under a swapped kinesthetic stream B: silent 0.21, false alarm 0.28, abstention 0.20. With a frozen camera (0.9) B
  raises false alarms (0.16) and its AURC grows from 0.04 to 0.27; under strong vision noise its silent failure is
  0.037 (full model 0.001).
- **Abstention is what turns the scores into safe decisions (C).** The full model's failure head alone behaves like
  Concat-Robust: conflict_vision silent 0.65 / false alarm 0.46, frozen camera false alarm 0.73 ± 0.37, vision noise
  silent 0.041, bias drift silent 0.019. AUROC is unchanged by construction.
- **The gates add little here (A).** Without gates the model is close to the full one on most conditions (conflict
  abstention 1.00, blackout abstention 1.00 under v1, bias drift silent 0.000 / abstention 0.25); clean abstention is
  slightly higher (0.10 vs 0.07) and frozen-camera abstention lower (0.76 vs 0.92), both without errors. The gate is kept in the model, but the
  report does not credit it with the robustness results.
- **Blackout:** rule v2 removes the abstention for every variant (A, B, full) with silent failure ≤ 0.007; v2 differs
  from v1 only under blackout among these conditions.
- **Unimodal (D, clean):** vision-only AUROC 1.000, silent 0.001, false alarm 0.003; kin-only AUROC 0.999, silent
  0.010, false alarm 0.015. Either modality alone suffices on clean data; the multimodal design matters under
  corrupted or conflicting inputs.

Variant B keeps the unused predictor weights (357 k of its 423 k parameters are used); A keeps the unused gate MLPs.
Runtime on the laptop GPU: D about 4 min for six runs (mostly data loading), A + B + C + references 208 s; about
8 min in total.
