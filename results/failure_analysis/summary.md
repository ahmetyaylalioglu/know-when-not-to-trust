# Remaining errors (test split, frozen models seeds 3-5; Rule+Health fitted on validation)

Counts are episodes with the error in at least one seed (seeds in brackets: in all three). Conflict errors are by construction and not listed.

| Model | Condition | Error | Episodes | By type |
|---|---|---|---|---|
| Rule+Health | clean | false alarm | 8 (8) | {'nominal': 8} |
| Rule+Health | calib_3deg_push | silent failure | 10 (10) | {'obstructed': 10} |
| Rule+Health | calib_3deg_push | false alarm | 24 (24) | {'nominal': 24} |
| Concat-Robust | blackout | silent failure | 24 (0) | {'partial': 24} |
| Proposed v2 | clean | UNRELIABLE | 57 (10) | {'partial': 30, 'nominal': 7, 'drop': 4, 'obstructed': 13, 'jam': 1, 'slip': 2} |
| Proposed v2 | calib_3deg_push | UNRELIABLE | 58 (10) | {'partial': 32, 'nominal': 7, 'drop': 3, 'obstructed': 13, 'jam': 1, 'slip': 2} |
| Proposed v2 | blackout | silent failure | 2 (0) | {'slip': 2} |

## Reading (figures `fig_*.png`: frames at four times above |F|, gripper torque, head x, guard and push start)
Counts and types are measured; the mechanisms below are read from the figures of the most persistent case per row
and are not quantified.
- **Rule+Health, clean false alarms (8 nominals):** nominals whose stroke ratio or guard-stop pattern falls outside the
  validation-fitted band; the hand-set task score has no notion of how much variation a nominal shows.
- **Rule+Health, 3° calibration offset during the push:** the offset bends the forward-kinematics stroke estimate, so
  10 obstructed episodes look complete (silent) and 24 nominals look short (false alarm). The learned models are not
  affected because they read the stroke from the joint and force trajectories jointly, not from one FK number.
- **Concat-Robust, camera blackout (silent, partial only; 24 episodes in 1–2 seeds, none in all 3):** partial strokes
  stop below the guard with low force, so the kinesthetic signature is weak; with black frames at the end the model
  sees no visual depth evidence and leans toward success.
- **Proposed rule v2, blackout (2 slip episodes, 1 seed):** same mechanism; slip with a light grip.
- **Proposed, UNRELIABLE on clean inputs (7.3 %):** mostly partial (30) and obstructed (13) episodes, where the stroke
  stops mid-depth without a guard trip, i.e. the cases where vision (peg still visible outside the hole) and force (no
  hard contact) disagree most. They are the ambiguous cases, not random ones; 10 are flagged by all three seeds.
