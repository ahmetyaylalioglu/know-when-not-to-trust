# Hypotheses: visually identical, physically different parts

Written and committed **before** E2 is run. The predictions below are filled in and committed before any E2 result
exists; they are not edited afterwards. Results go to a separate file.

## Setup (summary)
- Same demos replayed with peg mass scaled ×0.5 / ×1 / ×2 / ×3; same geometry and visual material.
- About 250 episodes per non-default level, nominal and the existing failure types, split by seed as before.
- If the gripper does not hold the ×3 peg during transport, the top level is capped at ×2.5.
- First-frame shortcut test across mass levels must be at chance (AUROC ≈ 0.5).

## E1: property estimation (mass level from clean inputs, 3 seeds)

| Input | Predicted accuracy | Reason |
|---|---|---|
| vision-only | _TBD_ | |
| kinesthetic-only | _TBD_ | |
| concat | _TBD_ | |

## E2: unseen physical variation (monitors trained on ×1 only; tested on ×0.5 / ×2 / ×3)

Predicted direction per model and mass level (failure AUROC, false-alarm rate, silent-failure rate, UNRELIABLE rate).

| Model | ×0.5 | ×2 | ×3 |
|---|---|---|---|
| Rule+Health | _TBD_ | _TBD_ | _TBD_ |
| Concat-Robust | _TBD_ | _TBD_ | _TBD_ |
| Proposed | _TBD_ | _TBD_ | _TBD_ |

### Specific predictions
1. _TBD_
2. _TBD_
3. _TBD_

### What would falsify them
- _TBD_
