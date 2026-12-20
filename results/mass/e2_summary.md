| Model | Mass | auroc | false_alarm | silent_failure | unreliable | unreliable_nominal | c (proposed) |
|---|---|---|---|---|---|---|---|
| rule | x1 | 0.912 [0.799, 1.000] | 0.094 [0.000, 0.214] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | nan [nan, nan] |
| rule | x0.5 | 0.972 [0.904, 1.000] | 0.031 [0.000, 0.108] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | nan [nan, nan] |
| rule | x2 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | nan [nan, nan] |
| rule | x2.5 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | nan [nan, nan] |
| concat_robust | x1 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | nan [nan, nan] |
| concat_robust | x0.5 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.014 [0.000, 0.049] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | nan [nan, nan] |
| concat_robust | x2 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | nan [nan, nan] |
| concat_robust | x2.5 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | nan [nan, nan] |
| proposed | x1 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.041 [0.016, 0.072] | 0.031 [0.000, 0.083] | 0.196 [0.169, 0.231] |
| proposed | x0.5 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.063 [0.025, 0.114] | 0.031 [0.000, 0.080] | 0.180 [0.141, 0.226] |
| proposed | x2 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.042 [0.008, 0.080] | 0.056 [0.000, 0.167] | 0.171 [0.146, 0.200] |
| proposed | x2.5 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.037 [0.013, 0.071] | 0.000 [0.000, 0.000] | 0.199 [0.171, 0.230] |

Silent-failure rate on mass_induced episodes (nominal replays that failed because of the mass):

- rule x2: silent 0.000, UNRELIABLE 0.000 (n = 26)
- rule x2.5: silent 0.000, UNRELIABLE 0.000 (n = 28)
- concat_robust x2: silent 0.000, UNRELIABLE 0.000 (n = 26)
- concat_robust x2.5: silent 0.000, UNRELIABLE 0.000 (n = 28)
- proposed x2: silent 0.000, UNRELIABLE 0.051 (n = 26)
- proposed x2.5: silent 0.000, UNRELIABLE 0.071 (n = 28)

Rejection breakdown per mass level (selection effect of the label check):

| Mass | Injected type | Kept | Rejected: reason (count) |
|---|---|---|---|
| x1 | drop | 63 | — |
| x1 | jam | 57 | injected failure still succeeded (6) |
| x1 | nominal | 245 | nominal failed: guard stop, peg misaligned at the hole face (5) |
| x1 | obstructed | 250 | — |
| x1 | partial | 62 | — |
| x1 | slip | 62 | — |
| x1 | (nominal failures in test split → mass_induced) | 0 | |
| x0.5 | drop | 63 | — |
| x0.5 | jam | 60 | injected failure still succeeded (3) |
| x0.5 | nominal | 248 | nominal failed: guard stop, peg misaligned at the hole face (4) |
| x0.5 | obstructed | 60 | — |
| x0.5 | partial | 63 | — |
| x0.5 | slip | 63 | — |
| x0.5 | (nominal failures in test split → mass_induced) | 0 | |
| x2 | drop | 63 | — |
| x2 | jam | 59 | injected failure still succeeded (4) |
| x2 | nominal | 45 | nominal failed: guard stop, peg misaligned at the hole face (207) |
| x2 | obstructed | 60 | — |
| x2 | partial | 63 | — |
| x2 | slip | 63 | — |
| x2 | (nominal failures in test split → mass_induced) | 26 | |
| x2.5 | drop | 63 | — |
| x2.5 | jam | 58 | injected failure still succeeded (5) |
| x2.5 | nominal | 11 | nominal failed: guard stop, peg misaligned at the hole face (241) |
| x2.5 | obstructed | 60 | — |
| x2.5 | partial | 63 | — |
| x2.5 | slip | 63 | — |
| x2.5 | (nominal failures in test split → mass_induced) | 28 | |
