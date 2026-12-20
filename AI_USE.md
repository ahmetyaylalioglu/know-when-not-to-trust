# AI assistance

AI tools were used in this project as permitted for the practical project, with disclosure (YZM5110, week 1).

- **Claude (chat, claude.ai):** design discussion, literature search, interpretation of results, task briefs for the
  coding agent, report text, report tables and architecture diagram, presentation slides.
- **Claude Code (coding agent, run on my own laptop):** implementation of the simulation pipeline, models, baselines,
  experiments, figures, demo clips, repository documentation and Git history clean-up.
- **Qwen2.5-VL-3B-Instruct** is evaluated as a baseline (zero-shot VLM judge), not used as an assistant.

No AI tool had access to company data, and none generated or altered results: every number in the report comes from
the scripts in this repository and their saved outputs.

## How the work was divided

**From me.** The problem area (monitoring robot insertions with vision and force, connected to my robotics work), the
constraints (no company data, a public simulator, a single laptop), and the research question of the mass study
(visually identical parts with different physical properties), including the four hypotheses in
`docs/hypotheses_mass.md`, written before the experiment ran.

**Developed in discussion with Claude.** The method. Claude proposed the candidate designs and their components
(reliability gates, learned cross-modal consistency, abstention) and the baselines; I chose this design among the
options discussed. The leakage checks and the frozen re-run protocol were also developed in discussion.

**My decisions during the work.** Approving every protocol change recorded in `docs/DECISIONS.md`, including the
frozen re-run after a test-set issue; asking for the confound check of the mass experiment (E1); running the VLM judge
despite the expected weak result; and choosing which results to report, negative ones included.

**From Claude Code.** Implementation, and some implementation-level proposals (for example the obstructed failure
type), each accepted by me and recorded in `docs/DECISIONS.md`.

## What I checked myself

- Ran `scripts\run_sample.py` and saw the expected decisions.
- Watched the four demo clips in `results/demo/`.
- Compared the main numbers in the report with `results/tables/`.
- Fed back problems I noticed in intermediate results, for example the false-alarm issue behind the early-window
  result, and that the raw E1 result and the within-type check must be reported together.

## Timeline (2026)

| Date | Work |
|---|---|
| 13 Dec | Topic and method chosen; first brief for the coding agent |
| 15 Dec | Simulation pipeline, failure types, baselines; a visual shortcut found and fixed |
| 16 Dec | Mass research question added |
| 20 Dec | Proposed model, frozen re-run, decision rule v2, mass study, severity sweep, resources, VLM judge, ablation; report, slides and public repository |
