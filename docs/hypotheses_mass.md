# Hypotheses — unseen physical variation (E2)

Recorded on 20 December 2026, before E2 was run. All failure monitors are
trained on x1 mass only and tested on x0.5 / x2 / x3.

H1 (direction). Problems increase with mass: the further the mass rises above
x1, the more the monitors' error rates (false alarms and/or silent failures)
increase. Test: error rates at x2 and x3 vs x1, per model, with 95% CIs.

H2 (Concat-Robust). For lighter pegs (x0.5) the monitor silently reports OK,
including on true failures (silent-failure rate increases vs x1). For heavier
pegs (x2, x3) it reports failures on nominal episodes (false-alarm rate
increases vs x1).

H3 (proposed model). Cross-modal agreement decreases when the mass differs
from training (the consistency residual c increases), so the UNRELIABLE rate
increases. Light and heavy pegs behave differently (the size of the change in
c and in the UNRELIABLE rate differs between x0.5 and x2/x3).

H4 (Rule+Health). The rule cannot adapt its thresholds: a single fixed
threshold tuned on x1 is not appropriate for other masses; heavy and light
pegs would each need a different fixed threshold. Test: false-alarm and
silent-failure rates of Rule+Health at x0.5/x2/x3 vs x1, and whether
re-tuning the thresholds per mass level (oracle, analysis only) removes
the gap.

Results will be reported against each hypothesis as supported, partly
supported or not supported, including negative findings.
