# Vibration Trend Classification and Onset Estimation

Entry for the make.fun bounty `u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`.

`main.py` (Python 3.13 standard library only) reads JSON `.in` files from
`MAKEFUN_INPUT_DIR` and writes `{"label", "onset_time"}` JSON `.out` files to
`MAKEFUN_OUTPUT_DIR`. Labels: `sustained_rise`, `step_stable`,
`spike_recovery`, `no_change`, `insufficient_data`.

Method: floor/inactive-reading separation, Hampel de-glitching, equal-count
binning, a departure scan against the early baseline, then onset refinement
by a local-plateau level crossing or, for genuinely rising departures, a
flat-before / linear-after kink fit. Rules A/B/C (insufficient data) and the
confirmation thresholds (pre >=6 readings / >=10 days, post >=7 / >=14 days)
are enforced before a change label is returned.

Local dev score: 8/8 public examples, ~50 ms per case (limit 1.2 s).
