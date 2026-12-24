# H0_baseline (Zero-Prior Neutral Baseline)

`H0_baseline` is the starting point for capability boundary measurement and Meta-Harness RSI evolution.

- **Policy**: Strictly neutral tool reference only (`--profile h0 --mode auto`).
- **No strategy priors**: Does not inject workflow routing heuristics, skills, or budget hints.
- **Role in RSI**: All evolved harnesses (`H1`, `H2`, ...) are evaluated and ranked against `H0_baseline` via `eval.scoring.lexicographic_rank_key`.
