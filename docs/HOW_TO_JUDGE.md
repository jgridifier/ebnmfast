# HOW_TO_JUDGE.md — judging ebnmfast output

## Quick summary

Always run both checks before trusting any flags:

```python
print(fit.diagnostics())
print(fit.null_test(B=200))
```

A `warn` verdict on `diagnostics()` is expected (the lfsr calibration check is
always `warn`). A `fail` verdict on any check means do not trust the results.

---

## Diagnostics

`fit.diagnostics()` returns a `Report` with five `Check` objects.

| Check | What it looks at | Pass | Warn | Fail |
|---|---|---|---|---|
| `n_minimum` | n vs power-study minimum | n ≥ 500 | 10 ≤ n < 500 | n < 10 |
| `s_constant` | variability of s values | s values vary | all s identical, n ≥ 3 | all s identical, n < 3 |
| `pi0_high` | null fraction π₀ | π₀ < 0.98 | 0.98 ≤ π₀ < 0.999 | π₀ ≥ 0.999 |
| `ll_normal_gap` | ash vs normal loglik gap | gap < 10 | 10 ≤ gap < 100 | gap ≥ 100 |
| `lfsr_calibration` | known calibration limitation | — | always | — |

### n_minimum

**Minimum n for 80% LRT null-test power: 500 units (pre-registered E4c study).**

Pre-registered LRT power study (PREREG-E4c.md, results in research/results/E4c_power.json):
B=200 reps, B_param=50 bootstrap draws per rep; A ∈ {1.5σ, 1.0σ}; 10% true effects;
seed 20461129. 17/18 cells completed (n=2000 null not completed; study killed at time limit).

| n | LRT power (A=1.5σ) | LRT power (A=1.0σ) | null size |
|---|---|---|---|
| 50 | 21.5% | 9.0% | 2.0% |
| 100 | 35.0% | 12.0% | 2.0% |
| 200 | 49.5% | 17.0% | 1.5% |
| 500 | **85.0%** | 28.5% | 6.5% |
| 1,000 | 99.0% | 50.0% | 3.0% |
| 2,000 | 100.0% | 74.0% | — |

80% LRT null-test power first reached at n = 500 for A = 1.5σ (the library's updated
`n_minimum` threshold). For A = 1.0σ effects, 80% power is not reached by n = 2,000.

**Size check (all-null scenario):** n=50/100/200 show size 1.5–2.0%, below the
pre-registered bar of [3%, 7%]. This is consistent with conservative behavior from
the fixed-scale grid optimization (see PREREG-E4c.md §3). n=500 shows 6.5% (within bar);
n=1000 shows 3.0% (within bar). n=2000 not completed.

**Legacy sign-flip test (E4/E4b studies):** flag power 80.7% first reached at n=5,000
(PREREG-E4b.md); sign-flip null-test power only 33.5% at n=10,000. These numbers
reflect flag power, not LRT power; superseded by the E4c LRT study.

### lfsr_calibration (standing warn)

This check is **always warn**. The lfsr calibration was off by 5.4 points in the
0.2–0.5 bin on the validation dataset (accepted 2026-11-29 under Jared's delegation).

- Flags at lfsr < 0.05: reliable — 1.9% wrong-sign rate on the validation data.
- lfsr values in the 0.2–0.5 range: may be miscalibrated by up to ~5 points.
- lfsr values > 0.5: not independently validated.

---

## The null test

`fit.null_test(B=200)` runs a **parametric bootstrap likelihood-ratio test** (default,
method='lrt', PREREG-E4c.md). The LRT statistic T = 2*(L_ash − L_null) compares the
ash fit to the pure null model (x_i ~ N(0, s_i²)). The null distribution is simulated
by drawing B bootstrap datasets x* ~ N(0, s_i²), refitting ash on each, and computing
T* for each. p = (1 + #{T* ≥ T}) / (B + 1).

- **pass** (p < 0.05): data is not consistent with the all-null model; evidence for
  real effects.
- **warn** (0.05 ≤ p < 0.20): borderline; weak evidence against the all-null model.
- **fail** (p ≥ 0.20): data is consistent with the all-null model.

The LRT has real power against any pattern of non-zero effects, including balanced
bidirectional effects (unlike the sign-flip test).

**Legacy sign-flip test:** `fit.null_test(B=200, method='signflip')` runs the original
sign-flip test on the sum of posterior means for flagged units (check name `sign_flip_null`).
Preserved for backward compatibility and direct replication of E4/E4b results. It has
power only against net-directional effects (≤ 0.7% power at n ≤ 2,000; see E4b results).

**lfsr_calibration no fail level:** The miscalibration is a bounded, known bias (5.4
points in the 0.2–0.5 bin) accepted as a standing limitation. There is no principled
threshold at which this bias becomes "too large" beyond the documented value, so it
stays a standing warn with no fail level (PREREG-E4c.md §5).

---

## Failure modes

**All effects shrunk to zero (pi0 = 1).**
Occurs when the signal is too weak (small n, small effect size, or high noise).
Check: pi0_high warn and no flags.

**Many false flags (lfsr ≈ 0.05 for most flagged units).**
Occurs when n is large and the mixture prior over-fits the grid. Check: ll_normal_gap
warn (heavy tails) or many flags with lfsr right at the 0.05 boundary.

**lfsr miscalibration in the 0.2–0.5 range.**
Known limitation. Do not interpret lfsr values in this range as exact probabilities.
Use flags (lfsr < 0.05) for decisions, not lfsr values in the grey zone.

**Identical standard errors.**
If all s values are the same, the posterior is a single mixture applied uniformly.
May indicate that σ̂ was estimated from a single pooled estimate. Check: s_constant warn.

---

## When not to use ebnmfast

- **n < 100**: too few units for the mixture prior to be reliable.
- **Non-independent observations**: ebnm assumes independent x_i.
- **Non-Gaussian noise**: the model assumes x_i | θ_i ~ N(θ_i, s_i²).
- **Very sparse signal** (< 1% true effects, weak effect size): the mixture prior
  may not identify any components; check pi0_high.

---

## Good output

A typical good result looks like:

```
verdict: warn
  [PASS] n_minimum: n=600 ≥ minimum 500 (LRT 80% power threshold, E4c) (value=600)
  [PASS] s_constant: measurement uncertainties vary (value=0.4821)
  [PASS] pi0_high: pi0=0.8234 < 0.98 (value=0.8234)
  [PASS] ll_normal_gap: ash vs normal loglik gap 8.3 is small (value=8.3)
  [WARN] lfsr_calibration: known limitation ... (value=5.4)
```

The aggregate verdict is `warn` solely because of the standing lfsr calibration warn.
If the only warn is `lfsr_calibration`, the results are reliable for flags (lfsr < 0.05).
