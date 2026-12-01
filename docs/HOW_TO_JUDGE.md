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
| `n_minimum` | n vs power-study minimum | n ≥ 5,000 | 10 ≤ n < 5,000 | n < 10 |
| `s_constant` | variability of s values | s values vary | all s identical, n ≥ 3 | all s identical, n < 3 |
| `pi0_high` | null fraction π₀ | π₀ < 0.98 | 0.98 ≤ π₀ < 0.999 | π₀ ≥ 0.999 |
| `ll_normal_gap` | ash vs normal loglik gap | gap < 10 | 10 ≤ gap < 100 | gap ≥ 100 |
| `lfsr_calibration` | known calibration limitation | — | always | — |

### n_minimum

**Minimum n for 80% flag power: 5,000 units (sign-flip null-test power: not reached up to 10,000; LRT power: see E4c results).**

Pre-registered power study (PREREG-E4.md, results in research/results/E4_power.json; extended to larger n by PREREG-E4b.md, results in research/results/E4b_power.json):
at A = 1.5σ (1.5 standard deviation effects), 10% true effects, B = 400 reps:

| n | flag power | null-test power |
|---|---|---|
| 50 | 10.7% | 0.3% |
| 100 | 10.2% | 0.0% |
| 200 | 17.0% | 0.7% |
| 500 | 24.5% | 0.3% |
| 1,000 | 36.5% | 0.5% |
| 2,000 | 55.5% | 1.5% |
| 5,000 | **80.7%** | 7.5% |
| 10,000 | 94.8% | 33.5% |

80% flag power is first reached at n = 5,000 (the library's `n_minimum` threshold). The
sign-flip null test is much weaker: its power is only 33.5% at n = 10,000 (it needs several
flagged units pointing the same way, so it only has power when many units are flagged).
These numbers are for A = 1.5σ effects in 10% of units; for stronger or more frequent effects,
smaller n may suffice.

**False-positive rate:** at most 2.0% of all-null replications had any false flag at any tested n (up to 10,000).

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
  [PASS] n_minimum: n=6000 ≥ minimum 5000 (value=6000)
  [PASS] s_constant: measurement uncertainties vary (value=0.4821)
  [PASS] pi0_high: pi0=0.8234 < 0.98 (value=0.8234)
  [PASS] ll_normal_gap: ash vs normal loglik gap 8.3 is small (value=8.3)
  [WARN] lfsr_calibration: known limitation ... (value=5.4)
```

The aggregate verdict is `warn` solely because of the standing lfsr calibration warn.
If the only warn is `lfsr_calibration`, the results are reliable for flags (lfsr < 0.05).
