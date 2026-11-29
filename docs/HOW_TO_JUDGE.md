# HOW_TO_JUDGE.md — judging ebnmfast output

## Quick summary

Always run both checks before trusting any flags:

```python
print(fit.diagnostics())
print(fit.null_test(B=200))
```

A `warn` verdict on `diagnostics()` is expected (the lfsr calibration check is
always `warn`). A `fail` verdict on any other check means do not trust the results.

---

## Diagnostics

`fit.diagnostics()` returns a `Report` with five `Check` objects.

| Check | What it looks at | Pass | Warn | Fail |
|---|---|---|---|---|
| `n_minimum` | n vs power-study minimum | n ≥ 1,000 | n < 1,000 | — |
| `s_constant` | variability of s values | s values vary | all s identical | — |
| `pi0_high` | null fraction π₀ | π₀ < 0.98 | π₀ ≥ 0.98 | — |
| `ll_normal_gap` | ash vs normal loglik gap | gap < 10 | gap ≥ 10 | — |
| `lfsr_calibration` | known calibration limitation | — | always | — |

### n_minimum

**Minimum n for 80% power: not reached on the tested grid.**

Pre-registered power study (PREREG-E4.md, results in research/results/E4_power.json):
at A = 1.5σ (1.5 standard deviation effects), 10% true effects, B = 400 reps:

| n | flag power | null-test power |
|---|---|---|
| 50 | 10.7% | 0.3% |
| 100 | 10.2% | 0.0% |
| 200 | 17.0% | 0.7% |
| 500 | 24.5% | 0.3% |
| 1,000 | 36.5% | 0.5% |

80% flag power was not reached on the grid. Recommend n ≥ 1,000 as a minimum
(the conservative limit set in the library). For stronger or more frequent effects,
smaller n may suffice.

**False-positive rate:** < 1.5% of null replications had any false flags at all n.

### lfsr_calibration (standing warn)

This check is **always warn**. The lfsr calibration was off by 5.4 points in the
0.2–0.5 bin on the validation dataset (accepted 2026-11-29 under Jared's delegation).

- Flags at lfsr < 0.05: reliable — 1.9% wrong-sign rate on the validation data.
- lfsr values in the 0.2–0.5 range: may be miscalibrated by up to ~5 points.
- lfsr values > 0.5: not independently validated.

---

## The null test

`fit.null_test(B=200)` runs a sign-flip test using the **sum of posterior means
for flagged units** (lfsr < 0.05) as the test statistic.

- **pass** (p < 0.05): flagged effects have a consistent direction; evidence for
  real effects in one direction.
- **warn** (0.05 ≤ p < 0.20): weak or marginal directional signal.
- **fail** (p ≥ 0.20): flagged effects have no net direction, or there are no flags.

**Important limitation:** this test has power only against *net directional* effects
(all effects positive, or all negative). For balanced bidirectional effects (some
positive, some negative), the test has essentially no power. Use `diagnostics()`
checks (pi0_high, ll_normal_gap) to assess signal strength in that case.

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
  [PASS] n_minimum: n=1200 ≥ minimum 1000 (value=1200)
  [PASS] s_constant: measurement uncertainties vary (value=0.4821)
  [PASS] pi0_high: pi0=0.8234 < 0.98 (value=0.8234)
  [PASS] ll_normal_gap: ash vs normal loglik gap 8.3 is small (value=8.3)
  [WARN] lfsr_calibration: known limitation ... (value=5.4)
```

The aggregate verdict is `warn` solely because of the standing lfsr calibration warn.
If the only warn is `lfsr_calibration`, the results are reliable for flags (lfsr < 0.05).
