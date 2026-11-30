# SKILL.md — ebnmfast skill card

## When to use it

Use `ebnmfast` when you have a vector of estimates `x` and their standard errors `s`
and you want to:
- Shrink noisy estimates toward zero using an empirical Bayes prior
- Identify estimates that are unlikely to have the wrong sign (lfsr < 0.05)
- Obtain posterior means, standard deviations and 90% credible intervals

Typical inputs: Δlog-values with measurement uncertainty (s = √2 × σ̂), or any
collection of effect estimates from independent units.

## The call

```python
from ebnmfast import ebnm
fit = ebnm(x, s, prior='ash', grid='exact')
```

**Returns** a `Fit` with:
- `fit.post_mean`, `fit.post_sd` — posterior means and standard deviations
- `fit.ci90_lower`, `fit.ci90_upper` — 90% credible intervals
- `fit.lfsr` — local false sign rate
- `fit.flags` — boolean mask: `lfsr < 0.05`
- `fit.loglik` — marginal log-likelihood
- `fit.pi0` — null fraction

## How to judge

Always run:

```python
print(fit.diagnostics())   # 5 checks: n_minimum, s_constant, pi0_high,
                            #           ll_normal_gap, lfsr_calibration
print(fit.null_test(B=200)) # sign-flip test on directional signal
```

| Verdict | Meaning |
|---|---|
| `pass` | No concerns |
| `warn` | At least one concern; check the reason strings |
| `fail` | Structural problem; do not trust the flags |

**Standing warn:** `lfsr_calibration` is always `warn` (known limitation: 5.4-point
miscalibration in the 0.2–0.5 lfsr bin on the validation dataset). Flags at
lfsr < 0.05 are reliable (1.9% wrong-sign rate).

**Minimum n:** 5,000 units. At the pre-registered effect size (A = 1.5σ, 10% true
effects), flag power was 36.5% at n = 1,000 and 80.7% at n = 5,000. See
`research/results/E4_power.json` and `E4b_power.json`.

## When not to use it

- **n < 100**: too few units for the mixture prior to be estimated reliably.
- **Effects not independent**: ebnm assumes independent observations; apply
  a grouping structure or hierarchical model instead.
- **Non-normal errors**: ebnm assumes `x_i | θ_i ~ N(θ_i, s_i²)`; for binary
  or count data use a generalized linear model.
- **Mode ≠ 0**: if your prior should be centered away from zero, pass `mode=`
  to `ebnm()`.
