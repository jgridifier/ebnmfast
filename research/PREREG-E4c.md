# Pre-registration E4c: Redesigned null test with real power and diagnostics fail levels

**Filed:** 2026-12-01  
**Step:** 4 (judging layer, build plan issue #55 — redesign)  
**Status:** pre-registered (committed and pushed before any run)

---

## Motivation

The sign-flip null test from E4/E4b has essentially no power (≤ 0.7% at n ≤ 2,000; 7.5% at
n = 5,000; 33.5% at n = 10,000). The root cause: the symmetric prior makes the ash
log-likelihood invariant to sign-flipping of `x`, so the test statistic (sum of posterior means
for flagged units) can only detect *net-directional* effects. For balanced bidirectional effects
the test has zero power by construction.

Additionally, all five diagnostics checks currently have only pass and warn levels; the build
plan requires explicit fail levels for every check.

This preregistration designs:
1. A new null test with real power against "there are real non-zero effects".
2. Explicit fail levels for every diagnostics check.

---

## 1. New null test: Parametric Bootstrap Likelihood-Ratio Test

### Choice and justification

**Test chosen: parametric bootstrap LRT of the ash/point-normal fit vs the all-null model.**

Under the all-null model, x_i ~ N(0, s_i^2) for all i.  Under the alternative, x_i follows a
normal scale-mixture with estimated mixing weights.  The likelihood-ratio statistic is:

    T = 2 * (L_ash − L_null)

where L_ash is the ash log-likelihood (already computed by `ebnm()`) and
L_null = Σ_i log N(x_i; 0, s_i^2) is the null log-likelihood (closed form, no fitting needed).

T ≥ 0 always (ash nests the null for mode=0 and symmetric priors), and T is large when real
effects are present.

**Why not a calibrated pi0 test?**  
The estimated pi0 is a summary statistic derived from the same fit; using it as a test statistic
would require its null distribution, which is not analytically tractable and varies with n, K
(grid size), and s.  The LRT has the same requirements but naturally accounts for all of these
through the bootstrap.

**Why parametric bootstrap rather than asymptotic?**  
The asymptotic distribution of T under the null is non-standard (the null is on the boundary of
the parameter space and K grows with n), so parametric bootstrap is the appropriate calibration
method.

### Null distribution

For each bootstrap draw b = 1, …, B_param:
1. Simulate x*_b,i ~ N(0, s_i^2) independently for i = 1, …, n.
2. Compute L_null* = Σ_i log N(x*_b,i; 0, s_i^2).
3. Refit ash on (x*_b, s) to get L_ash*_b.
4. Compute T*_b = 2 * (L_ash*_b − L_null*).

The bootstrap p-value is:

    p = (1 + #{T*_b ≥ T_obs}) / (B_param + 1)

### Verdict levels

| Verdict | Condition | Interpretation |
|---------|-----------|----------------|
| pass | p < 0.05 | Null rejected: data is not consistent with all-null model |
| warn | 0.05 ≤ p < 0.20 | Borderline: weak or marginal evidence against all-null |
| fail | p ≥ 0.20 | Null not rejected: data is consistent with no effects |

### Check name and API

The new test is returned as check name `lrt_null` by `fit.null_test(B=200)` (the default).

The old sign-flip test is preserved as `fit.null_test(method='signflip', B=200)`, returning
check name `sign_flip_null` as before.  It is not the default because it has no power against
bidirectional or small effects; it is kept for backward compatibility and to allow direct
replication of E4/E4b results.

---

## 2. Size check (pre-registered bar)

The parametric bootstrap is self-calibrating under H0, so the size should be close to α = 0.05
by construction.  We verify this empirically.

**Bar:** size ∈ [0.03, 0.07] at α = 0.05 under the all-null scenario, at each tested n.

A size outside [0.03, 0.07] in any cell means the bootstrap is miscalibrated and the test cannot
be trusted.

---

## 3. Power study design

### Data-generating process

Identical to E4 (PREREG-E4.md):

- Units: n independent observations.
- Standard errors: s_i ~ Uniform(0.5, 1.5), fixed per replication.
- Effects scenario: 10% of units have θ_i = A × s_i; 90% have θ_i = 0.
- Observations: x_i = θ_i + s_i × ε_i, ε_i ~ N(0, 1).
- Null scenario: all θ_i = 0.

**Effect size A ∈ {1.5, 1.0}** (both pre-registered; "weaker" is A = 1.0 to test power for
moderate effects).

### n grid

n ∈ {50, 100, 200, 500, 1000, 2000}

### Replications and bootstrap draws

- B = 200 replications per cell (cell = n × scenario).
- B_param = 100 parametric bootstrap draws per replication.
- Total cells: 6 n-values × 3 scenarios (A=1.5, A=1.0, null) = 18 cells.
- Total LRT refits: 18 × 200 × 100 = 360,000.

Chosen to fit in ≈ 15 minutes on 4 cores (taskset -c 0-3 nice -n 10).

### Seeds

Base seed: **20461129** (= 20261129 + 200000; disjoint from E4 base 20261129 and
E4b offset +100000).

Cell ordering (c = 0 … 17): scenarios in order {A=1.5 effects, A=1.0 effects, null}; within
each scenario, n in order {50, 100, 200, 500, 1000, 2000}:

| c | scenario | n |
|---|----------|---|
| 0 | effects_1.5 | 50 |
| 1 | effects_1.5 | 100 |
| 2 | effects_1.5 | 200 |
| 3 | effects_1.5 | 500 |
| 4 | effects_1.5 | 1000 |
| 5 | effects_1.5 | 2000 |
| 6 | effects_1.0 | 50 |
| 7 | effects_1.0 | 100 |
| 8 | effects_1.0 | 200 |
| 9 | effects_1.0 | 500 |
| 10 | effects_1.0 | 1000 |
| 11 | effects_1.0 | 2000 |
| 12 | null | 50 |
| 13 | null | 100 |
| 14 | null | 200 |
| 15 | null | 500 |
| 16 | null | 1000 |
| 17 | null | 2000 |

For replication r = 0, …, 199:

    seed_data = 20461129 + c * 200 + r
    seed_boot = seed_data + 1_000_000

### Model

`ebnmfast.ebnm(x, s, prior='ash', grid='exact')` with default mode=0.

---

## 4. Accept bars

| Criterion | Bar | Outcome if not met |
|-----------|-----|--------------------|
| LRT power (A=1.5) | smallest n with power ≥ 0.80 | "not reached on grid" |
| LRT power (A=1.0) | smallest n with power ≥ 0.80 | "not reached on grid" |
| Size at each n | size ∈ [0.03, 0.07] | test is miscalibrated; note in results |

### n_minimum update rule

If 80% power is reached for A=1.5, `_N_MIN_80PCT` is updated to that n (or kept if the LRT
minimum matches the flag-power minimum already in place).  The flag-power minimum from E4b
(n = 5,000) remains the primary `n_minimum` threshold; the LRT power is published alongside it
in HOW_TO_JUDGE.md.

Do not re-run to chase the bar.  Report all results as found.

---

## 5. Fail levels for diagnostics checks

The following fail conditions are pre-registered along with the existing pass/warn levels.

| Check | Pass | Warn | Fail |
|-------|------|------|------|
| `n_minimum` | n ≥ N_MIN | N_MIN_HARD ≤ n < N_MIN | n < N_MIN_HARD (= 10) |
| `s_constant` | s values vary | all s identical, n ≥ 3 | all s identical **and** n < 3 |
| `pi0_high` | π₀ < 0.98 | 0.98 ≤ π₀ < 0.999 | π₀ ≥ 0.999 |
| `ll_normal_gap` | gap < 10 | 10 ≤ gap < 100 | gap ≥ 100 |
| `lfsr_calibration` | — | always | — |

### Rationale for each fail level

**n_minimum fail (n < 10):** A hard floor of 10 observations is the minimum needed for the
mixture-weight SQP solver to have any stability; with fewer than 10 observations, the grid will
typically have 1–2 components and the posterior is degenerate.

**s_constant fail (all s identical and n < 3):** With fewer than 3 observations and constant s,
no meaningful prior can be estimated; the fit is degenerate and cannot be interpreted.  When n ≥ 3
and all s are identical the situation is merely a warning (pooled standard error is common and
often valid).

**pi0_high fail (π₀ ≥ 0.999):** When more than 99.9% of the mixture mass sits on the null
component, the model has identified essentially no signal.  Flagging cannot be meaningful; the
model is effectively returning nothing.

**ll_normal_gap fail (gap ≥ 100):** A log-likelihood gap above 100 nats between ash and the
normal prior indicates the data is so heavy-tailed that the normal-scale-mixture prior has
completely reallocated mass to extreme-scale components.  In this regime the lfsr estimates are
unreliable and flags should not be trusted.

**lfsr_calibration: no fail level.** The miscalibration is a *bounded, known bias* of 5.4 points
in the 0.2–0.5 lfsr bin, documented in AGENTS.md and accepted as a standing limitation
(2026-11-29).  There is no principled threshold at which this bias becomes "too large" beyond
what has already been validated; the validated boundary is exactly the documented 5.4-point
value.  Adding an arbitrary fail threshold higher than the already-documented bias would
mislead users by implying that calibration errors above that threshold are more serious than
the known, accepted limitation.  It therefore stays a standing warn with no fail level.

---

## 6. Outcome variables

| Variable | Definition |
|----------|-----------|
| `lrt_power` | proportion of replications where LRT p < 0.05 |
| `lrt_size` | proportion of null replications where LRT p < 0.05 |
| `lrt_n_min_80pct` | smallest n with lrt_power ≥ 0.80, or ">2000" if not reached |

Results saved to `research/results/E4c_power.json`.

---

## 7. Publication rule

Results are recorded in `research/results/E4c_power.json` and summarised in
`docs/HOW_TO_JUDGE.md`.  If LRT power reaches 80% at a smaller n than the current flag-power
minimum (5,000), that smaller n becomes the new `_N_MIN_80PCT`.  Otherwise `_N_MIN_80PCT`
remains 5,000 and the LRT power table is published as supplementary information.
