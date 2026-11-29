# Pre-registration E4: Power study for the ebnmfast judging layer

**Filed:** 2026-11-29  
**Step:** 4 (judging layer, build plan issue #55)  
**Status:** pre-registered (commit and push before any run)

---

## Objective

Determine the minimum number of units *n* at which ebnmfast achieves ≥ 80% power to:

1. **Flag criterion** — flag at least one true effect (lfsr < 0.05) when 10% of units have a
   real effect of size A = 1.5 standard deviations.
2. **Null-test criterion** — reject the sign-flip null at p < 0.05 under the same DGP.
   Test statistic: sum of posterior means for flagged units (lfsr < 0.05).  Flipping
   the sign of x_i flips its posterior mean; flags (determined by |x_i|) are invariant.
   The null distribution is Σ_flagged sᵢ·pmᵢ for independent sᵢ ∈ {±1} (no model refit).

Also check the false-positive rate (size) under the pure null.

---

## Data-generating process

- Units: *n* independent observations.
- Standard errors: s_i ~ Uniform(0.5, 1.5), fixed per replication.
- Effects: 10% of units have θ_i = A × s_i; the remaining 90% have θ_i = 0.
- Observations: x_i = θ_i + s_i × ε_i, ε_i ~ N(0, 1).
- Null scenario (size check): all θ_i = 0.

**Effect size A = 1.5** (pre-registered; not changed after seeing results).

---

## Grid

n ∈ {50, 100, 200, 500, 1000}

---

## Simulation design

- B = 400 replications per cell (n, scenario).
- For each replication the sign-flip test uses B_sf = 100 sign-flip draws.
- Seeds: base seed = 20261129; cell index c = 0, 1, ... 9 (5 n values × 2 scenarios);
  replication r = 0, ..., 399. Seed for each data draw:
  `seed_data = 20261129 + c * 400 + r`.
  Seed for sign-flip draws within that replication:
  `seed_sf = seed_data + 1_000_000`.
- Do not re-run to chase the bar. Report all results as found.

---

## Model

`ebnmfast.ebnm(x, s, prior='ash', grid='exact')` with default mode=0.

---

## Accept bars

- **Minimum n** for flag criterion: smallest n with power ≥ 0.80 (or report "not reached" if none).
- **Minimum n** for null-test criterion: same.
- **Size** (false-positive rate under all-null): must be ≤ 0.10 at all n (flag rate).

---

## Outcome variables

| Variable | Definition |
|---|---|
| `flag_power` | proportion of replications with ≥1 true-effect unit flagged |
| `nulltest_power` | proportion of replications where sign-flip p < 0.05 |
| `flag_size` | proportion of null replications with ≥1 unit flagged |
| `nulltest_size` | proportion of null replications where sign-flip p < 0.05 |

---

## Publication rule

Results are recorded in `research/results/E4_power.json` and summarised in
`docs/HOW_TO_JUDGE.md`. The minimum n is embedded in `_fit.py` as `_N_MIN_80PCT`.
If neither criterion reaches 0.80 on the grid, report the highest power achieved
and set `_N_MIN_80PCT = 1000` (the largest tested n) with a note.
