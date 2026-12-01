# Changelog

All notable changes to ebnmfast.

## Unreleased
- **Step 4c redesign** (PREREG-E4c.md, pre-registered 2026-12-01 before implementation):
  - `Fit.null_test()` default changed from sign-flip to **parametric bootstrap LRT**
    (T = 2*(L_ash − L_null); null distribution from B bootstrap refits; check name `lrt_null`).
    Has real power against any pattern of effects, including balanced bidirectional.
    Sign-flip test preserved as `method='signflip'` for backward compat (check name `sign_flip_null`).
  - **Fail levels** added for all diagnostics checks: `n_minimum` fails at n < 10;
    `s_constant` fails at all-s-identical with n < 3; `pi0_high` fails at π₀ ≥ 0.999;
    `ll_normal_gap` fails at gap ≥ 100. `lfsr_calibration` stays a standing warn with no
    fail level (bounded known bias; rationale in PREREG-E4c.md §5 and HOW_TO_JUDGE.md).
  - Every check now has pass, warn, and fail tests in `tests/test_judging.py`.
  - LRT power study (n ∈ {50,100,200,500,1000,2000}; A ∈ {1.5,1.0}; B=200; B_param=50 after
    computational amendment; fixed-scale grid optimization): 17/18 cells completed (n=2000 null
    not completed; study killed at time limit — reported as found per pre-registration).
    LRT power (A=1.5σ): 21.5%/35.0%/49.5%/85.0%/99.0%/100.0% at n=50/100/200/500/1000/2000.
    LRT power (A=1.0σ): 9.0%/12.0%/17.0%/28.5%/50.0%/74.0% (80% not reached by n=2000).
    Null size: 2.0%/2.0%/1.5% at n=50/100/200 (below [3%,7%] bar — conservative from fixed grid);
    6.5% at n=500, 3.0% at n=1000 (within bar); n=2000 not completed.
    `_N_MIN_80PCT` updated from 5,000 to **500** (first n with ≥80% LRT power, A=1.5σ).
    Results in `research/results/E4c_power.json`.
- Power study extension (PREREG-E4b.md, pre-registered before the run): flag power 0.555 / 0.807 / 0.948 at n = 2,000 / 5,000 / 10,000, so `n_minimum` is now 5,000 (was 1,000, a conservative placeholder). Sign-flip null-test power stays low (0.335 at n = 10,000).
- Docs: worked-example output corrected to the real output (the heavy-tail check warns).
- Removed stray internal labels from the parity notes.

## 0.1.0 — 2026-11-29

Initial release.

- `ebnm()` with `prior='ash'|'point_normal'|'normal'` and `grid='exact'|'ebnm'`.
- Posterior means, standard deviations, 90% credible intervals, lfsr, flags.
- NumPy active-set SQP backend: 3.17 ms per fit at ~1,000 units.
- Exact KL-bound scale grid (differs from ebnm's interpolated table by ~3×10⁻⁴;
  accepted intentional difference, Jared 2026-11-23).
- `Fit.diagnostics()`: five checks (n_minimum, s_constant, pi0_high, ll_normal_gap,
  lfsr_calibration); standing warn on the known lfsr calibration limitation.
- `Fit.null_test()`: sign-flip test on sum of posterior means for flagged units.
- Pre-registered power study (PREREG-E4.md); 80% flag power not reached at A = 1.5σ
  on grid {50,100,200,500,1000}; highest 36.5% at n = 1,000.
- GitHub Pages site (nine pages) built from the library-site-template.
- MIT licence; source-install only; not published to PyPI.
