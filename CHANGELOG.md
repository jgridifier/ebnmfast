# Changelog

All notable changes to ebnmfast.

## Unreleased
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
