# PARITY.md — ebnmfast parity documentation

## Original implementation

Oracle: **ebnm 1.1.42** (R, with mixsqp 0.3.54, R 4.5.3), run as a black-box
program on SYNTHETIC Q2-like data (seed 20261113). R is not installed in CI.
Recorded 2026-11-23.

## Results (oracle grid)

Using ebnm's own precomputed scale grid (passed as `scale=` to `fit_ash`):

| Mock | Prior | loglik diff | max post_mean diff | max lfsr diff |
|---|---|---|---|---|
| mock_a (n=998) | ash | 1.5×10⁻¹² | 4.5×10⁻⁸ | 4.6×10⁻⁹ |
| mock_a (n=998) | point_normal | 4.2×10⁻¹⁰ | 2.2×10⁻⁷ | 1.1×10⁻⁶ |
| mock_a (n=998) | normal | 4.8×10⁻¹¹ | 1.1×10⁻⁷ | 2.7×10⁻⁸ |
| mock_b (n=1702) | ash | 3.8×10⁻¹² | 4.5×10⁻⁸ | 4.6×10⁻⁹ |
| mock_b (n=1702) | point_normal | 1.0×10⁻⁸ | 1.1×10⁻⁶ | 4.2×10⁻⁶ |
| mock_b (n=1702) | normal | 1.3×10⁻¹⁰ | 1.5×10⁻⁷ | 3.9×10⁻⁸ |

## Known difference (default grid)

Using the library's default exact KL-bound grid (not ebnm's interpolated table):

| Mock | loglik diff | Accepted? |
|---|---|---|
| mock_a | 3.2×10⁻⁴ | Yes |
| mock_b | 3.7×10⁻⁴ | Yes |

**Decision (Jared, 2026-11-23 7:22 PM ET):** "Keep the exact grid and accept the
3e-4 miss on the default grid." The exact KL-bound grid is mathematically rigorous
(derived from the data via Willwerscheid 2021 Appendix) while ebnm uses a
precomputed interpolated table. The difference of ~3×10⁻⁴ in loglik does not
affect posterior means, lfsr, or flags materially.

## Fixture parity

`tests/fixtures/mock_{a,b}.json` contains SYNTHETIC data (fixed seeds 42, 43) and
the library's own outputs as regression fixtures. The parity suite (`test_parity.py`)
verifies that the library's outputs haven't changed from these recorded values.
