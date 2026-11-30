# Pre-registration E4b: extension of the E4 power grid to larger n

**Filed:** 2026-11-30 (committed and pushed before the run)
**Why:** E4 (PREREG-E4.md) did not reach 80% power for either criterion on its grid n <= 1,000 (best: flag 0.365, null test 0.005 at n = 1,000). The build plan asks for the minimum number of units at 80% power to be published. This extension asks whether 80% is reached at larger n. It does not replace or re-run E4.

## Design (identical to PREREG-E4.md except the grid and seeds)
- DGP, model, A = 1.5, 10% true effects, B = 400 replications per cell, B_sf = 100 sign-flip draws, flag rule lfsr < 0.05, null scenario for size: all as in PREREG-E4.md.
- Grid: n in {2000, 5000, 10000}, scenarios {effects, null}.
- Seeds: `seed_data = 20261129 + 100000 + cell_index * 400 + r` (cell index 0..5), `seed_sf = seed_data + 1_000_000`. These seeds are disjoint from E4.
- Script: `research/run_e4b.py` (a copy of `run_e4.py` with the grid and seed offset changed).

## Accept bars and rules
- Same as E4: minimum n with power >= 0.80 per criterion, or "not reached" on this grid. Size (flag rate under the all-null scenario) must be <= 0.10.
- Do not re-run to chase the bar; report as found. Results go to `research/results/E4b_power.json`.
- If 80% is reached, `_N_MIN_80PCT` and HOW_TO_JUDGE.md are updated to that n with the criterion named. If not, they say "not reached up to n = 10,000".
