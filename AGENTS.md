# AGENTS.md — working on ebnmfast

This file is for coding agents (and humans) picking up the repo.

## Purpose

`ebnmfast` is a **clean-room Python port** of Empirical Bayes Normal Means (EBNM),
implementing three prior families (ash, point-normal, normal) with an active-set SQP
mixture-weight solver. The R package **ebnm 1.1.42 is the oracle**. No ebnm source
code is in this tree.

Provenance: written by AI coding agents from the published papers; an independent
implementation, with ebnm (R) run only as a separate program to benchmark outputs.
See `NOTICE`.

Live site: https://jgridifier.github.io/ebnmfast/

## Repo map

```
src/ebnmfast/      Package source
  _core.py         Grid, SQP solver, mixture posterior
  _fit.py          Fit dataclass + diagnostics() + null_test()
  _judging.py      Check, Report dataclasses
tests/             Pytest suite
  fixtures/        Synthetic parity fixtures (mock_a.json, mock_b.json)
  test_parity.py   Regression tests vs fixtures
  test_judging.py  Every check driven pass/warn/fail
  test_api.py      API contract tests
  test_readme.py   README code blocks
docs/              GitHub Pages site (all 9 pages + assets)
  HOW_TO_JUDGE.md  Judging guide (also for agents)
  PARITY.md        Parity documentation
  api.md           API reference
bench/             Speed benchmark (run.py + results.json)
oracle/            README describing the R oracle run
research/          Pre-registrations and results
  PREREG-E4.md     E4 power study pre-registration
  results/E4_power.json  Power study results
examples/          agent_quickstart.py (≤15 lines, runs in CI)
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"
pytest -q
```

## Invariants

1. **R is the oracle.** ebnm 1.1.42 is the source of truth; parity numbers are
   recorded in `docs/PARITY.md`. R is not installed in CI; see `oracle/README.md`.
2. **Known difference.** Default (exact KL-bound) grid loglik differs from ebnm by
   ~3×10⁻⁴. This is intentional and documented (Jared decision 2026-11-23).
3. **Known limitation.** lfsr calibration off by 5.4 pts in the 0.2–0.5 bin; flags
   at lfsr < 0.05 are reliable (1.9% wrong-sign). Surfaced as a standing WARN in
   `diagnostics()`.
4. **Synthetic data only.** No real or private data in the repo. `tests/fixtures/`
   uses fixed-seed synthetic data.
5. **No neural nets.** Classical mixture model and SQP only.
6. **Pre-registration is frozen.** `research/PREREG-E4.md` was committed before the
   power study ran; do not edit its hypotheses, seeds, or bars.
