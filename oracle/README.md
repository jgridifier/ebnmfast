# oracle/

This folder describes how the R oracle was run to produce the parity numbers
recorded in `docs/PARITY.md`.

## What was done

ebnm 1.1.42 (R package, with mixsqp 0.3.54, R 4.5.3) was run as a black-box
oracle on SYNTHETIC Q2-like mock data (seed 20261113) during the port's
validation phase (2026-11-23). The script that produced the fixtures was
`runs/2026-11-23-build/ebnm/oracle/make_fixtures.R` in the research-lab
repository.

## R is not installed on this machine

R is not available in the CI environment.  The numeric oracle outputs
(loglik, post\_mean, post\_sd, lfsr for each prior family) were recorded
during development and are reported in `docs/PARITY.md` and `bench/results.json`.

The parity suite (`tests/test_parity.py`) runs against
`tests/fixtures/mock_{a,b}.json`, which contain SYNTHETIC data and the
library's own outputs.  Those fixtures serve as regression guards to catch
any silent change to the library's numerics.

## Clean-room status

No ebnm source code was copied or translated.  The R package was run only as
a separate program observing its numeric outputs.  See `NOTICE`.
