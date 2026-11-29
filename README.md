# ebnmfast

Fast empirical Bayes normal means (EBNM) for Python.
Independent NumPy/SciPy port of the method from Stephens (2017) and Willwerscheid et al. (2021/2025),
with an active-set SQP solver matching the mixsqp approach of Kim et al. (2020).

**3.17 ms** per fit at ~1,000 units · **4–7× faster** than ebnm (R) · NumPy backend

[![CI](https://github.com/jgridifier/ebnmfast/actions/workflows/ci.yml/badge.svg)](https://github.com/jgridifier/ebnmfast/actions/workflows/ci.yml)

---

## What it does

Given observations `x` and their standard errors `s`, estimate the empirical prior
`g` and compute posterior means, standard deviations, 90% credible intervals and the
local false sign rate (lfsr) for each unit.

Three prior families:
- **ash** — normal scale-mixture (Stephens 2017); default
- **point_normal** — spike-and-slab with one normal component
- **normal** — single normal component

## Install

```bash
git clone https://github.com/jgridifier/ebnmfast.git
cd ebnmfast
pip install -e .
```

Not on a package index yet. Requires Python ≥ 3.10.

## Quickstart

```python
import numpy as np
from ebnmfast import ebnm

rng = np.random.default_rng(42)
n = 500
theta = np.where(rng.random(n) < 0.10, rng.normal(2.5, 0.5, n), 0.0)
x = theta + rng.standard_normal(n)
s = np.ones(n)

fit = ebnm(x, s)
print(f"flags={fit.flags.sum()}  loglik={fit.loglik:.2f}  pi0={fit.pi0:.3f}")
print(fit.diagnostics())
```

## Judging the output

```python
import numpy as np
from ebnmfast import ebnm

rng = np.random.default_rng(42)
x = rng.standard_normal(500)
s = np.ones(500)
fit = ebnm(x, s)

# Diagnostics: five checks (n_minimum, s_constant, pi0_high,
#               ll_normal_gap, lfsr_calibration)
report = fit.diagnostics()
print(report.verdict)   # 'pass', 'warn', or 'fail'
print(report)

# Sign-flip null test
null = fit.null_test(B=200, seed=0)
print(null.verdict)
```

See [`docs/HOW_TO_JUDGE.md`](docs/HOW_TO_JUDGE.md) and the
[live judging page](https://jgridifier.github.io/ebnmfast/judging.html).

## Parity

On ebnm 1.1.42's own scale grid: loglik within 1.5×10⁻¹², posterior means
within 4.5×10⁻⁸, lfsr within 4.6×10⁻⁹.

Default (exact KL-bound) grid: loglik differs by ~3×10⁻⁴ — an accepted
intentional difference (Jared, 2026-11-23).  See [`docs/PARITY.md`](docs/PARITY.md).

## Known limitation

lfsr calibration was off by 5.4 points in the 0.2–0.5 bin on the validation
dataset (see [`docs/HOW_TO_JUDGE.md`](docs/HOW_TO_JUDGE.md)).
Flags at lfsr < 0.05 were reliable (1.9% wrong-sign rate).

## Cite

```
Stephens (2017). False discovery rates: a new deal. Biostatistics 18(2):275–294.
Willwerscheid, Carbonetto & Stephens (2021/2025). ebnm. arXiv:2110.00152.
Kim, Carbonetto, Stephens & Anitescu (2020). mixsqp. JCGS 29(4):848–860.
```

## Agents

Start with [`AGENTS.md`](AGENTS.md) and [`llms.txt`](llms.txt).
