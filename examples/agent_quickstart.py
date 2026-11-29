"""ebnmfast agent quickstart (≤15 lines). CI runs this on every push."""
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
print(fit.null_test(B=50, seed=0))
