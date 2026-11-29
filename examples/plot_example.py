"""Generate example output plots for the site (assets/example-fit.png, assets/example-null.png)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pathlib
from ebnmfast import ebnm

ASSETS = pathlib.Path(__file__).parent.parent / "docs" / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(2026)
n = 600
pct = 0.12
theta = np.where(rng.random(n) < pct, rng.normal(2.5, 0.5, n), 0.0)
x = theta + rng.standard_normal(n)
s = np.ones(n)

fit = ebnm(x, s)

# Figure 1: observed vs posterior mean, flagged units highlighted
fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(x[~fit.flags], fit.post_mean[~fit.flags], s=12, alpha=0.4, color="#888", label="not flagged")
ax.scatter(x[fit.flags], fit.post_mean[fit.flags], s=28, alpha=0.9, color="#1a73e8", label=f"flagged (lfsr<0.05, n={fit.flags.sum()})")
ax.axhline(0, color="black", lw=0.5)
ax.axvline(0, color="black", lw=0.5)
ax.set_xlabel("Observed x")
ax.set_ylabel("Posterior mean")
ax.set_title("ebnmfast: observed vs posterior mean")
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(ASSETS / "example-fit.png", dpi=120)
plt.close(fig)

# Figure 2: sign-flip null distribution vs observed statistic
null = fit.null_test(B=400, seed=0)
pm_flagged = fit.post_mean[fit.flags]
T_obs = float(np.sum(pm_flagged))
rng2 = np.random.default_rng(0)
T_null = [float(np.sum(rng2.choice([-1.0, 1.0], size=len(pm_flagged)) * pm_flagged))
          for _ in range(400)]
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(T_null, bins=30, color="#e8f0fe", edgecolor="#1a73e8", linewidth=0.8, label="null distribution")
ax.axvline(T_obs, color="#c5221f", lw=2, label=f"observed T = {T_obs:.2f}")
ax.axvline(-abs(T_obs), color="#c5221f", lw=1.5, linestyle="--")
ax.set_xlabel("Test statistic (sum of posterior means)")
ax.set_ylabel("Count")
ax.set_title("Sign-flip null test")
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(ASSETS / "example-null.png", dpi=120)
plt.close(fig)

print(f"Wrote example-fit.png and example-null.png to {ASSETS}")
print(f"flags={fit.flags.sum()}  loglik={fit.loglik:.2f}  pi0={fit.pi0:.3f}")
print(null)
