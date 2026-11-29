"""Run the pre-registered E4 power study (PREREG-E4.md).

Exactly follows the pre-registration: B=400 reps, B_sf=100 sign-flip draws,
n in {50,100,200,500,1000}, A=1.5, 10% true effects, base seed 20261129.

Optimisation: gm = grid_mult_for(1/n) is computed once per n value and
cached, since kl_target = 1/n is fixed within a cell.
"""
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from ebnmfast._core import smn_scale_grid, mix_weights, grid_mult_for
from ebnmfast._core import _mix_posterior

NS = [50, 100, 200, 500, 1000]
A = 1.5
FRAC = 0.10
B = 400
B_SF = 100
BASE_SEED = 20261129
RESULTS_DIR = pathlib.Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Precompute grid multipliers once per n (the expensive part).
print("Precomputing grid multipliers...")
gm_cache = {n: grid_mult_for(1.0 / n) for n in NS}
print({n: round(gm_cache[n], 4) for n in NS})


def _ash_fast(x: np.ndarray, s: np.ndarray, gm: float) -> dict:
    """Fast ash fit reusing a precomputed grid multiplier."""
    scale = smn_scale_grid(x, s, 0.0, grid_mult=gm)
    sig2 = s[:, None] ** 2 + scale[None, :] ** 2
    ll = -0.5 * (np.log(sig2) + (x[:, None]) ** 2 / sig2)
    L = np.exp(ll - ll.max(axis=1, keepdims=True))
    pi = mix_weights(L)
    return _mix_posterior(x, s, pi, np.zeros(len(scale)), scale)


results = {
    "prereg": "research/PREREG-E4.md",
    "A": A,
    "frac_effects": FRAC,
    "B": B,
    "B_sf": B_SF,
    "base_seed": BASE_SEED,
    "cells": [],
}

cell_idx = 0
t_start = time.perf_counter()

for scenario in ("effects", "null"):
    for n in NS:
        gm = gm_cache[n]
        flag_hits = 0
        nulltest_hits = 0
        seed_data = BASE_SEED + cell_idx * B

        for r in range(B):
            sd = seed_data + r
            rng = np.random.default_rng(sd)
            s_arr = rng.uniform(0.5, 1.5, n)
            if scenario == "effects":
                theta = np.where(rng.random(n) < FRAC, A * s_arr, 0.0)
            else:
                theta = np.zeros(n)
            x = theta + s_arr * rng.standard_normal(n)

            # Fit: get loglik, lfsr, and post_mean in one call
            raw = _ash_fast(x, s_arr, gm)
            obs_ll = float(raw["loglik"])
            lfsr = raw["lfsr"]
            flags = lfsr < 0.05
            if scenario == "effects":
                true_mask = theta != 0.0
                flag_hits += int(np.any(flags & true_mask))
            else:
                flag_hits += int(np.any(flags))

            # Sign-flip null test on sum(pm_flagged)
            pm_flagged = raw["post_mean"][lfsr < 0.05]
            if len(pm_flagged) == 0:
                # no flags: p_val = 1 (fail)
                p_val = 1.0
            else:
                T_obs = float(np.sum(pm_flagged))
                rng_sf = np.random.default_rng(sd + 1_000_000)
                n_ge_sf = 0
                for _ in range(B_SF):
                    signs_sf = rng_sf.choice([-1.0, 1.0], size=len(pm_flagged))
                    T_sf = float(np.sum(signs_sf * pm_flagged))
                    if abs(T_sf) >= abs(T_obs):
                        n_ge_sf += 1
                p_val = (n_ge_sf + 1) / (B_SF + 1)
            nulltest_hits += int(p_val < 0.05)

        power_flag = flag_hits / B
        power_nulltest = nulltest_hits / B
        elapsed = time.perf_counter() - t_start
        label = f"n={n} scenario={scenario}"
        print(f"  {label}: flag={power_flag:.3f} nulltest={power_nulltest:.3f}  [{elapsed:.1f}s]", flush=True)
        results["cells"].append({
            "n": n,
            "scenario": scenario,
            "flag_power": power_flag,
            "nulltest_power": power_nulltest,
        })
        cell_idx += 1

# Find minimums for 80% power (effects scenario)
flag_min = None
nulltest_min = None
for cell in results["cells"]:
    if cell["scenario"] != "effects":
        continue
    if flag_min is None and cell["flag_power"] >= 0.80:
        flag_min = cell["n"]
    if nulltest_min is None and cell["nulltest_power"] >= 0.80:
        nulltest_min = cell["n"]

results["flag_n_min_80pct"] = flag_min if flag_min is not None else ">1000"
results["nulltest_n_min_80pct"] = nulltest_min if nulltest_min is not None else ">1000"
print(f"\nflag n_min_80pct={results['flag_n_min_80pct']}")
print(f"nulltest n_min_80pct={results['nulltest_n_min_80pct']}")

out = RESULTS_DIR / "E4_power.json"
out.write_text(json.dumps(results, indent=2))
print(f"\nwrote {out}")
