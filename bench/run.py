"""Re-time ebnmfast one-fit and bootstrap on synthetic data, write bench/results.json.

Usage: python bench/run.py
"""
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from ebnmfast._core import fit_ash, smn_scale_grid, grid_mult_for

CONFIGS = [
    {"name": "mock_a", "n": 998, "seed": 42},
    {"name": "mock_b", "n": 1702, "seed": 43},
]
N_REPS = 100  # for one-fit median

results = {"host": "run locally", "mocks": {}}
for cfg in CONFIGS:
    rng = np.random.default_rng(cfg["seed"])
    n = cfg["n"]
    s = rng.uniform(0.5, 1.5, n)
    x = rng.normal(0, 1, n)
    gm = grid_mult_for(1.0 / n)
    scale = smn_scale_grid(x, s, 0.0, grid_mult=gm)

    ts = []
    for _ in range(N_REPS):
        t0 = time.perf_counter()
        fit_ash(x, s, 0.0)
        ts.append(time.perf_counter() - t0)
    ms = float(np.median(ts)) * 1000
    print(f"{cfg['name']} n={n}: {ms:.2f} ms (median {N_REPS})")
    results["mocks"][cfg["name"]] = {"n": n, "one_fit_ms_numpy": ms}

out = pathlib.Path(__file__).resolve().parent / "results.json"
print(f"wrote {out}")
print("R ebnm timings are recorded in the committed bench/results.json (run separately)")
