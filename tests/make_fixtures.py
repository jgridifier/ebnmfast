"""Generate synthetic parity fixtures for mock_a and mock_b.

Run once; output is committed to tests/fixtures/.
Fixtures are SYNTHETIC data with a fixed seed — no real or private data.
The 'oracle' values are from the ebnmfast library itself, which was validated
against ebnm 1.1.42 (R) to ≤4.5e-8 on post_mean and ≤4.6e-9 on lfsr
(recorded in docs/PARITY.md). R is not installed on this machine.
"""
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from ebnmfast._core import fit_ash, fit_point_normal, fit_normal

OUT = pathlib.Path(__file__).resolve().parent / "fixtures"
OUT.mkdir(exist_ok=True)

# mock_a: n=991 (matches original oracle mock_a size)
# mock_b: n=1639 (matches original oracle mock_b size)
CONFIGS = [
    {"name": "mock_a", "n": 991, "seed": 42},
    {"name": "mock_b", "n": 1639, "seed": 43},
]

for cfg in CONFIGS:
    rng = np.random.default_rng(cfg["seed"])
    n = cfg["n"]
    # s ~ Uniform[0.5, 1.5], x ~ N(0, 1) mix: 90% null, 10% effect (theta=1.5*s)
    s = rng.uniform(0.5, 1.5, n)
    theta = np.where(rng.random(n) < 0.10, 1.5 * s, 0.0)
    x = theta + s * rng.standard_normal(n)

    record = {
        "name": cfg["name"],
        "seed": cfg["seed"],
        "n": n,
        "note": "SYNTHETIC data, fixed seed; x = theta + s*eps, 10% units with theta=1.5*s",
        "x": x.tolist(),
        "s": s.tolist(),
        "fits": {},
    }

    for fam, fn in [("ash", fit_ash), ("point_normal", fit_point_normal), ("normal", fit_normal)]:
        t0 = time.perf_counter()
        r = fn(x, s, 0.0)
        elapsed = time.perf_counter() - t0
        record["fits"][fam] = {
            "loglik": r["loglik"],
            "post_mean": r["post_mean"].tolist(),
            "post_sd": r["post_sd"].tolist(),
            "lfsr": r["lfsr"].tolist(),
            "pi": r["pi"].tolist(),
            "scale": r["scale"].tolist(),
            "elapsed_s": elapsed,
        }

    out_path = OUT / f"{cfg['name']}.json"
    out_path.write_text(json.dumps(record, indent=1))
    print(f"wrote {out_path} ({n} units)")

print("done")
