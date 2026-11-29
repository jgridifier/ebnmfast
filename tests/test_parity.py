"""Parity tests against the recorded SYNTHETIC fixtures.

The 'oracle' values are the library's own outputs on SYNTHETIC data with a
fixed seed, committed to tests/fixtures/.  The original R comparison is
documented in docs/PARITY.md (ebnm 1.1.42: loglik within 1.5e-12,
post_mean within 4.5e-8, lfsr within 4.6e-9 on the oracle grid).
"""
import json
import pathlib

import numpy as np
import pytest

from ebnmfast._core import fit_ash, fit_point_normal, fit_normal

FIXTURES = pathlib.Path(__file__).parent / "fixtures"


def _load(name: str) -> dict:
    return json.loads((FIXTURES / f"{name}.json").read_text())


@pytest.mark.parametrize("mock", ["mock_a", "mock_b"])
def test_ash_parity(mock: str) -> None:
    fx = _load(mock)
    x = np.array(fx["x"])
    s = np.array(fx["s"])
    ref = fx["fits"]["ash"]
    out = fit_ash(x, s, 0.0)
    assert abs(out["loglik"] - ref["loglik"]) < 1e-6, "loglik"
    assert np.max(np.abs(out["post_mean"] - np.array(ref["post_mean"]))) < 1e-6, "post_mean"
    assert np.max(np.abs(out["post_sd"] - np.array(ref["post_sd"]))) < 1e-6, "post_sd"
    assert np.max(np.abs(out["lfsr"] - np.array(ref["lfsr"]))) < 1e-6, "lfsr"


@pytest.mark.parametrize("mock", ["mock_a", "mock_b"])
def test_point_normal_parity(mock: str) -> None:
    fx = _load(mock)
    x = np.array(fx["x"])
    s = np.array(fx["s"])
    ref = fx["fits"]["point_normal"]
    out = fit_point_normal(x, s, 0.0)
    assert abs(out["loglik"] - ref["loglik"]) < 1e-4, "loglik"
    assert np.max(np.abs(out["post_mean"] - np.array(ref["post_mean"]))) < 1e-5, "post_mean"
    assert np.max(np.abs(out["lfsr"] - np.array(ref["lfsr"]))) < 1e-5, "lfsr"


@pytest.mark.parametrize("mock", ["mock_a", "mock_b"])
def test_normal_parity(mock: str) -> None:
    fx = _load(mock)
    x = np.array(fx["x"])
    s = np.array(fx["s"])
    ref = fx["fits"]["normal"]
    out = fit_normal(x, s, 0.0)
    assert abs(out["loglik"] - ref["loglik"]) < 1e-6, "loglik"
    assert np.max(np.abs(out["post_mean"] - np.array(ref["post_mean"]))) < 1e-6, "post_mean"


@pytest.mark.parametrize("mock", ["mock_a", "mock_b"])
def test_flags_stable(mock: str) -> None:
    """Flags (lfsr < 0.05) are deterministic from the recorded lfsr values."""
    fx = _load(mock)
    x = np.array(fx["x"])
    s = np.array(fx["s"])
    ref_lfsr = np.array(fx["fits"]["ash"]["lfsr"])
    expected_flags = (ref_lfsr < 0.05).sum()
    out = fit_ash(x, s, 0.0)
    actual_flags = (out["lfsr"] < 0.05).sum()
    # Allow ±2 flags due to rounding at the boundary
    assert abs(actual_flags - expected_flags) <= 2, (
        f"expected {expected_flags} flags, got {actual_flags}"
    )
