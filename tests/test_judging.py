"""Every diagnostics check and null_test driven to pass, warn and fail."""
import numpy as np
import pytest

from ebnmfast import ebnm
from ebnmfast._fit import _N_MIN_80PCT
from ebnmfast._judging import Report


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _report_check(report: Report, name: str):
    for c in report.checks:
        if c.name == name:
            return c
    raise KeyError(f"check {name!r} not in report")


# ---------------------------------------------------------------------------
# n_minimum
# ---------------------------------------------------------------------------

def test_n_minimum_pass():
    rng = np.random.default_rng(1)
    n = _N_MIN_80PCT + 100
    x = rng.normal(0, 1, n)
    s = rng.uniform(0.5, 1.5, n)
    fit = ebnm(x, s)
    c = _report_check(fit.diagnostics(), "n_minimum")
    assert c.verdict == "pass", c


def test_n_minimum_warn():
    rng = np.random.default_rng(2)
    n = max(_N_MIN_80PCT - 100, 5)
    x = rng.normal(0, 1, n)
    s = rng.uniform(0.5, 1.5, n)
    fit = ebnm(x, s)
    c = _report_check(fit.diagnostics(), "n_minimum")
    assert c.verdict == "warn", c


# ---------------------------------------------------------------------------
# s_constant
# ---------------------------------------------------------------------------

def test_s_constant_pass():
    rng = np.random.default_rng(3)
    x = rng.normal(0, 1, 200)
    s = rng.uniform(0.5, 1.5, 200)   # variable
    fit = ebnm(x, s)
    c = _report_check(fit.diagnostics(), "s_constant")
    assert c.verdict == "pass", c


def test_s_constant_warn():
    rng = np.random.default_rng(4)
    x = rng.normal(0, 1, 200)
    s = np.full(200, 1.0)             # all identical
    fit = ebnm(x, s)
    c = _report_check(fit.diagnostics(), "s_constant")
    assert c.verdict == "warn", c


# ---------------------------------------------------------------------------
# pi0_high
# ---------------------------------------------------------------------------

def test_pi0_high_pass():
    """10% true effects → pi0 well below 0.98."""
    rng = np.random.default_rng(5)
    n = 500
    theta = np.where(rng.random(n) < 0.20, rng.normal(3.0, 0.5, n), 0.0)
    s = np.ones(n)
    x = theta + s * rng.standard_normal(n)
    fit = ebnm(x, s)
    c = _report_check(fit.diagnostics(), "pi0_high")
    assert c.verdict == "pass", f"pi0={fit.pi0}"


def test_pi0_high_warn():
    """Pure noise → pi0 near 1."""
    rng = np.random.default_rng(6)
    n = 500
    x = rng.normal(0, 0.01, n)        # signal/noise → 0
    s = np.ones(n)
    fit = ebnm(x, s)
    c = _report_check(fit.diagnostics(), "pi0_high")
    assert c.verdict == "warn", f"pi0={fit.pi0}"


# ---------------------------------------------------------------------------
# ll_normal_gap
# ---------------------------------------------------------------------------

def test_ll_normal_gap_pass():
    """Near-normal data → small ash vs normal gap."""
    rng = np.random.default_rng(7)
    n = 300
    x = rng.normal(0, 1, n)
    s = np.ones(n)
    fit = ebnm(x, s, prior="ash")
    c = _report_check(fit.diagnostics(), "ll_normal_gap")
    assert c.verdict == "pass", c


def test_ll_normal_gap_warn():
    """Heavy-tailed data (many large effects) → big gap."""
    rng = np.random.default_rng(8)
    n = 300
    # Cauchy-like: many large observations
    x = rng.standard_cauchy(n) * 2.0
    s = np.ones(n) * 0.5   # tight s, large x → heavier tails
    fit = ebnm(x, s, prior="ash")
    c = _report_check(fit.diagnostics(), "ll_normal_gap")
    assert c.verdict == "warn", c


def test_ll_normal_gap_pass_for_non_ash():
    """For prior='normal', the check is N/A and always pass."""
    rng = np.random.default_rng(9)
    x = rng.normal(0, 1, 100)
    s = np.ones(100)
    fit = ebnm(x, s, prior="normal")
    c = _report_check(fit.diagnostics(), "ll_normal_gap")
    assert c.verdict == "pass", c


# ---------------------------------------------------------------------------
# lfsr_calibration (always warn — known limitation)
# ---------------------------------------------------------------------------

def test_lfsr_calibration_always_warn():
    rng = np.random.default_rng(10)
    x = rng.normal(0, 1, 200)
    s = np.ones(200)
    fit = ebnm(x, s)
    c = _report_check(fit.diagnostics(), "lfsr_calibration")
    assert c.verdict == "warn", c


def test_lfsr_calibration_value():
    rng = np.random.default_rng(11)
    x = rng.normal(0, 1, 200)
    s = np.ones(200)
    fit = ebnm(x, s)
    c = _report_check(fit.diagnostics(), "lfsr_calibration")
    assert c.value == pytest.approx(5.4, abs=0.1)


# ---------------------------------------------------------------------------
# null_test: sign_flip_null
# ---------------------------------------------------------------------------

def test_null_test_pass():
    """Strong directional signal → null rejected."""
    rng = np.random.default_rng(20)
    n = 1000
    # All effects positive and large → strong directional signal
    theta = np.where(rng.random(n) < 0.30, 4.0, 0.0)
    s = np.ones(n)
    x = theta + s * rng.standard_normal(n)
    fit = ebnm(x, s)
    report = fit.null_test(B=200, seed=99)
    c = _report_check(report, "sign_flip_null")
    assert c.verdict == "pass", f"p={c.value}, flags={fit.flags.sum()}"


def test_null_test_fail():
    """Pure noise or no flags → null not rejected."""
    rng = np.random.default_rng(21)
    n = 200
    x = rng.normal(0, 0.01, n)   # signal/noise → 0
    s = np.ones(n)
    fit = ebnm(x, s)
    report = fit.null_test(B=200, seed=100)
    c = _report_check(report, "sign_flip_null")
    assert c.verdict == "fail", f"p={c.value}"


def test_null_test_p_value_range():
    """P-value is in (0, 1] when there are flags, else value is None."""
    rng = np.random.default_rng(20)
    n = 1000
    theta = np.where(rng.random(n) < 0.30, 4.0, 0.0)
    s = np.ones(n)
    x = theta + rng.standard_normal(n)
    fit = ebnm(x, s)
    report = fit.null_test(B=50, seed=42)
    c = _report_check(report, "sign_flip_null")
    assert fit.flags.sum() > 0, "expected flags for strong signal"
    assert c.value is not None
    assert 0.0 < c.value <= 1.0


# ---------------------------------------------------------------------------
# Overall report verdict
# ---------------------------------------------------------------------------

def test_report_verdict_worst():
    rng = np.random.default_rng(30)
    # Small n → n_minimum warn; identical s → s_constant warn
    n = max(_N_MIN_80PCT - 10, 5)
    x = rng.normal(0, 1, n)
    s = np.full(n, 1.0)
    fit = ebnm(x, s)
    report = fit.diagnostics()
    # Worst is at least warn (lfsr_calibration is always warn)
    assert report.verdict in ("warn", "fail")


def test_report_to_dict():
    rng = np.random.default_rng(31)
    x = rng.normal(0, 1, 200)
    s = np.ones(200)
    fit = ebnm(x, s)
    d = fit.diagnostics().to_dict()
    assert "verdict" in d
    assert "checks" in d
    assert isinstance(d["checks"], list)
    assert all("name" in c and "verdict" in c for c in d["checks"])


def test_report_str():
    rng = np.random.default_rng(32)
    x = rng.normal(0, 1, 200)
    s = np.ones(200)
    fit = ebnm(x, s)
    s_out = str(fit.diagnostics())
    assert "verdict:" in s_out
