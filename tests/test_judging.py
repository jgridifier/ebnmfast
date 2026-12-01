"""Every diagnostics check and null_test driven to pass, warn and fail."""
import numpy as np
import pytest

from ebnmfast import ebnm
from ebnmfast._fit import Fit, _N_MIN_80PCT, _N_HARD_FLOOR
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
    n = max(_N_MIN_80PCT - 100, _N_HARD_FLOOR + 5)
    x = rng.normal(0, 1, n)
    s = rng.uniform(0.5, 1.5, n)
    fit = ebnm(x, s)
    c = _report_check(fit.diagnostics(), "n_minimum")
    assert c.verdict == "warn", c


def test_n_minimum_fail():
    """n below hard floor → fail."""
    rng = np.random.default_rng(40)
    n = _N_HARD_FLOOR - 1  # 9
    x = rng.normal(0, 1, n)
    s = rng.uniform(0.5, 1.5, n)
    fit = ebnm(x, s)
    c = _report_check(fit.diagnostics(), "n_minimum")
    assert c.verdict == "fail", c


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
    s = np.full(200, 1.0)             # all identical, n >= 3
    fit = ebnm(x, s)
    c = _report_check(fit.diagnostics(), "s_constant")
    assert c.verdict == "warn", c


def test_s_constant_fail():
    """All s identical and n < 3 → fail (Fit constructed directly; ebnm requires n >= 3)."""
    x2 = np.array([1.0, 0.5])
    s2 = np.array([1.0, 1.0])
    fit = Fit(
        prior="ash", grid="exact", n=2, loglik=-2.0, pi0=0.5,
        post_mean=np.array([0.3, 0.1]), post_sd=np.array([0.5, 0.5]),
        ci90_lower=np.array([-0.5, -0.5]), ci90_upper=np.array([1.0, 0.5]),
        lfsr=np.array([0.1, 0.4]), flags=np.array([True, False]),
        _x=x2, _s=s2, _mode=0.0,
    )
    c = _report_check(fit.diagnostics(), "s_constant")
    assert c.verdict == "fail", c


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
    """Sparse weak effects → pi0 in (0.98, 0.999)."""
    rng = np.random.default_rng(3)
    n = 500
    theta = np.where(rng.random(n) < 0.02, rng.normal(2.5, 0.3, n), 0.0)
    s = np.ones(n)
    x = theta + rng.standard_normal(n)
    fit = ebnm(x, s)
    c = _report_check(fit.diagnostics(), "pi0_high")
    assert c.verdict == "warn", f"pi0={fit.pi0}"


def test_pi0_high_fail():
    """Essentially pure noise (signal/noise → 0) → pi0 >= 0.999 → fail."""
    rng = np.random.default_rng(42)
    n = 500
    x = rng.normal(0, 1e-6, n)
    s = np.ones(n) * 10.0
    fit = ebnm(x, s)
    c = _report_check(fit.diagnostics(), "pi0_high")
    assert c.verdict == "fail", f"pi0={fit.pi0}"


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
    """Moderately heavy-tailed data (t_5) → gap in (10, 100) → warn."""
    rng = np.random.default_rng(1)
    n = 100
    x = rng.standard_t(5, n) * 2.0
    s = np.ones(n)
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


def test_ll_normal_gap_fail():
    """Severely heavy-tailed data (Cauchy with tiny s) → gap >= 100 → fail."""
    rng = np.random.default_rng(13)
    n = 500
    x = rng.standard_cauchy(n) * 50.0
    s = np.ones(n) * 0.1
    fit = ebnm(x, s, prior="ash")
    c = _report_check(fit.diagnostics(), "ll_normal_gap")
    assert c.verdict == "fail", c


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
# null_test: LRT (default)
# ---------------------------------------------------------------------------

def test_null_test_lrt_pass():
    """Strong signal → LRT null rejected (pass)."""
    rng = np.random.default_rng(20)
    n = 1000
    theta = np.where(rng.random(n) < 0.30, 4.0, 0.0)
    s = np.ones(n)
    x = theta + s * rng.standard_normal(n)
    fit = ebnm(x, s)
    report = fit.null_test(B=200, seed=99)
    c = _report_check(report, "lrt_null")
    assert c.verdict == "pass", f"p={c.value}"


def test_null_test_lrt_fail():
    """Pure noise → LRT null not rejected (fail)."""
    rng = np.random.default_rng(21)
    n = 200
    x = rng.normal(0, 0.01, n)
    s = np.ones(n)
    fit = ebnm(x, s)
    report = fit.null_test(B=200, seed=100)
    c = _report_check(report, "lrt_null")
    assert c.verdict == "fail", f"p={c.value}"


def test_null_test_lrt_warn():
    """Weak/sparse effects → LRT borderline (warn)."""
    rng = np.random.default_rng(101)
    n = 100
    theta = np.where(rng.random(n) < 0.10, rng.normal(2.0, 0.5, n), 0.0)
    s = np.ones(n)
    x = theta + rng.standard_normal(n)
    fit = ebnm(x, s)
    report = fit.null_test(B=200, seed=42)
    c = _report_check(report, "lrt_null")
    assert c.verdict == "warn", f"p={c.value}"


def test_null_test_lrt_p_value_range():
    """LRT p-value is in (0, 1]."""
    rng = np.random.default_rng(20)
    n = 1000
    theta = np.where(rng.random(n) < 0.30, 4.0, 0.0)
    s = np.ones(n)
    x = theta + rng.standard_normal(n)
    fit = ebnm(x, s)
    report = fit.null_test(B=50, seed=42)
    c = _report_check(report, "lrt_null")
    assert c.value is not None
    assert 0.0 < c.value <= 1.0


# ---------------------------------------------------------------------------
# null_test: sign_flip_null (backward compatibility via method='signflip')
# ---------------------------------------------------------------------------

def test_null_test_signflip_pass():
    """Strong directional signal → sign-flip null rejected."""
    rng = np.random.default_rng(20)
    n = 1000
    theta = np.where(rng.random(n) < 0.30, 4.0, 0.0)
    s = np.ones(n)
    x = theta + s * rng.standard_normal(n)
    fit = ebnm(x, s)
    report = fit.null_test(B=200, seed=99, method="signflip")
    c = _report_check(report, "sign_flip_null")
    assert c.verdict == "pass", f"p={c.value}, flags={fit.flags.sum()}"


def test_null_test_signflip_fail():
    """Pure noise → sign-flip null not rejected."""
    rng = np.random.default_rng(21)
    n = 200
    x = rng.normal(0, 0.01, n)
    s = np.ones(n)
    fit = ebnm(x, s)
    report = fit.null_test(B=200, seed=100, method="signflip")
    c = _report_check(report, "sign_flip_null")
    assert c.verdict == "fail", f"p={c.value}"


def test_null_test_signflip_warn():
    """Moderate effects → sign-flip borderline (warn)."""
    rng = np.random.default_rng(200)
    n = 500
    theta = np.where(rng.random(n) < 0.10, rng.normal(2.5, 0.3, n), 0.0)
    s = np.ones(n)
    x = theta + rng.standard_normal(n)
    fit = ebnm(x, s)
    report = fit.null_test(B=400, seed=42, method="signflip")
    c = _report_check(report, "sign_flip_null")
    assert c.verdict == "warn", f"p={c.value}"


def test_null_test_signflip_p_value_range():
    """Sign-flip p-value is in (0, 1] when there are flags."""
    rng = np.random.default_rng(20)
    n = 1000
    theta = np.where(rng.random(n) < 0.30, 4.0, 0.0)
    s = np.ones(n)
    x = theta + rng.standard_normal(n)
    fit = ebnm(x, s)
    report = fit.null_test(B=50, seed=42, method="signflip")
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
