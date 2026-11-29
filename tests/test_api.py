"""Basic API tests for ebnm()."""
import numpy as np
import pytest

from ebnmfast import ebnm, Fit


def _basic_data(n: int = 200, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, n)
    s = rng.uniform(0.5, 1.5, n)
    return x, s


def test_returns_fit():
    x, s = _basic_data()
    fit = ebnm(x, s)
    assert isinstance(fit, Fit)


@pytest.mark.parametrize("prior", ["ash", "point_normal", "normal"])
def test_priors(prior: str):
    x, s = _basic_data()
    fit = ebnm(x, s, prior=prior)
    assert fit.prior == prior
    assert np.isfinite(fit.loglik)
    assert fit.post_mean.shape == (200,)
    assert fit.lfsr.shape == (200,)
    assert fit.flags.dtype == bool


def test_flags_are_lfsr_lt_005():
    x, s = _basic_data()
    fit = ebnm(x, s)
    assert np.array_equal(fit.flags, fit.lfsr < 0.05)


def test_ci90_ordered():
    x, s = _basic_data()
    fit = ebnm(x, s)
    assert np.all(fit.ci90_lower <= fit.ci90_upper)


def test_lfsr_in_01():
    x, s = _basic_data()
    fit = ebnm(x, s)
    assert np.all(fit.lfsr >= 0.0) and np.all(fit.lfsr <= 1.0)


def test_pi0_in_01():
    x, s = _basic_data()
    fit = ebnm(x, s)
    assert 0.0 <= fit.pi0 <= 1.0


def test_post_sd_non_negative():
    x, s = _basic_data()
    fit = ebnm(x, s)
    assert np.all(fit.post_sd >= 0.0)


def test_scalar_s():
    rng = np.random.default_rng(99)
    x = rng.normal(0, 1, 100)
    fit = ebnm(x, 1.0)
    assert fit.n == 100


def test_bad_prior_raises():
    x, s = _basic_data()
    with pytest.raises(ValueError, match="prior must be"):
        ebnm(x, s, prior="bad")


def test_bad_s_raises():
    x, s = _basic_data()
    s[0] = -1.0
    with pytest.raises(ValueError, match="positive"):
        ebnm(x, s)


def test_shape_mismatch_raises():
    x = np.ones(100)
    s = np.ones(99)
    with pytest.raises(ValueError, match="same shape"):
        ebnm(x, s)


def test_repr():
    x, s = _basic_data()
    fit = ebnm(x, s)
    r = repr(fit)
    assert "Fit(" in r
    assert "loglik=" in r


def test_deterministic():
    x, s = _basic_data()
    fit1 = ebnm(x, s)
    fit2 = ebnm(x, s)
    np.testing.assert_array_equal(fit1.post_mean, fit2.post_mean)
    np.testing.assert_array_equal(fit1.lfsr, fit2.lfsr)


def test_effects_detected():
    """With a strong signal, some flags should appear."""
    rng = np.random.default_rng(42)
    n = 500
    theta = np.where(rng.random(n) < 0.20, 3.0, 0.0)
    x = theta + rng.standard_normal(n)
    s = np.ones(n)
    fit = ebnm(x, s)
    assert fit.flags.sum() > 0, "expected flags with strong signal"
