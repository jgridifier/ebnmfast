"""Fit object returned by ebnm()."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from ._judging import Check, Report

# Power-study minimum updated by E4c (PREREG-E4c.md, results in research/results/E4c_power.json).
# LRT null-test power (B=200, B_param=50, A=1.5σ, 10% effects): 0.215/0.350/0.495/0.850/0.990/1.000
# at n=50/100/200/500/1000/2000, so 80% first reached at n=500.  Supersedes the flag-power minimum
# from PREREG-E4.md/E4b.md (which was 5000 and tracked flag power, not null-test power).
_N_MIN_80PCT = 500  # smallest tested n with >= 80% LRT null-test power (A=1.5σ, E4c study)

# Hard floor: below this n the mixture-weight solver is degenerate (pre-registered PREREG-E4c.md).
_N_HARD_FLOOR = 10


@dataclass
class Fit:
    """Result of an ebnm() call.

    Attributes
    ----------
    prior : str
        Prior family used: 'ash', 'point_normal', or 'normal'.
    grid : str
        Grid strategy used: 'exact' (KL-bound) or 'ebnm' (oracle grid).
    n : int
        Number of observations.
    loglik : float
        Marginal log-likelihood log p(x | g).
    pi0 : float
        Mass on the null/near-zero component.
    post_mean : ndarray, shape (n,)
        Posterior means E[θ | x].
    post_sd : ndarray, shape (n,)
        Posterior standard deviations.
    ci90_lower : ndarray, shape (n,)
        5th percentile of the posterior (lower end of 90% interval).
    ci90_upper : ndarray, shape (n,)
        95th percentile of the posterior (upper end of 90% interval).
    lfsr : ndarray, shape (n,)
        Local false sign rate.
    flags : ndarray of bool, shape (n,)
        True where lfsr < 0.05.
    """

    prior: str
    grid: str
    n: int
    loglik: float
    pi0: float
    post_mean: np.ndarray
    post_sd: np.ndarray
    ci90_lower: np.ndarray
    ci90_upper: np.ndarray
    lfsr: np.ndarray
    flags: np.ndarray
    # Private: stored for null_test; not part of the public repr.
    _x: np.ndarray
    _s: np.ndarray
    _mode: float

    def __repr__(self) -> str:
        n_flags = int(self.flags.sum())
        return (
            f"Fit(prior={self.prior!r}, n={self.n}, "
            f"loglik={self.loglik:.4f}, pi0={self.pi0:.3f}, flags={n_flags})"
        )

    # ------------------------------------------------------------------
    # Judging
    # ------------------------------------------------------------------

    def diagnostics(self) -> Report:
        """Return a Report with five diagnostic checks.

        Checks
        ------
        n_minimum
            Warn if n is below the power-study minimum for 80% power.
        s_constant
            Warn if all measurement uncertainties are identical (may indicate
            pooled estimation from limited data).
        pi0_high
            Warn if the null fraction pi0 is near 1 — likely nothing to find.
        ll_normal_gap
            Warn if the ash log-likelihood substantially exceeds the normal
            log-likelihood, indicating heavier tails than a pure normal prior.
        lfsr_calibration
            Standing warn: lfsr calibration was off by 5.4 points in the
            0.2–0.5 bin on the validation dataset (accepted known limitation).
        """
        checks: list[Check] = []

        # 1. n_minimum
        if self.n < _N_HARD_FLOOR:
            checks.append(Check(
                name="n_minimum",
                verdict="fail",
                value=self.n,
                threshold=_N_HARD_FLOOR,
                reason=(
                    f"n={self.n} is below the hard floor of {_N_HARD_FLOOR}; "
                    "the mixture-weight solver is degenerate at this sample size "
                    "(PREREG-E4c.md)"
                ),
            ))
        elif self.n < _N_MIN_80PCT:
            checks.append(Check(
                name="n_minimum",
                verdict="warn",
                value=self.n,
                threshold=_N_MIN_80PCT,
                reason=(
                    f"n={self.n} is below the pre-registered minimum of "
                    f"{_N_MIN_80PCT} units for 80% LRT null-test power "
                    f"(PREREG-E4c.md); results may be under-powered"
                ),
            ))
        else:
            checks.append(Check(
                name="n_minimum",
                verdict="pass",
                value=self.n,
                threshold=_N_MIN_80PCT,
                reason=f"n={self.n} ≥ minimum {_N_MIN_80PCT} (LRT 80% power threshold, E4c)",
            ))

        # 2. s_constant
        s_arr = self._s
        s_cv = float((s_arr.max() - s_arr.min()) / (s_arr.mean() + 1e-15))
        if s_cv < 0.001:
            if len(s_arr) < 3:
                checks.append(Check(
                    name="s_constant",
                    verdict="fail",
                    value=round(float(s_arr[0]), 6),
                    threshold=None,
                    reason=(
                        f"all measurement uncertainties are identical and n={len(s_arr)} < 3; "
                        "cannot estimate a prior from fewer than 3 observations with constant s "
                        "(PREREG-E4c.md)"
                    ),
                ))
            else:
                checks.append(Check(
                    name="s_constant",
                    verdict="warn",
                    value=round(float(s_arr[0]), 6),
                    threshold=None,
                    reason=(
                        "all measurement uncertainties are identical; if estimated "
                        "from limited replicates the uncertainty may be understated"
                    ),
                ))
        else:
            checks.append(Check(
                name="s_constant",
                verdict="pass",
                value=round(float(s_cv), 4),
                threshold=None,
                reason="measurement uncertainties vary (not all identical)",
            ))

        # 3. pi0_high
        if self.pi0 >= 0.999:
            checks.append(Check(
                name="pi0_high",
                verdict="fail",
                value=round(self.pi0, 4),
                threshold=0.999,
                reason=(
                    f"pi0={self.pi0:.4f} ≥ 0.999 — essentially all mass is on the null; "
                    "flagging is meaningless and lfsr estimates are unreliable "
                    "(PREREG-E4c.md)"
                ),
            ))
        elif self.pi0 > 0.98:
            checks.append(Check(
                name="pi0_high",
                verdict="warn",
                value=round(self.pi0, 4),
                threshold=0.98,
                reason=(
                    f"pi0={self.pi0:.4f} is near 1 — almost all mass is on the null; "
                    "likely nothing to find in this dataset"
                ),
            ))
        else:
            checks.append(Check(
                name="pi0_high",
                verdict="pass",
                value=round(self.pi0, 4),
                threshold=0.98,
                reason=f"pi0={self.pi0:.4f} < 0.98",
            ))

        # 4. ll_normal_gap (only meaningful when prior='ash')
        if self.prior == "ash":
            from ._core import fit_normal
            res_n = fit_normal(self._x, self._s, self._mode)
            gap = self.loglik - res_n["loglik"]
            if gap >= 100.0:
                checks.append(Check(
                    name="ll_normal_gap",
                    verdict="fail",
                    value=round(gap, 2),
                    threshold=100.0,
                    reason=(
                        f"ash loglik exceeds normal loglik by {gap:.1f}; "
                        "data is severely heavy-tailed — lfsr estimates are unreliable "
                        "(PREREG-E4c.md)"
                    ),
                ))
            elif gap > 10.0:
                checks.append(Check(
                    name="ll_normal_gap",
                    verdict="warn",
                    value=round(gap, 2),
                    threshold=10.0,
                    reason=(
                        f"ash loglik exceeds normal loglik by {gap:.1f}; "
                        "heavier tails than a pure normal prior are present in this dataset"
                    ),
                ))
            else:
                checks.append(Check(
                    name="ll_normal_gap",
                    verdict="pass",
                    value=round(gap, 2),
                    threshold=10.0,
                    reason=f"ash vs normal loglik gap {gap:.2f} is small",
                ))
        else:
            checks.append(Check(
                name="ll_normal_gap",
                verdict="pass",
                value=None,
                threshold=None,
                reason=f"prior='{self.prior}'; ll_normal_gap check only applies to ash",
            ))

        # 5. lfsr_calibration — standing known limitation
        checks.append(Check(
            name="lfsr_calibration",
            verdict="warn",
            value=5.4,
            threshold=5.0,
            reason=(
                "known limitation: lfsr calibration was off by 5.4 points in the "
                "0.2–0.5 bin on the validation dataset (accepted 2026-11-29); "
                "flags at lfsr < 0.05 were reliable (1.9% wrong-sign rate); "
                "see docs/HOW_TO_JUDGE.md"
            ),
        ))

        return Report(checks=checks)

    def null_test(
        self,
        B: int = 200,
        seed: int | None = None,
        method: Literal["lrt", "signflip"] = "lrt",
    ) -> Report:
        """Null test for the presence of real effects.

        Parameters
        ----------
        B : int
            Number of bootstrap / sign-flip draws (default 200).
            Minimum resolvable p-value is 1/(B+1).
        seed : int or None
            Random seed for reproducibility.
        method : {'lrt', 'signflip'}
            Test method.

            ``'lrt'`` (default) — Parametric bootstrap likelihood-ratio test.
            The LRT statistic is T = 2*(L_ash − L_null) where L_null is the
            log-likelihood under x_i ~ N(0, s_i^2).  The null distribution is
            obtained by simulating B datasets x* ~ N(0, s_i^2), refitting ash,
            and computing T* for each.  Has real power against any pattern of
            non-zero effects, including bidirectional (PREREG-E4c.md).

            ``'signflip'`` — Legacy sign-flip test on the sum of posterior means
            for flagged units (lfsr < 0.05).  Preserved for backward compatibility
            and direct replication of E4/E4b results.  **Not the default** because
            it has power only against *net directional* effects: the symmetric
            prior makes the ash log-likelihood invariant to sign-flipping, so the
            null distribution is computed without refitting, but this same
            invariance means the test has essentially no power against balanced
            bidirectional effects (≤ 0.7% power at n ≤ 2,000; see E4b results).

        Returns
        -------
        Report with one check: 'lrt_null' (method='lrt') or 'sign_flip_null'
        (method='signflip').

        Verdict
        -------
        pass  — null rejected (p < 0.05).
        warn  — borderline (0.05 ≤ p < 0.20).
        fail  — null not rejected (p ≥ 0.20).
        """
        if method == "lrt":
            return self._null_test_lrt(B=B, seed=seed)
        elif method == "signflip":
            return self._null_test_signflip(B=B, seed=seed)
        else:
            raise ValueError(f"method must be 'lrt' or 'signflip'; got {method!r}")

    def _null_test_lrt(self, B: int, seed: int | None) -> Report:
        """Parametric bootstrap LRT null test (default; PREREG-E4c.md)."""
        from ._core import fit_ash
        from scipy import stats as _stats

        x, s = self._x, self._s

        # Null log-likelihood: sum_i log N(x_i; 0, s_i^2)
        L_null = float(np.sum(_stats.norm.logpdf(x, 0.0, s)))
        T_obs = max(0.0, 2.0 * (self.loglik - L_null))

        # Reuse the data's scale grid for all bootstrap refits to avoid recomputing
        # smn_scale_grid B times (the grid construction dominates runtime).  Using a
        # fixed grid is slightly conservative but keeps the test well-calibrated.
        from ._core import smn_scale_grid as _smn_scale_grid
        scale = _smn_scale_grid(x, s, self._mode)

        rng = np.random.default_rng(seed)
        n_ge = 0
        for _ in range(B):
            x_star = rng.normal(0.0, s)
            L_null_star = float(np.sum(_stats.norm.logpdf(x_star, 0.0, s)))
            raw_star = fit_ash(x_star, s, mode=self._mode, scale=scale)
            T_star = max(0.0, 2.0 * (raw_star["loglik"] - L_null_star))
            if T_star >= T_obs:
                n_ge += 1

        p_value = (n_ge + 1) / (B + 1)

        if p_value < 0.05:
            verdict: Literal["pass", "warn", "fail"] = "pass"
            reason = (
                f"LRT null rejected: p={p_value:.4f} < 0.05 "
                f"(T_obs={T_obs:.2f}; {n_ge}/{B} bootstrap T* ≥ T_obs); "
                "data is not consistent with the all-null model"
            )
        elif p_value < 0.20:
            verdict = "warn"
            reason = (
                f"LRT borderline: p={p_value:.4f} (0.05–0.20); "
                f"T_obs={T_obs:.2f}; weak evidence against the all-null model"
            )
        else:
            verdict = "fail"
            reason = (
                f"LRT null not rejected: p={p_value:.4f} ≥ 0.20 "
                f"(T_obs={T_obs:.2f}; {n_ge}/{B} bootstrap T* ≥ T_obs); "
                "data is consistent with the all-null model"
            )

        return Report(checks=[Check(
            name="lrt_null",
            verdict=verdict,
            value=round(p_value, 5),
            threshold=0.05,
            reason=reason,
        )])

    def _null_test_signflip(self, B: int, seed: int | None) -> Report:
        """Legacy sign-flip null test (method='signflip'; see null_test docstring)."""
        pm_flagged = self.post_mean[self.flags]

        if len(pm_flagged) == 0:
            return Report(checks=[Check(
                name="sign_flip_null",
                verdict="fail",
                value=None,
                threshold=0.05,
                reason=(
                    "no flags (lfsr < 0.05): nothing to test; "
                    "data appears compatible with no effects"
                ),
            )])

        T_obs = float(np.sum(pm_flagged))
        rng = np.random.default_rng(seed)
        n_ge = 0
        for _ in range(B):
            signs = rng.choice([-1.0, 1.0], size=len(pm_flagged))
            T_sf = float(np.sum(signs * pm_flagged))
            if abs(T_sf) >= abs(T_obs):
                n_ge += 1

        p_value = (n_ge + 1) / (B + 1)

        if p_value < 0.05:
            verdict: Literal["pass", "warn", "fail"] = "pass"
            reason = (
                f"sign-flip null rejected: p={p_value:.4f} < 0.05 "
                f"({n_ge}/{B} flips ≥ |T_obs|={abs(T_obs):.3f}); "
                "directional signal present in flagged units"
            )
        elif p_value < 0.20:
            verdict = "warn"
            reason = (
                f"borderline: p={p_value:.4f} (0.05–0.20); "
                "weak or marginal directional signal — interpret flags with caution"
            )
        else:
            verdict = "fail"
            reason = (
                f"sign-flip null not rejected: p={p_value:.4f} ≥ 0.20 "
                f"({n_ge}/{B} flips ≥ |T_obs|={abs(T_obs):.3f}); "
                "flagged effects have no net direction — may be noise or balanced effects"
            )

        return Report(checks=[Check(
            name="sign_flip_null",
            verdict=verdict,
            value=round(p_value, 5),
            threshold=0.05,
            reason=reason,
        )])
