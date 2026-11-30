"""Fit object returned by ebnm()."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from ._judging import Check, Report

# Power-study minimum (pre-registered: PREREG-E4.md and its extension PREREG-E4b.md; results in
# research/results/E4_power.json and E4b_power.json). At A=1.5 (1.5σ true effects), 10% fraction,
# B=400 reps: flag power (>= 1 true effect flagged) is 0.365 at n=1000, 0.555 at n=2000,
# 0.807 at n=5000 and 0.948 at n=10000, so 80% is first reached at n=5000.
_N_MIN_80PCT = 5000  # smallest tested n with >= 80% power to flag at least one true 1.5σ effect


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
        if self.n < _N_MIN_80PCT:
            checks.append(Check(
                name="n_minimum",
                verdict="warn",
                value=self.n,
                threshold=_N_MIN_80PCT,
                reason=(
                    f"n={self.n} is below the pre-registered minimum of "
                    f"{_N_MIN_80PCT} units for 80% power to flag ≥1 true effect "
                    f"(PREREG-E4.md); results may be under-powered"
                ),
            ))
        else:
            checks.append(Check(
                name="n_minimum",
                verdict="pass",
                value=self.n,
                threshold=_N_MIN_80PCT,
                reason=f"n={self.n} ≥ minimum {_N_MIN_80PCT}",
            ))

        # 2. s_constant
        s_range = float(self.post_sd.max() - self.post_sd.min()) if len(self.post_sd) > 1 else 0.0
        s_arr = self._s
        s_cv = float((s_arr.max() - s_arr.min()) / (s_arr.mean() + 1e-15))
        if s_cv < 0.001:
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
        if self.pi0 > 0.98:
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
            if gap > 10.0:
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

    def null_test(self, B: int = 200, seed: int | None = None) -> Report:
        """Sign-flip null test.

        Under the null that all effects are zero, the sign of each observation
        is exchangeable.  For the ash model (symmetric prior, mode=0) the
        marginal log-likelihood is invariant to sign-flipping, so the test uses
        the **sum of posterior means for flagged units** as the test statistic.
        Flipping the sign of x_i flips the sign of its posterior mean, leaving
        the flag membership unchanged, so the null distribution is exactly the
        distribution of sum_flagged (s_i · pm_i) for independent random signs
        s_i ∈ {±1}.  No model refitting is needed.

        Parameters
        ----------
        B : int
            Number of sign-flip draws for the null distribution (default 200).
            Minimum resolvable p-value is 1/(B+1).
        seed : int or None
            Random seed for reproducibility.

        Returns
        -------
        Report with one check 'sign_flip_null'.

        Verdict
        -------
        pass  — null rejected (p < 0.05): flagged effects are directionally
                consistent; detectable signal present.
        warn  — borderline (0.05 ≤ p < 0.20): weak or marginal directional
                signal.
        fail  — null not rejected (p ≥ 0.20): flagged effects have no net
                direction; data compatible with no effects, or effects are
                equally split between signs.

        Note
        ----
        This test has power only against *net directional* effects (effects
        predominantly in one direction).  For balanced bidirectional effects
        it has little power; use diagnostics() (pi0_high, ll_normal_gap)
        instead.
        """
        pm_flagged = self.post_mean[self.flags]

        if len(pm_flagged) == 0:
            check = Check(
                name="sign_flip_null",
                verdict="fail",
                value=None,
                threshold=0.05,
                reason=(
                    "no flags (lfsr < 0.05): nothing to test; "
                    "data appears compatible with no effects"
                ),
            )
            return Report(checks=[check])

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

        check = Check(
            name="sign_flip_null",
            verdict=verdict,
            value=round(p_value, 5),
            threshold=0.05,
            reason=reason,
        )
        return Report(checks=[check])
