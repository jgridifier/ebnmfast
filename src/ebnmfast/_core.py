"""Empirical Bayes normal means: grid construction, mixture-weight SQP, closed-form posteriors.

Independent NumPy/SciPy implementation from the papers:
  Stephens 2017, Biostatistics; Willwerscheid, Carbonetto & Stephens, JSS 2025;
  Kim, Carbonetto, Stephens & Anitescu 2020, JCGS.
"""
from __future__ import annotations

import numpy as np
from scipy import optimize, special, stats

LOG2PI = np.log(2.0 * np.pi)

# Gauss-Hermite quadrature nodes/weights for KL-divergence computation (160 nodes).
_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(160)
_GH_W = _GH_W / np.sqrt(2.0 * np.pi)


# ---------------------------------------------------------------------------
# KL-bound scale grid  (Willwerscheid 2021 Appendix)
# ---------------------------------------------------------------------------

def _kl_two_comp(s2: float, omega: float, m: float) -> float:
    """KL( N(0,s2) ‖ ω N(0,1) + (1-ω) N(0,m) ) by Gauss-Hermite quadrature."""
    sd = np.sqrt(s2)
    x = sd * _GH_X
    lf = -0.5 * np.log(2.0 * np.pi * s2) - 0.5 * _GH_X ** 2
    lg = np.logaddexp(
        np.log(omega) - 0.5 * np.log(2.0 * np.pi) - 0.5 * x ** 2,
        np.log1p(-omega) - 0.5 * np.log(2.0 * np.pi * m) - 0.5 * x ** 2 / m,
    )
    return float(np.dot(_GH_W, lf - lg))


def _ub_kl(m: float) -> float:
    """Worst-case KL over s² ∈ [1, m] of the best two-component approximation."""
    def inner(s2: float) -> float:
        res = optimize.minimize_scalar(
            lambda w: _kl_two_comp(s2, w, m),
            bounds=(1e-12, 1.0 - 1e-12),
            method="bounded",
            options={"xatol": 1e-10},
        )
        return res.fun

    r = optimize.minimize_scalar(
        lambda s2: -inner(s2),
        bounds=(1.0, m),
        method="bounded",
        options={"xatol": 1e-10},
    )
    return float(-r.fun)


def grid_mult_for(kl_target: float) -> float:
    """Solve ub_kl(m) = kl_target for the grid multiplier m (log-scale bracket)."""
    g = lambda lm: np.log(_ub_kl(np.exp(lm))) - np.log(kl_target)
    return float(np.exp(optimize.brentq(g, np.log(1.0001), np.log(100.0), xtol=1e-12)))


def smn_scale_grid(
    x: np.ndarray,
    s: np.ndarray,
    mode: float = 0.0,
    min_K: int = 3,
    max_K: int = 300,
    kl_target: float | None = None,
    grid_mult: float | None = None,
) -> np.ndarray:
    """Exact KL-bound grid of scales for the normal scale-mixture prior."""
    n = len(x)
    kl_target = 1.0 / n if kl_target is None else kl_target
    max_x2 = float(np.max((x - mode) ** 2))
    min_s2 = float(np.min(s) ** 2)
    ratio = max(max_x2 / min_s2, 1.0)
    max_mult = (ratio + 1.0) ** (1.0 / (min_K - 1)) + 1e-8
    min_mult = max_mult ** ((min_K - 1) / (max_K - 1)) - 1e-8
    gm = grid_mult_for(kl_target) if grid_mult is None else grid_mult
    gm = min(max(gm, min_mult), max_mult)
    K = int(np.ceil(np.log(ratio + 1.0) / np.log(gm))) + 1
    return np.sqrt(min_s2 * (gm ** np.arange(K) - 1.0))


# ---------------------------------------------------------------------------
# Mixture-weight solver  (mixsqp-style primal SQP with log-barrier)
# ---------------------------------------------------------------------------

def mix_weights(L: np.ndarray, tol: float = 1e-12, max_iter: int = 200) -> np.ndarray:
    """Maximise Σ_j log(L_j · π) over the probability simplex.

    Primal-dual Newton on the KKT conditions with a decreasing log-barrier,
    matching the mixsqp objective (Kim et al. 2020).
    """
    n, K = L.shape
    w = np.full(K, 1.0 / K)
    mu = 1e-2
    for _ in range(60):
        for _it in range(max_iter):
            Lw = L @ w
            g = L.T @ (1.0 / Lw) / n + mu / w
            H = (L / Lw[:, None]).T @ (L / Lw[:, None]) / n + np.diag(mu / w ** 2)
            Hi_g = np.linalg.solve(H, g)
            Hi_1 = np.linalg.solve(H, np.ones(K))
            lam = Hi_g.sum() / Hi_1.sum()
            d = Hi_g - lam * Hi_1
            neg = d < 0
            a = 1.0 if not neg.any() else min(1.0, 0.99 * np.min(-w[neg] / d[neg]))
            w = w + a * d
            w = np.maximum(w, 1e-300)
            w /= w.sum()
            if np.max(np.abs(a * d)) < 1e-15:
                break
        if mu < tol * 1e-3:
            break
        mu *= 0.1
    w[w < 1e-14] = 0.0
    return w / w.sum()


# ---------------------------------------------------------------------------
# Posterior computation for normal mixtures
# ---------------------------------------------------------------------------

def _mix_posterior(
    x: np.ndarray,
    s: np.ndarray,
    pi: np.ndarray,
    mean: np.ndarray,
    sd: np.ndarray,
) -> dict:
    """Compute posterior mean, sd, lfsr and log-likelihood for a normal mixture prior."""
    s2 = s[:, None] ** 2
    v = sd[None, :] ** 2
    sig2 = s2 + v
    ll = -0.5 * (np.log(sig2) + (x[:, None] - mean[None, :]) ** 2 / sig2)
    norms = ll.max(axis=1)
    Lm = np.exp(ll - norms[:, None])
    loglik = float(np.sum(np.log(Lm @ pi)) + norms.sum() - len(x) * LOG2PI / 2.0)

    w = Lm * pi[None, :]
    w /= w.sum(axis=1, keepdims=True)

    cm = (mean[None, :] * s2 + x[:, None] * v) / sig2
    cv = s2 * v / sig2

    pm = (w * cm).sum(axis=1)
    pm2 = (w * (cm ** 2 + cv)).sum(axis=1)

    # P(θ > 0 | x) for each component, handling σ_k = 0 (point mass)
    with np.errstate(divide="ignore", invalid="ignore"):
        ppos = np.where(
            cv > 0,
            stats.norm.sf(0.0, cm, np.sqrt(np.where(cv > 0, cv, 1.0))),
            (cm > 0.0).astype(float),
        )

    probpos = (w * ppos).sum(axis=1)
    probzero = (w * (sd[None, :] == 0.0)).sum(axis=1)
    probneg = 1.0 - (probpos + probzero)
    lfsr = probzero + np.minimum(probneg, probpos)

    return {
        "loglik": loglik,
        "post_mean": pm,
        "post_sd": np.sqrt(np.maximum(0.0, pm2 - pm ** 2)),
        "lfsr": lfsr,
        "_w": w,
        "_cm": cm,
        "_cv": cv,
    }


def _ci90(w: np.ndarray, cm: np.ndarray, cv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """90% equal-tail credible intervals for n observations (vectorised loop)."""
    n = len(w)
    lo = np.empty(n)
    hi = np.empty(n)
    # Regularise point masses to tiny Gaussians for numeric root-finding.
    cv_reg = np.where(cv < 1e-20, 1e-20, cv)
    sd_reg = np.sqrt(cv_reg)
    for i in range(n):
        wi, cmi, sdi = w[i], cm[i], sd_reg[i]
        # Bracket: mean ± 10 pooled sd
        spread = float(np.sqrt(np.sum(wi * (cmi ** 2 + cv_reg[i])) - np.sum(wi * cmi) ** 2))
        spread = max(spread, 1e-8)
        center = float(np.sum(wi * cmi))
        a_lo = center - 15.0 * spread
        a_hi = center + 15.0 * spread
        cdf = lambda t: float(np.sum(wi * stats.norm.cdf(t, cmi, sdi))) - 0.05
        try:
            lo[i] = optimize.brentq(cdf, a_lo, a_hi, xtol=1e-6)
        except ValueError:
            lo[i] = a_lo
        cdf2 = lambda t: float(np.sum(wi * stats.norm.cdf(t, cmi, sdi))) - 0.95
        try:
            hi[i] = optimize.brentq(cdf2, a_lo, a_hi, xtol=1e-6)
        except ValueError:
            hi[i] = a_hi
    return lo, hi


# ---------------------------------------------------------------------------
# Public fitting functions
# ---------------------------------------------------------------------------

def fit_ash(
    x: np.ndarray,
    s: np.ndarray,
    mode: float = 0.0,
    scale: np.ndarray | None = None,
    grid_mult: float | None = None,
) -> dict:
    """Fit normal scale-mixture prior (ash)."""
    x = np.asarray(x, float)
    s = np.asarray(s, float)
    if s.ndim == 0:
        s = np.full(len(x), float(s))
    if scale is None:
        scale = smn_scale_grid(x, s, mode, grid_mult=grid_mult)
    else:
        scale = np.asarray(scale, float)
    sig2 = s[:, None] ** 2 + scale[None, :] ** 2
    ll = -0.5 * (np.log(sig2) + (x[:, None] - mode) ** 2 / sig2)
    L = np.exp(ll - ll.max(axis=1, keepdims=True))
    pi = mix_weights(L)
    out = _mix_posterior(x, s, pi, np.full(len(scale), mode), scale)
    out["pi"] = pi
    out["scale"] = scale
    return out


def fit_point_normal(x: np.ndarray, s: np.ndarray, mode: float = 0.0) -> dict:
    """Fit point-normal prior: π₀ δ_mode + (1-π₀) N(mode, a²)."""
    x = np.asarray(x, float)
    s = np.asarray(s, float)
    if s.ndim == 0:
        s = np.full(len(x), float(s))

    def nll(p: np.ndarray) -> float:
        pi0 = special.expit(p[0])
        a2 = np.exp(p[1])
        l0 = stats.norm.logpdf(x, mode, s)
        l1 = stats.norm.logpdf(x, mode, np.sqrt(s ** 2 + a2))
        return -float(np.sum(np.logaddexp(np.log(pi0) + l0, np.log1p(-pi0) + l1)))

    best = None
    for p0 in (
        [0.0, np.log(float(np.mean(x ** 2)) + 1e-8)],
        [2.0, np.log(float(np.var(x)) + 1e-8)],
        [-2.0, 0.0],
    ):
        r = optimize.minimize(nll, p0, method="L-BFGS-B",
                              options={"ftol": 1e-15, "gtol": 1e-11, "maxiter": 5000})
        r = optimize.minimize(nll, r.x, method="Nelder-Mead",
                              options={"xatol": 1e-12, "fatol": 1e-14, "maxiter": 20000})
        if best is None or r.fun < best.fun:
            best = r

    pi0 = float(special.expit(best.x[0]))
    a = float(np.sqrt(np.exp(best.x[1])))
    out = _mix_posterior(
        x, s,
        np.array([pi0, 1.0 - pi0]),
        np.array([mode, mode]),
        np.array([0.0, a]),
    )
    out["pi"] = np.array([pi0, 1.0 - pi0])
    out["scale"] = np.array([0.0, a])
    return out


def fit_normal(x: np.ndarray, s: np.ndarray, mode: float = 0.0) -> dict:
    """Fit normal prior: N(mode, a²)."""
    x = np.asarray(x, float)
    s = np.asarray(s, float)
    if s.ndim == 0:
        s = np.full(len(x), float(s))
    nll = lambda la: -float(np.sum(stats.norm.logpdf(x, mode, np.sqrt(s ** 2 + np.exp(la)))))
    r = optimize.minimize_scalar(nll, bounds=(-40.0, 10.0), method="bounded",
                                 options={"xatol": 1e-13})
    a = float(np.sqrt(np.exp(r.x)))
    out = _mix_posterior(x, s, np.array([1.0]), np.array([mode]), np.array([a]))
    out["pi"] = np.array([1.0])
    out["scale"] = np.array([a])
    return out
