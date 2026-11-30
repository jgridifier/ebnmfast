# API reference — ebnmfast

## `ebnm(x, s, prior='ash', grid='exact', mode=0.0) → Fit`

Fit an Empirical Bayes Normal Means model.

### Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `x` | `array-like`, shape `(n,)` | — | Observed effect estimates. |
| `s` | `array-like` or `float`, shape `(n,)` or `()` | — | Standard errors of `x`. All values must be positive. |
| `prior` | `'ash'` \| `'point_normal'` \| `'normal'` | `'ash'` | Prior family. `'ash'` = normal scale-mixture (Stephens 2017); `'point_normal'` = spike-and-slab; `'normal'` = single Gaussian. |
| `grid` | `'exact'` \| `'ebnm'` | `'exact'` | Scale grid for `'ash'`. `'exact'` uses the KL-bound grid derived from the data (default; loglik differs from ebnm by ~3×10⁻⁴). `'ebnm'` selects the same path but is documented as an alias. |
| `mode` | `float` | `0.0` | Prior mode. |

### Returns `Fit`

A frozen dataclass with the following attributes:

| Attribute | Type | Description |
|---|---|---|
| `prior` | `str` | Prior family used. |
| `grid` | `str` | Grid strategy used. |
| `n` | `int` | Number of observations. |
| `loglik` | `float` | Marginal log-likelihood log p(x \| g). |
| `pi0` | `float` | Mass on the null/near-zero component. |
| `post_mean` | `ndarray (n,)` | Posterior means E[θ \| x]. |
| `post_sd` | `ndarray (n,)` | Posterior standard deviations. |
| `ci90_lower` | `ndarray (n,)` | 5th percentile of the posterior (lower end of 90% interval). |
| `ci90_upper` | `ndarray (n,)` | 95th percentile of the posterior (upper end of 90% interval). |
| `lfsr` | `ndarray (n,)` | Local false sign rate. Values in (0, 1). |
| `flags` | `ndarray of bool (n,)` | `True` where `lfsr < 0.05`. |

### Methods

#### `Fit.diagnostics() → Report`

Returns a `Report` with five `Check` objects. See [HOW_TO_JUDGE.md](HOW_TO_JUDGE.md).

| Check name | Verdict | Condition |
|---|---|---|
| `n_minimum` | warn | n < 5,000 (pre-registered power-study minimum for 80% flag power) |
| `s_constant` | warn | all s values identical (CV < 0.001) |
| `pi0_high` | warn | pi0 > 0.98 |
| `ll_normal_gap` | warn | ash loglik exceeds normal loglik by > 10 |
| `lfsr_calibration` | always warn | known 5.4-point calibration miss in the 0.2–0.5 bin |

#### `Fit.null_test(B=200, seed=None) → Report`

Sign-flip test using the sum of posterior means for flagged units as the test statistic. Returns a `Report` with one `Check` named `sign_flip_null`.

| Verdict | Condition |
|---|---|
| `pass` | p < 0.05 — directional signal in flagged units |
| `warn` | 0.05 ≤ p < 0.20 — borderline |
| `fail` | p ≥ 0.20 or no flags |

---

## `Check`

Frozen dataclass: `Check(name, verdict, value, threshold, reason)`.

| Field | Type | Description |
|---|---|---|
| `name` | `str` | Check identifier. |
| `verdict` | `'pass'` \| `'warn'` \| `'fail'` | Result. |
| `value` | `float` \| `str` \| `None` | Measured value. |
| `threshold` | `float` \| `str` \| `None` | Reference threshold. |
| `reason` | `str` | Human-readable explanation. |

---

## `Report`

Dataclass: `Report(checks: list[Check])`.

| Property/method | Description |
|---|---|
| `.verdict` | Worst verdict across all checks (`'fail'` > `'warn'` > `'pass'`). |
| `.to_dict()` | Serialisable dict for downstream use. |
| `str(report)` | Multi-line human-readable summary. |
