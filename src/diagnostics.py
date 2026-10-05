"""
Diagnostic tests for the local risk-minimisation BSDE solution.

Three classes of checks are implemented:

1. **Cost-process martingale test** – the cost process
   ``C_t = Y_t − Y_0 − ∫xi dX`` should have near-zero conditional increments.
2. **Orthogonality test** – the cost-process increments should be uncorrelated
   with the traded-gain increments (Föllmer-Schweizer optimality condition).
3. **Y-martingale diagnostics** – the BSDE value process Y should be
   approximately a Q-martingale on pre-default states.
4. **Reconstruction accuracy** – the FS identity
   ``-L ≈ Y_0 + hedge + H`` is verified numerically.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _alive_mask(tau_idx: np.ndarray, N_steps: int) -> np.ndarray:
    """Boolean alive mask, shape ``(N_paths, N_steps+1)``."""
    t_grid = np.arange(N_steps + 1)
    return tau_idx[:, None] > t_grid[None, :]


def _t_test_mean(samples: np.ndarray) -> tuple[float, float]:
    """Two-sided t-test for zero mean.  Returns (mean, p-value)."""
    n = len(samples)
    if n < 2:
        return float(np.mean(samples)), 1.0
    m = float(np.mean(samples))
    s = float(np.std(samples, ddof=1))
    if s == 0.0:
        return m, 0.0 if m != 0.0 else 1.0
    t_stat = m / (s / np.sqrt(n))
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=n - 1))
    return m, p_val


# ---------------------------------------------------------------------------
# 1. Cost-process martingale test
# ---------------------------------------------------------------------------

def test_cost_process_martingale(
    cost_process: np.ndarray,
    tau_idx: np.ndarray,
    N_steps: int,
    N_paths: int,
    n_lags: int = 5,
) -> dict[str, object]:
    """Test that the cost-process increments have near-zero conditional mean.

    For a valid local risk-minimising strategy the cost process is a
    martingale, so  E[C_{t+1} − C_t | F_t] = 0.

    Two checks are performed:
    * **Unconditional mean test** – per time step, test that the sample mean
      of increments on alive paths is zero (one-sample t-test).
    * **Conditional mean test** – regress increments on the cost level at *t*
      (and up to ``n_lags`` lagged values) to detect predictability.

    Parameters
    ----------
    cost_process:
        Cost process paths, shape ``(N_paths, N_steps+1)``.
    tau_idx:
        Default time indices, shape ``(N_paths,)``.
    N_steps:
        Number of time steps.
    N_paths:
        Number of Monte Carlo paths.
    n_lags:
        Number of lagged cost values to include as regressors.

    Returns
    -------
    dict
        ``'increment_means'``  : mean increment per time step, shape ``(N_steps,)``.
        ``'increment_pvalues'``: per-step t-test p-values, shape ``(N_steps,)``.
        ``'overall_mean'``     : mean increment over all alive (n, t) pairs.
        ``'p_value_approx'``   : approximate pooled p-value (min of per-step).
        ``'regression_R2'``    : R² of increment ~ lagged-cost regression.
    """
    alive = _alive_mask(tau_idx, N_steps)          # (N_paths, N_steps+1)

    increments = cost_process[:, 1:] - cost_process[:, :-1]  # (N_paths, N_steps)

    inc_means = np.zeros(N_steps)
    inc_pvals = np.ones(N_steps)

    for t in range(N_steps):
        # Alive at t (increment from t to t+1 belongs to alive paths at t)
        mask = alive[:, t]
        inc_t = increments[mask, t]
        if len(inc_t) >= 2:
            inc_means[t], inc_pvals[t] = _t_test_mean(inc_t)

    # Overall statistics across all alive increments
    alive_step_mask = alive[:, :N_steps]           # (N_paths, N_steps)
    all_incs = increments[alive_step_mask]
    overall_mean = float(all_incs.mean()) if len(all_incs) > 0 else 0.0
    _, p_pooled = _t_test_mean(all_incs)

    # Regression of increments on lagged cost values
    regression_R2 = _regress_increments_on_lags(
        cost_process, increments, alive, N_steps, n_lags
    )

    return {
        "increment_means": inc_means,
        "increment_pvalues": inc_pvals,
        "overall_mean": overall_mean,
        "p_value_approx": float(p_pooled),
        "regression_R2": regression_R2,
    }


def _regress_increments_on_lags(
    cost_process: np.ndarray,
    increments: np.ndarray,
    alive: np.ndarray,
    N_steps: int,
    n_lags: int,
) -> float:
    """Regress cost increments on lagged cost levels; return R²."""
    X_rows, y_rows = [], []
    for t in range(n_lags, N_steps):
        mask = alive[:, t]
        if mask.sum() < 2:
            continue
        lag_block = np.column_stack(
            [cost_process[mask, t - lag] for lag in range(n_lags + 1)]
        )
        # Add intercept
        lag_block = np.column_stack([np.ones(lag_block.shape[0]), lag_block])
        X_rows.append(lag_block)
        y_rows.append(increments[mask, t])

    if not X_rows:
        return float("nan")

    X = np.vstack(X_rows)
    y = np.concatenate(y_rows)
    coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    y_hat = X @ coeffs
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


# ---------------------------------------------------------------------------
# 2. Orthogonality test
# ---------------------------------------------------------------------------

def test_orthogonality(
    cost_increments: np.ndarray,
    traded_gain_increments: np.ndarray,
    tau_idx: np.ndarray,
) -> dict[str, float]:
    """Test the Föllmer-Schweizer orthogonality condition.

    In the optimal FS decomposition the residual cost-process increments
    should be uncorrelated with the increments of the traded gain process
    ``G_t = ∫xi dX``.

    Parameters
    ----------
    cost_increments:
        ``C_{t+1} − C_t`` for each (path, step),
        shape ``(N_paths, N_steps)``.
    traded_gain_increments:
        ``G_{t+1} − G_t`` for each (path, step),
        same shape.
    tau_idx:
        Default time indices, shape ``(N_paths,)``.

    Returns
    -------
    dict
        ``'covariation'``   : empirical covariation (mean of products).
        ``'correlation'``   : Pearson correlation coefficient.
        ``'p_value_approx'``: two-sided p-value from Pearson r test.
    """
    N_paths, N_steps = cost_increments.shape
    t_grid = np.arange(N_steps)
    alive_steps = tau_idx[:, None] > t_grid[None, :]    # (N_paths, N_steps)

    dc = cost_increments[alive_steps]
    dg = traded_gain_increments[alive_steps]

    covariation = float(np.mean(dc * dg))

    if len(dc) >= 2 and dc.std() > 0 and dg.std() > 0:
        corr, p_val = stats.pearsonr(dc, dg)
    else:
        corr, p_val = 0.0, 1.0

    return {
        "covariation": covariation,
        "correlation": float(corr),
        "p_value_approx": float(p_val),
    }


# ---------------------------------------------------------------------------
# 3. Y-martingale diagnostics
# ---------------------------------------------------------------------------

def compute_martingale_diagnostics(
    Y_paths: np.ndarray,
    tau_idx: np.ndarray,
    dt: float,
    times: np.ndarray,
) -> dict[str, object]:
    """Check that Y is approximately a Q-martingale on pre-default states.

    For each time step *t*, regress ``Y_{t+1}`` on ``Y_t`` using alive paths
    and report the deviation from the identity regression (slope 1, intercept 0).

    Also reports per-step mean of ``Y_{t+1} − Y_t`` as a crude martingale check.

    Parameters
    ----------
    Y_paths:
        BSDE value process, shape ``(N_paths, N_steps+1)``.
    tau_idx:
        Default time indices, shape ``(N_paths,)``.
    dt:
        Time-step size.
    times:
        Time grid, shape ``(N_steps+1,)``.

    Returns
    -------
    dict
        ``'increment_means'``: mean ``Y_{t+1} − Y_t`` per step,
                               shape ``(N_steps,)``.
        ``'regression_slope'``: slope of Y_{t+1} ~ Y_t per step,
                                shape ``(N_steps,)``.
        ``'regression_intercept'``: per-step intercept,
                                    shape ``(N_steps,)``.
        ``'overall_increment_mean'``: grand-mean increment.
        ``'p_value_approx'``: pooled p-value for zero-mean increments.
    """
    N_paths, N_steps_plus1 = Y_paths.shape
    N_steps = N_steps_plus1 - 1
    alive = _alive_mask(tau_idx, N_steps)

    inc_means = np.zeros(N_steps)
    slopes = np.full(N_steps, np.nan)
    intercepts = np.full(N_steps, np.nan)
    all_incs = []

    for t in range(N_steps):
        mask = alive[:, t]
        if mask.sum() < 3:
            continue
        Y_t = Y_paths[mask, t]
        Y_t1 = Y_paths[mask, t + 1]
        delta = Y_t1 - Y_t
        inc_means[t] = delta.mean()
        all_incs.append(delta)

        # Simple OLS: Y_{t+1} = a + b * Y_t
        A = np.column_stack([np.ones_like(Y_t), Y_t])
        coeffs, _, _, _ = np.linalg.lstsq(A, Y_t1, rcond=None)
        intercepts[t] = coeffs[0]
        slopes[t] = coeffs[1]

    all_incs_flat = np.concatenate(all_incs) if all_incs else np.array([0.0])
    overall_mean = float(all_incs_flat.mean())
    _, p_val = _t_test_mean(all_incs_flat)

    return {
        "increment_means": inc_means,
        "regression_slope": slopes,
        "regression_intercept": intercepts,
        "overall_increment_mean": overall_mean,
        "p_value_approx": float(p_val),
    }


# ---------------------------------------------------------------------------
# 4. Reconstruction error
# ---------------------------------------------------------------------------

def compute_reconstruction_error(
    L_terminal: np.ndarray,
    Y0: float,
    hedge_integral: np.ndarray,
    residual_H: np.ndarray,
) -> dict[str, float]:
    """Numerical accuracy of the FS reconstruction.

    Checks the path-wise identity

        (−L_terminal)  ≈  Y0  +  hedge_integral  +  residual_H

    which should hold exactly by definition; any non-zero error signals a
    numerical bug in the computation pipeline.

    Parameters
    ----------
    L_terminal:
        Terminal loss (claim), shape ``(N_paths,)``.
    Y0:
        Scalar time-0 BSDE value.
    hedge_integral:
        Cumulative hedge gain up to maturity, shape ``(N_paths,)``.
    residual_H:
        FS residual (intrinsic risk), shape ``(N_paths,)``.

    Returns
    -------
    dict
        ``'mean_error'``, ``'max_error'``, ``'std_error'``.
    """
    err = np.abs(-L_terminal - (Y0 + hedge_integral + residual_H))
    return {
        "mean_error": float(err.mean()),
        "max_error": float(err.max()),
        "std_error": float(err.std()),
    }


# ---------------------------------------------------------------------------
# 5. Combined report
# ---------------------------------------------------------------------------

def run_all_diagnostics(
    cost_process: np.ndarray,
    traded_gain_process: np.ndarray,
    Y_paths: np.ndarray,
    L_terminal: np.ndarray,
    Y0: float,
    hedge_integral: np.ndarray,
    residual_H: np.ndarray,
    tau_idx: np.ndarray,
    dt: float,
    times: np.ndarray,
) -> dict[str, dict]:
    """Run all diagnostics and return a combined report.

    Parameters
    ----------
    cost_process:
        Cost process, shape ``(N_paths, N_steps+1)``.
    traded_gain_process:
        Cumulative hedge gain, shape ``(N_paths, N_steps+1)``.
    Y_paths:
        BSDE value process, shape ``(N_paths, N_steps+1)``.
    L_terminal:
        Terminal loss/claim, shape ``(N_paths,)``.
    Y0:
        Scalar time-0 BSDE value.
    hedge_integral:
        Cumulative hedge gain at maturity, shape ``(N_paths,)``.
    residual_H:
        FS residual, shape ``(N_paths,)``.
    tau_idx:
        Default time indices, shape ``(N_paths,)``.
    dt:
        Time-step size.
    times:
        Time grid, shape ``(N_steps+1,)``.

    Returns
    -------
    dict
        Keys: ``'martingale_test'``, ``'orthogonality_test'``,
        ``'y_martingale'``, ``'reconstruction'``.
    """
    N_paths, N_steps_plus1 = cost_process.shape
    N_steps = N_steps_plus1 - 1

    # Cost increments and traded-gain increments (aligned)
    cost_increments = cost_process[:, 1:] - cost_process[:, :-1]     # (N_paths, N_steps)
    gain_increments = traded_gain_process[:, 1:] - traded_gain_process[:, :-1]

    martingale_result = test_cost_process_martingale(
        cost_process, tau_idx, N_steps, N_paths
    )
    orthogonality_result = test_orthogonality(
        cost_increments, gain_increments, tau_idx
    )
    y_martingale_result = compute_martingale_diagnostics(
        Y_paths, tau_idx, dt, times
    )
    reconstruction_result = compute_reconstruction_error(
        L_terminal, Y0, hedge_integral, residual_H
    )

    return {
        "martingale_test": martingale_result,
        "orthogonality_test": orthogonality_result,
        "y_martingale": y_martingale_result,
        "reconstruction": reconstruction_result,
    }
