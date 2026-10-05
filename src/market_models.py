"""
Market model simulation utilities for XVA via local risk-minimization.

Provides GBM path simulation (single- and multi-asset), market price of risk
computation, and stochastic intensity models for default risk.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Single-asset GBM
# ---------------------------------------------------------------------------

def simulate_gbm(
    S0: float,
    mu: float,
    sigma: float,
    r1: float,
    rf: float,
    r: float,
    T: float,
    N_steps: int,
    N_paths: int,
    seed: int | None = None,
) -> dict:
    """Simulate a single-asset GBM under the physical measure P.

    The asset follows the Euler-Maruyama discretisation
    ``dS = S * (mu * dt + sigma * sqrt(dt) * Z)``
    where ``Z ~ N(0,1)``.  Bond accounts are deterministic because rates are
    assumed constant.

    Parameters
    ----------
    S0 : float
        Initial asset price.
    mu : float
        Physical-measure drift.
    sigma : float
        Volatility.
    r1 : float
        Short rate of the risky funding account (bank's borrowing rate).
    rf : float
        Default-free funding rate (used for the funding account ``Bf``).
    r : float
        Risk-free rate used for discounting (``Br``).
    T : float
        Time horizon.
    N_steps : int
        Number of time steps.
    N_paths : int
        Number of Monte Carlo paths.
    seed : int | None, optional
        RNG seed for reproducibility.

    Returns
    -------
    dict
        Keys:

        * ``'S'``    – asset paths, shape ``(N_paths, N_steps+1)``.
        * ``'dt'``   – time-step size.
        * ``'times'`` – time grid, shape ``(N_steps+1,)``.
        * ``'B1'``   – risky funding account ``exp(r1 * t)``,
          shape ``(N_steps+1,)`` (deterministic).
        * ``'Bf'``   – default-free funding account ``exp(rf * t)``,
          shape ``(N_steps+1,)``.
        * ``'Br'``   – risk-free discount factor account ``exp(r * t)``,
          shape ``(N_steps+1,)``.
        * ``'dW'``   – Brownian increments, shape ``(N_paths, N_steps)``.
        * ``'W'``    – Brownian motion paths, shape ``(N_paths, N_steps+1)``.
    """
    rng = np.random.default_rng(seed)
    dt = T / N_steps
    times = np.linspace(0.0, T, N_steps + 1)

    # Brownian increments under P
    Z = rng.standard_normal((N_paths, N_steps))
    dW = np.sqrt(dt) * Z  # (N_paths, N_steps)

    # Cumulative Brownian motion W_0 = 0
    W = np.zeros((N_paths, N_steps + 1))
    W[:, 1:] = np.cumsum(dW, axis=1)

    # Asset paths via Euler-Maruyama
    S = np.empty((N_paths, N_steps + 1))
    S[:, 0] = S0
    for i in range(N_steps):
        S[:, i + 1] = S[:, i] * (1.0 + mu * dt + sigma * dW[:, i])

    # Deterministic bond accounts
    B1 = np.exp(r1 * times)
    Bf = np.exp(rf * times)
    Br = np.exp(r * times)

    return {
        "S": S,
        "dt": dt,
        "times": times,
        "B1": B1,
        "Bf": Bf,
        "Br": Br,
        "dW": dW,
        "W": W,
    }


# ---------------------------------------------------------------------------
# Multi-asset GBM
# ---------------------------------------------------------------------------

def simulate_multi_asset_gbm(
    S0_vec: np.ndarray,
    mu_vec: np.ndarray,
    sigma_vec: np.ndarray,
    corr_mat: np.ndarray,
    r1_vec: np.ndarray,
    rf: float,
    r: float,
    T: float,
    N_steps: int,
    N_paths: int,
    seed: int | None = None,
) -> dict:
    """Simulate correlated multi-asset GBM under the physical measure P.

    Correlated Brownian increments are obtained via the Cholesky decomposition
    of *corr_mat*: independent standard normals are left-multiplied by the
    lower Cholesky factor ``L`` so that
    ``Cov(dW_i, dW_j) = corr_mat[i, j] * dt``.

    Each asset follows
    ``dS_k = S_k * (mu_k * dt + sigma_k * dW_k)``
    with the correlated Brownian increment ``dW_k``.

    Parameters
    ----------
    S0_vec : np.ndarray
        Initial asset prices, shape ``(d,)``.
    mu_vec : np.ndarray
        Physical-measure drifts, shape ``(d,)``.
    sigma_vec : np.ndarray
        Volatilities, shape ``(d,)``.
    corr_mat : np.ndarray
        Instantaneous correlation matrix, shape ``(d, d)``.
    r1_vec : np.ndarray
        Per-asset risky funding rates, shape ``(d,)``.
    rf : float
        Default-free funding rate.
    r : float
        Risk-free rate.
    T : float
        Time horizon.
    N_steps : int
        Number of time steps.
    N_paths : int
        Number of Monte Carlo paths.
    seed : int | None, optional
        RNG seed for reproducibility.

    Returns
    -------
    dict
        Keys:

        * ``'S'``    – asset paths, shape ``(N_paths, N_steps+1, d)``.
        * ``'dW'``   – correlated Brownian increments,
          shape ``(N_paths, N_steps, d)``.
        * ``'W'``    – cumulative Brownian motion,
          shape ``(N_paths, N_steps+1, d)``.
        * ``'dt'``   – time-step size.
        * ``'times'`` – time grid, shape ``(N_steps+1,)``.
        * ``'B1'``   – per-asset risky funding accounts,
          shape ``(d, N_steps+1)``.
        * ``'Bf'``   – default-free funding account, shape ``(N_steps+1,)``.
        * ``'Br'``   – risk-free discount account, shape ``(N_steps+1,)``.
    """
    S0_vec = np.asarray(S0_vec, dtype=float)
    mu_vec = np.asarray(mu_vec, dtype=float)
    sigma_vec = np.asarray(sigma_vec, dtype=float)
    corr_mat = np.asarray(corr_mat, dtype=float)
    r1_vec = np.asarray(r1_vec, dtype=float)

    d = len(S0_vec)
    rng = np.random.default_rng(seed)
    dt = T / N_steps
    times = np.linspace(0.0, T, N_steps + 1)

    # Cholesky decomposition: corr_mat = L @ L.T
    L = np.linalg.cholesky(corr_mat)  # (d, d) lower triangular

    # Independent standard normals then correlated via L
    Z = rng.standard_normal((N_paths, N_steps, d))          # (N_paths, N_steps, d)
    dW = np.sqrt(dt) * (Z @ L.T)                            # (N_paths, N_steps, d)

    # Cumulative Brownian motion
    W = np.zeros((N_paths, N_steps + 1, d))
    W[:, 1:, :] = np.cumsum(dW, axis=1)

    # Asset paths via Euler-Maruyama
    S = np.empty((N_paths, N_steps + 1, d))
    S[:, 0, :] = S0_vec
    for i in range(N_steps):
        S[:, i + 1, :] = S[:, i, :] * (1.0 + mu_vec * dt + sigma_vec * dW[:, i, :])

    # Deterministic bond accounts
    B1 = np.exp(np.outer(r1_vec, times))  # (d, N_steps+1)
    Bf = np.exp(rf * times)               # (N_steps+1,)
    Br = np.exp(r * times)                # (N_steps+1,)

    return {
        "S": S,
        "dW": dW,
        "W": W,
        "dt": dt,
        "times": times,
        "B1": B1,
        "Bf": Bf,
        "Br": Br,
    }


# ---------------------------------------------------------------------------
# Market price of risk
# ---------------------------------------------------------------------------

def compute_market_price_of_risk(
    mu: float | np.ndarray,
    r1: float | np.ndarray,
    sigma: float | np.ndarray,
) -> float | np.ndarray:
    """Compute the market price of risk (Sharpe ratio) theta = (mu - r1) / sigma.

    Under the Girsanov transformation the physical Brownian motion
    ``dW^P = dW^Q + theta * dt``, so *theta* captures the excess return per
    unit of volatility.

    Parameters
    ----------
    mu : float | np.ndarray
        Physical-measure drift(s).
    r1 : float | np.ndarray
        Risky short rate(s).
    sigma : float | np.ndarray
        Volatility / volatilities.

    Returns
    -------
    float | np.ndarray
        Market price(s) of risk.
    """
    return (np.asarray(mu) - np.asarray(r1)) / np.asarray(sigma)


# ---------------------------------------------------------------------------
# Intensity models
# ---------------------------------------------------------------------------

def simulate_intensity_constant(
    lam: float,
    T: float,
    N_steps: int,
    N_paths: int,
) -> np.ndarray:
    """Return a constant default intensity matrix.

    Parameters
    ----------
    lam : float
        Constant intensity value (hazard rate).
    T : float
        Time horizon (unused beyond implicit grid definition but kept for API
        consistency).
    N_steps : int
        Number of time steps.
    N_paths : int
        Number of Monte Carlo paths.

    Returns
    -------
    np.ndarray
        Constant intensity array of shape ``(N_paths, N_steps+1)`` with every
        entry equal to *lam*.
    """
    return lam * np.ones((N_paths, N_steps + 1))


def simulate_jacobi_intensity(
    lam0: float,
    kappa: float,
    theta_jac: float,
    vol_jac: float,
    lower: float,
    upper: float,
    T: float,
    N_steps: int,
    N_paths: int,
    seed: int | None = None,
) -> np.ndarray:
    """Simulate a bounded Jacobi / Wright-Fisher intensity via Euler-Maruyama.

    The SDE is
    ``d lambda = kappa * (theta_jac - lambda) * dt
               + vol_jac * sqrt((lambda - lower) * (upper - lambda)) * dW``

    Paths are kept inside ``[lower, upper]`` by a boundary-reflection scheme
    followed by a hard clip to guard against large steps.

    Parameters
    ----------
    lam0 : float
        Initial intensity value (must lie in ``[lower, upper]``).
    kappa : float
        Mean-reversion speed.
    theta_jac : float
        Long-run mean (must lie in ``(lower, upper)``).
    vol_jac : float
        Diffusion coefficient.
    lower : float
        Lower boundary for the intensity.
    upper : float
        Upper boundary for the intensity.
    T : float
        Time horizon.
    N_steps : int
        Number of time steps.
    N_paths : int
        Number of Monte Carlo paths.
    seed : int | None, optional
        RNG seed for reproducibility.

    Returns
    -------
    np.ndarray
        Intensity paths of shape ``(N_paths, N_steps+1)``.
    """
    rng = np.random.default_rng(seed)
    dt = T / N_steps
    sqrt_dt = np.sqrt(dt)

    lam = np.empty((N_paths, N_steps + 1))
    lam[:, 0] = np.clip(lam0, lower, upper)

    Z = rng.standard_normal((N_paths, N_steps))

    for i in range(N_steps):
        l = lam[:, i]
        # Diffusion coefficient: zero outside [lower, upper] by construction
        diff_coeff = vol_jac * np.sqrt(np.maximum((l - lower) * (upper - l), 0.0))
        l_new = l + kappa * (theta_jac - l) * dt + diff_coeff * sqrt_dt * Z[:, i]

        # Reflect at lower boundary
        below = l_new < lower
        l_new = np.where(below, 2.0 * lower - l_new, l_new)

        # Reflect at upper boundary
        above = l_new > upper
        l_new = np.where(above, 2.0 * upper - l_new, l_new)

        # Hard clip in case a second reflection is still needed
        lam[:, i + 1] = np.clip(l_new, lower, upper)

    return lam


def simulate_ou_intensity(
    lam0: float,
    kappa: float,
    theta_ou: float,
    vol_ou: float,
    lower: float,
    upper: float,
    T: float,
    N_steps: int,
    N_paths: int,
    seed: int | None = None,
) -> np.ndarray:
    """Simulate an Ornstein-Uhlenbeck intensity clipped to ``[lower, upper]``.

    The unconstrained SDE is
    ``d lambda = kappa * (theta_ou - lambda) * dt + vol_ou * dW``
    and the resulting path is projected (clipped) onto ``[lower, upper]`` at
    every step.

    Parameters
    ----------
    lam0 : float
        Initial intensity value.
    kappa : float
        Mean-reversion speed.
    theta_ou : float
        Long-run mean.
    vol_ou : float
        Diffusion coefficient.
    lower : float
        Lower clip boundary.
    upper : float
        Upper clip boundary.
    T : float
        Time horizon.
    N_steps : int
        Number of time steps.
    N_paths : int
        Number of Monte Carlo paths.
    seed : int | None, optional
        RNG seed for reproducibility.

    Returns
    -------
    np.ndarray
        Intensity paths of shape ``(N_paths, N_steps+1)``.
    """
    rng = np.random.default_rng(seed)
    dt = T / N_steps
    sqrt_dt = np.sqrt(dt)

    lam = np.empty((N_paths, N_steps + 1))
    lam[:, 0] = np.clip(lam0, lower, upper)

    Z = rng.standard_normal((N_paths, N_steps))

    for i in range(N_steps):
        l = lam[:, i]
        l_new = l + kappa * (theta_ou - l) * dt + vol_ou * sqrt_dt * Z[:, i]
        lam[:, i + 1] = np.clip(l_new, lower, upper)

    return lam
