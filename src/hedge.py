"""
Hedging quantities and Föllmer-Schweizer decomposition for XVA.

Given the BSDE solution (Y, Z) from :mod:`bsde_solver`, this module computes:

* The locally risk-minimising stock holding ``xi`` (delta hedge).
* The repo / money-market holding ``psi`` that enforces the self-financing
  constraint ``xi * S + psi * B1 = 0``.
* The treasury (Bf-bond) holding ``psi_f``.
* The Föllmer-Schweizer (FS) decomposition of the contingent claim.
* The cost process ``C_t = Y_t - Y_0 - ∫_0^t xi dX``.

Notation
--------
B1  : money-market account (repo account)
Bf  : risk-free funding bond (e.g. OIS)
S   : underlying asset price
W   : Brownian motion
xi  : number of shares of S held
psi : units of B1 (repo)
psi_f : units of Bf (treasury / risk-free bond)
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Hedge ratios
# ---------------------------------------------------------------------------

def compute_hedge_ratio_1d(
    Z_paths: np.ndarray,
    Bf_paths: np.ndarray,
    S_paths: np.ndarray,
    sigma: float,
    dt: float,
) -> np.ndarray:
    """Locally risk-minimising hedge ratio for a single underlying.

    From the BSDE martingale representation  dY_t = Z_t dW_t + …,
    matching to the hedged portfolio increment gives

        xi_t = Z_t * Bf_t / (S_t * sigma)

    Parameters
    ----------
    Z_paths:
        Diffusion process from the BSDE solver,
        shape ``(N_paths, N_steps)``.
    Bf_paths:
        Risk-free bond (numeraire) paths,
        shape ``(N_paths, N_steps+1)`` or ``(N_paths, N_steps)``.
        If ``N_steps+1`` columns are provided, only the first ``N_steps``
        columns are used.
    S_paths:
        Underlying price paths, same convention as ``Bf_paths``.
    sigma:
        Scalar constant volatility of the underlying.
    dt:
        Time-step size (unused in the ratio formula; kept for API consistency).

    Returns
    -------
    np.ndarray
        Hedge ratio paths, shape ``(N_paths, N_steps)``.
    """
    N_paths, N_steps = Z_paths.shape
    Bf = Bf_paths[:, :N_steps]
    S = S_paths[:, :N_steps]
    return Z_paths * Bf / (S * sigma)


def compute_hedge_ratio_nd(
    Z_matrix: np.ndarray,
    Bf_paths: np.ndarray,
    S_matrix: np.ndarray,
    sigma_vec: np.ndarray,
) -> np.ndarray:
    """Locally risk-minimising hedge ratio for *d* underlyings.

    For each asset *i*:
        xi_t^i = Z_t^i * Bf_t / (S_t^i * sigma_i)

    Parameters
    ----------
    Z_matrix:
        Diffusion coefficients, shape ``(N_paths, N_steps, d)``.
    Bf_paths:
        Risk-free bond paths, shape ``(N_paths, N_steps+1)`` or
        ``(N_paths, N_steps)``.
    S_matrix:
        Asset price paths, shape ``(N_paths, N_steps+1, d)`` or
        ``(N_paths, N_steps, d)``.
    sigma_vec:
        Volatility of each asset, shape ``(d,)``.

    Returns
    -------
    np.ndarray
        Hedge ratios, shape ``(N_paths, N_steps, d)``.
    """
    N_paths, N_steps, d = Z_matrix.shape
    Bf = Bf_paths[:, :N_steps, np.newaxis]          # (N_paths, N_steps, 1)
    S = S_matrix[:, :N_steps, :]                    # (N_paths, N_steps, d)
    sigma = sigma_vec[np.newaxis, np.newaxis, :]    # (1, 1, d)
    return Z_matrix * Bf / (S * sigma)


# ---------------------------------------------------------------------------
# Repo and treasury positions
# ---------------------------------------------------------------------------

def compute_repo_holding(
    xi_paths: np.ndarray,
    S_paths: np.ndarray,
    B1_paths: np.ndarray,
) -> np.ndarray:
    """Repo (money-market) position that zeroes the self-financing constraint.

    The instantaneous self-financing constraint

        xi_t * S_t + psi_t * B1_t = 0

    gives  ``psi_t = -xi_t * S_t / B1_t``.

    Parameters
    ----------
    xi_paths:
        Hedge ratios, shape ``(N_paths, N_steps)`` or
        ``(N_paths, N_steps, d)``.
    S_paths:
        Underlying prices, shape ``(N_paths, N_steps+1)`` or matching.
    B1_paths:
        Money-market account, same convention as ``S_paths``.

    Returns
    -------
    np.ndarray
        Repo holdings, same shape as ``xi_paths``.
    """
    N_steps = xi_paths.shape[1]
    if xi_paths.ndim == 2:
        S  = S_paths[:, :N_steps]
        B1 = B1_paths[:, :N_steps]
    else:
        # nd case: xi shape (N_paths, N_steps, d)
        S = S_paths[:, :N_steps, :]
        # Trim time axis; add trailing dim for broadcasting only when 2-D input
        B1_trimmed = B1_paths[:, :N_steps]
        B1 = B1_trimmed[..., np.newaxis] if B1_trimmed.ndim == 2 else B1_trimmed
    return -xi_paths * S / B1


def compute_treasury_position(
    Y_paths: np.ndarray,
    L_cumulative: np.ndarray,
) -> np.ndarray:
    """Position in the risk-free bond (treasury / Bf bond).

    In the FS decomposition the Bf-bond holding absorbs the residual value:

        psi_f_t = Y_t + L_cumulative_t

    where ``L_cumulative`` is the cumulative discounted loss process.

    Parameters
    ----------
    Y_paths:
        Value process from the BSDE, shape ``(N_paths, N_steps+1)``.
    L_cumulative:
        Cumulative discounted loss, shape ``(N_paths, N_steps+1)``.

    Returns
    -------
    np.ndarray
        Treasury holdings, shape ``(N_paths, N_steps+1)``.
    """
    return Y_paths + L_cumulative


# ---------------------------------------------------------------------------
# Constraint check
# ---------------------------------------------------------------------------

def check_repo_constraint(
    xi_paths: np.ndarray,
    S_paths: np.ndarray,
    psi_paths: np.ndarray,
    B1_paths: np.ndarray,
    tol: float = 1e-6,
) -> dict[str, float | bool]:
    """Verify the self-financing repo constraint ``xi * S + psi * B1 ≈ 0``.

    Parameters
    ----------
    xi_paths:
        Hedge ratios, shape ``(N_paths, N_steps)``.
    S_paths:
        Underlying prices, shape ``(N_paths, N_steps+1)`` or
        ``(N_paths, N_steps)``.
    psi_paths:
        Repo holdings, shape ``(N_paths, N_steps)``.
    B1_paths:
        Money-market account, same convention as ``S_paths``.
    tol:
        Absolute tolerance for the "passes" flag.

    Returns
    -------
    dict
        ``'max_error'``, ``'mean_error'``, ``'passes'`` (bool).
    """
    N_steps = xi_paths.shape[1]
    S = S_paths[:, :N_steps]
    B1 = B1_paths[:, :N_steps]
    residual = np.abs(xi_paths * S + psi_paths * B1)
    max_err = float(residual.max())
    mean_err = float(residual.mean())
    return {"max_error": max_err, "mean_error": mean_err, "passes": max_err < tol}


# ---------------------------------------------------------------------------
# Föllmer-Schweizer decomposition
# ---------------------------------------------------------------------------

def compute_fs_decomposition(
    Y_paths: np.ndarray,
    xi_paths: np.ndarray,
    S_paths: np.ndarray,
    B1_paths: np.ndarray,
    Bf_paths: np.ndarray,
    dW: np.ndarray,
    dt: float,
    tau_idx: np.ndarray,
    L_terminal: np.ndarray,
) -> dict[str, np.ndarray | float]:
    """Föllmer-Schweizer decomposition of the contingent claim.

    The claim ``-L_terminal`` is decomposed as:

        -L_terminal = Y_0 + ∫_0^T xi_t dX_t + H_L

    where the traded gain is computed against the stopped discounted
    price  ``X_t = (B1_t / Bf_t) * d(S_t / B1_t)`` and the residual
    ``H_L`` is the orthogonal component (intrinsic risk).

    Parameters
    ----------
    Y_paths:
        BSDE value process, shape ``(N_paths, N_steps+1)``.
    xi_paths:
        Hedge ratios, shape ``(N_paths, N_steps)``.
    S_paths:
        Underlying prices, shape ``(N_paths, N_steps+1)``.
    B1_paths:
        Money-market account, shape ``(N_paths, N_steps+1)``.
    Bf_paths:
        Risk-free bond, shape ``(N_paths, N_steps+1)``.
    dW:
        Brownian increments, shape ``(N_paths, N_steps)``.
    dt:
        Time-step size.
    tau_idx:
        Default time indices, shape ``(N_paths,)``.
    L_terminal:
        Terminal loss/claim, shape ``(N_paths,)``.

    Returns
    -------
    dict
        ``'Y0'``               : scalar time-0 mean value.
        ``'hedge_integral'``   : path-wise cumulative hedge gain,
                                 shape ``(N_paths,)``.
        ``'residual_H'``       : path-wise FS residual ``H_L``,
                                 shape ``(N_paths,)``.
        ``'reconstruction_error'`` : ``|(-L) - Y0 - hedge - H|`` summary dict.
    """
    N_paths, N_steps = dW.shape

    # Discounted stock increments: d(S/B1)_t = S_{t+1}/B1_{t+1} - S_t/B1_t
    disc_S = S_paths / B1_paths                                  # (N_paths, N_steps+1)
    delta_disc_S = disc_S[:, 1:] - disc_S[:, :-1]               # (N_paths, N_steps)

    # dX_t = (B1_t / Bf_t) * d(S_t / B1_t)
    scale = B1_paths[:, :N_steps] / Bf_paths[:, :N_steps]       # (N_paths, N_steps)
    dX = scale * delta_disc_S                                     # (N_paths, N_steps)

    # Stopped at default: zero out increments at and after tau
    t_grid = np.arange(N_steps)
    alive_steps = tau_idx[:, None] > t_grid[None, :]             # (N_paths, N_steps)
    dX_stopped = np.where(alive_steps, dX, 0.0)

    # Cumulative hedge integral: sum_t xi_t * dX_t
    hedge_integrand = xi_paths * dX_stopped                      # (N_paths, N_steps)
    hedge_integral = hedge_integrand.sum(axis=1)                 # (N_paths,)

    Y0 = float(Y_paths[:, 0].mean())

    # FS residual: H_L = -L_terminal - Y0 - hedge_integral
    residual_H = -L_terminal - Y0 - hedge_integral               # (N_paths,)

    reconstruction_error = compute_reconstruction_error_fs(
        L_terminal, Y0, hedge_integral, residual_H
    )

    return {
        "Y0": Y0,
        "hedge_integral": hedge_integral,
        "residual_H": residual_H,
        "reconstruction_error": reconstruction_error,
    }


def compute_reconstruction_error_fs(
    L_terminal: np.ndarray,
    Y0: float,
    hedge_integral: np.ndarray,
    residual_H: np.ndarray,
) -> dict[str, float]:
    """Numerical reconstruction accuracy of the FS decomposition.

    Checks: ``|(-L_terminal) - (Y0 + hedge_integral + residual_H)|``.

    Returns
    -------
    dict
        ``'max_error'``, ``'mean_error'``.
    """
    err = np.abs(-L_terminal - (Y0 + hedge_integral + residual_H))
    return {"max_error": float(err.max()), "mean_error": float(err.mean())}


# ---------------------------------------------------------------------------
# Cost process
# ---------------------------------------------------------------------------

def compute_cost_process(
    Y_paths: np.ndarray,
    xi_paths: np.ndarray,
    S_paths: np.ndarray,
    B1_paths: np.ndarray,
    Bf_paths: np.ndarray,
    dW: np.ndarray,
    dt: float,
    tau_idx: np.ndarray,
    L_increments: np.ndarray,
) -> np.ndarray:
    """Compute the cost process of the locally risk-minimising strategy.

    The cost process is

        C_t = Y_t - Y_0 - ∫_0^t xi_s dX_s - ∑_{s≤t} L_s

    where ``dX_s = (B1_s / Bf_s) * d(S_s / B1_s)`` is the discounted
    risky-asset gain and ``L_increments`` captures discrete loss cash-flows
    (e.g. default payments).

    A perfectly hedged strategy has ``C_t ≈ 0`` for all *t*.

    Parameters
    ----------
    Y_paths:
        BSDE value process, shape ``(N_paths, N_steps+1)``.
    xi_paths:
        Hedge ratios, shape ``(N_paths, N_steps)``.
    S_paths:
        Underlying prices, shape ``(N_paths, N_steps+1)``.
    B1_paths:
        Money-market account, shape ``(N_paths, N_steps+1)``.
    Bf_paths:
        Risk-free bond, shape ``(N_paths, N_steps+1)``.
    dW:
        Brownian increments, shape ``(N_paths, N_steps)``.
    dt:
        Time-step size.
    tau_idx:
        Default time indices, shape ``(N_paths,)``.
    L_increments:
        Discrete loss increments, shape ``(N_paths, N_steps+1)`` or
        ``(N_paths, N_steps)``.  Pass a zero array if not applicable.

    Returns
    -------
    np.ndarray
        Cost process, shape ``(N_paths, N_steps+1)``.
    """
    N_paths, N_steps_plus1 = Y_paths.shape
    N_steps = N_steps_plus1 - 1

    # Discounted stock increments
    disc_S = S_paths / B1_paths                                  # (N_paths, N_steps+1)
    delta_disc_S = disc_S[:, 1:] - disc_S[:, :-1]               # (N_paths, N_steps)
    scale = B1_paths[:, :N_steps] / Bf_paths[:, :N_steps]
    dX = scale * delta_disc_S                                     # (N_paths, N_steps)

    # Stop increments at default
    t_grid = np.arange(N_steps)
    alive_steps = tau_idx[:, None] > t_grid[None, :]
    dX_stopped = np.where(alive_steps, dX, 0.0)

    # Hedge gains increments
    hedge_inc = xi_paths * dX_stopped                            # (N_paths, N_steps)

    # Loss increments (pad to N_steps columns if needed)
    if L_increments.shape[1] == N_steps + 1:
        L_inc = L_increments[:, 1:]                             # drop t=0 column
    else:
        L_inc = L_increments                                    # already N_steps cols

    Y0 = Y_paths[:, 0:1]                                        # (N_paths, 1)

    # Build cost process cumulatively
    cost = np.zeros((N_paths, N_steps + 1))
    cum_hedge = np.cumsum(hedge_inc, axis=1)                     # (N_paths, N_steps)
    cum_loss = np.cumsum(L_inc, axis=1)                          # (N_paths, N_steps)

    cost[:, 0] = 0.0
    cost[:, 1:] = Y_paths[:, 1:] - Y0 - cum_hedge - cum_loss

    return cost
