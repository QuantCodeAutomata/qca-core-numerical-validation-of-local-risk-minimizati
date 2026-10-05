"""
Derivative contract valuation and cashflow construction for XVA.

Implements payoff functions, Black-Scholes pricing, closeout valuation,
collateral rules, and the full cashflow process ``A^{R,C}`` used in the
local risk-minimization framework for XVA.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.stats import norm

from .defaults import (
    pre_default_mask,
    survival_indicator_paths,
)


# ---------------------------------------------------------------------------
# Payoff functions
# ---------------------------------------------------------------------------

def european_call_payoff(S_T: np.ndarray, K: float) -> np.ndarray:
    """Compute the European call payoff ``max(S_T - K, 0)``.

    Parameters
    ----------
    S_T : np.ndarray
        Asset price(s) at maturity.
    K : float
        Strike price.

    Returns
    -------
    np.ndarray
        Non-negative payoff array with the same shape as *S_T*.
    """
    return np.maximum(np.asarray(S_T, dtype=float) - K, 0.0)


def european_put_payoff(S_T: np.ndarray, K: float) -> np.ndarray:
    """Compute the European put payoff ``max(K - S_T, 0)``.

    Parameters
    ----------
    S_T : np.ndarray
        Asset price(s) at maturity.
    K : float
        Strike price.

    Returns
    -------
    np.ndarray
        Non-negative payoff array with the same shape as *S_T*.
    """
    return np.maximum(K - np.asarray(S_T, dtype=float), 0.0)


def basket_call_payoff(
    S_T_matrix: np.ndarray,
    weights: np.ndarray,
    K: float,
) -> np.ndarray:
    """Compute a weighted basket call payoff ``max(sum_i w_i * S_T_i - K, 0)``.

    Parameters
    ----------
    S_T_matrix : np.ndarray
        Terminal asset prices, shape ``(N_paths, d)``.
    weights : np.ndarray
        Asset weights, shape ``(d,)``.  Need not sum to one.
    K : float
        Strike price.

    Returns
    -------
    np.ndarray
        Non-negative payoff array of shape ``(N_paths,)``.
    """
    S_T_matrix = np.asarray(S_T_matrix, dtype=float)
    weights = np.asarray(weights, dtype=float)
    basket = S_T_matrix @ weights  # (N_paths,)
    return np.maximum(basket - K, 0.0)


# ---------------------------------------------------------------------------
# Black-Scholes clean value
# ---------------------------------------------------------------------------

def compute_clean_value_bsm(
    S: np.ndarray,
    K: float,
    r: float,
    T_remaining: np.ndarray,
    sigma: float,
    option_type: str = "call",
) -> np.ndarray:
    """Compute the Black-Scholes price of a European option, vectorised.

    Handles the boundary case ``T_remaining = 0`` by returning the intrinsic
    (payoff) value directly, avoiding division by zero.

    Parameters
    ----------
    S : np.ndarray
        Current asset price(s).  Broadcast-compatible with *T_remaining*.
    K : float
        Strike price.
    r : float
        Constant risk-free rate used for discounting.
    T_remaining : np.ndarray
        Remaining time to maturity.  Broadcast-compatible with *S*.  Entries
        equal to zero are treated as expiry.
    sigma : float
        Constant volatility.
    option_type : str, optional
        ``'call'`` (default) or ``'put'``.

    Returns
    -------
    np.ndarray
        Option prices with shape determined by broadcasting *S* and
        *T_remaining*.

    Raises
    ------
    ValueError
        If *option_type* is not ``'call'`` or ``'put'``.
    """
    S = np.asarray(S, dtype=float)
    T_remaining = np.asarray(T_remaining, dtype=float)

    alive = T_remaining > 0.0
    sqrt_T = np.sqrt(np.where(alive, T_remaining, 1.0))  # avoid sqrt(0)

    log_ratio = np.where(alive, np.log(S / K), 0.0)
    d1 = np.where(
        alive,
        (log_ratio + (r + 0.5 * sigma ** 2) * T_remaining) / (sigma * sqrt_T),
        0.0,
    )
    d2 = d1 - sigma * sqrt_T
    discount = np.exp(-r * T_remaining)

    if option_type == "call":
        intrinsic = np.maximum(S - K, 0.0)
        price = np.where(
            alive,
            S * norm.cdf(d1) - K * discount * norm.cdf(d2),
            intrinsic,
        )
    elif option_type == "put":
        intrinsic = np.maximum(K - S, 0.0)
        price = np.where(
            alive,
            K * discount * norm.cdf(-d2) - S * norm.cdf(-d1),
            intrinsic,
        )
    else:
        raise ValueError(f"option_type must be 'call' or 'put', got '{option_type}'.")

    return price


# ---------------------------------------------------------------------------
# Monte Carlo clean value (simplified / fallback)
# ---------------------------------------------------------------------------

def compute_clean_value_mc(
    S_paths: np.ndarray,
    payoff_func: Callable[[np.ndarray], np.ndarray],
    Br_t: float | np.ndarray,
    Br_T: float | np.ndarray,
    times: np.ndarray,
    t_idx: int,
    N_inner: int | None = None,
) -> np.ndarray:
    """Estimate the conditional risk-neutral expectation ``E_Q[-(Br_t/Br_T)*X | F_t]``.

    This is a simplified cross-sectional estimator.  Because conditioning on
    the exact path value ``S_t`` requires inner simulation or regression, this
    implementation averages the discounted payoff uniformly across all paths,
    which yields an unbiased estimate of the *unconditional* expectation.
    For a Black-Scholes European option prefer :func:`compute_clean_value_bsm`.

    If *N_inner* is provided, the paths are partitioned into ``N_paths //
    N_inner`` groups of size *N_inner*; the local average within each group
    provides a rougher but cheaper path-wise estimate.

    Parameters
    ----------
    S_paths : np.ndarray
        Simulated asset paths, shape ``(N_paths, N_steps+1)`` (single asset)
        or ``(N_paths, N_steps+1, d)`` (multi-asset).
    payoff_func : Callable[[np.ndarray], np.ndarray]
        Payoff function applied to the terminal asset prices, returning shape
        ``(N_paths,)``.
    Br_t : float | np.ndarray
        Value of the risk-free bank account at the current time *t*.
    Br_T : float | np.ndarray
        Value of the risk-free bank account at maturity *T*.
    times : np.ndarray
        Time grid, shape ``(N_steps+1,)``.
    t_idx : int
        Index of the current time step.
    N_inner : int | None, optional
        Group size for the grouped estimator.  ``None`` uses the global mean.

    Returns
    -------
    np.ndarray
        Estimated clean values, shape ``(N_paths,)``.
    """
    # Terminal stock prices
    S_T = S_paths[:, -1] if S_paths.ndim == 2 else S_paths[:, -1, :]
    payoffs = payoff_func(S_T)          # (N_paths,)
    N_paths = len(payoffs)
    discount = float(np.squeeze(Br_t)) / float(np.squeeze(Br_T))

    if N_inner is None or N_inner >= N_paths:
        # Global-mean estimator (ignores conditioning)
        values = -discount * np.full(N_paths, np.mean(payoffs))
    else:
        # Grouped estimator: each block of N_inner paths shares the same estimate
        n_groups = N_paths // N_inner
        values = np.empty(N_paths)
        for g in range(n_groups):
            sl = slice(g * N_inner, (g + 1) * N_inner)
            values[sl] = -discount * np.mean(payoffs[sl])
        # Remaining paths (last partial group)
        remainder_start = n_groups * N_inner
        if remainder_start < N_paths:
            values[remainder_start:] = -discount * np.mean(payoffs[remainder_start:])

    return values


# ---------------------------------------------------------------------------
# Closeout and collateral utilities
# ---------------------------------------------------------------------------

def compute_closeout(
    clean_value: np.ndarray,
    delta_A_at_tau: float | np.ndarray = 0.0,
) -> np.ndarray:
    """Compute the closeout amount ``Q = -V + delta_A``.

    At maturity (``tau = T``) this reduces to ``Q = -X`` (negative of the
    terminal payoff) when ``delta_A = 0``.

    Parameters
    ----------
    clean_value : np.ndarray
        Clean mark-to-market value ``V`` of the contract, shape ``(N_paths,)``
        or broadcast-compatible.
    delta_A_at_tau : float | np.ndarray, optional
        Accrued coupon / dividend adjustment at default (default ``0.0``).

    Returns
    -------
    np.ndarray
        Closeout values ``Q``, same shape as *clean_value*.
    """
    return -np.asarray(clean_value, dtype=float) + delta_A_at_tau


def collateral_rule(
    clean_value: np.ndarray,
    rule: str = "none",
    alpha: float = 1.0,
) -> np.ndarray:
    """Compute the collateral amount ``C`` from the clean contract value.

    Parameters
    ----------
    clean_value : np.ndarray
        Clean mark-to-market value ``V``, arbitrary shape.
    rule : str, optional
        Collateral posting rule:

        * ``'none'``    – no collateral (default), returns zeros.
        * ``'partial'`` – partial collateralisation: ``C = alpha * V``.
        * ``'full'``    – full collateralisation: ``C = V``.
    alpha : float, optional
        Fraction of clean value posted as collateral (used only when
        *rule* is ``'partial'``).

    Returns
    -------
    np.ndarray
        Collateral amounts ``C``, same shape as *clean_value*.

    Raises
    ------
    ValueError
        If *rule* is not one of the supported options.
    """
    clean_value = np.asarray(clean_value, dtype=float)
    if rule == "none":
        return np.zeros_like(clean_value)
    elif rule == "partial":
        return alpha * clean_value
    elif rule == "full":
        return clean_value.copy()
    else:
        raise ValueError(f"rule must be 'none', 'partial', or 'full', got '{rule}'.")


def compute_collateral_remuneration_rate(
    C: np.ndarray,
    r_c_lend: float,
    r_c_borrow: float,
) -> np.ndarray:
    """Compute the path-wise collateral remuneration rate ``rbar_c``.

    The rate depends on the sign of the collateral balance:

    * ``C < 0``  (bank posts collateral) → rate ``r_c_lend``.
    * ``C >= 0`` (bank receives collateral) → rate ``r_c_borrow``.

    Parameters
    ----------
    C : np.ndarray
        Collateral amounts, arbitrary shape.
    r_c_lend : float
        Interest rate paid on collateral posted by the bank.
    r_c_borrow : float
        Interest rate paid on collateral received by the bank.

    Returns
    -------
    np.ndarray
        Rate array ``rbar_c``, same shape as *C*.
    """
    C = np.asarray(C, dtype=float)
    return r_c_lend * (C < 0).astype(float) + r_c_borrow * (C >= 0).astype(float)


def compute_closeout_exposure(
    Q: np.ndarray,
    C_tau_minus: np.ndarray,
) -> np.ndarray:
    """Compute the closeout exposure ``Y_tau = Q_tau - C_{tau^-}``.

    ``Y_tau`` is the net amount owed to the bank at default after netting
    out the collateral held just before default.

    Parameters
    ----------
    Q : np.ndarray
        Closeout amount at the default time, shape ``(N_paths,)``.
    C_tau_minus : np.ndarray
        Collateral held by the bank just before the default event,
        shape ``(N_paths,)``.

    Returns
    -------
    np.ndarray
        Net closeout exposure ``Y_tau``, shape ``(N_paths,)``.
    """
    return np.asarray(Q, dtype=float) - np.asarray(C_tau_minus, dtype=float)


def compute_recovery_payoff(
    Y_tau: np.ndarray,
    R_B: float,
    R_C: float,
    bank_first_mask: np.ndarray,
    cpty_first_mask: np.ndarray,
) -> np.ndarray:
    """Compute the recovery-adjusted payoff at the first default event.

    Uses the split-default convention:

    * **Counterparty defaults first** (``tau_C < tau_B``):

      ``R_tau = R_C * Y_tau^{+} - Y_tau^{-}``

      Bank recovers only a fraction ``R_C`` of its positive exposure but
      pays the full negative exposure.

    * **Bank defaults first** (``tau_B < tau_C``):

      ``R_tau = Y_tau^{+} - R_B * Y_tau^{-}``

      Bank receives the full positive exposure but the counterparty only
      recovers a fraction ``R_B`` of the bank's negative exposure.

    Here ``Y^{+} = max(Y, 0)`` and ``Y^{-} = max(-Y, 0)``.

    Parameters
    ----------
    Y_tau : np.ndarray
        Net closeout exposure at default, shape ``(N_paths,)``.
    R_B : float
        Recovery rate of the bank (fraction in ``[0, 1]``).
    R_C : float
        Recovery rate of the counterparty (fraction in ``[0, 1]``).
    bank_first_mask : np.ndarray
        Boolean array ``(N_paths,)``: ``True`` where bank defaults first.
    cpty_first_mask : np.ndarray
        Boolean array ``(N_paths,)``: ``True`` where counterparty defaults first.

    Returns
    -------
    np.ndarray
        Recovery payoff ``R_tau``, shape ``(N_paths,)``.  Zero for paths on
        which neither entity defaults (or they default simultaneously).
    """
    Y = np.asarray(Y_tau, dtype=float)
    Y_pos = np.maximum(Y, 0.0)   # Y^+
    Y_neg = np.maximum(-Y, 0.0)  # Y^-

    R_cpty_first = R_C * Y_pos - Y_neg           # Counterparty-defaults-first payoff
    R_bank_first = Y_pos - R_B * Y_neg           # Bank-defaults-first payoff

    result = np.where(cpty_first_mask, R_cpty_first, 0.0)
    result = np.where(bank_first_mask, R_bank_first, result)
    return result


# ---------------------------------------------------------------------------
# Cashflow process A^{R,C}
# ---------------------------------------------------------------------------

def build_cashflow_process(
    times: np.ndarray,
    tau_idx: np.ndarray,
    payoff_terminal: np.ndarray,
    C_paths: np.ndarray,
    rbar_c_paths: np.ndarray,
    dt: float,
    R_B: float,
    R_C: float,
    tau_B_idx: np.ndarray,
    tau_C_idx: np.ndarray,
    Q_paths: np.ndarray,
    collateral_rule_type: str = "none",
    alpha: float = 1.0,
) -> dict:
    """Build the funding/collateral-adjusted cashflow process ``A^{R,C}``.

    The cumulative cashflow process is decomposed into three components:

    1. **Ongoing collateral remuneration** (pre-default):
       At each time step ``t_i`` the bank pays/receives
       ``-rbar_c(t_i) * C(t_i) * dt``
       (negative sign: collateral remuneration is a cost to the hedger).

    2. **Terminal payoff** (for paths surviving to maturity):
       ``payoff_terminal`` is credited at maturity.

    3. **Recovery payment at default** (for paths that default before ``T``):
       ``R_tau`` computed via :func:`compute_recovery_payoff`.

    .. note::
       Discounting by the funding account ``Bf`` is *not* applied inside
       this function; all increments are in nominal (undiscounted) units.
       The caller is responsible for applying ``1/Bf`` weights when
       computing the risk-neutral price.

    Parameters
    ----------
    times : np.ndarray
        Time grid, shape ``(N_steps+1,)``.
    tau_idx : np.ndarray
        First-to-default indices, shape ``(N_paths,)``.  Sentinel
        ``N_steps + 1`` means no default within ``[0, T]``.
    payoff_terminal : np.ndarray
        Terminal contract payoff (e.g. option payoff at ``T``),
        shape ``(N_paths,)``.
    C_paths : np.ndarray
        Collateral amount paths, shape ``(N_paths, N_steps+1)``.
    rbar_c_paths : np.ndarray
        Collateral remuneration rate paths, shape ``(N_paths, N_steps+1)``.
    dt : float
        Uniform time-step size.
    R_B : float
        Recovery rate of the bank.
    R_C : float
        Recovery rate of the counterparty.
    tau_B_idx : np.ndarray
        Bank default indices, shape ``(N_paths,)``.
    tau_C_idx : np.ndarray
        Counterparty default indices, shape ``(N_paths,)``.
    Q_paths : np.ndarray
        Closeout value paths, shape ``(N_paths, N_steps+1)``.  The closeout
        value at default is read from column ``tau_idx`` for each path.
    collateral_rule_type : str, optional
        Collateral rule label stored in the output metadata (not applied
        here as *C_paths* is already computed).  Default ``'none'``.
    alpha : float, optional
        Collateral fraction stored in output metadata.  Default ``1.0``.

    Returns
    -------
    dict
        Keys:

        * ``'L_increments'`` – nominal cashflow increments,
          shape ``(N_paths, N_steps)``.  Entry ``[i, n]`` accumulates all
          payments on path *i* in interval ``[t_n, t_{n+1}]``.
        * ``'Rk_tau'`` – recovery payoff at default, shape ``(N_paths,)``.
          Zero for paths with no default event.
        * ``'tau_cashflow'`` – metadata dict with keys
          ``'tau_idx'``, ``'bank_first_mask'``, ``'cpty_first_mask'``,
          ``'Y_tau'``, ``'collateral_rule_type'``, ``'alpha'``.
    """
    N_paths = len(tau_idx)
    N_steps = len(times) - 1
    path_idx = np.arange(N_paths, dtype=np.intp)

    # ------------------------------------------------------------------ #
    # 1. Pre-default collateral remuneration increments
    # ------------------------------------------------------------------ #
    # survival[:, t] == True iff path has NOT defaulted by step t
    survival = survival_indicator_paths(tau_idx, N_steps, N_paths)  # (N_paths, N_steps+1)

    # For interval [t_n, t_{n+1}]: use survival at left endpoint t_n
    L_increments = np.zeros((N_paths, N_steps))
    for t in range(N_steps):
        alive = survival[:, t].astype(float)
        L_increments[:, t] += alive * (-rbar_c_paths[:, t] * C_paths[:, t] * dt)

    # ------------------------------------------------------------------ #
    # 2. Terminal payoff for paths that never default within [0, T]
    # ------------------------------------------------------------------ #
    no_default = tau_idx > N_steps   # sentinel N_steps+1 → survived to T
    L_increments[:, -1] += no_default.astype(float) * payoff_terminal

    # ------------------------------------------------------------------ #
    # 3. Recovery payment at default
    # ------------------------------------------------------------------ #
    bank_first_mask, cpty_first_mask = pre_default_mask(tau_B_idx, tau_C_idx, N_steps)

    # Clamp default index to valid grid positions for indexing
    tau_clamped = np.minimum(tau_idx, N_steps)

    # Collateral just before default: use the step preceding tau
    tau_prev = np.maximum(tau_clamped - 1, 0)
    C_tau_minus = C_paths[path_idx, tau_prev]          # (N_paths,)

    # Closeout value at default step
    Q_at_tau = Q_paths[path_idx, tau_clamped]          # (N_paths,)

    Y_tau = compute_closeout_exposure(Q_at_tau, C_tau_minus)
    R_tau = compute_recovery_payoff(Y_tau, R_B, R_C, bank_first_mask, cpty_first_mask)

    # Recovery only materialises when a default actually occurs within [0, T]
    default_occurred = tau_idx <= N_steps
    Rk_tau = np.where(default_occurred, R_tau, 0.0)

    return {
        "L_increments": L_increments,
        "Rk_tau": Rk_tau,
        "tau_cashflow": {
            "tau_idx": tau_idx,
            "bank_first_mask": bank_first_mask,
            "cpty_first_mask": cpty_first_mask,
            "Y_tau": Y_tau,
            "collateral_rule_type": collateral_rule_type,
            "alpha": alpha,
        },
    }
