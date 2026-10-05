"""
Monte Carlo estimation of valuation adjustments (xVA).

All expectations are taken under the risk-neutral measure Q on the simulated
path ensemble.  Stopping times tau_C (counterparty) and tau_B (bank) are
passed as integer indices into the discrete time grid
``times[0], …, times[N_steps]``.

Convention for default indices
-------------------------------
* ``tau_idx[n]``   = first default time index, ``N_steps + 1`` if no default.
* ``tau_C_idx[n]`` = counterparty default index, ``N_steps + 1`` if no default.
* ``tau_B_idx[n]`` = bank default index, ``N_steps + 1`` if no default.

XVA decomposition
-----------------
    V_t ≈ V_clean_t  +  CVA_t  −  DVA_t  +  CollVA_t  −  FVA_t

where all terms are time-0 scalars obtained via Monte Carlo.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# CVA
# ---------------------------------------------------------------------------

def compute_cva(
    Vclean_paths: np.ndarray,
    C_paths: np.ndarray,
    Br_paths: np.ndarray,
    tau_C_idx: np.ndarray,
    tau_B_idx: np.ndarray,
    tau_idx: np.ndarray,
    R_C: float,
    dt: float,
    T: float,
    N_steps: int,
) -> dict[str, float | np.ndarray]:
    """Credit Valuation Adjustment at time 0.

    Estimates

        CVA_0 = E_Q[ 1_{tau_C ≤ T, tau_C < tau_B}
                     * (Br_0 / Br_{tau_C})
                     * (1 - R_C)
                     * (Q_{tau_C} − C_{tau_C−})^+ ]

    where ``Q_{tau_C} = Vclean_{tau_C}`` (clean MtM at default).

    Parameters
    ----------
    Vclean_paths:
        Clean mark-to-market, shape ``(N_paths, N_steps+1)``.
    C_paths:
        Collateral, shape ``(N_paths, N_steps+1)``.
    Br_paths:
        Risk-free discount bond ``Br_t = exp(-∫_0^t r_s ds)``,
        shape ``(N_paths, N_steps+1)``.
    tau_C_idx:
        Counterparty default time indices, shape ``(N_paths,)``.
    tau_B_idx:
        Bank default time indices, shape ``(N_paths,)``.
    tau_idx:
        First-to-default indices (``min(tau_C, tau_B)``),
        shape ``(N_paths,)``.
    R_C:
        Counterparty recovery rate.
    dt:
        Time-step size (unused; kept for API symmetry).
    T:
        Maturity.
    N_steps:
        Number of time steps.

    Returns
    -------
    dict
        ``'cva'``           : scalar CVA_0.
        ``'contributions'`` : path-wise CVA terms, shape ``(N_paths,)``.
    """
    N_paths = Vclean_paths.shape[0]
    contributions = np.zeros(N_paths)

    # Counterparty is first to default and defaults before T
    cpty_first = (tau_C_idx < tau_B_idx) & (tau_C_idx <= N_steps)

    for n in np.where(cpty_first)[0]:
        k = tau_C_idx[n]
        discount = Br_paths[n, 0] / Br_paths[n, k]
        # Left-limit of collateral: use time step k-1 if possible
        C_prev = C_paths[n, k - 1] if k > 0 else C_paths[n, 0]
        exposure = max(Vclean_paths[n, k] - C_prev, 0.0)
        contributions[n] = discount * (1.0 - R_C) * exposure

    cva = float(contributions.mean())
    return {"cva": cva, "contributions": contributions}


# ---------------------------------------------------------------------------
# DVA
# ---------------------------------------------------------------------------

def compute_dva(
    Vclean_paths: np.ndarray,
    C_paths: np.ndarray,
    Br_paths: np.ndarray,
    tau_B_idx: np.ndarray,
    tau_C_idx: np.ndarray,
    tau_idx: np.ndarray,
    R_B: float,
    dt: float,
    T: float,
    N_steps: int,
) -> dict[str, float | np.ndarray]:
    """Debt Valuation Adjustment at time 0.

    Estimates

        DVA_0 = E_Q[ 1_{tau_B ≤ T, tau_B < tau_C}
                     * (Br_0 / Br_{tau_B})
                     * (1 - R_B)
                     * (C_{tau_B−} − Q_{tau_B})^+ ]

    (the bank's gain from its own default on negative exposures).

    Parameters
    ----------
    Vclean_paths:
        Clean mark-to-market, shape ``(N_paths, N_steps+1)``.
    C_paths:
        Collateral, shape ``(N_paths, N_steps+1)``.
    Br_paths:
        Risk-free discount bond, shape ``(N_paths, N_steps+1)``.
    tau_B_idx:
        Bank default time indices, shape ``(N_paths,)``.
    tau_C_idx:
        Counterparty default time indices, shape ``(N_paths,)``.
    tau_idx:
        First-to-default indices, shape ``(N_paths,)``.
    R_B:
        Bank recovery rate.
    dt:
        Time-step size (unused; kept for API symmetry).
    T:
        Maturity.
    N_steps:
        Number of time steps.

    Returns
    -------
    dict
        ``'dva'``           : scalar DVA_0.
        ``'contributions'`` : path-wise DVA terms, shape ``(N_paths,)``.
    """
    N_paths = Vclean_paths.shape[0]
    contributions = np.zeros(N_paths)

    bank_first = (tau_B_idx < tau_C_idx) & (tau_B_idx <= N_steps)

    for n in np.where(bank_first)[0]:
        k = tau_B_idx[n]
        discount = Br_paths[n, 0] / Br_paths[n, k]
        C_prev = C_paths[n, k - 1] if k > 0 else C_paths[n, 0]
        exposure = max(C_prev - Vclean_paths[n, k], 0.0)
        contributions[n] = discount * (1.0 - R_B) * exposure

    dva = float(contributions.mean())
    return {"dva": dva, "contributions": contributions}


# ---------------------------------------------------------------------------
# CollVA
# ---------------------------------------------------------------------------

def compute_collva(
    C_paths: np.ndarray,
    Br_paths: np.ndarray,
    rbar_c_paths: np.ndarray,
    rf: float,
    tau_idx: np.ndarray,
    dt: float,
    T: float,
    N_steps: int,
) -> float:
    """Collateral Valuation Adjustment at time 0.

    Estimates

        CollVA_0 = E_Q[ ∫_0^{τ ∧ T} C_u * (Br_0 / Br_u)
                        * (r̄_c_u − rf) du ]

    where ``r̄_c`` is the rate paid on posted collateral.

    Parameters
    ----------
    C_paths:
        Collateral amounts, shape ``(N_paths, N_steps+1)``.
    Br_paths:
        Risk-free discount bond, shape ``(N_paths, N_steps+1)``.
    rbar_c_paths:
        Collateral rate paths, shape ``(N_paths, N_steps+1)``.
    rf:
        Scalar risk-free rate.
    tau_idx:
        First-to-default indices, shape ``(N_paths,)``.
    dt:
        Time-step size.
    T:
        Maturity.
    N_steps:
        Number of time steps.

    Returns
    -------
    float
        Scalar CollVA_0.
    """
    N_paths = C_paths.shape[0]
    t_grid = np.arange(N_steps)
    alive = tau_idx[:, None] > t_grid[None, :]     # (N_paths, N_steps)

    # Integrand at each (n, t): C_t * (Br_0/Br_t) * (rbar_c_t - rf) * dt
    Br0 = Br_paths[:, 0:1]                         # (N_paths, 1)
    Br_t = Br_paths[:, :N_steps]                   # (N_paths, N_steps)
    discount = Br0 / Br_t
    spread = rbar_c_paths[:, :N_steps] - rf
    integrand = C_paths[:, :N_steps] * discount * spread * dt

    total = np.where(alive, integrand, 0.0).sum(axis=1)  # (N_paths,)
    return float(total.mean())


# ---------------------------------------------------------------------------
# FVA
# ---------------------------------------------------------------------------

def compute_fva(
    V_paths: np.ndarray,
    Br_paths: np.ndarray,
    rf: float,
    r: float,
    tau_idx: np.ndarray,
    dt: float,
    T: float,
    N_steps: int,
) -> float:
    """Funding Valuation Adjustment at time 0.

    Estimates

        FVA_0 = E_Q[ ∫_0^{τ ∧ T} V_u * (Br_0 / Br_u) * (rf − r) du ]

    where ``r`` is the bank's unsecured funding rate.

    Parameters
    ----------
    V_paths:
        Total value process (BSDE solution), shape ``(N_paths, N_steps+1)``.
    Br_paths:
        Risk-free discount bond, shape ``(N_paths, N_steps+1)``.
    rf:
        Scalar risk-free rate.
    r:
        Scalar unsecured funding rate.
    tau_idx:
        First-to-default indices, shape ``(N_paths,)``.
    dt:
        Time-step size.
    T:
        Maturity.
    N_steps:
        Number of time steps.

    Returns
    -------
    float
        Scalar FVA_0.
    """
    N_paths = V_paths.shape[0]
    t_grid = np.arange(N_steps)
    alive = tau_idx[:, None] > t_grid[None, :]

    Br0 = Br_paths[:, 0:1]
    Br_t = Br_paths[:, :N_steps]
    discount = Br0 / Br_t
    integrand = V_paths[:, :N_steps] * discount * (rf - r) * dt

    total = np.where(alive, integrand, 0.0).sum(axis=1)
    return float(total.mean())


# ---------------------------------------------------------------------------
# XVA decomposition error
# ---------------------------------------------------------------------------

def compute_xva_decomposition_error(
    V_paths: np.ndarray,
    Vclean_paths: np.ndarray,
    CVA: float,
    DVA: float,
    CollVA: float,
    FVA: float,
    tau_idx: np.ndarray,
    N_steps: int,
) -> dict[str, float]:
    """Accuracy of the xVA decomposition on pre-default paths.

    Checks the identity

        V_t  ≈  V_clean_t  +  CVA  −  DVA  +  CollVA  −  FVA

    by comparing path-averages on the set of alive (pre-default) paths at
    each time step.

    Parameters
    ----------
    V_paths:
        Total value process (BSDE solution),
        shape ``(N_paths, N_steps+1)``.
    Vclean_paths:
        Clean mark-to-market, shape ``(N_paths, N_steps+1)``.
    CVA:
        Scalar CVA_0.
    DVA:
        Scalar DVA_0.
    CollVA:
        Scalar CollVA_0.
    FVA:
        Scalar FVA_0.
    tau_idx:
        First-to-default indices, shape ``(N_paths,)``.
    N_steps:
        Number of time steps.

    Returns
    -------
    dict
        ``'mean_error'``     : mean absolute error across pre-default states.
        ``'max_error'``      : maximum absolute error across pre-default states.
        ``'relative_error'`` : mean error relative to mean |V_clean|.
    """
    t_grid = np.arange(N_steps + 1)
    alive = tau_idx[:, None] > t_grid[None, :]     # (N_paths, N_steps+1)
    # t=0: all paths should be alive; ensure at least t=0 is included
    alive[:, 0] = True

    xva_sum = CVA - DVA + CollVA - FVA
    reconstructed = Vclean_paths + xva_sum          # broadcast scalar
    error = np.abs(V_paths - reconstructed)

    err_alive = error[alive]
    vclean_alive = np.abs(Vclean_paths[alive])
    denom = vclean_alive.mean() if vclean_alive.mean() > 0 else 1.0

    return {
        "mean_error": float(err_alive.mean()),
        "max_error": float(err_alive.max()),
        "relative_error": float(err_alive.mean() / denom),
    }


# ---------------------------------------------------------------------------
# Wrapper
# ---------------------------------------------------------------------------

def compute_all_xva(
    Vclean_paths: np.ndarray,
    C_paths: np.ndarray,
    Br_paths: np.ndarray,
    tau_C_idx: np.ndarray,
    tau_B_idx: np.ndarray,
    tau_idx: np.ndarray,
    R_C: float,
    R_B: float,
    rbar_c_paths: np.ndarray,
    V_paths: np.ndarray,
    rf: float,
    r: float,
    dt: float,
    T: float,
    N_steps: int,
) -> dict[str, object]:
    """Compute all xVA terms and the decomposition accuracy in one call.

    Parameters
    ----------
    Vclean_paths:
        Clean mark-to-market, shape ``(N_paths, N_steps+1)``.
    C_paths:
        Collateral, shape ``(N_paths, N_steps+1)``.
    Br_paths:
        Risk-free discount bond, shape ``(N_paths, N_steps+1)``.
    tau_C_idx:
        Counterparty default indices, shape ``(N_paths,)``.
    tau_B_idx:
        Bank default indices, shape ``(N_paths,)``.
    tau_idx:
        First-to-default indices, shape ``(N_paths,)``.
    R_C:
        Counterparty recovery rate.
    R_B:
        Bank recovery rate.
    rbar_c_paths:
        Collateral rate paths, shape ``(N_paths, N_steps+1)``.
    V_paths:
        Total value (BSDE solution), shape ``(N_paths, N_steps+1)``.
    rf:
        Risk-free rate (scalar).
    r:
        Bank funding rate (scalar).
    dt:
        Time-step size.
    T:
        Maturity.
    N_steps:
        Number of time steps.

    Returns
    -------
    dict
        Keys: ``'CVA'``, ``'DVA'``, ``'CollVA'``, ``'FVA'``,
        ``'cva_contributions'``, ``'dva_contributions'``,
        ``'decomposition_error'``.
    """
    cva_result = compute_cva(
        Vclean_paths, C_paths, Br_paths,
        tau_C_idx, tau_B_idx, tau_idx,
        R_C, dt, T, N_steps,
    )
    dva_result = compute_dva(
        Vclean_paths, C_paths, Br_paths,
        tau_B_idx, tau_C_idx, tau_idx,
        R_B, dt, T, N_steps,
    )
    collva = compute_collva(
        C_paths, Br_paths, rbar_c_paths, rf, tau_idx, dt, T, N_steps
    )
    fva = compute_fva(V_paths, Br_paths, rf, r, tau_idx, dt, T, N_steps)

    CVA = cva_result["cva"]
    DVA = dva_result["dva"]

    decomp_error = compute_xva_decomposition_error(
        V_paths, Vclean_paths, CVA, DVA, collva, fva, tau_idx, N_steps
    )

    return {
        "CVA": CVA,
        "DVA": DVA,
        "CollVA": collva,
        "FVA": fva,
        "cva_contributions": cva_result["contributions"],
        "dva_contributions": dva_result["contributions"],
        "decomposition_error": decomp_error,
    }
