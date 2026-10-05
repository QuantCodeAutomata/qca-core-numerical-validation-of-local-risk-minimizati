"""
XVA computation layer built on top of the LSMC BSDE solver.

Provides helpers for:
  * building the phi (close-out) paths fed into the BSDE generator,
  * computing hedge ratios from Z paths,
  * checking the repo-market constraint,
  * computing CVA, DVA, FVA, CollVA via Monte Carlo integration,
  * computing KVA from the variance (cost) process,
  * a one-call pipeline ``run_xva_pipeline`` that wires everything together.

The BSDE generator used here is (see ``bsde_solver.py``):

    f_bar(t, y, z) = -z * theta_t
                     + (phi_C_t - y) * lambda_C_t
                     + (phi_B_t - y) * lambda_B_t

where phi_C, phi_B encode the credit-adjusted close-out values:

    phi_C = C + R_C * (Q - C)^+  - (Q - C)^-
    phi_B = C + (Q - C)^+        - R_B * (Q - C)^-

with Q = Vclean (clean mark-to-market used as close-out value) and C the
collateral amount.
"""

from __future__ import annotations

import numpy as np

from .bsde_solver import bsde_solver_lsmc, bsde_solver_multi_asset
from .contract import (
    collateral_rule,
    compute_clean_value_bsm,
    compute_collateral_remuneration_rate,
)
from .market_models import compute_market_price_of_risk


# ---------------------------------------------------------------------------
# Close-out (phi) path helpers
# ---------------------------------------------------------------------------

def compute_phi_paths(
    Vclean_paths: np.ndarray,
    C_paths: np.ndarray,
    R_B: float,
    R_C: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the generator jump targets phi_B and phi_C.

    At time *t* the close-out exposure is ``Y_t = Q_t - C_t`` where
    ``Q_t = Vclean_t`` is the clean mark-to-market used for close-out.

    * Counterparty-default jump target (phi_C):
      ``phi_C = C + R_C * max(Q-C, 0) - max(-(Q-C), 0)``
    * Bank-default jump target (phi_B):
      ``phi_B = C + max(Q-C, 0) - R_B * max(-(Q-C), 0)``

    Parameters
    ----------
    Vclean_paths : np.ndarray
        Clean value paths, shape ``(N_paths, N_steps+1)``.
    C_paths : np.ndarray
        Collateral paths, shape ``(N_paths, N_steps+1)``.
    R_B : float
        Recovery rate of the bank.
    R_C : float
        Recovery rate of the counterparty.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(phi_B_paths, phi_C_paths)``, each shape ``(N_paths, N_steps+1)``.
    """
    Q = Vclean_paths.copy()
    Q_minus_C = Q - C_paths
    pos = np.maximum(Q_minus_C, 0.0)
    neg = np.maximum(-Q_minus_C, 0.0)

    phi_C_paths = C_paths + R_C * pos - neg
    phi_B_paths = C_paths + pos - R_B * neg

    return phi_B_paths, phi_C_paths


# ---------------------------------------------------------------------------
# Hedge ratios
# ---------------------------------------------------------------------------

def compute_hedge_ratios(
    Z_paths: np.ndarray,
    S_paths: np.ndarray,
    sigma: float,
) -> np.ndarray:
    """Compute per-step hedge ratios xi_t = Z_t / (sigma * S_t).

    In the GBM setting the diffusion coefficient of Y decomposes as
    ``Z_t = xi_t * sigma * S_t`` (one-dimensional case), so the stock holding
    of the locally risk-minimising hedge is ``xi_t = Z_t / (sigma * S_t)``.

    Parameters
    ----------
    Z_paths : np.ndarray
        Diffusion coefficient paths, shape ``(N_paths, N_steps)``.
    S_paths : np.ndarray
        Asset price paths, shape ``(N_paths, N_steps+1)``.
    sigma : float
        Constant volatility.

    Returns
    -------
    np.ndarray
        Hedge ratio paths ``xi``, shape ``(N_paths, N_steps)``.
    """
    S_left = S_paths[:, :-1]   # (N_paths, N_steps)  left endpoint
    denom = sigma * S_left
    denom = np.where(np.abs(denom) < 1e-12, 1e-12, denom)
    return Z_paths / denom


def compute_hedge_ratios_multi(
    Z_paths: np.ndarray,
    S_paths: np.ndarray,
    sigma_vec: np.ndarray,
) -> np.ndarray:
    """Multi-asset version: xi^i_t = Z^i_t / (sigma_i * S^i_t).

    Parameters
    ----------
    Z_paths : np.ndarray
        Shape ``(N_paths, N_steps, d)``.
    S_paths : np.ndarray
        Shape ``(N_paths, N_steps+1, d)``.
    sigma_vec : np.ndarray
        Volatility vector, shape ``(d,)``.

    Returns
    -------
    np.ndarray
        Shape ``(N_paths, N_steps, d)``.
    """
    S_left = S_paths[:, :-1, :]                    # (N_paths, N_steps, d)
    denom = sigma_vec[np.newaxis, np.newaxis, :] * S_left
    denom = np.where(np.abs(denom) < 1e-12, 1e-12, denom)
    return Z_paths / denom


# ---------------------------------------------------------------------------
# Repo constraint
# ---------------------------------------------------------------------------

def check_repo_constraint(
    xi_paths: np.ndarray,
    S_paths: np.ndarray,
    B1: np.ndarray,
) -> dict[str, np.ndarray]:
    """Check the repo-market self-financing constraint.

    In the locally risk-minimising strategy the stock position is funded
    entirely through the repo account, so the *net* repo position satisfies

        psi_t = -xi_t    (number of repo contracts)

    and the cash constraint is

        xi_t * S_t + psi_t * B1_t ≈ xi_t * (S_t - B1_t).

    For the constraint to be tight we need ``B1_t ≈ S_t`` (only for
    one-period hedging) or, more generally, the residual
    ``|xi_t * S_t - |psi_t| * B1_t|`` should be small relative to
    ``|xi_t * S_t|``.

    Here we report the residual as a fraction of the average stock exposure.

    Parameters
    ----------
    xi_paths : np.ndarray
        Hedge ratios, shape ``(N_paths, N_steps)``.
    S_paths : np.ndarray
        Asset paths, shape ``(N_paths, N_steps+1)``.
    B1 : np.ndarray
        Repo account values, shape ``(N_steps+1,)``.

    Returns
    -------
    dict
        ``'stock_exposure'`` – xi * S, shape ``(N_paths, N_steps)``.
        ``'repo_exposure'`` – -xi * B1 (psi * B1), shape ``(N_paths, N_steps)``.
        ``'residual_mean'`` – mean absolute residual as fraction of mean stock exposure.
    """
    S_left = S_paths[:, :-1]                       # (N_paths, N_steps)
    B1_left = B1[:-1]                              # (N_steps,)
    stock_exp = xi_paths * S_left
    repo_exp = -xi_paths * B1_left                 # psi * B1 (psi = -xi in repo units)
    mean_abs_stock = np.mean(np.abs(stock_exp)) + 1e-12
    residual_mean = np.mean(np.abs(stock_exp + repo_exp)) / mean_abs_stock
    return {
        "stock_exposure": stock_exp,
        "repo_exposure": repo_exp,
        "residual_mean": float(residual_mean),
    }


# ---------------------------------------------------------------------------
# XVA term computation
# ---------------------------------------------------------------------------

def compute_xva_terms(
    Y_paths: np.ndarray,
    C_paths: np.ndarray,
    times: np.ndarray,
    Br: np.ndarray,
    rf: float,
    r_c_lend: float,
    r_c_borrow: float,
    lambda_B_paths: np.ndarray,
    lambda_C_paths: np.ndarray,
    R_B: float,
    R_C: float,
) -> dict[str, float | np.ndarray]:
    """Compute CVA, DVA, FVA, and CollVA via Monte Carlo integration.

    All quantities are in units of the time-0 discount factor (i.e., they are
    present values).  Concretely, each term is approximated by

        xVA_0 ≈ (1/N) sum_{paths} sum_{k=0}^{N-1} integrand_{k} * dt_k

    where the discounting uses the risk-free account ``Br``.

    Definitions
    -----------
    * **CVA**: ``E[∫_0^T (Br_0/Br_t) * λ_C * (1-R_C) * (Y_t - C_t)^+ dt]``
    * **DVA**: ``E[∫_0^T (Br_0/Br_t) * λ_B * (1-R_B) * (Y_t - C_t)^- dt]``
    * **FVA**: ``E[∫_0^T (Br_0/Br_t) * (rf - r) * (Y_t - C_t) dt]``
      where r is implied from Br (``Br(t) = exp(r*t)``).
    * **CollVA**: ``E[∫_0^T (Br_0/Br_t) * (rf - rbar_c(C_t)) * C_t dt]``

    Parameters
    ----------
    Y_paths : np.ndarray
        BSDE value paths, shape ``(N_paths, N_steps+1)``.
    C_paths : np.ndarray
        Collateral paths, shape ``(N_paths, N_steps+1)``.
    times : np.ndarray
        Time grid, shape ``(N_steps+1,)``.
    Br : np.ndarray
        Risk-free discount account, shape ``(N_steps+1,)``.
    rf : float
        Funding rate.
    r_c_lend : float
        Collateral rate paid when bank posts collateral (C < 0).
    r_c_borrow : float
        Collateral rate received when bank holds collateral (C >= 0).
    lambda_B_paths : np.ndarray
        Bank intensity paths, shape ``(N_paths, N_steps+1)``.
    lambda_C_paths : np.ndarray
        Counterparty intensity paths, shape ``(N_paths, N_steps+1)``.
    R_B : float
        Bank recovery rate.
    R_C : float
        Counterparty recovery rate.

    Returns
    -------
    dict
        Scalar xVA terms (``'CVA'``, ``'DVA'``, ``'FVA'``, ``'CollVA'``,
        ``'XVA_total'``) and profile arrays
        (``'CVA_profile'``, ``'DVA_profile'``, ``'FVA_profile'``,
        ``'CollVA_profile'``), shape ``(N_steps,)``.
    """
    N_steps = len(times) - 1
    CVA_total = 0.0
    DVA_total = 0.0
    FVA_total = 0.0
    CollVA_total = 0.0

    CVA_profile = np.zeros(N_steps)
    DVA_profile = np.zeros(N_steps)
    FVA_profile = np.zeros(N_steps)
    CollVA_profile = np.zeros(N_steps)

    for k in range(N_steps):
        dt = times[k + 1] - times[k]
        disc = 1.0 / Br[k]               # Br_0 / Br_t  (Br_0 = 1 by construction)

        Y_k = Y_paths[:, k]
        C_k = C_paths[:, k]
        lam_B_k = lambda_B_paths[:, k]
        lam_C_k = lambda_C_paths[:, k]

        exposure = Y_k - C_k

        # Infer instantaneous risk-free rate from Br spacing
        r_k = np.log(Br[k + 1] / Br[k]) / dt if dt > 0 else 0.0

        # CVA
        cva_integrand = disc * lam_C_k * (1.0 - R_C) * np.maximum(exposure, 0.0) * dt
        CVA_inc = float(np.mean(cva_integrand))
        CVA_total += CVA_inc
        CVA_profile[k] = CVA_inc / (dt + 1e-15)

        # DVA
        dva_integrand = disc * lam_B_k * (1.0 - R_B) * np.maximum(-exposure, 0.0) * dt
        DVA_inc = float(np.mean(dva_integrand))
        DVA_total += DVA_inc
        DVA_profile[k] = DVA_inc / (dt + 1e-15)

        # FVA  (funding spread on net exposure)
        fva_integrand = disc * (rf - r_k) * exposure * dt
        FVA_inc = float(np.mean(fva_integrand))
        FVA_total += FVA_inc
        FVA_profile[k] = FVA_inc / (dt + 1e-15)

        # CollVA  (collateral remuneration spread)
        rbar_c_k = compute_collateral_remuneration_rate(C_k, r_c_lend, r_c_borrow)
        collva_integrand = disc * (rf - rbar_c_k) * C_k * dt
        CollVA_inc = float(np.mean(collva_integrand))
        CollVA_total += CollVA_inc
        CollVA_profile[k] = CollVA_inc / (dt + 1e-15)

    xva_total = -CVA_total + DVA_total - FVA_total - CollVA_total

    return {
        "CVA": CVA_total,
        "DVA": DVA_total,
        "FVA": FVA_total,
        "CollVA": CollVA_total,
        "XVA_total": xva_total,
        "CVA_profile": CVA_profile,
        "DVA_profile": DVA_profile,
        "FVA_profile": FVA_profile,
        "CollVA_profile": CollVA_profile,
    }


# ---------------------------------------------------------------------------
# KVA
# ---------------------------------------------------------------------------

def compute_kva(
    Y_paths: np.ndarray,
    C_paths: np.ndarray,
    times: np.ndarray,
    Br: np.ndarray,
    lambda_B_paths: np.ndarray,
    lambda_C_paths: np.ndarray,
    hurdle_rate: float = 0.10,
    alpha: float = 0.95,
) -> dict[str, float | np.ndarray]:
    """Compute the Capital Valuation Adjustment (KVA).

    Capital is defined at each time step as the product of the total default
    intensity and the Potential Future Exposure (PFE) at quantile *alpha*:

        K_t = (lambda_B_t + lambda_C_t) * PFE_alpha(|Y_t - C_t|)

    where PFE_alpha is the alpha-quantile of the cross-sectional distribution.
    This yields

        KVA_0 = E[∫_0^T (Br_0/Br_t) * hurdle_rate * K_t dt].

    Parameters
    ----------
    Y_paths : np.ndarray
        Value paths, shape ``(N_paths, N_steps+1)``.
    C_paths : np.ndarray
        Collateral paths, shape ``(N_paths, N_steps+1)``.
    times : np.ndarray
        Time grid, shape ``(N_steps+1,)``.
    Br : np.ndarray
        Risk-free discount account, shape ``(N_steps+1,)``.
    lambda_B_paths : np.ndarray
        Bank intensity paths, shape ``(N_paths, N_steps+1)``.
    lambda_C_paths : np.ndarray
        Counterparty intensity paths, shape ``(N_paths, N_steps+1)``.
    hurdle_rate : float, optional
        Required return on economic capital (default ``0.10``).
    alpha : float, optional
        PFE quantile level (default ``0.95``).

    Returns
    -------
    dict
        ``'KVA'`` (scalar) and ``'KVA_profile'`` (shape ``(N_steps,)``).
    """
    N_steps = len(times) - 1
    KVA_total = 0.0
    KVA_profile = np.zeros(N_steps)

    for k in range(N_steps):
        dt = times[k + 1] - times[k]
        disc = 1.0 / Br[k]

        exposure = Y_paths[:, k] - C_paths[:, k]
        pfe = float(np.quantile(np.abs(exposure), alpha))

        lam_total_k = float(np.mean(lambda_B_paths[:, k] + lambda_C_paths[:, k]))
        K_t = lam_total_k * pfe

        kva_inc = disc * hurdle_rate * K_t * dt
        KVA_total += kva_inc
        KVA_profile[k] = kva_inc / (dt + 1e-15)

    return {"KVA": KVA_total, "KVA_profile": KVA_profile}


# ---------------------------------------------------------------------------
# Full XVA pipeline (1-D)
# ---------------------------------------------------------------------------

def run_xva_pipeline(
    S0: float,
    mu: float,
    sigma: float,
    K: float,
    T: float,
    r: float,
    r1: float,
    rf: float,
    lambda_B: float,
    lambda_C: float,
    R_B: float,
    R_C: float,
    alpha_coll: float,
    r_c_lend: float,
    r_c_borrow: float,
    N_steps: int,
    N_paths: int,
    gbm_result: dict,
    intensity_B_paths: np.ndarray,
    intensity_C_paths: np.ndarray,
    tau_B_idx: np.ndarray,
    tau_C_idx: np.ndarray,
    tau_idx: np.ndarray,
    Vclean_paths: np.ndarray,
    degree: int = 2,
) -> dict:
    """End-to-end XVA pipeline for a single-asset European call.

    Parameters
    ----------
    S0, mu, sigma, K, T, r, r1, rf : float
        Market and contract parameters.
    lambda_B, lambda_C : float
        Constant default intensities (used only to build constant paths if
        ``intensity_B_paths`` / ``intensity_C_paths`` are not overridden).
    R_B, R_C : float
        Recovery rates.
    alpha_coll : float
        Collateral fraction (0 = none, 1 = full).
    r_c_lend, r_c_borrow : float
        Collateral remuneration rates.
    N_steps, N_paths : int
        Simulation parameters.
    gbm_result : dict
        Output of ``market_models.simulate_gbm``.
    intensity_B_paths, intensity_C_paths : np.ndarray
        Shape ``(N_paths, N_steps+1)``.
    tau_B_idx, tau_C_idx, tau_idx : np.ndarray
        Default-time indices, shape ``(N_paths,)``.
    Vclean_paths : np.ndarray
        Clean BSM values, shape ``(N_paths, N_steps+1)``.
    degree : int, optional
        LSMC polynomial degree (default ``2``).

    Returns
    -------
    dict
        Keys: ``'Y'``, ``'Z'``, ``'xi'``, ``'xva'``, ``'kva'``,
        ``'repo_check'``.
    """
    S_paths = gbm_result["S"]
    dW = gbm_result["dW"]
    dt = gbm_result["dt"]
    times = gbm_result["times"]
    B1 = gbm_result["B1"]
    Br = gbm_result["Br"]

    # Collateral
    C_paths = collateral_rule(Vclean_paths, rule="partial", alpha=alpha_coll)
    rbar_c_paths = compute_collateral_remuneration_rate(C_paths, r_c_lend, r_c_borrow)

    # Market price of risk
    theta = compute_market_price_of_risk(mu, r1, sigma)
    theta_paths = np.full((N_paths, N_steps + 1), theta)

    # Close-out (phi) paths
    phi_B_paths, phi_C_paths = compute_phi_paths(Vclean_paths, C_paths, R_B, R_C)

    # Terminal condition: discounted payoff
    from .contract import european_call_payoff
    payoff_T = european_call_payoff(S_paths[:, -1], K)
    terminal_Y = np.exp(-r * T) * payoff_T

    # BSDE solve
    bsde_out = bsde_solver_lsmc(
        terminal_Y=terminal_Y,
        dW=dW,
        dt=dt,
        times=times,
        theta_paths=theta_paths,
        lambda_B_paths=intensity_B_paths,
        lambda_C_paths=intensity_C_paths,
        phi_B_paths=phi_B_paths,
        phi_C_paths=phi_C_paths,
        S_paths=S_paths,
        Vclean_paths=Vclean_paths,
        C_paths=C_paths,
        tau_idx=tau_idx,
        degree=degree,
    )

    Y_paths = bsde_out["Y"]
    Z_paths = bsde_out["Z"]

    # Hedge ratios
    xi_paths = compute_hedge_ratios(Z_paths, S_paths, sigma)

    # Repo constraint check
    repo_check = check_repo_constraint(xi_paths, S_paths, B1)

    # xVA terms
    xva = compute_xva_terms(
        Y_paths=Y_paths,
        C_paths=C_paths,
        times=times,
        Br=Br,
        rf=rf,
        r_c_lend=r_c_lend,
        r_c_borrow=r_c_borrow,
        lambda_B_paths=intensity_B_paths,
        lambda_C_paths=intensity_C_paths,
        R_B=R_B,
        R_C=R_C,
    )

    # KVA
    kva = compute_kva(
        Y_paths=Y_paths,
        C_paths=C_paths,
        times=times,
        Br=Br,
        lambda_B_paths=intensity_B_paths,
        lambda_C_paths=intensity_C_paths,
    )

    return {
        "Y": Y_paths,
        "Z": Z_paths,
        "xi": xi_paths,
        "C": C_paths,
        "xva": xva,
        "kva": kva,
        "repo_check": repo_check,
    }
