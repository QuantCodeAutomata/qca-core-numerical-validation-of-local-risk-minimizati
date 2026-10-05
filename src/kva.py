"""
Capital Valuation Adjustment (KVA) via the cost-process Expected Shortfall.

The KVA is the present value of the hurdle-rate return on regulatory /
economic capital required to support the residual (un-hedgeable) risk
carried by the local risk-minimisation strategy.

The formula implemented is:

    KVA_0 = E_Q[ ∫_0^{τ ∧ T}  (Br_0 / Br_u)  *  h
                                * ES_α[ ΔC_{u, Δt} | G_u ]  du ]

where
  * ``h``           is the capital hurdle rate,
  * ``ES_α``        is the conditional Expected Shortfall at level ``α``,
  * ``ΔC_{u,Δt}``  = ``C_{u+Δt} − C_u``  is the cost-process increment
                    over horizon ``Δt``,
  * ``G_u``         is the pre-default filtration at time *u*.

The conditional ES is approximated cross-sectionally: at each time *t* we
treat the distribution of ``ΔC_{t, Δt}`` across alive Monte Carlo paths as
a sample from the conditional distribution given ``G_t``.

References
----------
Green, Kenyon, Dennis (2014): "KVA: Capital Valuation Adjustment".
"""

from __future__ import annotations

import itertools

import numpy as np


# ---------------------------------------------------------------------------
# Expected Shortfall
# ---------------------------------------------------------------------------

def compute_conditional_es(
    cost_increments: np.ndarray,
    alpha: float = 0.95,
    method: str = "empirical",
) -> float:
    """Conditional Expected Shortfall (ES / CVaR) at confidence level *α*.

    Computes the mean of the worst ``(1 − α)`` fraction of observations,

        ES_α = E[ X | X ≥ VaR_α ]

    where ``VaR_α`` is the ``α``-quantile of ``cost_increments``.

    Parameters
    ----------
    cost_increments:
        Sample of cost-process increments, shape ``(N_paths,)``.
    alpha:
        Confidence level, e.g. ``0.95`` for 95 % ES.
    method:
        Only ``'empirical'`` is currently supported (sorted tail average).

    Returns
    -------
    float
        Scalar ES estimate.
    """
    n = len(cost_increments)
    if n == 0:
        return 0.0

    sorted_inc = np.sort(cost_increments)          # ascending

    # Index of the VaR_alpha quantile (first index in the tail)
    k = int(np.floor(alpha * n))
    k = min(k, n - 1)                             # safety clip

    tail = sorted_inc[k:]
    return float(tail.mean()) if len(tail) > 0 else float(sorted_inc[-1])


# ---------------------------------------------------------------------------
# Core KVA calculation
# ---------------------------------------------------------------------------

def compute_kva_0(
    cost_process: np.ndarray,
    Br_paths: np.ndarray,
    tau_idx: np.ndarray,
    dt: float,
    times: np.ndarray,
    alpha: float = 0.95,
    hurdle_rate: float = 0.1,
    Delta_t_steps: int = 1,
    N_steps: int | None = None,
) -> dict[str, object]:
    """Estimate KVA at time 0 via direct Monte Carlo.

    Algorithm:
      1. For each time step *t* (0 to ``N_steps − 1``):
         a. Identify alive paths: ``tau_idx > t``.
         b. Compute cost-process increments over horizon ``Δt`` steps:
            ``ΔC_{n,t} = C[n, min(t+Δt, N_steps)] − C[n, t]``.
         c. Compute cross-sectional ES_α of {ΔC_{n,t} : n alive}.
         d. KVA integrand at *t*: ``mean_{alive}(Br_0 / Br_t) * h * ES_t * dt``.
      2. ``KVA_0 = ∑_t`` integrand_t.

    Parameters
    ----------
    cost_process:
        Cost process paths, shape ``(N_paths, N_steps+1)``.
    Br_paths:
        Risk-free discount bond, shape ``(N_paths, N_steps+1)``.
    tau_idx:
        Default time indices, shape ``(N_paths,)``.
    dt:
        Time-step size.
    times:
        Time grid, shape ``(N_steps+1,)``.
    alpha:
        ES confidence level.
    hurdle_rate:
        Capital hurdle rate *h*.
    Delta_t_steps:
        Horizon for the cost increment in time steps.
    N_steps:
        Number of time steps; inferred from ``cost_process`` if *None*.

    Returns
    -------
    dict
        ``'KVA_0'``                : scalar KVA at time 0.
        ``'es_profile'``           : ES_α per time step, shape ``(N_steps,)``.
        ``'kva_integrand_profile'``: KVA integrand per step, shape ``(N_steps,)``.
    """
    if N_steps is None:
        N_steps = cost_process.shape[1] - 1

    es_profile = np.zeros(N_steps)
    integrand_profile = np.zeros(N_steps)

    for t in range(N_steps):
        alive = tau_idx > t
        n_alive = int(alive.sum())
        if n_alive == 0:
            continue

        t_end = min(t + Delta_t_steps, N_steps)
        delta_C = cost_process[alive, t_end] - cost_process[alive, t]

        es_t = compute_conditional_es(delta_C, alpha=alpha)
        es_profile[t] = es_t

        # Discounted KVA integrand at this step (average over alive paths)
        discount = Br_paths[alive, 0] / Br_paths[alive, t]
        mean_discount = float(discount.mean())

        integrand_profile[t] = mean_discount * hurdle_rate * es_t * dt

    kva_0 = float(integrand_profile.sum())

    return {
        "KVA_0": kva_0,
        "es_profile": es_profile,
        "kva_integrand_profile": integrand_profile,
    }


# ---------------------------------------------------------------------------
# KVA time profile
# ---------------------------------------------------------------------------

def compute_kva_time_profile(
    cost_process: np.ndarray,
    Br_paths: np.ndarray,
    tau_idx: np.ndarray,
    dt: float,
    times: np.ndarray,
    alpha: float = 0.95,
    hurdle_rate: float = 0.1,
    Delta_t_steps: int = 1,
) -> np.ndarray:
    """Approximate KVA value at each time step (remaining capital cost).

    For each time *t*, the KVA-at-*t* is the sum of future KVA integrands
    from *t* onwards, discounted back to *t*:

        KVA_t ≈ ∑_{s ≥ t} (Br_t / Br_s) * h * ES_α(ΔC_{s, Δt}) * dt

    averaged over alive paths.

    Parameters
    ----------
    cost_process:
        Cost process paths, shape ``(N_paths, N_steps+1)``.
    Br_paths:
        Risk-free discount bond, shape ``(N_paths, N_steps+1)``.
    tau_idx:
        Default time indices, shape ``(N_paths,)``.
    dt:
        Time-step size.
    times:
        Time grid, shape ``(N_steps+1,)``.
    alpha:
        ES confidence level.
    hurdle_rate:
        Capital hurdle rate.
    Delta_t_steps:
        Cost-increment horizon in steps.

    Returns
    -------
    np.ndarray
        KVA time profile, shape ``(N_steps+1,)``.
    """
    N_steps = cost_process.shape[1] - 1

    # First compute the forward integrand at each step
    kva_result = compute_kva_0(
        cost_process, Br_paths, tau_idx, dt, times,
        alpha=alpha, hurdle_rate=hurdle_rate,
        Delta_t_steps=Delta_t_steps, N_steps=N_steps,
    )
    integrand = kva_result["kva_integrand_profile"]   # (N_steps,)

    # KVA at time t = sum of future integrands re-discounted to t
    kva_profile = np.zeros(N_steps + 1)
    for t in range(N_steps - 1, -1, -1):
        alive = tau_idx > t
        n_alive = int(alive.sum())
        if n_alive == 0:
            kva_profile[t] = 0.0
            continue
        # Re-discount future integrands from their time s to time t
        remaining = 0.0
        for s in range(t, N_steps):
            alive_s = tau_idx > s
            if alive_s.sum() == 0:
                continue
            # Average ratio Br_t / Br_s over paths alive at both t and s
            both_alive = alive & alive_s
            if both_alive.sum() == 0:
                continue
            rediscount = float(
                (Br_paths[both_alive, t] / Br_paths[both_alive, s]).mean()
            )
            remaining += rediscount * integrand[s]
        kva_profile[t] = remaining

    return kva_profile


# ---------------------------------------------------------------------------
# Sensitivity analysis
# ---------------------------------------------------------------------------

def kva_sensitivity_analysis(
    cost_process: np.ndarray,
    Br_paths: np.ndarray,
    tau_idx: np.ndarray,
    dt: float,
    times: np.ndarray,
    alpha_list: list[float],
    hurdle_rate_list: list[float],
    Delta_t_steps_list: list[int],
) -> dict[tuple, dict]:
    """Run KVA over a grid of (alpha, hurdle_rate, Delta_t_steps) parameters.

    Parameters
    ----------
    cost_process:
        Cost process paths, shape ``(N_paths, N_steps+1)``.
    Br_paths:
        Risk-free discount bond, shape ``(N_paths, N_steps+1)``.
    tau_idx:
        Default time indices, shape ``(N_paths,)``.
    dt:
        Time-step size.
    times:
        Time grid, shape ``(N_steps+1,)``.
    alpha_list:
        Confidence levels to evaluate.
    hurdle_rate_list:
        Hurdle rates to evaluate.
    Delta_t_steps_list:
        Increment horizons (in time steps) to evaluate.

    Returns
    -------
    dict
        Keys are ``(alpha, hurdle_rate, Delta_t_steps)`` tuples.
        Values are the dicts returned by :func:`compute_kva_0`.
    """
    N_steps = cost_process.shape[1] - 1
    results: dict[tuple, dict] = {}

    for alpha, h, dts in itertools.product(
        alpha_list, hurdle_rate_list, Delta_t_steps_list
    ):
        key = (alpha, h, dts)
        results[key] = compute_kva_0(
            cost_process, Br_paths, tau_idx, dt, times,
            alpha=alpha, hurdle_rate=h,
            Delta_t_steps=dts, N_steps=N_steps,
        )

    return results
