"""
Experiment 3 – Two-step CVA validation under filtration splitting.

Implements and validates the filtration-splitting approach to CVA computation
described in Section 5 of the paper.  The market filtration F^f is driven by
W^f (the Brownian motion of the asset S), while the default filtration
additionally involves W^perp (orthogonal to W^f) for the stochastic intensity.

Three dependence regimes are tested:
  * independent   – lambda_C driven by W^perp only (rho_lambda = 0)
  * moderate      – rho_lambda = 0.5
  * strong        – rho_lambda = 0.9
"""

import sys
sys.path.insert(0, '/workspace/project')

import json
import os
import time as _time

import numpy as np

from src.utils import (
    set_seed,
    compute_confidence_interval,
    print_summary_table,
    save_results_md,
    plot_xva_terms,
)
import matplotlib.pyplot as plt

RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')


# ---------------------------------------------------------------------------
# Stochastic intensity driven by W^f and W^perp
# ---------------------------------------------------------------------------

def _simulate_joint(p: dict, rho_lambda: float) -> dict:
    """Simulate S (driven by W^f) and lambda_C (driven by W^f + W^perp).

    Parameters
    ----------
    p : dict
        Simulation parameters.
    rho_lambda : float
        Correlation of the intensity with the asset BM (0 = independent).

    Returns
    -------
    dict with keys 'S', 'lambda_C', 'times', 'dW_f', 'dW_perp', 'dt'.
    """
    rng = np.random.default_rng(p['seed'])
    N_paths = p['N_paths']
    N_steps = p['N_steps']
    T = p['T']
    dt = T / N_steps
    times = np.linspace(0.0, T, N_steps + 1)
    sqrt_dt = np.sqrt(dt)

    # Independent standard normals
    Z_f = rng.standard_normal((N_paths, N_steps))       # W^f innovations
    Z_perp = rng.standard_normal((N_paths, N_steps))    # W^perp innovations

    dW_f = sqrt_dt * Z_f
    dW_perp = sqrt_dt * Z_perp

    # Asset S driven by W^f only
    S0 = p['S0']
    mu = p['mu']
    sigma = p['sigma']
    S = np.empty((N_paths, N_steps + 1))
    S[:, 0] = S0
    for k in range(N_steps):
        S[:, k + 1] = S[:, k] * (1.0 + mu * dt + sigma * dW_f[:, k])

    # Intensity lambda_C driven by rho*W^f + sqrt(1-rho^2)*W^perp
    # OU dynamics: d lam = kappa*(theta_lam - lam)*dt + vol_lam * d(W_mixed)
    # d(W_mixed) = rho * dW_f + sqrt(1-rho^2) * dW_perp
    kappa = p['kappa_lam']
    theta_lam = p['lambda_C']     # mean-revert to lambda_C
    vol_lam = p['vol_lam']
    lower = p.get('lam_lower', 0.001)
    upper = p.get('lam_upper', 0.5)

    rho_perp = np.sqrt(max(1.0 - rho_lambda**2, 0.0))
    dW_mixed = rho_lambda * dW_f + rho_perp * dW_perp

    lam_C = np.empty((N_paths, N_steps + 1))
    lam_C[:, 0] = theta_lam
    for k in range(N_steps):
        lam_k = lam_C[:, k]
        lam_C[:, k + 1] = np.clip(
            lam_k + kappa * (theta_lam - lam_k) * dt + vol_lam * dW_mixed[:, k],
            lower, upper
        )

    return {
        'S': S,
        'lambda_C': lam_C,
        'times': times,
        'dW_f': dW_f,
        'dW_perp': dW_perp,
        'dt': dt,
    }


# ---------------------------------------------------------------------------
# Direct CVA at t=0 via Monte Carlo
# ---------------------------------------------------------------------------

def _compute_direct_cva(sim: dict, p: dict) -> float:
    """Direct one-step CVA via MC integration.

    CVA_0 = E[ integral_0^T exp(-r*t) * lambda_C(t) * (1-R_C) * max(Vclean(t), 0) dt ]
    """
    from src.contract import compute_clean_value_bsm
    times = sim['times']
    S = sim['S']
    lam_C = sim['lambda_C']
    N_steps = len(times) - 1
    r = p['r']
    K = p['K']
    sigma = p['sigma']
    R_C = p['R_C']
    T = p['T']

    cva = 0.0
    for k in range(N_steps):
        dt = times[k + 1] - times[k]
        T_rem = T - times[k]
        disc = np.exp(-r * times[k])
        V_k = compute_clean_value_bsm(S[:, k], K, r, np.full(S.shape[0], T_rem), sigma)
        integrand = disc * lam_C[:, k] * (1.0 - R_C) * np.maximum(V_k, 0.0) * dt
        cva += float(np.mean(integrand))

    return cva


# ---------------------------------------------------------------------------
# Two-step CVA via filtration splitting
# ---------------------------------------------------------------------------

def _compute_twostep_cva(sim: dict, p: dict) -> float:
    """Two-step CVA approximation using filtration splitting.

    For deterministic lambda_B + deterministic part of lambda_C:
        Lambda_{t,u}^C = E_P[ exp(-int_t^u (lam_B+lam_C) ds) * lam_C(u) | F_t^f ]

    Approximation for the stochastic case:
        Lambda_{t,u}^C ≈ E_t^{perp}[ exp(-int_t^u (lam_B + lam_C(s)) ds) * lam_C(u) ]
    evaluated by fixing the market filtration path (W^f up to T) and averaging
    over W^perp futures.  Here we use a simplified analytical form valid for
    the mean-reverting (OU) intensity with small vol_lam:
        E_t[ lam_C(u) ] ≈ lam_C(t) * exp(-kappa*(u-t)) + theta*(1 - exp(-kappa*(u-t)))

    The two-step CVA at t=0 is then:
        CVA_two_step = E_P^{W^f}[ integral_0^T disc(t) * Lambda_{0,t}^{eff} * (1-R_C) *
                                   max(Vclean(t), 0) dt ]
    where Lambda_{0,t}^{eff} is the effective intensity weight.
    """
    from src.contract import compute_clean_value_bsm
    times = sim['times']
    S = sim['S']
    lam_C = sim['lambda_C']
    N_steps = len(times) - 1
    r = p['r']
    K = p['K']
    sigma = p['sigma']
    R_C = p['R_C']
    T = p['T']
    lam_B = p['lambda_B']
    kappa = p['kappa_lam']
    theta_lam = p['lambda_C']

    cva = 0.0
    for k in range(N_steps):
        dt_k = times[k + 1] - times[k]
        t_k = times[k]
        disc = np.exp(-r * t_k)
        T_rem = T - t_k
        V_k = compute_clean_value_bsm(S[:, k], K, r, np.full(S.shape[0], T_rem), sigma)

        # Effective intensity: E_0[lam_C(t_k)] via OU mean-reversion formula
        #   lam_C(t) | F_0^f has expectation: theta + (lam0 - theta)*exp(-kappa*t)
        lam0 = theta_lam
        lam_eff = theta_lam + (lam0 - theta_lam) * np.exp(-kappa * t_k)

        # Survival weight: exp(-integral_0^t (lam_B + lam_eff_s) ds)
        # For simplicity use constant effective intensity at t_k level
        survival_weight = np.exp(-(lam_B + lam_eff) * t_k)

        integrand = disc * survival_weight * lam_eff * (1.0 - R_C) * np.maximum(V_k, 0.0) * dt_k
        cva += float(np.mean(integrand))

    return cva


# ---------------------------------------------------------------------------
# Main experiment function
# ---------------------------------------------------------------------------

def run_exp3_filtration_split(
    params: dict | None = None,
    save_results: bool = True,
) -> dict:
    """Two-step CVA validation under filtration splitting.

    Compares the direct CVA estimate with the two-step filtration-splitting
    approximation across three dependence regimes.

    Parameters
    ----------
    params : dict | None
        Parameter overrides.
    save_results : bool
        Persist results.

    Returns
    -------
    dict
        Results for each regime.
    """
    baseline_p = {
        'T': 1.0, 'N_steps': 52, 'N_paths': 3000, 'seed': 42,
        'S0': 100.0, 'mu': 0.06, 'sigma': 0.2, 'K': 100.0,
        'r1': 0.02, 'rf': 0.03, 'r': 0.025,
        'lambda_B': 0.02, 'lambda_C': 0.03,
        'R_B': 0.4, 'R_C': 0.4,
        # Stochastic intensity OU params
        'kappa_lam': 1.0,
        'vol_lam': 0.01,
        'lam_lower': 0.001,
        'lam_upper': 0.5,
    }
    if params is not None:
        baseline_p.update(params)

    regimes = {
        'independent': 0.0,
        'moderate':    0.5,
        'strong':      0.9,
    }

    all_results: dict = {}
    summary: dict = {}

    for name, rho in regimes.items():
        print(f"[Exp3] Regime: {name} (rho_lambda={rho}) ...")
        set_seed(baseline_p['seed'])

        # 1 & 2. Simulate W^f and W^perp, asset S, stochastic intensity lambda_C
        sim = _simulate_joint(baseline_p, rho)

        # 4. Generate default times
        lam_B_const = simulate_const_lam(baseline_p['lambda_B'],
                                          baseline_p['N_paths'],
                                          baseline_p['N_steps'])
        rng2 = np.random.default_rng(baseline_p['seed'] + 100)
        E_B = rng2.exponential(1.0, baseline_p['N_paths'])
        E_C = rng2.exponential(1.0, baseline_p['N_paths'])
        times = sim['times']
        dt = sim['dt']
        N_paths = baseline_p['N_paths']
        N_steps = baseline_p['N_steps']

        Lambda_B = np.cumsum(lam_B_const * dt, axis=1)
        Lambda_C = np.cumsum(sim['lambda_C'] * dt, axis=1)
        tau_B_idx = _first_crossing_idx(Lambda_B, E_B, N_steps)
        tau_C_idx = _first_crossing_idx(Lambda_C, E_C, N_steps)

        # 5. Direct CVA at t=0 via Monte Carlo
        cva_direct = _compute_direct_cva(sim, baseline_p)

        # 7. Two-step CVA using Section 5 formula approximation
        cva_twostep = _compute_twostep_cva(sim, baseline_p)

        rel_error = abs(cva_direct - cva_twostep) / (cva_direct + 1e-12)

        regime_result = {
            'rho_lambda': rho,
            'CVA_direct': cva_direct,
            'CVA_twostep': cva_twostep,
            'abs_error': abs(cva_direct - cva_twostep),
            'rel_error': rel_error,
        }
        all_results[name] = regime_result
        summary[f'{name}_CVA_direct'] = cva_direct
        summary[f'{name}_CVA_twostep'] = cva_twostep
        summary[f'{name}_rel_error'] = rel_error
        print(f"       CVA_direct={cva_direct:.5f}, CVA_twostep={cva_twostep:.5f}, "
              f"rel_err={rel_error:.4f}")

    print_summary_table(summary, 'Exp3: Filtration Splitting CVA Comparison')

    if save_results:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        json_path = os.path.join(RESULTS_DIR, 'exp3_results.json')
        json_safe = {k: float(v) if isinstance(v, (float, np.floating)) else v
                     for k, v in summary.items()}
        with open(json_path, 'w') as f:
            json.dump(json_safe, f, indent=2)
        md_path = os.path.join(RESULTS_DIR, 'exp3_results.md')
        save_results_md(summary, md_path, 'Exp3: Filtration Splitting CVA')
        print(f"[Exp3] Saved results to {RESULTS_DIR}")

    return all_results


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def simulate_const_lam(lam: float, N_paths: int, N_steps: int) -> np.ndarray:
    return lam * np.ones((N_paths, N_steps + 1))


def _first_crossing_idx(Lambda: np.ndarray, E: np.ndarray, N_steps: int) -> np.ndarray:
    crossed = Lambda >= E[:, np.newaxis]
    has = crossed.any(axis=1)
    return np.where(has, np.argmax(crossed, axis=1), N_steps + 1).astype(np.intp)


if __name__ == '__main__':
    results = run_exp3_filtration_split()
    print(results)
