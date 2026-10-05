"""
Experiment 2 – Multi-asset XVA scaling.

Scales the core XVA computation to d-asset correlated GBM basket calls,
studies how xVA terms grow with dimension and how correlation affects them.

Baseline: T=1, N_steps=52, N_paths=3000, d in [2, 5], correlation=0.3
"""

import sys
sys.path.insert(0, '/workspace/project')

import json
import os
import time as _time

import numpy as np

from src.market_models import (
    simulate_multi_asset_gbm,
    simulate_intensity_constant,
    compute_market_price_of_risk,
)
from src.defaults import generate_default_times
from src.contract import (
    basket_call_payoff,
    collateral_rule,
    compute_collateral_remuneration_rate,
)
from src.bsde_solver import bsde_solver_multi_asset
from src.bsde_xva import (
    compute_phi_paths,
    compute_hedge_ratios_multi,
    compute_xva_terms,
    compute_kva,
)
from src.utils import (
    set_seed,
    print_summary_table,
    save_results_md,
    plot_xva_terms,
)
import matplotlib.pyplot as plt

RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')


# ---------------------------------------------------------------------------
# Basket clean value (Monte Carlo approximation for multi-asset)
# ---------------------------------------------------------------------------

def basket_clean_value_mc(
    S_paths: np.ndarray,
    weights: np.ndarray,
    K: float,
    r: float,
    T_remaining: float,
    N_inner: int = 200,
    seed: int = 0,
) -> np.ndarray:
    """Estimate basket call clean values via nested Monte Carlo.

    For each current state ``S_paths[:, k, :]`` (at time step k), this
    function generates ``N_inner`` forward paths and averages the discounted
    payoff.  Returns a (N_paths,) array.
    """
    rng = np.random.default_rng(seed)
    N_paths, d = S_paths.shape
    if T_remaining <= 0.0:
        basket = S_paths @ weights
        return np.maximum(basket - K, 0.0)

    # Simplified: GBM log-normal approximation
    # Under risk-neutral Q with drift r and given sigma_vec = 0.2 per asset
    sigma = 0.2
    Z = rng.standard_normal((N_paths, N_inner, d))
    log_growth = (r - 0.5 * sigma**2) * T_remaining + sigma * np.sqrt(T_remaining) * Z
    S_T = S_paths[:, np.newaxis, :] * np.exp(log_growth)   # (N_paths, N_inner, d)
    baskets_T = S_T @ weights                               # (N_paths, N_inner)
    payoffs = np.maximum(baskets_T - K, 0.0)
    disc_payoffs = np.exp(-r * T_remaining) * payoffs
    return np.mean(disc_payoffs, axis=1)


# ---------------------------------------------------------------------------
# Single-dimension run
# ---------------------------------------------------------------------------

def _run_dimension(d: int, p: dict, corr: float) -> dict:
    """Run a complete XVA computation for a *d*-asset basket call.

    Returns summary scalars.
    """
    set_seed(p['seed'])
    N_paths = p['N_paths']
    N_steps = p['N_steps']
    T = p['T']
    K = p['K']
    r = p['r']
    r1 = p.get('r1', 0.02)
    rf = p['rf']
    mu = p.get('mu', 0.06)
    sigma = p.get('sigma', 0.2)
    R_B = p['R_B']
    R_C = p['R_C']
    alpha_coll = p['alpha_coll']
    r_c_lend = p['r_c_lend']
    r_c_borrow = p['r_c_borrow']
    lambda_B = p['lambda_B']
    lambda_C = p['lambda_C']

    S0_vec = np.full(d, p['S0'])
    mu_vec = np.full(d, mu)
    sigma_vec = np.full(d, sigma)
    r1_vec = np.full(d, r1)
    weights = np.ones(d) / d                 # equal-weight basket

    # Correlation matrix
    corr_mat = corr * np.ones((d, d)) + (1 - corr) * np.eye(d)

    t0 = _time.perf_counter()

    # a. Simulate multi-asset GBM
    gbm = simulate_multi_asset_gbm(
        S0_vec=S0_vec, mu_vec=mu_vec, sigma_vec=sigma_vec,
        corr_mat=corr_mat, r1_vec=r1_vec, rf=rf, r=r,
        T=T, N_steps=N_steps, N_paths=N_paths, seed=p['seed']
    )
    S_paths = gbm['S']      # (N_paths, N_steps+1, d)
    dW = gbm['dW']          # (N_paths, N_steps, d)
    dt = gbm['dt']
    times = gbm['times']
    Br = gbm['Br']

    # b. Compute basket clean value at each node using MC approximation
    Vclean_paths = np.zeros((N_paths, N_steps + 1))
    for k in range(N_steps + 1):
        T_rem = T - times[k]
        Vclean_paths[:, k] = basket_clean_value_mc(
            S_paths[:, k, :], weights, K, r, T_rem, N_inner=200, seed=p['seed'] + k
        )

    # c. Default simulation
    intensity_B = simulate_intensity_constant(lambda_B, T, N_steps, N_paths)
    intensity_C = simulate_intensity_constant(lambda_C, T, N_steps, N_paths)
    tau_B_idx, tau_C_idx, tau_idx = generate_default_times(
        intensity_B, intensity_C, dt, seed=p['seed'] + 1
    )

    # d. Collateral
    C_paths = collateral_rule(Vclean_paths, rule='partial', alpha=alpha_coll)
    rbar_c_paths = compute_collateral_remuneration_rate(C_paths, r_c_lend, r_c_borrow)

    # e. Close-out paths
    phi_B_paths, phi_C_paths = compute_phi_paths(Vclean_paths, C_paths, R_B, R_C)

    # f. Terminal payoff
    payoff_T = basket_call_payoff(S_paths[:, -1, :], weights, K)
    terminal_Y = np.exp(-r * T) * payoff_T

    # Market price of risk (per asset, constant)
    theta_vec = compute_market_price_of_risk(mu_vec, r1_vec, sigma_vec)   # (d,)

    # g. BSDE solve (multi-asset)
    bsde_out = bsde_solver_multi_asset(
        terminal_Y=terminal_Y,
        dW_matrix=dW,
        dt=dt,
        times=times,
        theta_vec=theta_vec,
        lambda_B_paths=intensity_B,
        lambda_C_paths=intensity_C,
        phi_B_paths=phi_B_paths,
        phi_C_paths=phi_C_paths,
        S_matrix=S_paths,
        Vclean_paths=Vclean_paths,
        C_paths=C_paths,
        tau_idx=tau_idx,
        degree=p.get('degree', 2),
    )
    Y_paths = bsde_out['Y']
    Z_paths = bsde_out['Z']

    elapsed = _time.perf_counter() - t0

    # h. Hedge ratios componentwise
    xi_paths = compute_hedge_ratios_multi(Z_paths, S_paths, sigma_vec)

    # i. Check repo constraints for each asset
    S_left = S_paths[:, :-1, :]
    B1_left = gbm['B1'][:, :-1]                     # (d, N_steps)
    repo_residuals = []
    for i in range(d):
        stock_exp_i = xi_paths[:, :, i] * S_left[:, :, i]
        repo_exp_i = -xi_paths[:, :, i] * B1_left[i]
        mean_abs = np.mean(np.abs(stock_exp_i)) + 1e-12
        repo_residuals.append(float(np.mean(np.abs(stock_exp_i + repo_exp_i)) / mean_abs))

    # j. xVA terms
    xva = compute_xva_terms(
        Y_paths=Y_paths, C_paths=C_paths, times=times, Br=Br,
        rf=rf, r_c_lend=r_c_lend, r_c_borrow=r_c_borrow,
        lambda_B_paths=intensity_B, lambda_C_paths=intensity_C,
        R_B=R_B, R_C=R_C,
    )

    return {
        'd': d,
        'corr': corr,
        'Y0': float(np.mean(Y_paths[:, 0])),
        'CVA': xva['CVA'],
        'DVA': xva['DVA'],
        'FVA': xva['FVA'],
        'CollVA': xva['CollVA'],
        'XVA_total': xva['XVA_total'],
        'repo_residual_mean': float(np.mean(repo_residuals)),
        'elapsed_s': elapsed,
        '_xva_profiles': xva,
        '_times': times,
    }


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_exp2_multi_asset(
    d_list: list[int] | None = None,
    params: dict | None = None,
    save_results: bool = True,
) -> dict:
    """Run multi-asset XVA scaling experiment.

    Parameters
    ----------
    d_list : list[int] | None
        Dimensions to test.  Default ``[2, 5]``.
    params : dict | None
        Parameter overrides.
    save_results : bool
        Persist results and plots.

    Returns
    -------
    dict
        Nested results keyed by dimension then correlation.
    """
    if d_list is None:
        d_list = [2, 5]

    baseline_p = {
        'T': 1.0, 'N_steps': 52, 'N_paths': 3000, 'seed': 42,
        'S0': 100.0, 'mu': 0.06, 'sigma': 0.2, 'K': 100.0,
        'r1': 0.02, 'rf': 0.03, 'r': 0.025,
        'lambda_B': 0.02, 'lambda_C': 0.03,
        'R_B': 0.4, 'R_C': 0.4,
        'alpha_coll': 0.5, 'r_c_lend': 0.015, 'r_c_borrow': 0.025,
        'degree': 2,
    }
    if params is not None:
        baseline_p.update(params)

    corr_values = [0.0, 0.3, 0.7]       # sensitivity to correlation
    all_results: dict = {}

    for d in d_list:
        all_results[d] = {}
        for corr in corr_values:
            print(f"[Exp2] d={d}, corr={corr:.1f} ...")
            res = _run_dimension(d, baseline_p, corr)
            all_results[d][corr] = res
            print(f"       Y0={res['Y0']:.4f}, CVA={res['CVA']:.4f}, "
                  f"elapsed={res['elapsed_s']:.1f}s")

    # Compile scalar summary
    summary = {}
    for d in d_list:
        for corr in corr_values:
            key = f'd{d}_corr{corr:.1f}'
            r = all_results[d][corr]
            summary[f'{key}_Y0'] = r['Y0']
            summary[f'{key}_CVA'] = r['CVA']
            summary[f'{key}_DVA'] = r['DVA']
            summary[f'{key}_XVA'] = r['XVA_total']
            summary[f'{key}_elapsed'] = r['elapsed_s']

    print_summary_table(summary, 'Exp2: Multi-Asset XVA Scaling')

    if save_results:
        os.makedirs(RESULTS_DIR, exist_ok=True)

        json_path = os.path.join(RESULTS_DIR, 'exp2_results.json')
        json_safe = {k: float(v) if isinstance(v, (float, np.floating)) else v
                     for k, v in summary.items()}
        with open(json_path, 'w') as f:
            json.dump(json_safe, f, indent=2)

        md_path = os.path.join(RESULTS_DIR, 'exp2_results.md')
        save_results_md(summary, md_path, 'Exp2: Multi-Asset XVA Scaling')

        # Plot xVA profiles for last d, baseline correlation
        d_last = d_list[-1]
        corr_base = 0.3
        r_plot = all_results[d_last].get(corr_base, all_results[d_last][corr_values[0]])
        xp = r_plot['_xva_profiles']
        fig = plot_xva_terms(
            r_plot['_times'],
            xp['CVA_profile'], xp['DVA_profile'],
            xp['CollVA_profile'], xp['FVA_profile'],
            title=f'Exp2: xVA Profiles d={d_last}, corr={corr_base:.1f}',
            save_path=os.path.join(RESULTS_DIR, f'exp2_xva_d{d_last}.png'),
        )
        plt.close(fig)
        print(f"[Exp2] Saved results to {RESULTS_DIR}")

    return all_results


if __name__ == '__main__':
    results = run_exp2_multi_asset(d_list=[2, 5])
    print(results)
