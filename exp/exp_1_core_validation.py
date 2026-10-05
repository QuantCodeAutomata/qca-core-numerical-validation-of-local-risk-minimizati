"""
Experiment 1 – Core one-asset XVA validation via local risk-minimisation.

Baseline parameters:
  T=1.0, N_steps=52 (weekly), N_paths=5000, seed=42
  S0=100, mu=0.06, sigma=0.2, K=100
  r1=0.02, rf=0.03, r=0.025
  lambda_B=0.02, lambda_C=0.03
  R_B=0.4, R_C=0.4
  alpha_coll=0.5
  r_c_lend=0.015, r_c_borrow=0.025
"""

import sys
sys.path.insert(0, '/workspace/project')

import json
import os
import time as _time

import numpy as np

from src.market_models import (
    simulate_gbm,
    simulate_intensity_constant,
    compute_market_price_of_risk,
)
from src.defaults import generate_default_times
from src.contract import (
    european_call_payoff,
    compute_clean_value_bsm,
    collateral_rule,
    compute_collateral_remuneration_rate,
    compute_closeout,
    compute_closeout_exposure,
)
from src.bsde_solver import bsde_solver_lsmc
from src.bsde_xva import (
    compute_phi_paths,
    compute_hedge_ratios,
    check_repo_constraint,
    compute_xva_terms,
    compute_kva,
)
from src.utils import (
    set_seed,
    compute_confidence_interval,
    plot_paths,
    plot_xva_terms,
    print_summary_table,
    save_results_md,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')


# ---------------------------------------------------------------------------
# Default parameters
# ---------------------------------------------------------------------------

BASELINE_PARAMS = {
    # Horizon and simulation
    'T': 1.0,
    'N_steps': 52,
    'N_paths': 5000,
    'seed': 42,
    # Asset
    'S0': 100.0,
    'mu': 0.06,
    'sigma': 0.2,
    'K': 100.0,
    # Rates
    'r1': 0.02,
    'rf': 0.03,
    'r': 0.025,
    # Credit
    'lambda_B': 0.02,
    'lambda_C': 0.03,
    'R_B': 0.4,
    'R_C': 0.4,
    # Collateral
    'alpha_coll': 0.5,
    'r_c_lend': 0.015,
    'r_c_borrow': 0.025,
    # LSMC
    'degree': 2,
}


# ---------------------------------------------------------------------------
# Core helper: build all ingredients and run BSDE + xVA
# ---------------------------------------------------------------------------

def _run_single(p: dict) -> dict:
    """Run one full XVA computation with parameters *p*."""
    set_seed(p['seed'])

    # 1. Simulate GBM paths
    gbm = simulate_gbm(
        S0=p['S0'], mu=p['mu'], sigma=p['sigma'],
        r1=p['r1'], rf=p['rf'], r=p['r'],
        T=p['T'], N_steps=p['N_steps'], N_paths=p['N_paths'],
        seed=p['seed'],
    )
    S_paths = gbm['S']
    dW = gbm['dW']
    dt = gbm['dt']
    times = gbm['times']
    B1 = gbm['B1']
    Br = gbm['Br']

    # 2. Simulate constant intensities and generate defaults
    intensity_B = simulate_intensity_constant(p['lambda_B'], p['T'], p['N_steps'], p['N_paths'])
    intensity_C = simulate_intensity_constant(p['lambda_C'], p['T'], p['N_steps'], p['N_paths'])

    tau_B_idx, tau_C_idx, tau_idx = generate_default_times(
        intensity_B, intensity_C, dt, seed=p['seed'] + 1
    )

    # 3. Compute clean value via Black-Scholes at each time step
    #    Vclean[i, k] = BSM call price at (t_k, S[i,k]) with remaining time T - t_k
    T_remaining = p['T'] - times            # (N_steps+1,)
    # Broadcast: S_paths (N_paths, N_steps+1), T_remaining (N_steps+1,)
    Vclean_paths = compute_clean_value_bsm(
        S_paths, p['K'], p['r'], T_remaining, p['sigma'], option_type='call'
    )

    # 4. Set up collateral (partial, alpha=0.5)
    C_paths = collateral_rule(Vclean_paths, rule='partial', alpha=p['alpha_coll'])

    # 5. Compute collateral remuneration rate
    rbar_c_paths = compute_collateral_remuneration_rate(C_paths, p['r_c_lend'], p['r_c_borrow'])

    # 6. Build A^{R,C}: terminal payoff for surviving paths
    payoff_T = european_call_payoff(S_paths[:, -1], p['K'])

    # 7. Define phi_B and phi_C as close-out exposures (Q - C_tau)
    #    phi_C = C + R_C*(Vclean-C)^+ - (Vclean-C)^-
    #    phi_B = C + (Vclean-C)^+ - R_B*(Vclean-C)^-
    phi_B_paths, phi_C_paths = compute_phi_paths(
        Vclean_paths, C_paths, p['R_B'], p['R_C']
    )

    # 8. Set terminal BSDE condition: discounted payoff adjusted for defaults
    terminal_Y = np.exp(-p['r'] * p['T']) * payoff_T

    # Market price of risk
    theta = compute_market_price_of_risk(p['mu'], p['r1'], p['sigma'])
    theta_paths = np.full((p['N_paths'], p['N_steps'] + 1), theta)

    # 9. Solve BSDE via LSMC
    t0 = _time.perf_counter()
    bsde_out = bsde_solver_lsmc(
        terminal_Y=terminal_Y,
        dW=dW,
        dt=dt,
        times=times,
        theta_paths=theta_paths,
        lambda_B_paths=intensity_B,
        lambda_C_paths=intensity_C,
        phi_B_paths=phi_B_paths,
        phi_C_paths=phi_C_paths,
        S_paths=S_paths,
        Vclean_paths=Vclean_paths,
        C_paths=C_paths,
        tau_idx=tau_idx,
        degree=p['degree'],
    )
    elapsed = _time.perf_counter() - t0

    Y_paths = bsde_out['Y']
    Z_paths = bsde_out['Z']

    # 10. Compute hedge ratios and check repo constraint
    xi_paths = compute_hedge_ratios(Z_paths, S_paths, p['sigma'])
    repo_check = check_repo_constraint(xi_paths, S_paths, B1)

    # 11. Compute FS decomposition
    V0_bs = float(compute_clean_value_bsm(
        np.array([p['S0']]), p['K'], p['r'],
        np.array([p['T']]), p['sigma'], option_type='call'
    )[0])
    Y0_bsde = float(np.mean(Y_paths[:, 0]))

    # 12. Compute xVA terms via Monte Carlo
    xva = compute_xva_terms(
        Y_paths=Y_paths,
        C_paths=C_paths,
        times=times,
        Br=Br,
        rf=p['rf'],
        r_c_lend=p['r_c_lend'],
        r_c_borrow=p['r_c_borrow'],
        lambda_B_paths=intensity_B,
        lambda_C_paths=intensity_C,
        R_B=p['R_B'],
        R_C=p['R_C'],
    )

    # KVA
    kva = compute_kva(
        Y_paths=Y_paths,
        C_paths=C_paths,
        times=times,
        Br=Br,
        lambda_B_paths=intensity_B,
        lambda_C_paths=intensity_C,
    )

    Y0_decomp = V0_bs + xva['XVA_total']

    return {
        'V0_bs': V0_bs,
        'Y0_bsde': Y0_bsde,
        'Y0_decomp': Y0_decomp,
        'residual': Y0_bsde - Y0_decomp,
        'CVA': xva['CVA'],
        'DVA': xva['DVA'],
        'FVA': xva['FVA'],
        'CollVA': xva['CollVA'],
        'XVA_total': xva['XVA_total'],
        'KVA': kva['KVA'],
        'repo_residual': repo_check['residual_mean'],
        'elapsed_s': elapsed,
        # paths for plotting
        '_S_paths': S_paths,
        '_Y_paths': Y_paths,
        '_times': times,
        '_xva_profiles': xva,
    }


# ---------------------------------------------------------------------------
# Special case: no-default
# ---------------------------------------------------------------------------

def _run_no_default(p: dict) -> dict:
    """Special case with lambda_B = lambda_C = 0."""
    p2 = dict(p)
    p2['lambda_B'] = 0.0
    p2['lambda_C'] = 0.0
    res = _run_single(p2)
    return {'V0_bs': res['V0_bs'], 'Y0_bsde': res['Y0_bsde'],
            'CVA': res['CVA'], 'DVA': res['DVA']}


# ---------------------------------------------------------------------------
# Special case: no-spread
# ---------------------------------------------------------------------------

def _run_no_spread(p: dict) -> dict:
    """Special case with rf = r and rbar_c = rf (no funding spread)."""
    p2 = dict(p)
    p2['rf'] = p['r']
    p2['r_c_lend'] = p['r']
    p2['r_c_borrow'] = p['r']
    res = _run_single(p2)
    return {'V0_bs': res['V0_bs'], 'Y0_bsde': res['Y0_bsde'],
            'FVA': res['FVA'], 'CollVA': res['CollVA']}


# ---------------------------------------------------------------------------
# Main experiment function
# ---------------------------------------------------------------------------

def run_exp1_core(params: dict | None = None, save_results: bool = True) -> dict:
    """Run the core one-asset XVA validation experiment.

    Parameters
    ----------
    params : dict | None
        Override any key from ``BASELINE_PARAMS``.  ``None`` uses all defaults.
    save_results : bool
        Write JSON and Markdown results to ``results/`` and save plots.

    Returns
    -------
    dict
        Summary dict with scalar xVA terms, diagnostics, and special cases.
    """
    p = dict(BASELINE_PARAMS)
    if params is not None:
        p.update(params)

    print(f"[Exp1] Running with N_paths={p['N_paths']}, N_steps={p['N_steps']} ...")

    # --- Baseline run ---
    baseline = _run_single(p)

    # 13. Diagnostics
    ci_mean, ci_lo, ci_hi = compute_confidence_interval(
        baseline['_Y_paths'][:, 0]
    )

    # 14. Special cases
    print("[Exp1] Running no-default special case ...")
    sc_no_default = _run_no_default(p)
    print("[Exp1] Running no-spread special case ...")
    sc_no_spread = _run_no_spread(p)

    # Compile results
    results = {
        'V0_bs': baseline['V0_bs'],
        'Y0_bsde': baseline['Y0_bsde'],
        'Y0_decomp': baseline['Y0_decomp'],
        'residual': baseline['residual'],
        'CVA': baseline['CVA'],
        'DVA': baseline['DVA'],
        'FVA': baseline['FVA'],
        'CollVA': baseline['CollVA'],
        'XVA_total': baseline['XVA_total'],
        'KVA': baseline['KVA'],
        'repo_residual': baseline['repo_residual'],
        'elapsed_s': baseline['elapsed_s'],
        'CI_mean': ci_mean,
        'CI_lower': ci_lo,
        'CI_upper': ci_hi,
        # Special cases
        'sc_no_default_Y0': sc_no_default['Y0_bsde'],
        'sc_no_default_CVA': sc_no_default['CVA'],
        'sc_no_default_DVA': sc_no_default['DVA'],
        'sc_no_spread_Y0': sc_no_spread['Y0_bsde'],
        'sc_no_spread_FVA': sc_no_spread['FVA'],
        'sc_no_spread_CollVA': sc_no_spread['CollVA'],
        'params': p,
    }

    # Print summary
    scalar_results = {k: v for k, v in results.items()
                      if isinstance(v, (float, int, np.floating, np.integer))}
    print_summary_table(scalar_results, 'Exp1: Core XVA Validation')

    if save_results:
        os.makedirs(RESULTS_DIR, exist_ok=True)

        # 15. Save results
        json_path = os.path.join(RESULTS_DIR, 'exp1_results.json')
        json_safe = {k: (float(v) if isinstance(v, (float, np.floating)) else
                         int(v) if isinstance(v, (int, np.integer)) else
                         v)
                     for k, v in results.items()
                     if not isinstance(v, (np.ndarray, dict))}
        json_safe['params'] = {k: (float(v) if isinstance(v, float) else v)
                               for k, v in p.items()}
        with open(json_path, 'w') as f:
            json.dump(json_safe, f, indent=2)
        print(f"[Exp1] Results saved to {json_path}")

        md_path = os.path.join(RESULTS_DIR, 'exp1_results.md')
        save_results_md(scalar_results, md_path, 'Exp1: Core XVA Validation')

        # Generate plots
        fig_paths = plot_paths(
            baseline['_S_paths'], baseline['_times'],
            title='Exp1: Asset Price Paths', xlabel='Time', ylabel='S(t)',
            n_paths=20, save_path=os.path.join(RESULTS_DIR, 'exp1_asset_paths.png')
        )
        import matplotlib.pyplot as plt
        plt.close(fig_paths)

        fig_y = plot_paths(
            baseline['_Y_paths'], baseline['_times'],
            title='Exp1: BSDE Value Paths', xlabel='Time', ylabel='Y(t)',
            n_paths=20, save_path=os.path.join(RESULTS_DIR, 'exp1_bsde_paths.png')
        )
        plt.close(fig_y)

        xp = baseline['_xva_profiles']
        fig_xva = plot_xva_terms(
            baseline['_times'],
            xp['CVA_profile'], xp['DVA_profile'],
            xp['CollVA_profile'], xp['FVA_profile'],
            title='Exp1: xVA Term Profiles',
            save_path=os.path.join(RESULTS_DIR, 'exp1_xva_profiles.png'),
        )
        plt.close(fig_xva)
        print("[Exp1] Plots saved.")

    return results


if __name__ == '__main__':
    results = run_exp1_core()
    print(results)
