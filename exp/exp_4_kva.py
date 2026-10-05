"""
Experiment 4 – Capital Valuation Adjustment (KVA) estimation.

Computes KVA from the locally risk-minimising strategy cost process across
a grid of alpha (confidence levels) and hurdle rates.  Runs benchmark cases
(no-default, no-spread, zero-collateral, full-collateral) and sensitivity
studies with respect to default intensities and recovery rates.
"""

import sys
sys.path.insert(0, '/workspace/project')

import json
import os
import time as _time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
)
from src.bsde_solver import bsde_solver_lsmc
from src.bsde_xva import (
    compute_phi_paths,
    compute_hedge_ratios,
    compute_xva_terms,
    compute_kva,
)
from src.utils import (
    set_seed,
    print_summary_table,
    save_results_md,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')


# ---------------------------------------------------------------------------
# Shared setup helper
# ---------------------------------------------------------------------------

def _setup_and_solve(p: dict) -> dict:
    """Run GBM + defaults + BSDE for given parameters. Returns all paths."""
    set_seed(p['seed'])

    gbm = simulate_gbm(
        S0=p['S0'], mu=p['mu'], sigma=p['sigma'],
        r1=p['r1'], rf=p['rf'], r=p['r'],
        T=p['T'], N_steps=p['N_steps'], N_paths=p['N_paths'], seed=p['seed'],
    )
    S_paths = gbm['S']
    dW = gbm['dW']
    dt = gbm['dt']
    times = gbm['times']
    Br = gbm['Br']

    intensity_B = simulate_intensity_constant(p['lambda_B'], p['T'], p['N_steps'], p['N_paths'])
    intensity_C = simulate_intensity_constant(p['lambda_C'], p['T'], p['N_steps'], p['N_paths'])
    tau_B_idx, tau_C_idx, tau_idx = generate_default_times(
        intensity_B, intensity_C, dt, seed=p['seed'] + 1
    )

    T_remaining = p['T'] - times
    Vclean_paths = compute_clean_value_bsm(
        S_paths, p['K'], p['r'], T_remaining, p['sigma'], option_type='call'
    )

    C_paths = collateral_rule(Vclean_paths, rule='partial', alpha=p['alpha_coll'])
    phi_B_paths, phi_C_paths = compute_phi_paths(Vclean_paths, C_paths, p['R_B'], p['R_C'])

    payoff_T = european_call_payoff(S_paths[:, -1], p['K'])
    terminal_Y = np.exp(-p['r'] * p['T']) * payoff_T

    theta = compute_market_price_of_risk(p['mu'], p['r1'], p['sigma'])
    theta_paths = np.full((p['N_paths'], p['N_steps'] + 1), theta)

    bsde_out = bsde_solver_lsmc(
        terminal_Y=terminal_Y, dW=dW, dt=dt, times=times,
        theta_paths=theta_paths,
        lambda_B_paths=intensity_B, lambda_C_paths=intensity_C,
        phi_B_paths=phi_B_paths, phi_C_paths=phi_C_paths,
        S_paths=S_paths, Vclean_paths=Vclean_paths, C_paths=C_paths,
        tau_idx=tau_idx, degree=p.get('degree', 2),
    )

    return {
        'Y': bsde_out['Y'],
        'Z': bsde_out['Z'],
        'C': C_paths,
        'Br': Br,
        'times': times,
        'intensity_B': intensity_B,
        'intensity_C': intensity_C,
        'S_paths': S_paths,
        'Vclean': Vclean_paths,
    }


# ---------------------------------------------------------------------------
# Main experiment function
# ---------------------------------------------------------------------------

def run_exp4_kva(
    params: dict | None = None,
    save_results: bool = True,
) -> dict:
    """Estimate KVA across alpha and hurdle rate grids, plus benchmarks.

    Parameters
    ----------
    params : dict | None
        Override baseline parameters.
    save_results : bool
        Persist results to ``results/``.

    Returns
    -------
    dict
        Nested dict with KVA values and benchmark comparisons.
    """
    baseline_p = {
        'T': 1.0, 'N_steps': 52, 'N_paths': 5000, 'seed': 42,
        'S0': 100.0, 'mu': 0.06, 'sigma': 0.2, 'K': 100.0,
        'r1': 0.02, 'rf': 0.03, 'r': 0.025,
        'lambda_B': 0.02, 'lambda_C': 0.03,
        'R_B': 0.4, 'R_C': 0.4,
        'alpha_coll': 0.5, 'r_c_lend': 0.015, 'r_c_borrow': 0.025,
        'degree': 2,
    }
    if params is not None:
        baseline_p.update(params)

    alpha_grid = [0.90, 0.95, 0.99]
    hurdle_grid = [0.05, 0.10, 0.15]

    print("[Exp4] Running baseline setup ...")
    t0 = _time.perf_counter()
    base = _setup_and_solve(baseline_p)
    elapsed_setup = _time.perf_counter() - t0
    print(f"       Setup elapsed: {elapsed_setup:.1f}s")

    # 3. KVA grid over alpha x hurdle_rate
    kva_grid: dict[str, float] = {}
    kva_matrix = np.zeros((len(alpha_grid), len(hurdle_grid)))
    for i, alpha in enumerate(alpha_grid):
        for j, hurdle in enumerate(hurdle_grid):
            kva_res = compute_kva(
                Y_paths=base['Y'], C_paths=base['C'],
                times=base['times'], Br=base['Br'],
                lambda_B_paths=base['intensity_B'],
                lambda_C_paths=base['intensity_C'],
                hurdle_rate=hurdle, alpha=alpha,
            )
            kva_grid[f'alpha{alpha:.2f}_hr{hurdle:.2f}'] = kva_res['KVA']
            kva_matrix[i, j] = kva_res['KVA']
            print(f"       alpha={alpha:.2f}, hurdle={hurdle:.2f}: KVA={kva_res['KVA']:.5f}")

    # 4. Benchmark: no-default
    p_nd = dict(baseline_p)
    p_nd['lambda_B'] = 0.0
    p_nd['lambda_C'] = 0.0
    base_nd = _setup_and_solve(p_nd)
    kva_nd = compute_kva(
        Y_paths=base_nd['Y'], C_paths=base_nd['C'],
        times=base_nd['times'], Br=base_nd['Br'],
        lambda_B_paths=base_nd['intensity_B'],
        lambda_C_paths=base_nd['intensity_C'],
    )

    # Benchmark: no-spread
    p_ns = dict(baseline_p)
    p_ns['rf'] = baseline_p['r']
    p_ns['r_c_lend'] = baseline_p['r']
    p_ns['r_c_borrow'] = baseline_p['r']
    base_ns = _setup_and_solve(p_ns)
    kva_ns = compute_kva(
        Y_paths=base_ns['Y'], C_paths=base_ns['C'],
        times=base_ns['times'], Br=base_ns['Br'],
        lambda_B_paths=base_ns['intensity_B'],
        lambda_C_paths=base_ns['intensity_C'],
    )

    # Benchmark: zero-collateral
    p_zc = dict(baseline_p)
    p_zc['alpha_coll'] = 0.0
    base_zc = _setup_and_solve(p_zc)
    kva_zc = compute_kva(
        Y_paths=base_zc['Y'], C_paths=base_zc['C'],
        times=base_zc['times'], Br=base_zc['Br'],
        lambda_B_paths=base_zc['intensity_B'],
        lambda_C_paths=base_zc['intensity_C'],
    )

    # Benchmark: full-collateral
    p_fc = dict(baseline_p)
    p_fc['alpha_coll'] = 1.0
    base_fc = _setup_and_solve(p_fc)
    kva_fc = compute_kva(
        Y_paths=base_fc['Y'], C_paths=base_fc['C'],
        times=base_fc['times'], Br=base_fc['Br'],
        lambda_B_paths=base_fc['intensity_B'],
        lambda_C_paths=base_fc['intensity_C'],
    )

    # 5. Sensitivity to intensities
    intensity_vals = [0.01, 0.02, 0.05, 0.10]
    kva_intensity_sensitivity: dict[str, float] = {}
    for lam in intensity_vals:
        p_sens = dict(baseline_p)
        p_sens['lambda_B'] = lam
        p_sens['lambda_C'] = lam
        base_sens = _setup_and_solve(p_sens)
        kva_s = compute_kva(
            Y_paths=base_sens['Y'], C_paths=base_sens['C'],
            times=base_sens['times'], Br=base_sens['Br'],
            lambda_B_paths=base_sens['intensity_B'],
            lambda_C_paths=base_sens['intensity_C'],
        )
        kva_intensity_sensitivity[f'lam{lam:.2f}'] = kva_s['KVA']

    # Compile summary
    summary = {
        'KVA_baseline': kva_grid.get('alpha0.95_hr0.10', kva_matrix[1, 1]),
        'KVA_no_default': kva_nd['KVA'],
        'KVA_no_spread': kva_ns['KVA'],
        'KVA_zero_coll': kva_zc['KVA'],
        'KVA_full_coll': kva_fc['KVA'],
        **kva_grid,
        **{f'sens_{k}': v for k, v in kva_intensity_sensitivity.items()},
    }

    print_summary_table(summary, 'Exp4: KVA Estimation')

    if save_results:
        os.makedirs(RESULTS_DIR, exist_ok=True)

        json_path = os.path.join(RESULTS_DIR, 'exp4_results.json')
        json_safe = {k: float(v) if isinstance(v, (float, np.floating)) else v
                     for k, v in summary.items()}
        with open(json_path, 'w') as f:
            json.dump(json_safe, f, indent=2)

        md_path = os.path.join(RESULTS_DIR, 'exp4_results.md')
        save_results_md(summary, md_path, 'Exp4: KVA Estimation')

        # Plot KVA grid as heatmap
        fig, ax = plt.subplots(figsize=(8, 5))
        im = ax.imshow(kva_matrix, aspect='auto', cmap='viridis')
        ax.set_xticks(range(len(hurdle_grid)))
        ax.set_xticklabels([f'{h:.2f}' for h in hurdle_grid])
        ax.set_yticks(range(len(alpha_grid)))
        ax.set_yticklabels([f'{a:.2f}' for a in alpha_grid])
        ax.set_xlabel('Hurdle Rate')
        ax.set_ylabel('Alpha (PFE quantile)')
        ax.set_title('Exp4: KVA Heatmap')
        plt.colorbar(im, ax=ax, label='KVA')
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS_DIR, 'exp4_kva_heatmap.png'), dpi=150)
        plt.close(fig)

        # Plot sensitivity to lambda
        fig2, ax2 = plt.subplots(figsize=(7, 4))
        lam_keys = sorted(kva_intensity_sensitivity.keys())
        lam_vals = [float(k.replace('lam', '')) for k in lam_keys]
        kva_vals = [kva_intensity_sensitivity[k] for k in lam_keys]
        ax2.plot(lam_vals, kva_vals, 'o-', color='red')
        ax2.set_xlabel('Intensity (lambda_B = lambda_C)')
        ax2.set_ylabel('KVA')
        ax2.set_title('Exp4: KVA Sensitivity to Intensity')
        ax2.grid(True, alpha=0.3)
        fig2.tight_layout()
        fig2.savefig(os.path.join(RESULTS_DIR, 'exp4_kva_sensitivity.png'), dpi=150)
        plt.close(fig2)

        print(f"[Exp4] Saved results to {RESULTS_DIR}")

    return {
        'summary': summary,
        'kva_grid': kva_grid,
        'kva_matrix': kva_matrix,
        'benchmarks': {
            'no_default': kva_nd['KVA'],
            'no_spread': kva_ns['KVA'],
            'zero_coll': kva_zc['KVA'],
            'full_coll': kva_fc['KVA'],
        },
        'intensity_sensitivity': kva_intensity_sensitivity,
        'alpha_grid': alpha_grid,
        'hurdle_grid': hurdle_grid,
    }


if __name__ == '__main__':
    results = run_exp4_kva()
    print(results['summary'])
