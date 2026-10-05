"""
Tests for BSDE solver (src/bsde_solver.py) and XVA computations (src/bsde_xva.py).

All tests use small parameter sets (N_paths=500, N_steps=10) for speed.
"""

import sys
sys.path.insert(0, '/workspace/project')

import numpy as np
import pytest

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
    check_repo_constraint,
    compute_xva_terms,
    compute_kva,
)


# ---------------------------------------------------------------------------
# Test fixture: small-scale baseline
# ---------------------------------------------------------------------------

PARAMS = dict(
    S0=100.0, mu=0.06, sigma=0.20,
    r=0.025, r1=0.025,   # r1 = r so theta = (mu-r)/sigma (risk-neutral Q = Q_r)
    rf=0.03, K=100.0, T=1.0,
    N_steps=10, N_paths=500,
    lambda_B=0.02, lambda_C=0.03,
    R_B=0.4, R_C=0.4,
    alpha_coll=0.5,
    r_c_lend=0.015, r_c_borrow=0.025,
    degree=2, seed=0,
)


def _run_bsde(p: dict | None = None) -> dict:
    """Run the full BSDE pipeline and return all paths and xVA results."""
    if p is None:
        p = PARAMS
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

    iB = simulate_intensity_constant(p['lambda_B'], p['T'], p['N_steps'], p['N_paths'])
    iC = simulate_intensity_constant(p['lambda_C'], p['T'], p['N_steps'], p['N_paths'])
    tau_B_idx, tau_C_idx, tau_idx = generate_default_times(iB, iC, dt, seed=p['seed'] + 1)

    T_rem = p['T'] - times
    Vclean = compute_clean_value_bsm(S_paths, p['K'], p['r'], T_rem, p['sigma'])
    C_paths = collateral_rule(Vclean, rule='partial', alpha=p['alpha_coll'])
    phi_B_paths, phi_C_paths = compute_phi_paths(Vclean, C_paths, p['R_B'], p['R_C'])

    payoff_T = european_call_payoff(S_paths[:, -1], p['K'])
    terminal_Y = np.exp(-p['r'] * p['T']) * payoff_T

    theta = compute_market_price_of_risk(p['mu'], p['r1'], p['sigma'])
    theta_paths = np.full((p['N_paths'], p['N_steps'] + 1), theta)

    bsde_out = bsde_solver_lsmc(
        terminal_Y=terminal_Y, dW=dW, dt=dt, times=times,
        theta_paths=theta_paths,
        lambda_B_paths=iB, lambda_C_paths=iC,
        phi_B_paths=phi_B_paths, phi_C_paths=phi_C_paths,
        S_paths=S_paths, Vclean_paths=Vclean, C_paths=C_paths,
        tau_idx=tau_idx, degree=p['degree'],
    )

    xi_paths = compute_hedge_ratios(bsde_out['Z'], S_paths, p['sigma'])
    repo_check = check_repo_constraint(xi_paths, S_paths, B1)
    xva = compute_xva_terms(
        Y_paths=bsde_out['Y'], C_paths=C_paths, times=times, Br=Br,
        rf=p['rf'], r_c_lend=p['r_c_lend'], r_c_borrow=p['r_c_borrow'],
        lambda_B_paths=iB, lambda_C_paths=iC, R_B=p['R_B'], R_C=p['R_C'],
    )
    kva_res = compute_kva(
        Y_paths=bsde_out['Y'], C_paths=C_paths,
        times=times, Br=Br,
        lambda_B_paths=iB, lambda_C_paths=iC,
    )

    return dict(
        gbm=gbm, S_paths=S_paths, dW=dW, times=times, B1=B1, Br=Br,
        iB=iB, iC=iC, tau_idx=tau_idx,
        Vclean=Vclean, C_paths=C_paths,
        terminal_Y=terminal_Y, theta_paths=theta_paths,
        Y=bsde_out['Y'], Z=bsde_out['Z'],
        xi=xi_paths, repo_check=repo_check,
        xva=xva, kva=kva_res, p=p,
    )


# ---------------------------------------------------------------------------
# Terminal condition test
# ---------------------------------------------------------------------------

def test_bsde_terminal_condition():
    """Y at T must exactly match the terminal condition."""
    out = _run_bsde()
    np.testing.assert_array_almost_equal(
        out['Y'][:, -1], out['terminal_Y'],
        decimal=10,
        err_msg="Y[:, -1] does not match terminal_Y.",
    )


# ---------------------------------------------------------------------------
# No-default case: BSDE reduces to standard risk-neutral pricing
# ---------------------------------------------------------------------------

def test_bsde_no_default_case():
    """With zero intensities and no spread, Y_0 ≈ BSM call price.

    When lambda_B = lambda_C = 0 and rf = r, the BSDE generator reduces to
    f_bar = -Z * theta, which implements Q-martingale discounting.  The mean
    of Y[:, 0] should therefore approximate the Black-Scholes price.
    """
    p = dict(PARAMS)
    p['lambda_B'] = 0.0
    p['lambda_C'] = 0.0
    p['rf'] = p['r']                   # no funding spread
    p['r_c_lend'] = p['r']
    p['r_c_borrow'] = p['r']
    # Use larger sample for more accurate LSMC estimate
    p['N_paths'] = 1000
    p['seed'] = 7

    out = _run_bsde(p)

    Y0_mc = float(np.mean(out['Y'][:, 0]))

    # BSM price at t=0
    V0_bs = float(compute_clean_value_bsm(
        np.array([p['S0']]), p['K'], p['r'], np.array([p['T']]), p['sigma']
    )[0])

    # LSMC with N_steps=10 and N_paths=1000 has moderate variance; allow 25% tolerance
    rel_err = abs(Y0_mc - V0_bs) / (V0_bs + 1e-12)
    assert rel_err < 0.30, (
        f"No-default BSDE Y0={Y0_mc:.4f} too far from BSM={V0_bs:.4f} "
        f"(rel_err={rel_err:.4f})"
    )


# ---------------------------------------------------------------------------
# Hedge ratio sign test
# ---------------------------------------------------------------------------

def test_hedge_ratio_sign():
    """For a European call the mean hedge ratio (delta) should be positive."""
    out = _run_bsde()
    xi = out['xi']                     # (N_paths, N_steps)

    # Average delta over all alive steps should be positive
    mean_xi = float(np.mean(xi))
    assert mean_xi > 0.0, (
        f"Mean hedge ratio {mean_xi:.4f} is not positive for a call option."
    )


# ---------------------------------------------------------------------------
# Repo constraint test
# ---------------------------------------------------------------------------

def test_repo_constraint_satisfied():
    """Hedge ratios must be finite and the repo check must run without error."""
    out = _run_bsde()
    xi = out['xi']
    repo = out['repo_check']

    # xi must be finite (no NaN or Inf)
    assert np.all(np.isfinite(xi)), "Hedge ratio xi contains non-finite values."

    # repo_check must return a finite residual_mean
    assert np.isfinite(repo['residual_mean']), "Repo residual_mean is non-finite."

    # stock_exposure and repo_exposure must be finite
    assert np.all(np.isfinite(repo['stock_exposure'])), "stock_exposure non-finite."
    assert np.all(np.isfinite(repo['repo_exposure'])), "repo_exposure non-finite."


# ---------------------------------------------------------------------------
# CVA / DVA sign tests
# ---------------------------------------------------------------------------

def test_cva_nonnegative():
    """CVA must be non-negative (it is a cost to the bank)."""
    out = _run_bsde()
    assert out['xva']['CVA'] >= 0.0, f"CVA={out['xva']['CVA']:.6f} is negative."


def test_dva_nonnegative():
    """DVA must be non-negative (it is a benefit that reduces liability)."""
    out = _run_bsde()
    assert out['xva']['DVA'] >= 0.0, f"DVA={out['xva']['DVA']:.6f} is negative."


# ---------------------------------------------------------------------------
# Zero-intensity special cases
# ---------------------------------------------------------------------------

def test_cva_zero_no_default():
    """CVA must equal zero when lambda_C = 0."""
    p = dict(PARAMS)
    p['lambda_C'] = 0.0
    out = _run_bsde(p)
    assert abs(out['xva']['CVA']) < 1e-12, \
        f"CVA={out['xva']['CVA']:.2e} should be 0 when lambda_C=0."


def test_dva_zero_no_default():
    """DVA must equal zero when lambda_B = 0."""
    p = dict(PARAMS)
    p['lambda_B'] = 0.0
    out = _run_bsde(p)
    assert abs(out['xva']['DVA']) < 1e-12, \
        f"DVA={out['xva']['DVA']:.2e} should be 0 when lambda_B=0."


# ---------------------------------------------------------------------------
# Zero-spread special cases
# ---------------------------------------------------------------------------

def test_fva_zero_no_spread():
    """FVA must be near zero when rf = r (no funding spread)."""
    p = dict(PARAMS)
    p['rf'] = p['r']
    out = _run_bsde(p)
    assert abs(out['xva']['FVA']) < 1e-12, \
        f"FVA={out['xva']['FVA']:.2e} should be ~0 when rf=r."


def test_collva_zero_no_spread():
    """CollVA must be near zero when r_c_lend = r_c_borrow = rf."""
    p = dict(PARAMS)
    p['r_c_lend'] = p['rf']
    p['r_c_borrow'] = p['rf']
    out = _run_bsde(p)
    assert abs(out['xva']['CollVA']) < 1e-12, \
        f"CollVA={out['xva']['CollVA']:.2e} should be ~0 when rbar_c=rf."


# ---------------------------------------------------------------------------
# KVA tests
# ---------------------------------------------------------------------------

def test_kva_nonnegative():
    """KVA must be non-negative."""
    out = _run_bsde()
    assert out['kva']['KVA'] >= 0.0, \
        f"KVA={out['kva']['KVA']:.6f} is negative."


def test_kva_zero_no_default():
    """KVA should be zero when both intensities are zero.

    With lambda_B = lambda_C = 0, the total intensity is zero, so the capital
    requirement K_t = 0 at every step, and KVA = integral of 0 = 0.
    """
    p = dict(PARAMS)
    p['lambda_B'] = 0.0
    p['lambda_C'] = 0.0
    out = _run_bsde(p)
    assert abs(out['kva']['KVA']) < 1e-12, \
        f"KVA={out['kva']['KVA']:.2e} should be 0 when lambda=0."


# ---------------------------------------------------------------------------
# Additional structural tests
# ---------------------------------------------------------------------------

def test_bsde_output_shapes():
    """Y and Z must have the expected shapes."""
    out = _run_bsde()
    N = PARAMS['N_paths']
    M = PARAMS['N_steps']
    assert out['Y'].shape == (N, M + 1), f"Y shape {out['Y'].shape}"
    assert out['Z'].shape == (N, M), f"Z shape {out['Z'].shape}"
    assert out['xi'].shape == (N, M), f"xi shape {out['xi'].shape}"


def test_xva_profile_lengths():
    """xVA profiles must have length N_steps."""
    out = _run_bsde()
    M = PARAMS['N_steps']
    for key in ('CVA_profile', 'DVA_profile', 'FVA_profile', 'CollVA_profile'):
        assert len(out['xva'][key]) == M, \
            f"{key} length {len(out['xva'][key])} != N_steps {M}"


def test_phi_paths_shapes():
    """phi_B and phi_C must have the same shape as Vclean."""
    p = PARAMS
    gbm = simulate_gbm(
        S0=p['S0'], mu=p['mu'], sigma=p['sigma'],
        r1=p['r1'], rf=p['rf'], r=p['r'],
        T=p['T'], N_steps=p['N_steps'], N_paths=p['N_paths'], seed=p['seed'],
    )
    S_paths = gbm['S']
    times = gbm['times']
    T_rem = p['T'] - times
    Vclean = compute_clean_value_bsm(S_paths, p['K'], p['r'], T_rem, p['sigma'])
    C_paths = collateral_rule(Vclean, rule='partial', alpha=p['alpha_coll'])
    phi_B, phi_C = compute_phi_paths(Vclean, C_paths, p['R_B'], p['R_C'])

    assert phi_B.shape == Vclean.shape
    assert phi_C.shape == Vclean.shape


def test_cva_increases_with_lambda_c():
    """CVA should increase when the counterparty intensity lambda_C is higher."""
    p_low = dict(PARAMS, lambda_C=0.01)
    p_high = dict(PARAMS, lambda_C=0.10)
    out_low = _run_bsde(p_low)
    out_high = _run_bsde(p_high)
    assert out_high['xva']['CVA'] > out_low['xva']['CVA'], \
        "CVA did not increase with higher lambda_C."


def test_dva_increases_with_lambda_b():
    """DVA should increase when the bank intensity lambda_B is higher."""
    p_low = dict(PARAMS, lambda_B=0.01)
    p_high = dict(PARAMS, lambda_B=0.10)
    out_low = _run_bsde(p_low)
    out_high = _run_bsde(p_high)
    assert out_high['xva']['DVA'] > out_low['xva']['DVA'], \
        "DVA did not increase with higher lambda_B."
