"""
Tests for src/market_models.py
"""
import sys
sys.path.insert(0, '/workspace/project')

import numpy as np
import pytest

from src.market_models import (
    simulate_gbm,
    simulate_multi_asset_gbm,
    simulate_intensity_constant,
    simulate_jacobi_intensity,
    simulate_ou_intensity,
    compute_market_price_of_risk,
)


# ---------------------------------------------------------------------------
# Shared small-scale parameters
# ---------------------------------------------------------------------------
SMALL = dict(S0=100.0, mu=0.06, sigma=0.2, r1=0.02, rf=0.03, r=0.025,
             T=1.0, N_steps=10, N_paths=500, seed=0)


def _gbm():
    return simulate_gbm(**SMALL)


# ---------------------------------------------------------------------------
# Single-asset GBM tests
# ---------------------------------------------------------------------------

def test_gbm_positive_paths():
    """All simulated asset prices must be strictly positive."""
    result = _gbm()
    S = result['S']
    assert np.all(S > 0), "GBM paths contain non-positive values."


def test_gbm_shape():
    """Output shapes must match (N_paths, N_steps+1) for S and (N_paths, N_steps) for dW."""
    result = _gbm()
    N = SMALL['N_paths']
    M = SMALL['N_steps']
    assert result['S'].shape == (N, M + 1), f"S shape {result['S'].shape} != ({N}, {M+1})"
    assert result['dW'].shape == (N, M), f"dW shape {result['dW'].shape} != ({N}, {M})"
    assert result['W'].shape == (N, M + 1), f"W shape {result['W'].shape} != ({N}, {M+1})"
    assert len(result['times']) == M + 1
    assert len(result['B1']) == M + 1
    assert len(result['Bf']) == M + 1
    assert len(result['Br']) == M + 1


def test_gbm_seed_reproducibility():
    """Same seed must yield identical paths; different seeds must differ."""
    r1 = simulate_gbm(**SMALL)
    r2 = simulate_gbm(**SMALL)
    np.testing.assert_array_equal(r1['S'], r2['S'],
                                  err_msg="Same seed produced different paths.")

    p_diff = dict(SMALL, seed=999)
    r3 = simulate_gbm(**p_diff)
    assert not np.allclose(r1['S'], r3['S']), "Different seeds produced identical paths."


def test_money_market_monotone():
    """Bond accounts B1, Bf, Br must be strictly monotone increasing."""
    result = _gbm()
    for key in ('B1', 'Bf', 'Br'):
        arr = result[key]
        diffs = np.diff(arr)
        assert np.all(diffs >= 0), f"{key} is not non-decreasing."
        assert np.all(diffs > 0) or arr[0] == arr[-1], \
            f"{key} appears constant despite non-zero rate."
    # With positive rates, first and last values must differ
    for key in ('B1', 'Bf', 'Br'):
        assert result[key][-1] > result[key][0], f"{key} did not grow over time."


def test_gbm_initial_value():
    """S[:, 0] must equal S0 for all paths."""
    result = _gbm()
    assert np.allclose(result['S'][:, 0], SMALL['S0']), "S[:, 0] != S0."


def test_gbm_brownian_zero_at_start():
    """Brownian motion must start at zero."""
    result = _gbm()
    assert np.allclose(result['W'][:, 0], 0.0), "W[:, 0] != 0."


# ---------------------------------------------------------------------------
# Multi-asset GBM tests
# ---------------------------------------------------------------------------

def _multi_gbm(d: int = 3):
    S0_vec = np.full(d, 100.0)
    mu_vec = np.full(d, 0.06)
    sigma_vec = np.full(d, 0.2)
    r1_vec = np.full(d, 0.02)
    rho = 0.3
    corr_mat = rho * np.ones((d, d)) + (1 - rho) * np.eye(d)
    return simulate_multi_asset_gbm(
        S0_vec=S0_vec, mu_vec=mu_vec, sigma_vec=sigma_vec,
        corr_mat=corr_mat, r1_vec=r1_vec, rf=0.03, r=0.025,
        T=1.0, N_steps=10, N_paths=500, seed=0,
    )


def test_multi_asset_correlation():
    """Check that the empirical correlation matrix of returns matches the input."""
    d = 3
    rho = 0.3
    result = _multi_gbm(d)
    S = result['S']    # (500, 11, 3)

    # Log-returns at step 1
    log_ret = np.log(S[:, 1, :] / S[:, 0, :])   # (500, 3)
    emp_corr = np.corrcoef(log_ret.T)             # (3, 3)

    # Off-diagonal correlation should be near rho=0.3 (tolerance ±0.15)
    for i in range(d):
        for j in range(i + 1, d):
            assert abs(emp_corr[i, j] - rho) < 0.15, \
                f"Empirical corr[{i},{j}]={emp_corr[i,j]:.3f} too far from {rho}"


def test_multi_asset_shape():
    """Multi-asset simulation must return correct array shapes."""
    d = 3
    result = _multi_gbm(d)
    assert result['S'].shape == (500, 11, d)
    assert result['dW'].shape == (500, 10, d)
    assert result['B1'].shape == (d, 11)


# ---------------------------------------------------------------------------
# Intensity model tests
# ---------------------------------------------------------------------------

def test_intensity_bounded():
    """Jacobi and OU intensities must remain within [lower, upper]."""
    lower, upper = 0.001, 0.3
    lam_jac = simulate_jacobi_intensity(
        lam0=0.05, kappa=1.0, theta_jac=0.05, vol_jac=0.2,
        lower=lower, upper=upper, T=1.0, N_steps=10, N_paths=500, seed=1
    )
    assert np.all(lam_jac >= lower - 1e-10), "Jacobi intensity below lower bound."
    assert np.all(lam_jac <= upper + 1e-10), "Jacobi intensity above upper bound."

    lam_ou = simulate_ou_intensity(
        lam0=0.05, kappa=1.0, theta_ou=0.05, vol_ou=0.02,
        lower=lower, upper=upper, T=1.0, N_steps=10, N_paths=500, seed=2
    )
    assert np.all(lam_ou >= lower - 1e-10), "OU intensity below lower bound."
    assert np.all(lam_ou <= upper + 1e-10), "OU intensity above upper bound."


def test_intensity_constant_shape():
    """Constant intensity must return array of correct shape."""
    lam = simulate_intensity_constant(0.03, T=1.0, N_steps=10, N_paths=500)
    assert lam.shape == (500, 11)
    assert np.allclose(lam, 0.03)


# ---------------------------------------------------------------------------
# Market price of risk
# ---------------------------------------------------------------------------

def test_market_price_of_risk():
    """theta = (mu - r1) / sigma."""
    mu, r1, sigma = 0.08, 0.02, 0.25
    theta = compute_market_price_of_risk(mu, r1, sigma)
    expected = (mu - r1) / sigma
    assert abs(theta - expected) < 1e-12, f"theta={theta} != {expected}"


def test_market_price_of_risk_vector():
    """Works element-wise for arrays."""
    mu = np.array([0.06, 0.08, 0.10])
    r1 = np.array([0.02, 0.03, 0.04])
    sigma = np.array([0.20, 0.25, 0.30])
    theta = compute_market_price_of_risk(mu, r1, sigma)
    expected = (mu - r1) / sigma
    np.testing.assert_allclose(theta, expected)
