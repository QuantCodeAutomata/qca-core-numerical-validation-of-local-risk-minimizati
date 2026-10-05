"""
Tests for src/contract.py
"""
import sys
sys.path.insert(0, '/workspace/project')

import numpy as np
import pytest

from src.contract import (
    european_call_payoff,
    european_put_payoff,
    basket_call_payoff,
    compute_clean_value_bsm,
    collateral_rule,
    compute_collateral_remuneration_rate,
    compute_closeout,
    compute_closeout_exposure,
    compute_recovery_payoff,
    build_cashflow_process,
)


# ---------------------------------------------------------------------------
# Payoff tests
# ---------------------------------------------------------------------------

def test_call_payoff_nonnegative():
    """European call payoff must be non-negative for any S and K."""
    S = np.array([50.0, 80.0, 100.0, 120.0, 150.0])
    K = 100.0
    payoffs = european_call_payoff(S, K)
    assert np.all(payoffs >= 0), "Call payoff contains negative values."


def test_put_payoff_nonnegative():
    """European put payoff must be non-negative."""
    S = np.array([50.0, 80.0, 100.0, 120.0, 150.0])
    K = 100.0
    payoffs = european_put_payoff(S, K)
    assert np.all(payoffs >= 0), "Put payoff contains negative values."


def test_call_payoff_values():
    """Call payoff should equal max(S-K, 0) exactly."""
    S = np.array([80.0, 100.0, 120.0])
    K = 100.0
    expected = np.array([0.0, 0.0, 20.0])
    np.testing.assert_allclose(european_call_payoff(S, K), expected)


def test_put_call_parity():
    """C - P = S * exp(0) - K * exp(-r*T) approximately (Black-Scholes).

    Put-call parity: C(S, K, r, T, sigma) - P(S, K, r, T, sigma) = S - K * exp(-r*T)
    """
    S = np.array([90.0, 100.0, 110.0])
    K = 100.0
    r = 0.05
    T = 1.0
    sigma = 0.20
    T_arr = np.full(len(S), T)

    C = compute_clean_value_bsm(S, K, r, T_arr, sigma, option_type='call')
    P = compute_clean_value_bsm(S, K, r, T_arr, sigma, option_type='put')

    # Put-call parity: C - P = S - K * exp(-r*T)
    lhs = C - P
    rhs = S - K * np.exp(-r * T)
    np.testing.assert_allclose(lhs, rhs, atol=1e-8,
                                err_msg="Put-call parity violated.")


# ---------------------------------------------------------------------------
# BSM boundary tests
# ---------------------------------------------------------------------------

def test_bsm_boundary_deep_itm():
    """Deep ITM call price approaches S - K * exp(-r*T)."""
    S = np.array([1000.0])     # very deep ITM
    K = 100.0
    r = 0.05
    T = np.array([1.0])
    sigma = 0.2
    C = compute_clean_value_bsm(S, K, r, T, sigma, option_type='call')
    lower_bound = S - K * np.exp(-r * 1.0)
    # Deep ITM: C should be very close to intrinsic discounted value
    assert float(C[0]) > 0.95 * float(lower_bound[0]), \
        f"Deep ITM call {C[0]:.4f} too far from lower bound {lower_bound[0]:.4f}"


def test_bsm_boundary_deep_otm():
    """Deep OTM call price should be near zero."""
    S = np.array([1.0])        # extremely OTM
    K = 100.0
    r = 0.05
    T = np.array([1.0])
    sigma = 0.2
    C = compute_clean_value_bsm(S, K, r, T, sigma, option_type='call')
    assert float(C[0]) < 1e-4, f"Deep OTM call {C[0]:.6f} not near zero."


def test_bsm_at_expiry_equals_intrinsic():
    """At T=0 the BSM price should equal the intrinsic payoff."""
    S = np.array([90.0, 100.0, 110.0])
    K = 100.0
    r = 0.05
    T_zero = np.zeros(len(S))
    sigma = 0.2
    C = compute_clean_value_bsm(S, K, r, T_zero, sigma, option_type='call')
    expected = european_call_payoff(S, K)
    np.testing.assert_allclose(C, expected, atol=1e-10)


def test_bsm_positive():
    """BSM price must be non-negative."""
    rng = np.random.default_rng(0)
    S = rng.uniform(50, 150, 50)
    K = 100.0
    r = 0.03
    T_arr = rng.uniform(0.1, 2.0, 50)
    sigma = 0.25
    C = compute_clean_value_bsm(S, K, r, T_arr, sigma, option_type='call')
    assert np.all(C >= 0), "BSM prices contain negative values."


# ---------------------------------------------------------------------------
# Collateral rule tests
# ---------------------------------------------------------------------------

def test_collateral_rule_none():
    """Rule 'none' must return zeros."""
    V = np.array([10.0, -5.0, 0.0, 20.0])
    C = collateral_rule(V, rule='none')
    np.testing.assert_array_equal(C, np.zeros_like(V))


def test_collateral_rule_full():
    """Rule 'full' must return Vclean exactly."""
    V = np.array([10.0, -5.0, 0.0, 20.0])
    C = collateral_rule(V, rule='full')
    np.testing.assert_array_equal(C, V)


def test_collateral_rule_partial():
    """Rule 'partial' with alpha=0.5 must return 0.5 * Vclean."""
    V = np.array([10.0, 20.0, -5.0])
    C = collateral_rule(V, rule='partial', alpha=0.5)
    np.testing.assert_allclose(C, 0.5 * V)


def test_collateral_rule_invalid():
    """Invalid rule must raise ValueError."""
    with pytest.raises(ValueError):
        collateral_rule(np.array([1.0]), rule='random_rule')


# ---------------------------------------------------------------------------
# Recovery payoff tests
# ---------------------------------------------------------------------------

def test_recovery_payoff_range():
    """Recovery payoff for counterparty default must be in [R_C * Y_pos, Y_pos]."""
    rng = np.random.default_rng(1)
    Y_tau = rng.uniform(-10.0, 10.0, 100)
    R_B, R_C = 0.4, 0.4

    # All counterparty defaults
    bank_first = np.zeros(100, dtype=bool)
    cpty_first = np.ones(100, dtype=bool)
    R_payout = compute_recovery_payoff(Y_tau, R_B, R_C, bank_first, cpty_first)

    # For cpty-first: payout = R_C * Y^+ - Y^-
    Y_pos = np.maximum(Y_tau, 0)
    Y_neg = np.maximum(-Y_tau, 0)
    expected = R_C * Y_pos - Y_neg
    np.testing.assert_allclose(R_payout, expected, atol=1e-12)


def test_recovery_payoff_bank_default():
    """Bank-first recovery payoff must equal Y^+ - R_B * Y^-."""
    Y_tau = np.array([-5.0, 0.0, 5.0, 10.0])
    R_B, R_C = 0.3, 0.5
    bank_first = np.ones(4, dtype=bool)
    cpty_first = np.zeros(4, dtype=bool)
    R_payout = compute_recovery_payoff(Y_tau, R_B, R_C, bank_first, cpty_first)

    Y_pos = np.maximum(Y_tau, 0)
    Y_neg = np.maximum(-Y_tau, 0)
    expected = Y_pos - R_B * Y_neg
    np.testing.assert_allclose(R_payout, expected, atol=1e-12)


# ---------------------------------------------------------------------------
# Closeout exposure tests
# ---------------------------------------------------------------------------

def test_closeout_exposure():
    """Y_tau = Q_tau - C_tau."""
    Q = np.array([10.0, -5.0, 3.0])
    C = np.array([2.0, -1.0, 3.0])
    Y_tau = compute_closeout_exposure(Q, C)
    np.testing.assert_allclose(Y_tau, Q - C)


def test_closeout_sign():
    """Positive Q > C gives positive net exposure."""
    Q = np.array([10.0])
    C = np.array([3.0])
    Y = compute_closeout_exposure(Q, C)
    assert float(Y[0]) > 0, "Expected positive closeout exposure."


def test_compute_closeout_formula():
    """compute_closeout: Q = -V + delta_A."""
    V = np.array([5.0, -3.0])
    Q = compute_closeout(V, delta_A_at_tau=0.0)
    np.testing.assert_allclose(Q, -V)

    delta_A = 1.0
    Q2 = compute_closeout(V, delta_A_at_tau=delta_A)
    np.testing.assert_allclose(Q2, -V + delta_A)


# ---------------------------------------------------------------------------
# Basket payoff
# ---------------------------------------------------------------------------

def test_basket_call_payoff_nonnegative():
    """Basket call payoff must be non-negative."""
    rng = np.random.default_rng(3)
    S_T = rng.uniform(50, 150, (100, 3))
    w = np.ones(3) / 3
    K = 100.0
    payoff = basket_call_payoff(S_T, w, K)
    assert np.all(payoff >= 0)


def test_basket_call_payoff_formula():
    """Basket payoff = max(w @ S_T - K, 0)."""
    S_T = np.array([[80.0, 100.0, 120.0],
                    [90.0, 90.0, 90.0]])
    w = np.array([1.0 / 3, 1.0 / 3, 1.0 / 3])
    K = 95.0
    expected = np.maximum(S_T @ w - K, 0.0)
    np.testing.assert_allclose(basket_call_payoff(S_T, w, K), expected)


# ---------------------------------------------------------------------------
# Collateral remuneration rate
# ---------------------------------------------------------------------------

def test_collateral_remuneration_rate():
    """Rate = r_c_borrow when C >= 0, r_c_lend when C < 0."""
    C = np.array([-2.0, 0.0, 3.0])
    r_lend = 0.015
    r_borrow = 0.025
    rates = compute_collateral_remuneration_rate(C, r_lend, r_borrow)
    # C < 0 → lend rate; C >= 0 → borrow rate
    expected = np.array([r_lend, r_borrow, r_borrow])
    np.testing.assert_allclose(rates, expected)
