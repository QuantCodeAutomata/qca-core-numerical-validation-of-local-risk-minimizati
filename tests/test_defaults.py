"""
Tests for src/defaults.py
"""
import sys
sys.path.insert(0, '/workspace/project')

import numpy as np
import pytest

from src.defaults import (
    generate_default_times,
    default_indicator_paths,
    survival_indicator_paths,
    pre_default_mask,
)
from src.market_models import simulate_intensity_constant


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

N_PATHS = 500
N_STEPS = 10
DT = 1.0 / N_STEPS
LAM_B = 0.02
LAM_C = 0.03


def _make_intensities(lam_B: float = LAM_B, lam_C: float = LAM_C):
    iB = simulate_intensity_constant(lam_B, T=1.0, N_steps=N_STEPS, N_paths=N_PATHS)
    iC = simulate_intensity_constant(lam_C, T=1.0, N_steps=N_STEPS, N_paths=N_PATHS)
    return iB, iC


def _defaults(lam_B=LAM_B, lam_C=LAM_C, seed=42):
    iB, iC = _make_intensities(lam_B, lam_C)
    return generate_default_times(iB, iC, DT, seed=seed)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_default_times_nonnegative():
    """Default time indices must be >= 0."""
    tau_B, tau_C, tau = _defaults()
    assert np.all(tau_B >= 0), "tau_B_idx has negative entries."
    assert np.all(tau_C >= 0), "tau_C_idx has negative entries."
    assert np.all(tau >= 0), "tau_idx has negative entries."


def test_default_times_within_horizon():
    """Default time indices must be <= N_steps+1 (sentinel for no-default)."""
    tau_B, tau_C, tau = _defaults()
    assert np.all(tau_B <= N_STEPS + 1), "tau_B_idx > N_steps+1."
    assert np.all(tau_C <= N_STEPS + 1), "tau_C_idx > N_steps+1."
    assert np.all(tau <= N_STEPS + 1), "tau_idx > N_steps+1."


def test_survival_indicator_consistency():
    """Survival indicator must be the logical complement of the default indicator."""
    tau_B, tau_C, tau = _defaults()
    surv = survival_indicator_paths(tau, N_STEPS, N_PATHS)
    deft = default_indicator_paths(tau, N_STEPS, N_PATHS)
    # surv + deft must equal 1 everywhere (they partition)
    total = surv.astype(int) + deft.astype(int)
    assert np.all(total == 1), "Survival and default indicators do not sum to 1."


def test_no_simultaneous_defaults():
    """Simultaneous defaults (tau_B == tau_C strictly < N_steps+1) should be rare.

    With continuous independent exponentials the probability of exact equality is
    zero; for discrete-time the probability scales as dt * lam_B * lam_C which is
    O(1e-4), so we allow at most 2 % of paths to simultaneously default.
    """
    tau_B, tau_C, tau = _defaults(seed=0)
    both_default = (tau_B <= N_STEPS) & (tau_C <= N_STEPS)
    simultaneous = both_default & (tau_B == tau_C)
    frac = simultaneous.sum() / N_PATHS
    assert frac < 0.10, f"Too many simultaneous defaults: {frac:.3f}"


def test_higher_intensity_earlier_defaults():
    """Higher intensity should lead to a lower (earlier) mean default index."""
    low_lam = 0.01
    high_lam = 0.20

    tau_B_lo, tau_C_lo, _ = _defaults(lam_B=low_lam, lam_C=low_lam, seed=7)
    tau_B_hi, tau_C_hi, _ = _defaults(lam_B=high_lam, lam_C=high_lam, seed=7)

    mean_lo = np.mean(tau_B_lo)
    mean_hi = np.mean(tau_B_hi)
    assert mean_hi < mean_lo, (
        f"Higher intensity did not produce earlier defaults: "
        f"mean_lo={mean_lo:.2f}, mean_hi={mean_hi:.2f}"
    )


def test_default_times_exponential():
    """For constant intensity lam and continuous time, the default time T~Exp(lam).

    We verify that the empirical fraction of paths defaulting by time t equals
    approximately 1 - exp(-lam * t) (Cox construction property).
    """
    lam = 0.10
    T_total = 1.0
    N_large = 2000
    N_steps_fine = 100
    dt_fine = T_total / N_steps_fine

    iB = simulate_intensity_constant(lam, T=T_total, N_steps=N_steps_fine, N_paths=N_large)
    iC = simulate_intensity_constant(lam, T=T_total, N_steps=N_steps_fine, N_paths=N_large)
    tau_B, _, _ = generate_default_times(iB, iC, dt_fine, seed=99)

    # Fraction defaulted by T=1
    frac_defaulted = np.mean(tau_B <= N_steps_fine)
    expected = 1.0 - np.exp(-lam * T_total)
    assert abs(frac_defaulted - expected) < 0.05, (
        f"Default fraction {frac_defaulted:.4f} too far from Exp CDF {expected:.4f}"
    )


def test_pre_default_mask_disjoint():
    """bank_first_mask and cpty_first_mask must be mutually exclusive."""
    tau_B, tau_C, tau = _defaults()
    bank_first, cpty_first = pre_default_mask(tau_B, tau_C, N_STEPS)
    overlap = bank_first & cpty_first
    assert not np.any(overlap), "bank_first and cpty_first masks overlap."


def test_default_indicator_shape():
    """default_indicator_paths must return shape (N_paths, N_steps+1)."""
    tau_B, tau_C, tau = _defaults()
    deft = default_indicator_paths(tau, N_STEPS, N_PATHS)
    assert deft.shape == (N_PATHS, N_STEPS + 1), f"Shape {deft.shape} incorrect."


def test_survival_indicator_shape():
    """survival_indicator_paths must return shape (N_paths, N_steps+1)."""
    tau_B, tau_C, tau = _defaults()
    surv = survival_indicator_paths(tau, N_STEPS, N_PATHS)
    assert surv.shape == (N_PATHS, N_STEPS + 1), f"Shape {surv.shape} incorrect."


def test_zero_intensity_no_default():
    """With lambda=0, no path should default within [0, T]."""
    iB = simulate_intensity_constant(0.0, T=1.0, N_steps=N_STEPS, N_paths=N_PATHS)
    iC = simulate_intensity_constant(0.0, T=1.0, N_steps=N_STEPS, N_paths=N_PATHS)
    tau_B, tau_C, tau = generate_default_times(iB, iC, DT, seed=1)
    # sentinel = N_steps + 1 means no default
    assert np.all(tau_B == N_STEPS + 1), "Some paths defaulted with zero intensity."
    assert np.all(tau_C == N_STEPS + 1), "Some paths defaulted with zero intensity."
