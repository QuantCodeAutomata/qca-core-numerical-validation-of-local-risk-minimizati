"""
Default-time generation and default indicator utilities.

Implements the Cox (doubly stochastic Poisson) construction for generating
correlated default times for two entities (bank B and counterparty C), and
provides helper arrays used throughout the XVA computation.
"""

from __future__ import annotations

import numpy as np


def generate_default_times(
    intensity_B: np.ndarray,
    intensity_C: np.ndarray,
    dt: float,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate default time indices via the Cox (doubly stochastic) construction.

    For each entity ``k in {B, C}`` the cumulative hazard at grid point ``n`` is
    approximated by the right-endpoint Riemann sum

    ``Lambda_k(t_n) = sum_{j=0}^{n} lambda_k(t_j) * dt``

    and the default time is the first grid index where ``Lambda_k`` exceeds an
    independent ``Exp(1)`` draw.  Paths on which no default occurs within
    ``[0, T]`` are assigned the sentinel index ``N_steps + 1``.

    Parameters
    ----------
    intensity_B : np.ndarray
        Bank intensity paths, shape ``(N_paths, N_steps+1)``.
    intensity_C : np.ndarray
        Counterparty intensity paths, shape ``(N_paths, N_steps+1)``.
    dt : float
        Uniform time-step size.
    seed : int | None, optional
        RNG seed for reproducibility.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        ``(tau_B_idx, tau_C_idx, tau_idx)`` – integer arrays of shape
        ``(N_paths,)`` giving the grid index of the default event.
        ``tau_idx = min(tau_B_idx, tau_C_idx)`` is the first-to-default index.
        A value of ``N_steps + 1`` denotes no default within the horizon.
    """
    rng = np.random.default_rng(seed)
    N_paths, N_steps_p1 = intensity_B.shape
    N_steps = N_steps_p1 - 1

    # Cumulative hazard: Lambda(t_n) = cumsum over time axis
    Lambda_B = np.cumsum(intensity_B * dt, axis=1)  # (N_paths, N_steps+1)
    Lambda_C = np.cumsum(intensity_C * dt, axis=1)

    # Independent Exp(1) triggers
    E_B = rng.exponential(1.0, size=N_paths)  # (N_paths,)
    E_C = rng.exponential(1.0, size=N_paths)

    # First crossing: Lambda_k(t_n) >= E_k
    crossed_B = Lambda_B >= E_B[:, np.newaxis]  # (N_paths, N_steps+1)
    crossed_C = Lambda_C >= E_C[:, np.newaxis]

    def _first_crossing(crossed: np.ndarray) -> np.ndarray:
        """Return index of first True along axis-1; sentinel N_steps+1 if none."""
        has_crossed = crossed.any(axis=1)
        idx = np.where(has_crossed, np.argmax(crossed, axis=1), N_steps + 1)
        return idx.astype(np.intp)

    tau_B_idx = _first_crossing(crossed_B)
    tau_C_idx = _first_crossing(crossed_C)
    tau_idx = np.minimum(tau_B_idx, tau_C_idx)

    return tau_B_idx, tau_C_idx, tau_idx


def default_indicator_paths(
    tau_idx: np.ndarray,
    N_steps: int,
    N_paths: int,
) -> np.ndarray:
    """Construct the default indicator array ``1_{tau <= t}``.

    Parameters
    ----------
    tau_idx : np.ndarray
        Default time indices, shape ``(N_paths,)``.  The sentinel value
        ``N_steps + 1`` represents no default within the horizon.
    N_steps : int
        Number of time steps.
    N_paths : int
        Number of Monte Carlo paths.

    Returns
    -------
    np.ndarray
        Boolean array of shape ``(N_paths, N_steps+1)``.  Entry ``[i, n]``
        is ``True`` iff path *i* has defaulted by time step *n*
        (i.e. ``tau_idx[i] <= n``).
    """
    t_grid = np.arange(N_steps + 1, dtype=np.intp)  # (N_steps+1,)
    return tau_idx[:, np.newaxis] <= t_grid[np.newaxis, :]


def survival_indicator_paths(
    tau_idx: np.ndarray,
    N_steps: int,
    N_paths: int,
) -> np.ndarray:
    """Construct the survival indicator array ``1_{tau > t}``.

    Parameters
    ----------
    tau_idx : np.ndarray
        Default time indices, shape ``(N_paths,)``.  Sentinel value
        ``N_steps + 1`` represents no default within the horizon.
    N_steps : int
        Number of time steps.
    N_paths : int
        Number of Monte Carlo paths.

    Returns
    -------
    np.ndarray
        Boolean array of shape ``(N_paths, N_steps+1)``.  Entry ``[i, n]``
        is ``True`` iff path *i* is still alive at time step *n*
        (i.e. ``tau_idx[i] > n``).
    """
    t_grid = np.arange(N_steps + 1, dtype=np.intp)
    return tau_idx[:, np.newaxis] > t_grid[np.newaxis, :]


def pre_default_mask(
    tau_B_idx: np.ndarray,
    tau_C_idx: np.ndarray,
    N_steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Identify which entity defaults first (before the other).

    Both masks are ``False`` for paths on which the two entities default
    simultaneously (``tau_B_idx == tau_C_idx``) or neither defaults.

    Parameters
    ----------
    tau_B_idx : np.ndarray
        Bank default indices, shape ``(N_paths,)``.
    tau_C_idx : np.ndarray
        Counterparty default indices, shape ``(N_paths,)``.
    N_steps : int
        Number of time steps (used to identify no-default sentinel paths).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(bank_first_mask, cpty_first_mask)`` – boolean arrays of shape
        ``(N_paths,)``.

        * ``bank_first_mask[i]`` is ``True`` iff bank defaults strictly
          before the counterparty (``tau_B < tau_C``).
        * ``cpty_first_mask[i]`` is ``True`` iff counterparty defaults
          strictly before the bank (``tau_C < tau_B``).
    """
    bank_first_mask = tau_B_idx < tau_C_idx
    cpty_first_mask = tau_C_idx < tau_B_idx
    return bank_first_mask, cpty_first_mask
