"""
Utility functions for the XVA via local risk-minimization project.

Provides random seed management, confidence interval estimation, plotting
helpers for sample paths and xVA term profiles, summary table printing,
and Markdown result serialisation.
"""

from __future__ import annotations

import json
import os
from typing import Sequence

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------------------
# Random seed management
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    """Set the global random seed for numpy (and scipy, which uses numpy's RNG).

    Parameters
    ----------
    seed : int
        Non-negative integer seed value.
    """
    np.random.seed(seed)


# ---------------------------------------------------------------------------
# Statistical utilities
# ---------------------------------------------------------------------------

def compute_confidence_interval(
    x: np.ndarray,
    confidence: float = 0.95,
) -> tuple[float, float, float]:
    """Compute a Student-t confidence interval for the mean of *x*.

    Parameters
    ----------
    x : np.ndarray
        1-D sample array.
    confidence : float, optional
        Coverage level (default ``0.95``).

    Returns
    -------
    tuple[float, float, float]
        ``(mean, lower, upper)`` where *lower* and *upper* are the bounds of
        the two-sided ``confidence`` interval for the population mean.
    """
    x = np.asarray(x, dtype=float).ravel()
    n = len(x)
    mean = float(np.mean(x))
    sem = float(stats.sem(x))
    alpha = 1.0 - confidence
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
    margin = t_crit * sem
    return mean, mean - margin, mean + margin


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def plot_paths(
    paths: np.ndarray,
    times: np.ndarray,
    title: str,
    xlabel: str,
    ylabel: str,
    n_paths: int = 20,
    figsize: tuple[int, int] = (10, 6),
    save_path: str | None = None,
) -> plt.Figure:
    """Plot a selection of Monte Carlo sample paths.

    Parameters
    ----------
    paths : np.ndarray
        Path matrix of shape ``(N_paths, N_steps+1)``.
    times : np.ndarray
        Time grid, shape ``(N_steps+1,)``.
    title : str
        Figure title.
    xlabel : str
        x-axis label.
    ylabel : str
        y-axis label.
    n_paths : int, optional
        Number of paths to display (default ``20``).
    figsize : tuple[int, int], optional
        Figure size (default ``(10, 6)``).
    save_path : str | None, optional
        File path to save the figure.  The figure is *not* saved when
        ``None`` (default).

    Returns
    -------
    plt.Figure
        The created Matplotlib figure.
    """
    fig, ax = plt.subplots(figsize=figsize)
    n_show = min(n_paths, paths.shape[0])
    for i in range(n_show):
        ax.plot(times, paths[i], lw=0.8, alpha=0.6)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if save_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_xva_terms(
    times: np.ndarray,
    CVA_profile: np.ndarray,
    DVA_profile: np.ndarray,
    CollVA_profile: np.ndarray,
    FVA_profile: np.ndarray,
    title: str = "xVA Terms",
    save_path: str | None = None,
) -> plt.Figure:
    """Plot the time profile of xVA term densities.

    Parameters
    ----------
    times : np.ndarray
        Time grid, shape ``(N_steps+1,)``.
    CVA_profile : np.ndarray
        CVA density at each time step, shape ``(N_steps,)``.
    DVA_profile : np.ndarray
        DVA density, shape ``(N_steps,)``.
    CollVA_profile : np.ndarray
        CollVA density, shape ``(N_steps,)``.
    FVA_profile : np.ndarray
        FVA density, shape ``(N_steps,)``.
    title : str, optional
        Figure title (default ``'xVA Terms'``).
    save_path : str | None, optional
        File path for saving.  Not saved when ``None`` (default).

    Returns
    -------
    plt.Figure
        The created Matplotlib figure.
    """
    # Mid-points of each interval for plotting
    t_mid = 0.5 * (times[:-1] + times[1:])

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(t_mid, CVA_profile, label="CVA", color="red", lw=1.5)
    ax.plot(t_mid, DVA_profile, label="DVA", color="green", lw=1.5)
    ax.plot(t_mid, CollVA_profile, label="CollVA", color="blue", lw=1.5)
    ax.plot(t_mid, FVA_profile, label="FVA", color="orange", lw=1.5)
    ax.axhline(0, color="black", lw=0.6, ls="--")
    ax.set_title(title)
    ax.set_xlabel("Time")
    ax.set_ylabel("xVA density")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if save_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# Summary reporting
# ---------------------------------------------------------------------------

def print_summary_table(results_dict: dict, title: str) -> None:
    """Print a formatted summary table to stdout.

    Parameters
    ----------
    results_dict : dict
        Mapping of label → scalar (or formattable) value.
    title : str
        Table header.
    """
    width = 52
    print()
    print("=" * width)
    print(f"  {title}")
    print("=" * width)
    for key, val in results_dict.items():
        if isinstance(val, float):
            print(f"  {key:<30s} {val:>12.6f}")
        elif isinstance(val, (int, np.integer)):
            print(f"  {key:<30s} {val:>12d}")
        elif isinstance(val, np.ndarray):
            scalar = float(np.mean(val))
            print(f"  {key:<30s} {scalar:>12.6f}  (mean)")
        else:
            print(f"  {key:<30s} {str(val):>12s}")
    print("=" * width)
    print()


def save_results_md(results: dict, filepath: str, title: str) -> None:
    """Serialise a results dictionary to a Markdown file.

    Scalar numeric values are formatted as tables; non-serialisable objects
    (arrays, etc.) are converted to their string representation.

    Parameters
    ----------
    results : dict
        Results to serialise.
    filepath : str
        Output file path (will be created or overwritten).
    title : str
        Document title (rendered as a level-1 heading).
    """
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)

    rows: list[tuple[str, str]] = []
    for key, val in results.items():
        if isinstance(val, float):
            rows.append((key, f"{val:.6f}"))
        elif isinstance(val, (int, np.integer)):
            rows.append((key, str(int(val))))
        elif isinstance(val, np.ndarray):
            if val.size == 1:
                rows.append((key, f"{float(val):.6f}"))
            else:
                rows.append((key, f"array shape={val.shape}, mean={float(np.mean(val)):.6f}"))
        elif isinstance(val, dict):
            rows.append((key, json.dumps({k: str(v) for k, v in val.items()})))
        else:
            rows.append((key, str(val)))

    with open(filepath, "w") as fh:
        fh.write(f"# {title}\n\n")
        fh.write("| Key | Value |\n")
        fh.write("|-----|-------|\n")
        for key, val_str in rows:
            fh.write(f"| {key} | {val_str} |\n")
        fh.write("\n")
