# XVA via Local Risk-Minimization – Project Notes

## Repository layout
```
src/              Python package (market models, defaults, contract)
tests/            Test suite
data/             Raw / processed data
exp/              Experiment scripts
results/          Output artefacts
```

## src/ module summary

### `market_models.py`
- `simulate_gbm` – single-asset GBM under P (Euler-Maruyama). Returns dict with
  `S (N_paths×N_steps+1)`, `dW`, `W`, `B1/Bf/Br` (1-D deterministic bonds).
- `simulate_multi_asset_gbm` – d-asset correlated GBM. Cholesky of `corr_mat`
  applied as `Z @ L.T`. Returns `S (N_paths×N_steps+1×d)`, `B1 (d×N_steps+1)`.
- `compute_market_price_of_risk` – `(mu - r1) / sigma` (scalar or array).
- `simulate_intensity_constant` – constant `(N_paths, N_steps+1)` matrix.
- `simulate_jacobi_intensity` – bounded Jacobi SDE; Euler-Maruyama + reflection
  then hard clip.
- `simulate_ou_intensity` – OU process clipped to `[lower, upper]`.

### `defaults.py`
- `generate_default_times` – Cox construction via right-endpoint cumulative
  hazard `np.cumsum(intensity*dt)`. Sentinel index `N_steps+1` = no default.
- `default_indicator_paths` / `survival_indicator_paths` – boolean
  `(N_paths, N_steps+1)` arrays.
- `pre_default_mask` – strict inequalities: `tau_B < tau_C` → bank first.
  Simultaneous defaults → neither mask is True.

### `contract.py`
- Payoffs: `european_call_payoff`, `european_put_payoff`, `basket_call_payoff`.
- `compute_clean_value_bsm` – vectorised BSM; intrinsic value at `T_remaining=0`.
- `compute_clean_value_mc` – simplified cross-sectional estimator; prefer BSM
  for European contracts. Returns `E_Q[-(Br_t/Br_T)*X | F_t]`.
- `compute_closeout` – `Q = -V + delta_A`.
- `collateral_rule` – `'none'` / `'partial'` / `'full'`.
- `compute_collateral_remuneration_rate` – `r_c_lend` when `C<0`, `r_c_borrow`
  when `C>=0`.
- `compute_closeout_exposure` – `Y_tau = Q_tau - C_{tau^-}`.
- `compute_recovery_payoff` – split-default convention with recovery rates
  `R_B`, `R_C`.
- `build_cashflow_process` – assembles `L_increments (N_paths×N_steps)` and
  `Rk_tau (N_paths,)`. Increments are **undiscounted**; caller applies `1/Bf`.

### `bsde_solver.py`
Least-Squares Monte Carlo (LSMC) solver for the reduced XVA F-BSDE.

**Generator**: `f_bar(t,y,z) = -z*theta + (phi_C-y)*lambda_C + (phi_B-y)*lambda_B`

Key functions:
- `basis_functions_1d(S_t, Vclean_t, C_t, degree)` – polynomial basis via
  `sklearn.PolynomialFeatures`; optional Vclean and C columns appended.
  Returns `(N_paths, n_basis)`.
- `basis_functions_nd(S_t_matrix, Vclean_t, C_t, degree)` – same for d-dim S.
- `estimate_Z_from_regression(Y_next, dW_t, basis, dt)` – Z via
  `lstsq(basis, Y_next*dW_t/dt)` (Clark-Ocone identity). Returns `(n_alive,)`.
- `bsde_solver_lsmc(terminal_Y, dW, dt, times, theta, lam_B, lam_C, phi_B,
  phi_C, S, Vclean, C, tau_idx, survival_mask, degree)` – main backward
  loop with predictor-corrector (two f_bar evaluations per step). Returns
  `{'Y': (N_paths, N_steps+1), 'Z': (N_paths, N_steps)}`.
- `bsde_solver_multi_asset(...)` – d-dimensional version; Z has shape
  `(N_paths, N_steps, d)`, one regression per Brownian component.

**Convention**: `tau_idx[n] = N_steps+1` means no default; alive at t iff
`tau_idx > t`. Defaulted paths have Y = 0.

### `hedge.py`
Hedge ratios and Föllmer-Schweizer (FS) decomposition.

- `compute_hedge_ratio_1d(Z, Bf, S, sigma, dt)` – `xi = Z*Bf/(S*sigma)`.
  Returns `(N_paths, N_steps)`.
- `compute_hedge_ratio_nd(Z_matrix, Bf, S_matrix, sigma_vec)` – per-asset
  `xi^i = Z^i*Bf/(S^i*sigma_i)`. Returns `(N_paths, N_steps, d)`.
- `compute_repo_holding(xi, S, B1)` – `psi = -xi*S/B1`; handles 2-D and 3-D
  `B1` inputs via ndim check before adding `np.newaxis`.
- `compute_treasury_position(Y, L_cumulative)` – `psi_f = Y + L_cumulative`.
- `check_repo_constraint(xi, S, psi, B1, tol)` – max/mean |xi*S + psi*B1|.
- `compute_fs_decomposition(Y, xi, S, B1, Bf, dW, dt, tau_idx, L_terminal)` –
  FS decomposition: `hedge_integral = sum xi*(B1/Bf)*d(S/B1)`, stopped at tau.
  `residual_H = -L_terminal - Y0 - hedge_integral`. Returns dict.
- `compute_cost_process(Y, xi, S, B1, Bf, dW, dt, tau_idx, L_increments)` –
  `C_t = Y_t - Y0 - cumsum(xi*dX) - cumsum(L)`. Returns `(N_paths, N_steps+1)`.

### `xva.py`
Monte Carlo estimation of CVA, DVA, CollVA, FVA and decomposition error.

- `compute_cva(Vclean, C, Br, tau_C_idx, tau_B_idx, tau_idx, R_C, dt, T, N)` –
  CVA = E[1_{cpty first, tau<=T} * (Br0/Br_tau) * (1-R_C) * (Vclean-C-)^+].
  Returns `{'cva': scalar, 'contributions': (N_paths,)}`.
- `compute_dva(...)` – same structure for bank default; negative-exposure term.
- `compute_collva(C, Br, rbar_c, rf, tau_idx, dt, T, N)` – scalar integral
  E[∫ C*(Br0/Br)*(rbar_c-rf) dt over alive steps].
- `compute_fva(V, Br, rf, r, tau_idx, dt, T, N)` – scalar integral of
  V*(Br0/Br)*(rf-r).
- `compute_xva_decomposition_error(V, Vclean, CVA, DVA, CollVA, FVA, tau_idx,
  N)` – error |V-(Vclean+CVA-DVA+CollVA-FVA)| on alive (n,t) pairs.
- `compute_all_xva(...)` – wrapper returning all xVA scalars + contributions +
  `decomposition_error` dict.

### `diagnostics.py`
Statistical tests for validating the LSMC solution.

- `test_cost_process_martingale(cost, tau_idx, N_steps, N_paths, n_lags)` –
  per-step t-tests on increments + lag regression R². Returns
  `increment_means`, `increment_pvalues`, `overall_mean`, `p_value_approx`,
  `regression_R2`.
- `test_orthogonality(cost_inc, gain_inc, tau_idx)` – Pearson correlation
  between residual-cost and traded-gain increments via `scipy.stats.pearsonr`.
- `compute_martingale_diagnostics(Y, tau_idx, dt, times)` – OLS slope/intercept
  of Y_{t+1} ~ Y_t per step; reports overall increment mean and pooled p-value.
- `compute_reconstruction_error(L_terminal, Y0, hedge_integral, residual_H)` –
  checks |(-L)-(Y0+hedge+H)| (should be machine-epsilon).
- `run_all_diagnostics(...)` – runs all four checks; returns combined dict with
  keys `martingale_test`, `orthogonality_test`, `y_martingale`, `reconstruction`.

### `kva.py`
Capital Valuation Adjustment via cost-process Expected Shortfall.

**Formula**: `KVA_0 = E_Q[∫_0^{τ∧T} (Br0/Br_u)*h*ES_α[ΔC_{u,Δt}|G_u] du]`

- `compute_conditional_es(increments, alpha, method)` – empirical tail average:
  sort, take `sorted[floor(alpha*n):]`, return mean. (Top (1-α) fraction.)
- `compute_kva_0(cost, Br, tau_idx, dt, times, alpha, hurdle_rate,
  Delta_t_steps, N_steps)` – direct MC: at each step compute cross-sectional
  ES of ΔC, discount, sum. Returns `{'KVA_0', 'es_profile', 'kva_integrand_profile'}`.
- `compute_kva_time_profile(...)` – remaining KVA at each t (backwards sum of
  future discounted integrands). Returns `(N_steps+1,)`.
- `kva_sensitivity_analysis(cost, Br, tau_idx, dt, times, alpha_list,
  hurdle_rate_list, Delta_t_steps_list)` – grid search via `itertools.product`;
  returns dict keyed by `(alpha, hurdle_rate, Delta_t_steps)` tuples.

## Design patterns across new modules
- All path arrays: `(N_paths, N_steps+1)` for stock/values; `(N_paths, N_steps)`
  for dW/Z/xi/psi.
- Default sentinel: `tau_idx[n] = N_steps+1` for no-default paths.
- Alive mask: `tau_idx[:, None] > np.arange(N_steps+1)[None, :]` – recomputed
  locally to avoid passing extra arguments.
- Regressions use `np.linalg.lstsq(basis, target, rcond=None)` throughout.
- Dead paths have Y = 0, Z = 0, xi = 0 after default.

### `utils.py`
General utilities shared across experiments and tests.

- `set_seed(seed)` – `np.random.seed(seed)` for reproducibility.
- `compute_confidence_interval(x, confidence=0.95)` – Student-t CI via
  `scipy.stats.sem`; returns `(mean, lower, upper)`.
- `plot_paths(paths, times, title, xlabel, ylabel, n_paths, figsize, save_path)` –
  plots up to n_paths sample paths; saves figure if `save_path` given.
- `plot_xva_terms(times, CVA_profile, DVA_profile, CollVA_profile, FVA_profile, ...)` –
  plots xVA density profiles at midpoints `0.5*(times[:-1]+times[1:])`.
- `print_summary_table(results_dict, title)` – formatted ASCII table.
- `save_results_md(results, filepath, title)` – Markdown table; numpy arrays
  rendered as `shape + mean`, dicts as JSON.

### `bsde_xva.py`
XVA computation layer wrapping `bsde_solver.py`.

- `compute_phi_paths(Vclean, C, R_B, R_C)` – builds BSDE jump targets:
  `phi_C = C + R_C*(Q-C)^+ - (Q-C)^-` where Q=Vclean; returns `(phi_B, phi_C)`.
- `compute_hedge_ratios(Z_paths, S_paths, sigma)` – `xi = Z / (sigma * S_left)`;
  shape `(N_paths, N_steps)`.
- `compute_hedge_ratios_multi(Z_paths, S_paths, sigma_vec)` – componentwise for
  d-asset case; shape `(N_paths, N_steps, d)`.
- `check_repo_constraint(xi, S, B1)` – computes stock exposure `xi*S`, repo
  exposure `-xi*B1`, and `residual_mean = mean|xi*S - xi*B1| / mean|xi*S|`.
- `compute_xva_terms(Y, C, times, Br, rf, r_c_lend, r_c_borrow, lam_B, lam_C,
  R_B, R_C)` – CVA/DVA/FVA/CollVA as MC integrals using `disc = 1/Br[k]`;
  infers spot risk-free rate from `log(Br[k+1]/Br[k])/dt`. Returns scalar
  totals and profile arrays `(N_steps,)`.
- `compute_kva(Y, C, times, Br, lam_B, lam_C, hurdle_rate, alpha)` – capital
  `K_t = (lam_B+lam_C)*PFE_alpha(|Y-C|)`; KVA = MC integral.
- `run_xva_pipeline(...)` – end-to-end one-liner for single-asset European call.

**xVA sign convention**:
  `XVA_total = -CVA + DVA - FVA - CollVA`  (added to V^{clean} for total Y0)

## Experiment modules

### `exp/exp_1_core_validation.py`
One-asset core validation. Run with `run_exp1_core(params=None, save_results=True)`.

Baseline: T=1, N_steps=52, N_paths=5000, S0=100, K=100, r=0.025, sigma=0.2,
lambda_B=0.02, lambda_C=0.03, R_B=R_C=0.4, alpha_coll=0.5.

Key outputs: `V0_bs`, `Y0_bsde`, `CVA`, `DVA`, `FVA`, `CollVA`, `KVA`.
Saves JSON + MD to `results/exp1_results.*` and plots to `results/exp1_*.png`.
Special cases: no-default (lambda=0) and no-spread (rf=r, rbar_c=rf).

### `exp/exp_2_multi_asset.py`
Multi-asset scaling. `run_exp2_multi_asset(d_list=[2,5])`.

For each `d`: equal-weight basket call, correlated GBM via Cholesky.
Basket clean value approximated by nested MC (N_inner=200 inner paths).
Studies three correlation levels: 0.0, 0.3, 0.7.

### `exp/exp_3_filtration_split.py`
Two-step CVA validation. `run_exp3_filtration_split()`.

Three regimes (rho_lambda ∈ {0, 0.5, 0.9}): intensity mixed as
`rho*W^f + sqrt(1-rho^2)*W^perp` (OU mean-reverting).
Direct CVA vs. two-step approximation (Section 5 formula via OU mean-reversion).

### `exp/exp_4_kva.py`
KVA estimation. `run_exp4_kva()`.

Grid search over alpha ∈ {0.90, 0.95, 0.99} × hurdle_rate ∈ {0.05, 0.10, 0.15}.
Benchmarks: no-default, no-spread, zero-collateral, full-collateral.
Sensitivity to lambda: values {0.01, 0.02, 0.05, 0.10}.

## Tests (tests/)

| File | Coverage | Count |
|------|----------|-------|
| `test_market_models.py` | GBM, multi-asset, intensities, MPR | 12 |
| `test_defaults.py` | Cox construction, indicators, masks | 10 |
| `test_contract.py` | Payoffs, BSM, collateral, recovery | 17 |
| `test_bsde_xva.py` | BSDE terminal, no-default, xVA signs | 17 |

All 59 tests pass in < 1 second (N_paths=500, N_steps=10 for BSDE tests).

**Key test design decisions**:
- No-default test: sets `r1=r` so Q-measure drift = r; uses 30% tolerance for LSMC.
- CVA/DVA=0 tests: set lambda=0 → integral integrand is identically 0.
- FVA=0: set `rf=r` → rate differential is 0.
- CollVA=0: set `r_c_lend=r_c_borrow=rf` → rate differential is 0.
- KVA=0: set `lambda_B=lambda_C=0` → `lam_total_k=0` → `K_t=0`.

## Environment
- Python 3.12, numpy 1.26, scipy 1.14, pandas 2.2, scikit-learn 1.5.1,
  matplotlib (Agg backend used in utils.py).
- No `requirements.txt` present; install via `pip install numpy scipy pandas scikit-learn matplotlib`.
- Package is importable as `from src.<module> import ...` from the project root.
- All experiment files have `sys.path.insert(0, '/workspace/project')` at top.
