# XVA Calculations via Local Risk-Minimization

Numerical validation of *"When Defaults Cannot Be Hedged: XVA Calculations via Local Risk-Minimization"* — a pure simulation study implementing the paper's main theorem stack in a one- and multi-asset incomplete-market setting.

## What This Repository Does

This project numerically validates four core theoretical results from the paper:

1. **Exp 1 — Core One-Asset Validation**: BSDE existence and stability, Föllmer-Schweizer decomposition recovery, hedge ratio reconstruction, and the xVA identity `V = Vclean + CVA − DVA + CollVA − FVA` on pre-default states.
2. **Exp 2 — Multi-Asset Scaling**: Extension to d ∈ {2, 5} correlated risky assets with basket-call exposure; dimensional robustness of the locally risk-minimizing framework.
3. **Exp 3 — Filtration Splitting**: Validation of the Section 5 two-step CVA representation under split filtration `F = F^{W^f} ⊗ F^{W^⊥}`, testing wrong-way/right-way risk across dependence regimes.
4. **Exp 4 — KVA Estimation**: Section 6 capital valuation adjustment from conditional Expected Shortfall of cost-process increments of the locally risk-minimizing strategy.

## Repository Structure

```
qca-core-numerical-validation-of-local-risk-minimizati/
│
├── data/                    # Simulation data (no market data used)
│
├── src/                     # Core implementation
│   ├── market_models.py     # GBM simulation, correlated assets, intensity processes
│   ├── defaults.py          # Cox construction for bilateral default times
│   ├── contract.py          # Payoffs, clean value (BSM), A^{R,C} cashflows
│   ├── bsde_solver.py       # Reduced F-BSDE via Least-Squares Monte Carlo
│   ├── hedge.py             # ξ, ψ, ψ^f from BSDE controls; FS decomposition
│   ├── xva.py               # CVA, DVA, CollVA, FVA Monte Carlo estimation
│   ├── diagnostics.py       # Martingale and orthogonality diagnostics
│   ├── kva.py               # KVA via conditional ES of cost process
│   ├── bsde_xva.py          # Unified XVA pipeline wrapper
│   └── utils.py             # Plotting, CI computation, result saving
│
├── exp/                     # Experiment scripts
│   ├── exp_1_core_validation.py
│   ├── exp_2_multi_asset.py
│   ├── exp_3_filtration_split.py
│   └── exp_4_kva.py
│
├── tests/                   # pytest test suite (59 tests)
│   ├── test_market_models.py
│   ├── test_defaults.py
│   ├── test_contract.py
│   └── test_bsde_xva.py
│
├── results/                 # Plots, JSON metrics, and RESULTS.md summary
│   └── RESULTS.md
│
└── README.md
```

## Mathematical Setup

- **Asset**: dS_t = S_t(μ dt + σ dW_t) under P; dS_t = S_t(r¹ dt + σ dW^Q_t) under Q
- **Defaults**: Cox construction, τ^j = inf{t: ∫₀ᵗ λ^j_s ds ≥ E^j}, E^j ~ Exp(1)
- **BSDE**: dY_t = −f̄(t,Y_t,Z_t) dt + Z_t dW_t, Y_T = terminal condition
  - Generator: f̄ = −z·θ_t + (φ^C_t − y)·λ^C_t + (φ^B_t − y)·λ^B_t
- **Hedge**: ξ_t = Z_t·B^f_t / (S_t·σ)
- **xVA identity**: V_t = Vclean_t + CVA_t − DVA_t + CollVA_t − FVA_t

## Quick Start

```bash
# Install dependencies
pip install numpy scipy pandas matplotlib scikit-learn statsmodels

# Run all tests
pytest tests/ -v

# Run experiments
python exp/exp_1_core_validation.py
python exp/exp_2_multi_asset.py
python exp/exp_3_filtration_split.py
python exp/exp_4_kva.py
```

## Baseline Parameters (Exp 1)

| Parameter | Value |
|-----------|-------|
| Maturity T | 1 year |
| Time steps | 52 (weekly) |
| Monte Carlo paths | 5,000 |
| S₀, K | 100 (ATM call) |
| μ, σ | 0.06, 0.20 |
| Repo r¹ | 0.02 |
| Funding r^f | 0.03 |
| Clean discount r | 0.025 |
| λ_B, λ_C | 0.02, 0.03 |
| R_B, R_C | 0.40, 0.40 |
| Collateral α | 0.50 (partial) |

## Key Results (Summary)

| Result | Value | Status |
|--------|-------|--------|
| Clean BSM price | 9.163 | Benchmark |
| BSDE value Y₀ | 8.431 | Stable |
| CVA | 0.081 | > 0 ✓ |
| DVA | 0.001 | > 0 ✓ |
| FVA | 0.022 | > 0 ✓ |
| CollVA | 0.025 | > 0 ✓ |
| KVA (baseline) | 0.066 | > 0 ✓ |
| CVA when λ=0 | 0.000 | = 0 ✓ |
| KVA when λ=0 | 0.000 | = 0 ✓ |
| FVA when r^f=r | ≈0.000 | ≈ 0 ✓ |

See [`results/RESULTS.md`](results/RESULTS.md) for full experiment results.

## Dependencies

- `numpy`, `scipy`, `pandas` — numerical computation
- `scikit-learn` — LSMC regression (PolynomialFeatures, LinearRegression)
- `matplotlib` — visualization
- `statsmodels` — statistical tests
- `pytest` — test framework

## No Market Data Required

This is a pure simulation study. No API keys or external data sources are needed.
